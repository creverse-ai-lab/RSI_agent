"""Lessons written by one run and read by a later run of another project in the same database."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.memory import lessons_from_round, mechanism, memory_config, select_lessons
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from .test_redesign import DRAFT, Redesigner, code_step, proposal
from .test_sequential_repairs import PunctuationRoles


def manifest(project, **options):
    return {"project": project, "guide": "Collapse repeated dots and dashes.", "metric": "exact",
            "research_features": "baseline", "pipeline": {"steps": [DRAFT]},
            "design": [{"id": f"{project}-example", "input": f"{project} x--", "expected": f"{project} x-"}],
            "dev": [{"id": f"{project}-both", "input": f"{project} a--b..", "expected": f"{project} a-b."},
                    {"id": f"{project}-clean", "input": f"{project} c-d.", "expected": f"{project} c-d."}],
            "final": [{"id": f"{project}-held", "input": f"{project} e..f--", "expected": f"{project} e.f-"}],
            "case_slots_per_round": 2, "few_shot": False, "memory": {"scope": "all"}, **options}


class MemoryGraphTest(unittest.IsolatedAsyncioTestCase):
    async def run_in(self, store, model, data, rounds=1):
        validate_manifest(data)
        run = store.begin(data["project"], data, {})
        await build_graph(model, data, store, run["id"], None, rounds).ainvoke({"checkpoint": {}})
        return run["id"], store.get(run["id"])["checkpoint"]

    async def test_lessons_cross_projects_and_reach_router_patcher_and_designer(self):
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            first = PunctuationRoles()
            first_id, _ = await self.run_in(store, first, manifest("alpha"))
            self.assertFalse(any("experience" in p for _, p in first.calls))
            self.assertEqual(store.recall("another-run", 50)[0]["project"], "alpha")
            self.assertEqual(store.recall(first_id, 50), [])  # a run never reads its own lessons

            designer = Redesigner([proposal(code_step())])
            await self.run_in(store, designer, manifest("beta"))
            routing = next(p for role, p in designer.calls if role == "R6" and "mode" not in p)
            lessons = routing["experience"]
            self.assertEqual({row["project"] for row in lessons}, {"alpha"})
            self.assertEqual({row["kind"] for row in lessons}, {"item_repair"})
            self.assertEqual({(row["need"], tuple(row["mechanism"]), row["local_outcome"], row["cross_case"])
                              for row in lessons}, {("format", ("edit llm instruction",), "verified", "selected")})
            redesign, = [p for role, p in designer.calls if role == "R7" and p.get("mode") == "redesign"]
            self.assertNotIn("experience", redesign)  # alpha recorded no redesign or example trial

            third = PunctuationRoles()
            await self.run_in(store, third, manifest("gamma"))
            patch = next(p for role, p in third.calls if role == "R7" and p.get("mode") == "patch")
            self.assertEqual({row["project"] for row in patch["experience"]}, {"alpha"})
            gamma_router = next(p for role, p in third.calls if role == "R6" and "mode" not in p)
            kinds = {(row["project"], row["kind"]) for row in gamma_router["experience"]}
            self.assertEqual(kinds, {("alpha", "item_repair"), ("beta", "redesign")})
            beta = next(row for row in gamma_router["experience"] if row["project"] == "beta")
            self.assertEqual((beta["mechanism"], beta["cross_case"]), (["from llm", "to llm > code + tests"], "selected"))
            stored = json.dumps(store.recall("x", 50), ensure_ascii=False)
            for private in ("a--b..", "a-b.", "c-d.", "e..f--", '"expected"', "x--"):
                self.assertNotIn(private, stored)

    async def test_memory_is_off_by_default_and_scoped_to_the_project_when_on(self):
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            await self.run_in(store, PunctuationRoles(), manifest("alpha"))
            for setting in (None, False):
                with self.subTest(setting=setting):
                    data = manifest(f"beta-{setting}")
                    data.pop("memory") if setting is None else data.update(memory=setting)
                    silent = PunctuationRoles()
                    await self.run_in(store, silent, data)
                    self.assertFalse(any("experience" in p for _, p in silent.calls))
            self.assertEqual({row["project"] for row in store.recall("x", 50)}, {"alpha"})
            # The default scope reads this project's earlier runs and nothing from another project.
            own = PunctuationRoles()
            await self.run_in(store, own, manifest("gamma", memory=True))
            self.assertFalse(any("experience" in p for _, p in own.calls))
            again = PunctuationRoles()
            await self.run_in(store, again, {**manifest("gamma", memory=True), "guide": "Collapse repeated dashes and dots."})
            seen = [row["project"] for _, p in again.calls for row in p.get("experience", [])]
            self.assertTrue(seen)
            self.assertEqual(set(seen), {"gamma"})
        self.assertIsNone(memory_config({}))
        self.assertEqual(memory_config({"memory": True}), {"limit": 6, "scope": "project"})
        for bad in ("on", {"limit": 0}, {"limit": 21}, {"size": 3}, {"scope": "team"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                memory_config({"memory": bad})


class LessonTest(unittest.TestCase):
    def test_mechanism_names_operations_without_project_text(self):
        llm = {"id": "a", "op": "llm", "arg": "secret instruction", "sources": ["input"]}
        edits = [{"index": 0, "before": llm, "after": {**llm, "arg": "other"}},
                 {"index": 1, "before": None, "after": {"id": "b", "op": "code", "arg": "def run(x):\n    return x",
                                                         "sources": ["a"], "when": {"on": "a", "test": "@", "else": "a"}}},
                 {"index": 0, "before": llm, "after": {"id": "a", "op": "expr", "arg": "@", "sources": ["input"]}},
                 {"index": 0, "before": llm, "after": {**llm, "sources": ["other"]}},
                 {"index": 0, "before": llm, "after": None}]
        self.assertEqual(mechanism(edits), ["edit llm instruction", "append code + when", "replace llm with expr",
                                            "edit llm instruction and rewire its sources", "remove llm"])

    def test_round_lessons_record_prediction_and_both_outcomes(self):
        step = {"id": "draft", "op": "llm", "arg": "a", "sources": ["input"]}
        item = {"id": "i1", "need": "format", "claim": "Too   long " + "x" * 400,
                "repair_plan": {"action": "Tighten the instruction", "expected_behavior": "Shorter"},
                "proposal": {"edits": [{"index": 0, "before": step, "after": {**step, "arg": "b"}}],
                             "reason": "The limit was missing", "check": "Output has at most 20 words"}}
        rd = {"round": 1, "selected": "base", "candidates": {"cand": {"comparison": {
                  "eligible": False, "pairs": {"other": {"delta": -1, "new_violations": []}}}}},
              "cases": [{"case_id": "c", "items": [item, {**deepcopy(item), "id": "i2"}],
                         "repair_origin": {"candidate_id": "cand"},
                         "repair_steps": [{"id": "i1", "outcome": "verified", "reason": "reflected"},
                                          {"id": "i2", "outcome": "rejected", "reason": "R8 found a regression"},
                                          {"id": "i3", "outcome": "unattempted"}]}]}
        held, failed = lessons_from_round(rd, "p", "semantic", {"steps": [step]})
        self.assertEqual((held["local_outcome"], held["cross_case"]), ("verified", "regressed_another_case"))
        self.assertEqual((failed["local_outcome"], failed["cross_case"]), ("rejected", "not_compared"))
        self.assertEqual((held["predicted"], held["rationale"]), ("Output has at most 20 words", "The limit was missing"))
        self.assertLessEqual(len(held["problem"]), 300)
        self.assertTrue(held["problem"].startswith("Too long x"))

    def test_selection_prefers_the_same_need_and_measured_results_without_repeats(self):
        def lesson(need, cross, kind="item_repair", how="edit llm instruction"):
            return {"kind": kind, "need": need, "mechanism": [how], "local_outcome": "verified", "cross_case": cross}
        pool = [lesson("missing_fact", "selected"), lesson("format", "not_compared"), lesson("format", "selected"),
                lesson("format", "selected"), lesson(None, "selected", "redesign", "to code")]
        picked = select_lessons(pool, {"format"}, 3)
        self.assertEqual([(row["need"], row["cross_case"]) for row in picked],
                         [("format", "selected"), ("format", "not_compared"), ("missing_fact", "selected")])
        self.assertEqual([row["kind"] for row in select_lessons(pool, (), 5, kinds=("redesign",))], ["redesign"])


if __name__ == "__main__":
    unittest.main()
