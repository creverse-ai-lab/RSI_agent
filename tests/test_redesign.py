"""Whole-pipeline redesign, the restructure route and the pool of partial winners, on the real graph."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.redesign import partial_winners, redesign_config, update_frontier
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from .test_sequential_repairs import PunctuationRoles

COLLAPSE = 'import re\n\ndef run(text):\n    return re.sub(r"([.-])\\1+", r"\\1", text)\n'
TESTS = [{"args": ["a--b.."], "expected": "a-b."}, {"args": ["a-b."], "expected": "a-b."}]
DRAFT = {"id": "draft", "op": "llm", "arg": "copy", "sources": ["input"]}


def code_step(tests=TESTS, source=COLLAPSE):
    return {"id": "collapse", "op": "code", "sources": ["draft"], "arg": source, "tests": tests}


class Redesigner(PunctuationRoles):
    """Item repairs are blocked; only a whole-pipeline proposal can add the missing mechanism."""

    def __init__(self, proposals, **options):
        super().__init__(**{"initial_route": "defer", "trial": "impossible", **options})
        self.proposals = list(proposals)

    async def __call__(self, role, payload):
        if role == "R7" and payload.get("mode") == "redesign":
            self.calls.append((role, deepcopy(payload)))
            return self.proposals.pop(0)
        return await super().__call__(role, payload)


def proposal(*steps):
    return {"pipeline": {"steps": [DRAFT, *steps]}, "changes": ["Apply the exact collapsing rule in code"],
            "check": "Repeated marks become single; single marks stay", "reason": "The rule is mechanical"}


class RedesignGraphTest(unittest.IsolatedAsyncioTestCase):
    async def run_graph(self, model, rounds=1, **manifest_options):
        manifest = {"project": "punctuation", "guide": "Collapse repeated dots and dashes.",
                    "metric": "exact", "research_features": "baseline", "pipeline": {"steps": [DRAFT]},
                    "design": [{"id": "example", "input": "x--", "expected": "x-"}],
                    "dev": [{"id": "both", "input": "a--b..", "expected": "a-b."},
                            {"id": "clean", "input": "c-d.", "expected": "c-d."}],
                    "final": [{"id": "held-out", "input": "e..f--", "expected": "e.f-"}],
                    "case_slots_per_round": 2, "few_shot": False, **manifest_options}
        validate_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            run = store.begin("punctuation", manifest, {})
            await build_graph(model, manifest, store, run["id"], None, rounds).ainvoke({"checkpoint": {}})
            return store.get(run["id"])["checkpoint"]

    def redesigns(self, model):
        return [p for role, p in model.calls if role == "R7" and p.get("mode") == "redesign"]

    async def test_stagnant_round_adopts_a_tested_code_step(self):
        model = Redesigner([proposal(code_step())])
        cp = await self.run_graph(model)
        rd = cp["rounds"][0]
        report = rd["redesign"]
        self.assertEqual((report["status"], report["trigger"], report["outcome"]), ("compared", "stagnation", "eligible"))
        self.assertEqual(rd["selected"], report["pipeline_id"])
        self.assertEqual([s["op"] for s in cp["pipeline"]["steps"]], ["llm", "code"])
        self.assertEqual({k: run["output"] for k, run in cp["runs"].items()}, {"both": "a-b.", "clean": "c-d."})
        self.assertEqual(cp["final"]["working"]["held-out"]["output"], "e.f-")
        self.assertEqual((cp["final"]["status"], cp["final"]["release_reasons"]), ("complete", []))
        self.assertFalse(cp["release_blocked"])
        request, = self.redesigns(model)
        self.assertEqual([row["case_id"] for row in request["failures"]], ["both"])
        self.assertEqual([f["claim"] for f in request["failures"][0]["findings"]], ["Duplicate dash", "Duplicate dot"])
        self.assertIn("code", request["allowed_operation_ids"])
        serialized = json.dumps(request)
        for hidden in ('"expected":', "e..f--", "e.f-"):
            self.assertNotIn(hidden, serialized)

    async def test_failed_code_tests_return_to_the_designer_once(self):
        broken = code_step(tests=[{"args": ["a--b"], "expected": "ab"}])
        model = Redesigner([proposal(broken), proposal(code_step())])
        cp = await self.run_graph(model)
        first, second = self.redesigns(model)
        self.assertNotIn("rejected_proposal", first)
        self.assertIn("code tests failed", second["rejected_proposal"]["reason"])
        self.assertEqual(second["rejected_proposal"]["pipeline"]["steps"][1], broken)
        self.assertEqual(cp["rounds"][0]["redesign"]["status"], "compared")
        self.assertEqual(cp["pipeline"]["steps"][-1], code_step())

    async def test_invalid_or_declined_redesign_keeps_the_baseline(self):
        unsafe = code_step(source="import os\n\ndef run(text):\n    return os.getcwd()")
        cases = {
            "unsafe twice": ([proposal(unsafe), proposal(unsafe)], "withheld", "may import only"),
            "declined": ([{"pipeline": None, "reason": "The input lacks the needed fact"}], "declined", "lacks"),
            "same pipeline": ([proposal(), proposal()], "withheld", "at least|repeats the current"),
            "no change list": ([{**proposal(code_step()), "changes": []}] * 2, "withheld", "changes and a check"),
        }
        for name, (proposals, status, reason) in cases.items():
            with self.subTest(name=name):
                cp = await self.run_graph(Redesigner(proposals))
                report = cp["rounds"][0]["redesign"]
                self.assertEqual(report["status"], status)
                self.assertRegex(report["reason"], reason)
                self.assertEqual(cp["pipeline"], {"steps": [DRAFT]})
                self.assertEqual(cp["rounds"][0]["candidates"], {})

    async def test_a_regressing_redesign_is_measured_but_not_selected(self):
        eager = code_step(source="def run(text):\n    return text.replace('-', '').replace('.', '')",
                          tests=[{"args": ["a--"], "expected": "a"}])
        cp = await self.run_graph(Redesigner([proposal(eager)]))
        rd = cp["rounds"][0]
        self.assertEqual((rd["redesign"]["status"], rd["redesign"]["outcome"]), ("compared", "not_eligible"))
        comparison = rd["candidates"][rd["redesign"]["pipeline_id"]]["comparison"]
        self.assertFalse(comparison["eligible"])
        self.assertEqual(cp["pipeline"], {"steps": [DRAFT]})

    async def test_partial_winner_is_carried_to_the_next_rounds_designer(self):
        narrow = code_step(source=COLLAPSE.replace("return re.sub", "return text.upper() if '--' not in text else re.sub"),
                           tests=[{"args": ["a--b.."], "expected": "a-b."}])
        model = Redesigner([proposal(narrow), proposal(code_step())])
        cp = await self.run_graph(model, rounds=2)
        first, second = cp["rounds"]
        losing = first["redesign"]["pipeline_id"]
        self.assertEqual(first["redesign"]["outcome"], "not_eligible")
        self.assertEqual(first["frontier"], [{"id": losing, "round": 1, "wins": ["both"], "losses": ["clean"]}])
        earlier, later = self.redesigns(model)
        self.assertEqual((earlier["partial_winners"], earlier["prior_redesigns"]), ([], []))
        self.assertEqual(later["partial_winners"], [{"pipeline": first["redesign"]["pipeline"],
                                                     "improved_cases": ["both"], "regressed_cases": ["clean"]}])
        self.assertEqual([(row["round"], row["outcome"]) for row in later["prior_redesigns"]], [(1, "not_eligible")])
        self.assertEqual(second["selected"], second["redesign"]["pipeline_id"])
        self.assertEqual(second["frontier"], [])
        self.assertEqual(cp["pipeline"]["steps"][-1], code_step())

    async def test_alternatives_race_on_unsolved_cases_before_the_controls(self):
        eager = code_step(source="def run(text):\n    return text.replace('-', '').replace('.', '')",
                          tests=[{"args": ["a--"], "expected": "a"}])
        narrow = code_step(source=COLLAPSE.replace("return re.sub", "return text.upper() if '--' not in text else re.sub"),
                           tests=[{"args": ["a--b.."], "expected": "a-b."}])
        options = [proposal(code_step()), proposal(eager), proposal(narrow), proposal(code_step())]
        model = Redesigner([{"candidates": options, "reason": "Three ways to apply the exact rule"}])
        cp = await self.run_graph(model, redesign={"candidates": 3})
        rd = cp["rounds"][0]
        request, = self.redesigns(model)
        self.assertEqual(request["max_candidates"], 3)
        trials = rd["redesign"]["trials"]
        self.assertEqual([t["outcome"] for t in trials], ["eligible", "eliminated_on_unsolved_cases", "not_eligible"])
        self.assertEqual([t["focus"]["cases"] for t in trials], [["both"]] * 3)
        self.assertEqual(set(rd["candidates"]), {trials[0]["pipeline_id"], trials[2]["pipeline_id"]})
        self.assertEqual((rd["redesign"]["status"], rd["redesign"]["pipeline_id"]), ("compared", trials[0]["pipeline_id"]))
        self.assertEqual(rd["selected"], trials[0]["pipeline_id"])
        # The eliminated alternative never ran on the already-correct control case.
        runs = [p for role, p in model.calls if role == "TASK" and p["sources"]["input"] == "c-d."]
        self.assertEqual(len(runs), 3)  # baseline and the two survivors
        # The selected design already solves the case the narrow one won, so nothing is left to combine.
        self.assertEqual(rd["frontier"], [])

    async def test_one_invalid_alternative_does_not_block_a_valid_one(self):
        unsafe = code_step(source="import os\n\ndef run(text):\n    return os.getcwd()")
        model = Redesigner([{"candidates": [proposal(unsafe), proposal(code_step())], "reason": "Two designs"}])
        cp = await self.run_graph(model)
        report = cp["rounds"][0]["redesign"]
        self.assertEqual(len(self.redesigns(model)), 1)
        self.assertIn("may import only", report["rejected_proposal"]["reason"])
        self.assertEqual([t["outcome"] for t in report["trials"]], ["eligible"])
        self.assertEqual(cp["pipeline"]["steps"][-1], code_step())

    async def test_router_restructure_request_reaches_the_designer(self):
        class Router(Redesigner):
            async def __call__(self, role, payload):
                if role == "R6" and "mode" not in payload and payload["checklist"]:
                    self.calls.append((role, deepcopy(payload)))
                    return {"route": "restructure", "ids": ["i1", "i2"], "structure": "code",
                            "structure_change": "Keep the draft and add a code stage that collapses repeated marks",
                            "reason": "An exact rule is delegated to a model", "hypothesis": "Code applies it exactly",
                            "falsifier": "A repeated mark survives"}
                return await super().__call__(role, payload)

        model = Router([proposal(code_step())], trial=None)
        cp = await self.run_graph(model, redesign={"on_stagnation": False})
        row = cp["rounds"][0]["cases"][0]
        self.assertEqual((row["route"], row["restructure_request"]["structure"]), ("restructure", "code"))
        self.assertIsNone(row["candidate"])
        self.assertFalse([p for role, p in model.calls if role == "R7" and p.get("mode") == "patch"])
        request, = self.redesigns(model)
        self.assertEqual(request["trigger"], "router_request")
        self.assertEqual([(r["case_id"], r["ids"]) for r in request["requests"]], [("both", ["i1", "i2"])])
        self.assertEqual(cp["pipeline"]["steps"][-1]["op"], "code")

    async def test_redesign_can_be_disabled_or_limited_to_router_requests(self):
        for setting in (False, {"on_stagnation": False}):
            with self.subTest(setting=setting):
                model = Redesigner([proposal(code_step())])
                cp = await self.run_graph(model, redesign=setting)
                self.assertFalse(self.redesigns(model))
                self.assertEqual(cp["rounds"][0]["redesign"]["status"], "disabled" if setting is False else "skipped")
                self.assertEqual(cp["pipeline"], {"steps": [DRAFT]})
        self.assertEqual(redesign_config({}), {"on_stagnation": True, "candidates": 2})
        for bad in ("yes", {"on_stagnation": 1}, {"always": True}, {"candidates": 0}, {"candidates": 5}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redesign_config({"redesign": bad})

    async def test_a_selectable_item_repair_needs_no_redesign(self):
        model = Redesigner([], initial_route="change", trial=None)
        cp = await self.run_graph(model)
        self.assertFalse(self.redesigns(model))
        self.assertEqual(cp["rounds"][0]["redesign"]["status"], "skipped")
        self.assertEqual(cp["pipeline"]["steps"][0]["arg"], "both")

    async def test_item_patch_with_code_runs_its_tests_before_the_probe(self):
        class CodePatcher(PunctuationRoles):
            attempts = 0

            async def __call__(self, role, payload):
                if role == "R7" and payload.get("mode") == "patch":
                    self.calls.append((role, deepcopy(payload)))
                    CodePatcher.attempts += 1
                    tests = TESTS if "rejected_proposal" in payload else [{"args": ["a--"], "expected": "a"}]
                    return {"edits": [{"index": 1, "before": None, "after": code_step(tests)}],
                            "check": "Repeated marks collapse", "reason": "Exact rule"}
                if role == "R6" and "mode" not in payload:
                    reply = await super().__call__(role, payload)
                    return {**reply, "component_roles": {}, "new_component_role": "Collapse repeated marks in code"}
                return await super().__call__(role, payload)

        model = CodePatcher(select_one=True)
        cp = await self.run_graph(model)
        row = cp["rounds"][0]["cases"][0]
        first = row["repair_steps"][0]
        self.assertIn("code tests failed", first["rejected_proposal"]["reason"])
        self.assertEqual(first["outcome"], "verified")
        self.assertEqual(cp["pipeline"]["steps"][-1], code_step())
        self.assertEqual(cp["runs"]["both"]["output"], "a-b.")


class FrontierTest(unittest.TestCase):
    @staticmethod
    def runs(**scores):
        return {key: {"grade": {"score": value}, "output": key} for key, value in scores.items()}

    def arm(self, name, eligible=False, **scores):
        return {"pipeline": {"steps": [{"id": name, "op": "strip", "sources": ["input"], "arg": ""}]},
                "runs": self.runs(**scores), "comparison": {"eligible": eligible}}

    def test_partial_winners_beat_the_baseline_somewhere_without_being_selectable(self):
        base = self.runs(a=0, b=0, c=1)
        arms = {"fixes_a": self.arm("fixes_a", a=1, b=0, c=0), "fixes_b": self.arm("fixes_b", a=0, b=1, c=1),
                "worse": self.arm("worse", a=0, b=0, c=0), "winner": self.arm("winner", True, a=1, b=0, c=1)}
        rows = {row["id"]: row for row in partial_winners(base, arms)}
        self.assertEqual(set(rows), {"fixes_a", "fixes_b"})
        self.assertEqual((rows["fixes_a"]["wins"], rows["fixes_a"]["losses"]), (["a"], ["c"]))

    def test_frontier_keeps_complementary_members_and_drops_dominated_or_stale_ones(self):
        chosen = self.runs(a=1, b=0, c=0)
        arms = {"sel": self.arm("sel", True, a=1, b=0, c=0), "b_only": self.arm("b_only", a=0, b=1, c=0),
                "c_only": self.arm("c_only", a=0, b=0, c=1), "b_weaker": self.arm("b_weaker", a=0, b=1, c=0)}
        old = [{"id": "old_c", "pipeline": {}, "scores": {"a": 0, "b": 0, "c": 1}, "wins": ["c"], "losses": ["a"],
                "round": 1, "rubric_version": 1},
               {"id": "stale", "pipeline": {}, "scores": {"a": 1, "b": 1, "c": 1}, "wins": ["b"], "losses": [],
                "round": 1, "rubric_version": 0}]
        frontier = update_frontier(old, chosen, arms, selected="sel", round_number=2, rubric_version=1)
        ids = [row["id"] for row in frontier]
        self.assertNotIn("sel", ids)
        self.assertNotIn("stale", ids)
        self.assertEqual(len(ids), 2)
        self.assertEqual({tuple(row["wins"]) for row in frontier}, {("b",), ("c",)})
        self.assertTrue(all(row["rubric_version"] == 1 for row in frontier))
        # Once the selected pipeline solves a case, a member that only won there is no longer on the frontier.
        solved = update_frontier(frontier, self.runs(a=1, b=1, c=0), {}, selected="x", round_number=3, rubric_version=1)
        self.assertEqual([tuple(row["wins"]) for row in solved], [("c",)])


if __name__ == "__main__":
    unittest.main()
