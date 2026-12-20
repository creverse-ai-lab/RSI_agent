"""Worked examples for model steps: the pipeline field and the design-split candidate stage."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.fewshot import demonstrations, few_shot_config, target_steps
from rsi.pipeline import execute, validate_pipeline
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from .test_sequential_repairs import PunctuationRoles

DRAFT = {"id": "draft", "op": "llm", "arg": "copy", "sources": ["input"]}


def collapse(text):
    return text.replace("--", "-").replace("..", ".")


class Learner(PunctuationRoles):
    """The model step applies the rule only when it is shown a worked example."""

    def __init__(self, knows=(), **options):
        super().__init__(**{"initial_route": "defer", "trial": "impossible", **options})
        self.knows = set(knows)

    async def __call__(self, role, payload):
        if role == "TASK" and payload["instruction"] == "copy":
            self.calls.append((role, deepcopy(payload)))
            text = payload["sources"]["input"]
            return {"output": collapse(text) if payload.get("examples") or text in self.knows else text}
        return await super().__call__(role, payload)


class FewShotGraphTest(unittest.IsolatedAsyncioTestCase):
    async def run_graph(self, model, rounds=1, **options):
        manifest = {"project": "punctuation", "guide": "Collapse repeated dots and dashes.",
                    "metric": "exact", "research_features": "baseline", "pipeline": {"steps": [DRAFT]},
                    "design": [{"id": "example", "input": "x--", "expected": "x-"},
                               {"id": "second", "input": "y..", "expected": "y."}],
                    "dev": [{"id": "both", "input": "a--b..", "expected": "a-b."},
                            {"id": "clean", "input": "c-d.", "expected": "c-d."}],
                    "final": [{"id": "held-out", "input": "e..f--", "expected": "e.f-"}],
                    "case_slots_per_round": 2, "redesign": False, **options}
        validate_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            run = store.begin("punctuation", manifest, {})
            await build_graph(model, manifest, store, run["id"], None, rounds).ainvoke({"checkpoint": {}})
            return store.get(run["id"])["checkpoint"]

    async def test_stagnant_round_adopts_labeled_design_examples(self):
        model = Learner()
        cp = await self.run_graph(model)
        rd = cp["rounds"][0]
        report = rd["few_shot"]
        self.assertEqual((report["status"], report["outcome"], report["steps"]), ("compared", "eligible", {"draft": 2}))
        self.assertEqual(report["origins"], {"bootstrapped": 0, "labeled": 2})
        self.assertEqual(rd["selected"], report["pipeline_id"])
        self.assertEqual(cp["pipeline"]["steps"][0]["examples"],
                         [{"sources": {"input": "x--"}, "output": "x-"}, {"sources": {"input": "y.."}, "output": "y."}])
        self.assertEqual(cp["final"]["working"]["held-out"]["output"], "e.f-")
        self.assertFalse(cp["release_blocked"])
        shown = json.dumps([p["examples"] for role, p in model.calls if role == "TASK" and "examples" in p])
        for private in ("a--b..", "a-b.", "c-d.", "e..f--", "e.f-"):
            self.assertNotIn(private, shown)

    async def test_solved_design_cases_supply_the_steps_actual_input_and_output(self):
        model = Learner(knows={"x--"})
        cp = await self.run_graph(model, few_shot={"max_examples": 1})
        report = cp["rounds"][0]["few_shot"]
        self.assertEqual(report["origins"], {"bootstrapped": 1, "labeled": 0})
        self.assertEqual(cp["pipeline"]["steps"][0]["examples"], [{"sources": {"input": "x--"}, "output": "x-"}])
        self.assertEqual(cp["design_runs"]["pipeline_id"], cp["rounds"][0]["baseline"])

    async def test_examples_wait_for_a_round_without_a_selectable_candidate(self):
        model = Learner(initial_route="change", trial=None)
        cp = await self.run_graph(model)
        self.assertEqual(cp["rounds"][0]["few_shot"]["status"], "skipped")
        self.assertIn("selectable candidate", cp["rounds"][0]["few_shot"]["reason"])
        self.assertFalse([p for role, p in model.calls if role == "TASK" and "examples" in p])
        forced = await self.run_graph(Learner(initial_route="change", trial=None), few_shot={"always": True})
        self.assertEqual(forced["rounds"][0]["few_shot"]["status"], "compared")

    async def test_examples_can_be_disabled_and_are_not_retried_for_the_same_pipeline(self):
        off = await self.run_graph(Learner(), few_shot=False)
        self.assertEqual((off["rounds"][0]["few_shot"]["status"], off["pipeline"]), ("disabled", {"steps": [DRAFT]}))

        class Unmoved(Learner):
            async def __call__(self, role, payload):
                if role == "TASK" and payload["instruction"] == "copy":
                    self.calls.append((role, deepcopy(payload)))
                    return {"output": payload["sources"]["input"]}
                return await super().__call__(role, payload)

        model = Unmoved()
        cp = await self.run_graph(model, rounds=2)
        self.assertEqual([rd["few_shot"]["status"] for rd in cp["rounds"]], ["compared", "already_compared"])
        self.assertEqual(cp["rounds"][0]["few_shot"]["outcome"], "not_eligible")
        design_calls = [p for role, p in model.calls if role == "TASK" and p["sources"]["input"] in ("x--", "y..")]
        self.assertEqual(len(design_calls), 2)  # the design split ran once and was reused in round two
        for bad in ("on", {"max_examples": 0}, {"max_examples": 6}, {"always": 1}, {"k": 3}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                few_shot_config({"few_shot": bad})


    async def test_a_lost_design_run_marks_the_trial_incomplete_without_another_request(self):
        class Lossy(Learner):
            async def __call__(self, role, payload):
                if role == "TASK" and payload["instruction"] == "copy":
                    self.calls.append((role, deepcopy(payload)))
                    if payload["sources"]["input"] == "x--" and self.lose and not getattr(self, "lost", False):
                        self.lost = True
                        raise RuntimeError("network unavailable")
                    return {"output": payload["sources"]["input"]}
                return await super().__call__(role, payload)

        runs = {}
        for lose in (False, True):
            model = Lossy()
            model.lose = lose
            runs[lose] = model, await self.run_graph(model, rounds=2)
        (clean, _), (model, cp) = runs[False], runs[True]
        first, second = (rd["few_shot"] for rd in cp["rounds"])
        # The labeled example still stands in for the lost run, and the loss stays on record without its text.
        self.assertEqual((first["status"], first["origins"], first.get("incomplete")),
                         ("compared", {"bootstrapped": 0, "labeled": 2}, True))
        # Round two reuses the cached design runs as before and reports the same loss.
        self.assertEqual((second["status"], second.get("incomplete")), ("already_compared", True))
        self.assertNotIn("network", json.dumps(cp["rounds"]))
        self.assertFalse(any(rd["few_shot"].get("incomplete") for rd in runs[False][1]["rounds"]))
        # Recording the loss asks the model nothing more, in the same order.
        self.assertEqual([role for role, _ in model.calls], [role for role, _ in clean.calls])
        design = [p for role, p in model.calls if role == "TASK" and p["sources"]["input"] in ("x--", "y..")]
        self.assertEqual(len(design), 2)

class ExampleFieldTest(unittest.IsolatedAsyncioTestCase):
    async def test_examples_reach_the_model_step_and_are_validated(self):
        seen = []

        async def model(role, payload):
            seen.append(payload)
            return {"output": "ok"}

        shown = [{"sources": {"input": "x--"}, "output": "x-"}]
        plan = {"steps": [{**DRAFT, "examples": shown}, {"id": "end", "op": "strip", "sources": ["draft"], "arg": ""}]}
        result = await execute(model, plan, "a--")
        self.assertEqual(seen, [{"instruction": "copy", "sources": {"input": "a--"}, "examples": shown}])
        self.assertEqual(result["trace"][0]["example_count"], 1)
        invalid = [
            {"id": "end", "op": "strip", "sources": ["input"], "arg": "", "examples": shown},
            {**DRAFT, "examples": []},
            {**DRAFT, "examples": shown * 6},
            {**DRAFT, "examples": [{"sources": {"other": 1}, "output": 1}]},
            {**DRAFT, "examples": [{"sources": {"input": 1}}]},
            {**DRAFT, "examples": shown, "samples": 2},
            {**DRAFT, "examples": shown, "each": "input"},
        ]
        for step in invalid:
            with self.subTest(step=step), self.assertRaises(ValueError):
                validate_pipeline({"steps": [step]})

    def test_demonstrations_respect_targets_limits_and_origin_rules(self):
        first = {"id": "extract", "op": "llm", "arg": "extract", "sources": ["input"]}
        last = {"id": "write", "op": "llm", "arg": "write", "sources": ["extract"]}
        fixed = {"id": "fixed", "op": "llm", "arg": "x", "sources": ["input"], "samples": 2}
        plan = {"steps": [fixed, first, last]}
        self.assertEqual(target_steps(plan, []), ["extract", "write"])
        blamed = [{"items": [{"step": "write", "validity": {"status": "confirmed"}},
                             {"step": "extract", "validity": {"status": "rejected"}}]}]
        self.assertEqual(target_steps(plan, blamed), ["write"])
        # A finding saved with a non-text step names no step; it must not stop the run.
        stored = [{"items": [{"step": ["write"], "validity": {"status": "confirmed"}}]}]
        self.assertEqual(target_steps(plan, stored), ["extract", "write"])

        def run(case, score):
            return {"grade": {"score": score, "violations": [], "readiness": "ready" if score else "edit"},
                    "trace": [{"id": "extract", "inputs": {"input": case}, "output": case.upper()},
                              {"id": "write", "inputs": {"extract": case.upper()}, "output": case * 2}]}

        design = [{"id": key, "input": key, "expected": key * 2} for key in ("a", "b", "c", "huge" * 2000)]
        runs = {"a": run("a", 1), "b": run("b", 0), "c": run("c", 1), "huge" * 2000: run("huge" * 2000, 1)}
        found, counts = demonstrations(plan, design, runs, ["extract", "write"], 5)
        # The unsolved case adds nothing: the last step does not read the project input directly.
        self.assertEqual(found["write"], [{"sources": {"extract": "A"}, "output": "aa"},
                                          {"sources": {"extract": "C"}, "output": "cc"}])
        self.assertEqual((len(found["extract"]), counts), (2, {"bootstrapped": 4, "labeled": 0}))
        limited, _ = demonstrations(plan, design, runs, ["write"], 1)
        self.assertEqual(limited, {"write": [{"sources": {"extract": "A"}, "output": "aa"}]})


if __name__ == "__main__":
    unittest.main()
