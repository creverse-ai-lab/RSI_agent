"""R7 must not write a held-out input into a worked example: refused before any request, record or retry sees it."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.store import Store
from rsi.workflow import build_graph

from .test_fewshot import DRAFT, Learner

LEAK = [{"sources": {"input": "b.."}, "output": "b."}]


class Leaky(Learner):
    """R7 shows the final case's input and answer as a worked example in every mode."""

    async def __call__(self, role, payload):
        if role != "R7":
            return await super().__call__(role, payload)
        self.calls.append((role, deepcopy(payload)))
        if payload["mode"] == "initial":
            return {"pipeline": {"steps": [{**DRAFT, "examples": LEAK}]}}
        if payload["mode"] == "redesign":
            return {"reason": "Show the rule", "candidates": [
                {"pipeline": {"steps": [{**DRAFT, "arg": "both", "examples": LEAK}]}, "changes": ["examples"], "check": "c"}]}
        before = payload["pipeline"]["steps"][0]
        return {"edits": [{"index": 0, "before": before, "after": {**before, "examples": LEAK}}],
                "check": "Inspect punctuation", "reason": "Show the rule"}


class GeneratedExampleTest(unittest.IsolatedAsyncioTestCase):
    async def run_graph(self, model, **options):
        manifest = {"project": "punctuation", "guide": "Collapse repeated dots and dashes.", "metric": "exact",
                    "research_features": "baseline", "pipeline": {"steps": [DRAFT]}, "few_shot": False,
                    "design": [{"id": "example", "input": "x--", "expected": "x-"}],
                    "dev": [{"id": "main", "input": "a--", "expected": "a-"}],
                    "final": [{"id": "held-out", "input": "b..", "expected": "b."}], **options}
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            run = store.begin("punctuation", manifest, {})
            graph = build_graph(model, manifest, store, run["id"], None, 1)
            try:
                await graph.ainvoke({"checkpoint": {}})
                return store.get(run["id"])["checkpoint"], None
            except ValueError as error:
                return store.get(run["id"])["checkpoint"], error

    def assertUnseen(self, model, cp):
        # The final case reaches TASK only as final verification, never as a demonstration or a role payload.
        shown = [p for role, p in model.calls if role != "TASK" or "examples" in p]
        self.assertNotIn("b..", json.dumps(shown))
        self.assertNotIn('"b."', json.dumps({k: v for k, v in (cp or {}).items() if k != "final"}))

    async def test_an_initial_design_with_a_held_out_example_stops_the_start(self):
        model = Leaky()
        cp, error = await self.run_graph(model, pipeline=None)
        self.assertRegex(str(error), "repeats a held-out input")
        self.assertNotIn("held-out'", str(error))
        self.assertNotIn("b..", str(error))
        self.assertEqual([role for role, _ in model.calls if role in ("TASK", "R8")], [])
        self.assertUnseen(model, cp)

    async def test_patch_and_redesign_proposals_with_a_held_out_example_are_refused(self):
        model = Leaky(initial_route="change", trial=None)
        cp, error = await self.run_graph(model, redesign={"candidates": 1})
        self.assertIsNone(error)
        modes = [p["mode"] for role, p in model.calls if role == "R7"]
        self.assertIn("patch", modes)
        self.assertIn("redesign", modes)
        rd = cp["rounds"][0]
        self.assertEqual(rd["redesign"]["status"], "withheld")
        self.assertRegex(rd["redesign"]["reason"], "repeats a held-out input")
        self.assertEqual(cp["pipeline"], {"steps": [DRAFT]})
        self.assertUnseen(model, cp)

    async def test_design_examples_are_accepted(self):
        class Designer(Leaky):
            async def __call__(self, role, payload):
                if role == "R7" and payload["mode"] == "initial":
                    self.calls.append((role, deepcopy(payload)))
                    return {"pipeline": {"steps": [{**DRAFT, "examples": [{"sources": {"input": "x--"}, "output": "x-"}]}]}}
                return await super().__call__(role, payload)

        model = Designer(initial_route="defer")
        cp, error = await self.run_graph(model, pipeline=None, redesign=False)
        self.assertIsNone(error)
        self.assertEqual(cp["initial"]["steps"][0]["examples"], [{"sources": {"input": "x--"}, "output": "x-"}])


if __name__ == "__main__":
    unittest.main()
