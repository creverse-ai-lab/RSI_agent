"""Keep the final holdout available when exploration runs out of requests."""
import tempfile
import unittest
from pathlib import Path

from rsi.model import BudgetExceeded
from rsi.store import Store
from rsi.workflow import build_graph, evaluate

from .test_workflow import RoleFixture


class MeteredRoles(RoleFixture):
    def __init__(self, budget):
        super().__init__()
        self.remaining = budget

    async def __call__(self, role, payload):
        if not self.remaining:
            raise BudgetExceeded("Fixture request budget exhausted")
        self.remaining -= 1
        if role == "TASK":
            self.calls.append((role, payload))
            return {"output": next(iter(payload["sources"].values()))}
        return await super().__call__(role, payload)


class FinalBudgetTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        def cases(split, count):
            return [{"id": f"{split}-{i}", "input": f"{split}-{i}", "expected": f"{split}-{i}"}
                    for i in range(count)]

        pipeline = {"steps": [{"id": key, "op": "llm", "arg": "Copy the input",
                               "sources": [source]} for key, source in
                              (("first", "input"), ("second", "first"), ("third", "second"))]}
        self.manifest = {"project": "test", "guide": "Copy the input", "metric": "semantic",
                         "pipeline": pipeline, "dev": cases("dev", 4), "final": cases("final", 2),
                         "case_slots_per_round": 4}
        spec = {"guide": self.manifest["guide"], "metric": "semantic", "scoring_sheet": [],
                "requirements": [], "preferences": []}
        runs = await evaluate(MeteredRoles(16), spec, pipeline, self.manifest["dev"])
        self.assertTrue(all(row["grade"]["score"] == 1 for row in runs.values()))
        self.checkpoint = {"phase": "swarm", "spec": spec, "initial": pipeline, "pipeline": pipeline,
                           "runs": runs, "initial_dev": runs, "rounds": [], "cases": []}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name, "run.sqlite"))
        self.addCleanup(self.store.close)

    async def run_from_checkpoint(self, call):
        run = self.store.begin("test", self.manifest, {})["id"]
        graph = build_graph(call, self.manifest, self.store, run, None, 3)
        await graph.ainvoke({"checkpoint": self.checkpoint})
        return self.store.get(run)["checkpoint"]

    async def test_resume_uses_eight_remaining_calls_on_two_final_cases(self):
        call = MeteredRoles(8)
        cp = await self.run_from_checkpoint(call)
        self.assertEqual(cp["rounds"], [])
        self.assertEqual(cp["stop_reason"], "insufficient_exploration_budget")
        self.assertEqual(cp["final"]["status"], "complete")
        self.assertEqual(set(cp["final"]["working"]), {"final-0", "final-1"})
        self.assertEqual([role for role, _ in call.calls].count("TASK"), 6)
        self.assertEqual([role for role, _ in call.calls].count("R9"), 2)
        self.assertEqual(call.remaining, 0)

    async def test_round_runs_when_exploration_and_holdout_both_fit(self):
        call = MeteredRoles(17)
        cp = await self.run_from_checkpoint(call)
        self.assertEqual(len(cp["rounds"]), 1)
        self.assertEqual([role for role, _ in call.calls].count("R3"), 4)
        self.assertEqual([role for role, _ in call.calls].count("R6"), 4)
        self.assertEqual([role for role, _ in call.calls].count("R10"), 1)
        self.assertEqual(cp["final"]["status"], "complete")
        self.assertEqual(call.remaining, 0)

    async def test_interrupted_audit_leaves_final_evidence_and_reports_budget(self):
        self.checkpoint.update(phase="audit_rubric", candidates={}, cases=[
            {"case_id": case["id"], "route": "keep", "items": []} for case in self.manifest["dev"]])
        cp = await self.run_from_checkpoint(MeteredRoles(8))
        self.assertEqual(cp["rounds"][0]["rubric_audit"]["status"], "budget_exhausted")
        self.assertFalse(cp["rubric_blocked"])
        self.assertTrue(cp["release_blocked"])
        self.assertEqual(cp["final"]["status"], "budget_exhausted")
        self.assertEqual(set(cp["final"]["working"]), {"final-0", "final-1"})
