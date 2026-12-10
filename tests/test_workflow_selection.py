"""Exercise scheduler, frozen pair checks and release gates through the compiled graph."""
import json
import tempfile
import unittest
from pathlib import Path

from rsi.__main__ import review
from rsi.store import Store
from .test_workflow import RoleFixture
from rsi.workflow import build_graph, validate_manifest


class SelectionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        self.manifest["metric"] = "semantic"
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name, "run.sqlite"))
        self.addCleanup(self.store.close)

    async def run_graph(self, call, rounds=1):
        key = self.store.begin("test", self.manifest, {})["id"]
        graph = build_graph(call, self.manifest, self.store, key, None, rounds)
        await graph.ainvoke({"checkpoint": {}})
        return self.store.get(key)

    async def test_unstable_winner_withholds_selection_and_skips_final(self):
        class PositionJudge(RoleFixture):
            async def __call__(self, role, p):
                result = await super().__call__(role, p)
                if role == "R9" and p.get("mode") == "pair":
                    result["winner"] = "A"
                return result

        call = PositionJudge()
        record = await self.run_graph(call, 3)
        cp = record["checkpoint"]
        last, = cp["rounds"]
        self.assertIsNone(last["selected"])
        self.assertEqual(cp["final"]["status"], "evaluator_unverified")
        checks, = last["evaluator_checks"].values()
        self.assertTrue(checks["leading"]["winner_flipped"])
        self.assertEqual(cp["pipeline"], cp["initial"])
        self.assertNotIn("Red  Room", json.dumps(call.calls))
        self.assertIsNone(review(record)["recommended"])

    async def test_relative_improvement_remains_available_for_experiment_only(self):
        class Editable(RoleFixture):
            async def __call__(self, role, p):
                result = await super().__call__(role, p)
                if role == "R9":
                    if p.get("mode") == "pair":
                        result.update(A="edit", B="edit")
                    else:
                        result.update(readiness="edit", score=(1 + result["score"]) / 3)
                return result

        record = await self.run_graph(Editable())
        cp = record["checkpoint"]
        self.assertNotEqual(cp["pipeline"], cp["initial"])
        self.assertEqual(review(record)["working_pipeline"], cp["pipeline"])
        self.assertIsNone(review(record)["recommended"])
        self.assertIn("final/held-out: edit", cp["final"]["release_reasons"])
        with self.assertRaises(ValueError):
            self.store.decide(record["id"], "approve")

    async def test_indeterminate_final_pair_blocks_approval_and_preserves_question(self):
        class MissingEvidence(RoleFixture):
            async def __call__(self, role, p):
                result = await super().__call__(role, p)
                if role == "R9" and p.get("mode") == "pair" and p["input"] == {"text": "Red  Room\t"}:
                    result.update(winner="indeterminate", reason="Which source version applies?")
                return result

        record = await self.run_graph(MissingEvidence())
        cp = record["checkpoint"]
        self.assertNotEqual(cp["pipeline"], cp["initial"])
        self.assertTrue(cp["release_blocked"])
        self.assertEqual(review(record)["final_status"], "evaluator_unverified")
        self.assertEqual(cp["final"]["evaluator_checks"]["held-out"]["status"], "inconclusive")
        self.assertTrue(any("Which source version" in s for s in cp["final"]["release_reasons"]))
        with self.assertRaises(ValueError):
            self.store.decide(record["id"], "approve")

    async def test_final_only_regression_blocks_release_of_dev_winner(self):
        class FinalRegression(RoleFixture):
            async def __call__(self, role, p):
                result = await super().__call__(role, p)
                if role == "R9" and p.get("input") == {"text": "Red  Room\t"} and "output" in p:
                    result.update(score=1 if p["output"].endswith("\t") else 0.8, readiness="ready",
                                  violations=[])
                    for item in result["assessments"]:
                        item.update(status="met", observation="Passes the final assessment.")
                return result

        record = await self.run_graph(FinalRegression())
        cp = record["checkpoint"]
        self.assertNotEqual(cp["pipeline"], cp["initial"])
        self.assertTrue(cp["release_blocked"])
        self.assertTrue(any("회귀" in reason for reason in cp["final"]["release_reasons"]))

    async def test_round_slots_rotate_but_candidates_still_face_all_cases(self):
        self.manifest["metric"] = "exact"
        self.manifest["case_slots_per_round"] = 1
        # A case no repair here can solve keeps the run going after round 1.
        self.manifest["dev"].append({"id": "unsolved", "input": {"text": "plain"}, "expected": "different"})
        record = await self.run_graph(RoleFixture(), 2)
        first, second = record["checkpoint"]["rounds"]
        self.assertEqual([r["route"] for r in first["cases"]], ["change", "unscheduled", "unscheduled"])
        self.assertFalse(first["cases"][1]["repair_attempted"])
        # Round 2 takes a case round 1 did not schedule, and leaves the one it already tried.
        self.assertEqual(second["cases"][0]["route"], "unscheduled")
        self.assertEqual(sum(r["route"] != "unscheduled" for r in second["cases"]), 1)
        self.assertEqual(set(next(iter(first["candidates"].values()))["runs"]), {"leading", "already-clean", "unsolved"})
        with self.assertRaisesRegex(ValueError, "case_slots"):
            validate_manifest({**self.manifest, "case_slots_per_round": 0})
