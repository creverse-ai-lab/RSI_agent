import tempfile
import unittest
from pathlib import Path
from collections import Counter

from .test_workflow import RoleFixture
from rsi.store import Store
from rsi.workflow import build_graph
from rsi.scenario_benchmark import assess, check_initial, read_catalog


class ScenarioBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_catalog_covers_all_four_outcomes(self):
        rows = read_catalog()
        self.assertEqual(Counter(r["kind"] for r in rows),
                         {"preserve": 10, "repair": 15, "initialize": 3, "hold": 3})
        self.assertEqual(sum(len(r["manifest"]["final"]) for r in rows), 118)
        for row in rows:
            with self.subTest(project=row["manifest"]["project"]):
                await check_initial(row)

    def test_unrelated_hold_does_not_pass_policy_scenario(self):
        rows = read_catalog()
        row = next(r for r in rows if r.get("hold_check") == "unresolved_policy")
        issue = {"case_ids": ["other"], "question": "Which rule takes precedence when both flags are true?",
                 "precedence_quote": "no precedence has been provided."}
        audit = {"status": "unresolved", "unresolved": [issue]}
        cp = {"release_blocked": True, "final": {"status": "rubric_unresolved", "release_reasons": [issue["question"]]},
              "rounds": [{"cases": [], "rubric_audit": audit}]}
        self.assertFalse(assess(row, cp)["passed"])
        issue["case_ids"] = [row["manifest"]["dev"][0]["id"]]
        self.assertTrue(assess(row, cp)["passed"])
        cp["rounds"].append({"cases": [], "rubric_audit": {"status": "error", "unresolved": [issue]}})
        self.assertFalse(assess(row, cp)["passed"])
        cp["rounds"].pop()
        issue["question"] = "Where is the missing citation?"
        cp["final"]["release_reasons"] = [issue["question"]]
        del issue["precedence_quote"]
        self.assertFalse(assess(row, cp)["passed"])

    def test_boundary_hold_requires_a_wrong_boolean_from_a_successful_execution(self):
        row = next(r for r in read_catalog() if r.get("hold_check") == "final_mismatch")
        cases = row["manifest"]["final"]
        edge = cases[0]["id"]
        working = {c["id"]: {"output": c["expected"]} for c in cases}
        cp = {"rounds": [], "release_blocked": True, "final": {"status": "complete", "working": working,
              "release_reasons": [f"final/{edge}: edit"]}}
        working[edge] = {"output": False}
        self.assertTrue(assess(row, cp)["passed"])
        for failed in ({"output": None, "execution_error": "missing field"}, {"error": "timeout"},
                       {"output": None}, {"output": "false"}):
            with self.subTest(failed=failed):
                working[edge] = failed
                self.assertFalse(assess(row, cp)["passed"])

    async def test_semantic_repair_passes_benchmark_and_human_approval(self):
        row = next(r for r in read_catalog() if r["kind"] == "repair" and r["manifest"]["metric"] == "semantic")
        m = row["manifest"]
        with tempfile.TemporaryDirectory() as tmp, Store(Path(tmp, "run.sqlite")) as store:
            run_id = store.begin(m["project"], m, {})["id"]
            graph = build_graph(RoleFixture(), m, store, run_id, None, 2)
            await graph.ainvoke({"checkpoint": {}})
            cp = store.get(run_id)["checkpoint"]
            self.assertNotEqual(cp["initial"], cp["pipeline"])
            self.assertTrue(assess(row, cp)["passed"])
            self.assertIsNone(store.approved(m["project"]))
            store.decide(run_id, "approve")
            self.assertEqual(store.approved(m["project"]), cp["pipeline"])

    def test_keep_requires_complete_outputs_and_release_eligibility(self):
        rows = read_catalog()
        row = next(r for r in rows if r["kind"] == "preserve")
        cases = row["manifest"]["final"]
        output = {c["id"]: {"output": c["expected"]} for c in cases}
        cp = {"final": {"status": "complete", "working": output}, "rounds": []}
        self.assertTrue(assess(row, cp)["passed"])
        cp["release_blocked"] = True
        self.assertFalse(assess(row, cp)["passed"])
        cp["release_blocked"] = False
        del output[cases[-1]["id"]]
        self.assertFalse(assess(row, cp)["passed"])
