import unittest
from collections import Counter

from rsi.scenario_benchmark import assess, check_initial, read_catalog


class ScenarioBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_catalog_covers_all_four_outcomes(self):
        rows = read_catalog()
        self.assertEqual(Counter(r["kind"] for r in rows),
                         {"preserve": 10, "repair": 14, "initialize": 3, "hold": 3})
        self.assertEqual(sum(len(r["manifest"]["final"]) for r in rows), 117)
        for row in rows:
            with self.subTest(project=row["manifest"]["project"]):
                await check_initial(row)

    def test_unrelated_hold_does_not_pass_policy_scenario(self):
        rows = read_catalog()
        row = next(r for r in rows if r.get("hold_check") == "unresolved_policy")
        cp = {"release_blocked": True, "final": {"status": "rubric_unresolved"},
              "rounds": [{"cases": [], "rubric_audit": {"unresolved": [{"case_ids": ["other"]}]}}]}
        self.assertFalse(assess(row, cp)["passed"])
        cp["rounds"][0]["rubric_audit"]["unresolved"][0]["case_ids"] = [row["manifest"]["dev"][0]["id"]]
        self.assertTrue(assess(row, cp)["passed"])
        cp["final"]["status"] = "budget_exhausted"
        self.assertFalse(assess(row, cp)["passed"])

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
