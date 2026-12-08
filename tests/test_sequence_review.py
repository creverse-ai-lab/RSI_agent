import unittest
from unittest.mock import AsyncMock, patch

from rsi.__main__ import review
from rsi.composition import compose_candidate
from rsi.research_report import round_research_metrics


class SequenceReviewTest(unittest.IsolatedAsyncioTestCase):
    def test_locally_reflected_excludes_item_rolled_back_by_its_diagnostic(self):
        items = [{"id": key, "status": "applied", "audit": {"status": "reflected"}, "repair_attempted": True}
                 for key in ("i1", "i2")]
        row = {"case_id": "dev", "items": items, "verified_ids": ["i1"]}
        counts = round_research_metrics({"cases": [row]})["dev"]["counts"]
        self.assertEqual((counts["repair_attempted"], counts["locally_reflected"]), (2, 1))

    def test_legacy_diagnostic_displays_unattempted_findings_and_their_reasons(self):
        selected = {"id": "i1", "claim": "missing citation", "repair_attempted": False,
                    "validity": {"status": "confirmed"}, "feasibility": {"status": "possible"},
                    "reason": "Eligible for experiment selection"}
        other = {"id": "i2", "claim": "invalid reference", "repair_attempted": False,
                 "reason": "No source for comparison"}
        row = {"case_id": "dev", "route": "diagnostic", "reason": "Frozen evidence is inconclusive",
               "experiment": {"ids": ["i1"]}, "items": [selected, other]}
        rd = {"round": 1, "cases": [row], "candidates": {}, "selected": None}
        rec = {"id": "a", "project": "p", "version": 1, "status": "running", "checkpoint": {"rounds": [rd]}}
        log = review(rec)["rounds"][0]["cases"][0]["repair_log"]
        self.assertEqual([(r["id"], r["reason"]) for r in log["unattempted_items"]],
                         [("i1", row["reason"]), ("i2", other["reason"])])

    async def test_composition_rechecks_verified_item_diagnostics_on_changed_output(self):
        base = {"steps": [{"id": "write", "op": "llm", "arg": "compose", "sources": ["input"]}]}
        candidate = {"steps": [{**base["steps"][0], "arg": "preserve the supplied count"}]}
        config = {"id": "count", "kind": "evidence_review", "depends_on": ["G1"],
                  "description": "The supplied count differs from the output."}
        source = {"candidate_id": "a", "parent": base, "candidate": candidate, "before_output": 8,
                  "evidence": {"round": 1},
                  "case": {"case_id": "dev", "verified_ids": ["i1"], "probe": {"output": 4},
                           "diagnostic_guards": [{"item_id": "i1", "config": config}]}}
        another = {**source, "candidate_id": "b"}
        sources = {"1/dev": source, "1/other": another}
        async def call(role, payload):
            if role == "R7_compose":
                return {"action": "reuse", "sources": ["1/dev"], "reason": "reuse existing repair"}
            self.assertEqual(role, "DIAGNOSTIC_JUDGE")
            return {"status": "supported", "reason": "The output contains the wrong count",
                    "citations": [{"path": ["output"], "value": 10}], "request_verification": False}

        case = {"id": "dev", "input": 4}
        cp = {"spec": {}, "rounds": [], "pipeline": base, "candidates": {}, "runs": {}}
        review_item = AsyncMock(return_value={"passed": True})
        with patch("rsi.composition.composition_sources", return_value=sources):
            report, arms = await compose_candidate(call, cp, [case],
                                                   AsyncMock(return_value={"dev": {"output": 10}}),
                                                   review_item, lambda plan: "a", None)
        self.assertEqual(arms, {})
        self.assertEqual(report["status"], "withheld")
        audit = report["audits"]["1/dev"]
        self.assertFalse(audit["passed"])
        self.assertEqual(audit["diagnostics"][0]["candidate_diagnostic"]["status"], "supported")
