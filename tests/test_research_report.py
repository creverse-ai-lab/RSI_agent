import unittest

from rsi.research_report import round_research_metrics
from rsi.workflow import comparison, digest


def _run(score):
    return {"output": score, "grade": {"score": score, "violations": []},
            "usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0}, "elapsed_seconds": 0}


class ResearchReportTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {"steps": [{"id": "patch"}]}
        self.candidate_id = digest(self.candidate)
        self.row = {
            "baseline": "initial",
            "exploration_baseline": "previous",
            "rubric_version": 2,
            "rubric_audit": {"version_before": 1},
            "cases": [
                {"case_id": "dev-a", "candidate": self.candidate,
                 "repair_origin": {"candidate_id": self.candidate_id},
                 "probe_mode": "frozen_parent", "repair_outcome": "candidate",
                 "fact_coverage": [{"fact_id": "f1", "status": "missing"},
                                   {"fact_id": "f2", "status": "missing"},
                                   {"fact_id": "f3", "status": "covered"}],
                 "items": [
                     {"id": "i1", "required_fact": {"id": "f1"}, "status": "applied",
                      "validity": {"status": "confirmed"}, "feasibility": {"status": "possible"},
                      "repair_attempted": True, "audit": {"status": "reflected"}},
                     {"id": "i2", "required_fact": {"id": "f2"}, "status": "deferred",
                      "validity": {"status": "rejected", "reason": "Already present"},
                      "audit": {"status": "reflected"}},
                     {"id": "i3", "validity": {"status": "unknown",
                                              "atomic_claims": [{"status": "insufficient"}]}},
                 ],
                 "diagnostic_gaps": [{"lens": "coverage", "reason": "One response was missing"}]},
                {"case_id": "dev-b", "candidate": None, "items": [], "route": "unscheduled"},
            ],
            "candidates": {self.candidate_id: {
                "comparison": comparison({"dev-a": _run(0), "dev-b": _run(1)},
                                         {"dev-a": _run(1), "dev-b": _run(0)}),
            }},
            "provisional_comparisons": {self.candidate_id: comparison(
                {"dev-a": _run(0), "dev-b": _run(1)}, {"dev-a": _run(1), "dev-b": _run(1)},
            )},
        }

    def test_distinguishes_local_repair_from_round_comparisons(self):
        report = round_research_metrics(self.row)
        first = report["dev-a"]
        self.assertEqual(first["counts"], {"detected": 3, "confirmed": 1, "rejected": 1, "unconfirmed": 1,
                                           "confirmed_and_possible": 1, "repair_attempted": 1,
                                           "locally_reflected": 1})
        self.assertEqual(first["items"][1]["validity_reason"], "Already present")
        self.assertEqual(first["items"][2]["atomic_claims"], [{"status": "insufficient"}])
        self.assertEqual(first["fact_coverage"][2]["status"], "covered")
        self.assertTrue(first["diagnostic_gaps"])
        self.assertNotIn("labeled_omissions", first)
        effect = first["development_effect"]
        self.assertEqual(effect["baseline"], "initial")
        self.assertEqual(effect["rubric_version"], 2)
        self.assertEqual(effect["originating_case"]["delta"], 1)
        self.assertEqual(effect["development"], {"cases": 2, "scored": 2, "mean_gain": 0, "regressions": 1})
        self.assertFalse(effect["eligible"])
        provisional = first["exploration_effect"]
        self.assertEqual(provisional["baseline"], "previous")
        self.assertEqual(provisional["rubric_version"], 1)
        self.assertEqual(provisional["development"]["mean_gain"], 0.5)
        self.assertNotIn("development_effect", report["dev-b"])

    def test_measures_only_independently_labeled_facts(self):
        report = round_research_metrics(self.row, fact_labels={
            "dev-a": {"f1": "missing", "f2": "present", "f3": "missing", "f4": "unknown"},
        })
        self.assertEqual(report["dev-a"]["labeled_omissions"], {
            "labeled_missing": 2, "labeled_present": 1, "detected_missing": ["f1"], "missed": ["f3"],
            "false_positives": ["f2"], "confirmed_missing": ["f1"], "reflected_missing": ["f1"],
        })

    def test_retains_incomplete_compare_and_legacy_candidate_link(self):
        self.row["cases"][0].pop("repair_origin")
        self.row["candidates"][self.candidate_id]["comparison"] = comparison(
            {"dev-a": _run(0), "dev-b": _run(1)}, {"dev-a": {"error": "grading unavailable"}, "dev-b": _run(1)},
        )
        effect = round_research_metrics(self.row)["dev-a"]["development_effect"]
        self.assertEqual(effect["originating_case"], {"error": "grading unavailable"})
        self.assertEqual(effect["development"]["scored"], 1)
        self.assertIsNone(effect["development"]["mean_gain"])
