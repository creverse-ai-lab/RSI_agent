"""A candidate that ties on mean score is still selected when something else gets better and nothing gets worse."""
import unittest

from rsi.joint_search import apply_cost_objective
from rsi.workflow import comparison, selection_rank


def run(output, score, readiness, violations=(), unmet=()):
    assessments = [{"id": i, "status": "unmet" if i in unmet else "met", "observation": "o"} for i in ("G1", "P1", "P2")]
    return {"output": output, "trace": [], "elapsed_seconds": 0.0,
            "usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
            "grade": {"score": score, "readiness": readiness, "violations": list(violations), "assessments": assessments,
                      "reason": "r"}}


BASE = {"a": run("old a", 0.8, "edit", ["G1"], ["G1", "P1"]), "b": run("same b", 1, "ready")}


class TieSelectionTest(unittest.TestCase):
    def test_equal_score_with_a_quality_gain_is_eligible(self):
        cases = {
            "readiness": run("new a", 0.8, "ready", ["G1"], ["G1", "P1"]),
            "violations": run("new a", 0.8, "edit", [], ["G1", "P1"]),
            "criteria": run("new a", 0.8, "edit", ["G1"], ["G1"]),
        }
        for signal, changed in cases.items():
            with self.subTest(signal=signal):
                result = comparison(BASE, {**BASE, "a": changed})
                self.assertEqual(result["mean_gain"], 0)
                self.assertTrue(result["eligible"])
                self.assertEqual(result["improvements"], [signal])

    def test_no_gain_a_regrade_of_the_same_output_or_a_regression_is_not_eligible(self):
        # Equal in every respect: nothing to gain from switching.
        self.assertFalse(comparison(BASE, {**BASE, "a": run("new a", 0.8, "edit", ["G1"], ["G1", "P1"])})["eligible"])
        # The same output graded again more kindly is grader noise, not an improvement.
        self.assertFalse(comparison(BASE, {**BASE, "a": run("old a", 0.8, "ready", [], [])})["eligible"])
        # A gain on one case does not excuse a regression on another.
        worse_b = run("worse b", 1, "edit", [], ["P2"])
        self.assertFalse(comparison(BASE, {"a": run("new a", 0.8, "ready", ["G1"], ["G1", "P1"]), "b": worse_b})["eligible"])

    def test_a_crash_that_now_runs_but_is_still_wrong_is_no_new_violation(self):
        crash = {"output": None, "trace": [], "elapsed_seconds": 0.0, "execution_error": "s: boom",
                 "usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
                 "grade": {"score": 0, "reason": "boom", "violations": ["execution_failed"]}}
        wrong = run("almost", 0, "edit", ["exact mismatch"])
        base = {"c": crash, "d": run("x", 0, "edit", ["exact mismatch"])}
        result = comparison(base, {"c": wrong, "d": run("right", 1, "ready")})
        self.assertEqual(result["pairs"]["c"]["new_violations"], [])
        self.assertTrue(result["eligible"])
        # A violation added to an output that was graded before, or a graded output that now crashes, still counts.
        base = {"c": run("old", 0, "edit", ["G1"]), "d": base["d"]}
        self.assertFalse(comparison(base, {"c": run("new", 0, "edit", ["G1", "P1"]), "d": run("right", 1, "ready")})["eligible"])
        self.assertFalse(comparison(base, {"c": crash, "d": run("right", 1, "ready")})["eligible"])
        # So does one added to an output the grader read and called invalid: only a crash left nothing to grade.
        base = {"c": run("old", 0, "invalid", ["G1"]), "d": base["d"]}
        self.assertFalse(comparison(base, {"c": run("new", 0, "invalid", ["G1", "P1"]), "d": run("right", 1, "ready")})["eligible"])

    def test_a_higher_score_ranks_above_a_tie_and_readiness_above_criteria(self):
        score = comparison(BASE, {**BASE, "a": run("new a", 0.9, "edit", ["G1"], ["G1", "P1"])})
        ready = comparison(BASE, {**BASE, "a": run("new a", 0.8, "ready", ["G1"], ["G1", "P1"])})
        criteria = comparison(BASE, {**BASE, "a": run("new a", 0.8, "edit", ["G1"], ["G1"])})
        ranked = sorted([("criteria", criteria), ("ready", ready), ("score", score)],
                        key=lambda row: selection_rank(row[0], row[1]), reverse=True)
        self.assertEqual([name for name, _ in ranked], ["score", "ready", "criteria"])

    def test_joint_search_records_a_tie_gain_as_its_selection_basis(self):
        trial = {**BASE, "a": run("new a", 0.8, "ready", ["G1"], ["G1", "P1"])}
        result = apply_cost_objective(comparison(BASE, trial), BASE, trial)
        self.assertEqual((result["eligible"], result["selection_basis"]), (True, "quality_tie_gain"))


if __name__ == "__main__":
    unittest.main()
