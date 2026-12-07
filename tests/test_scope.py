import unittest

from rsi.scope import diagnostic_impact, independent_frozen_diagnostic, scoped_hold


class ScopedHoldTest(unittest.TestCase):
    def test_every_null_grade_question_must_be_accounted_for_on_its_own_case(self):
        issue = {"case_ids": ["33"], "question": "What counts?", "criterion_impact": "grounded",
                 "dependent_experiments": []}
        report = {"status": "unresolved", "unresolved": [issue]}
        gap = {"case_id": "33", "questions": ["What counts?"], "evidence_gaps": []}
        self.assertTrue(independent_frozen_diagnostic(report, [gap]))
        for patch in ({"case_id": "34"}, {"questions": []}, {"questions": ["What counts?", "How strict?"]},
                      {"evidence_gaps": ["Which passage?"]}):
            self.assertFalse(independent_frozen_diagnostic(report, [{**gap, **patch}]))
        for patch in ({"rescore_errors": {"33": "missing"}}, {"status": "error"},
                      {"unresolved": [issue, {"question": "Another question?"}]}):
            self.assertFalse(independent_frozen_diagnostic({**report, **patch}, [gap]))

    def test_criterion_sources_bound_experiment_independence(self):
        spec = {"guide": "Check content. Check style.",
                "diagnostic_criteria": {"content": "Check content.", "style": "Check style."},
                "frozen_diagnostic": {"id": "wording", "depends_on": ["style"]}}
        issue = {"affected_criteria": ["content"], "criterion_sources": {"content": "Check content."},
                 "criterion_reason": "Permitted content does not change wording."}
        self.assertEqual(diagnostic_impact(issue, spec)["dependent_experiments"], [])
        both = {**issue, "affected_criteria": ["style", "content"], "criterion_sources": spec["diagnostic_criteria"]}
        self.assertEqual(diagnostic_impact(both, spec)["dependent_experiments"], ["wording"])
        for patch in ({"criterion_sources": {}}, {"criterion_sources": {"content": "Unsupported rule"}},
                      {"affected_criteria": ["invented"]}, {"affected_criteria": []}, {"criterion_reason": ""}):
            with self.subTest(patch=patch):
                impact = diagnostic_impact({**issue, **patch}, spec)
                self.assertEqual(impact, {"criterion_impact": "unknown", "dependent_experiments": ["wording"]})

    def setUp(self):
        self.dev = [{"id": "30", "scope": "word"}, {"id": "42", "scope": "long_word"},
                    {"id": "44", "scope": "referent"}]
        self.issue = {"question": "Can an adjacent clue suffice?", "case_ids": ["30"],
                      "affected_scopes": ["word"], "scope_reason": "The guide limits the clue rule to word items."}
        self.report = {"status": "unresolved", "unresolved": [self.issue]}

    def test_local_question_can_affect_more_than_its_discovery_case(self):
        self.assertEqual(scoped_hold(self.report, self.dev), ["word"])
        self.issue["affected_scopes"].append("long_word")
        self.assertEqual(scoped_hold(self.report, self.dev), ["long_word", "word"])

    def test_missing_or_conflicting_boundaries_cannot_isolate_a_hold(self):
        for patch in ({"scope_reason": ""}, {"affected_scopes": []}, {"affected_scopes": ["referent"]},
                      {"affected_scopes": ["word", "unknown"]}, {"case_ids": ["unknown"]},
                      {"case_ids": ["30", "44"]}):
            with self.subTest(patch=patch):
                report = {**self.report, "unresolved": [self.issue, {**self.issue, **patch}]}
                self.assertEqual(scoped_hold(report, self.dev), [])
        self.assertEqual(scoped_hold({"status": "unresolved", "unresolved": [{"case_ids": ["30"]}]}, self.dev), [])
        self.assertEqual(scoped_hold(self.report, [*self.dev, {"id": "new"}]), [])
        self.assertEqual(scoped_hold(self.report, [self.dev[0]]), [])

    def test_ungraded_outputs_errors_or_global_questions_block_isolation(self):
        for patch in ({"status": "error"}, {"ungraded": [{"case_id": "44"}]},
                      {"rescore_errors": {"candidate": {"44": "unavailable"}}},
                      {"unresolved": [self.issue, {"question": "Global weighting?", "case_ids": ["30"]}]}):
            self.assertEqual(scoped_hold({**self.report, **patch}, self.dev), [])
