import unittest

from rsi.scope import scoped_hold


class ScopedHoldTest(unittest.TestCase):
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
