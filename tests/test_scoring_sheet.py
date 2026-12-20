"""Frozen questions, independent evidence and bounded rubric clarification."""
import json
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock

from rsi.reliability import GradeValidationError, build_scoring_sheet, grade_output, repeat_status
from rsi.rubric import audit


class SheetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.spec = {"metric": "semantic", "guide": "Local clues may resolve vocabulary questions.",
                     "requirements": [{"id": "G1", "requirement": "Support the unique key.",
                                       "question": "How many answers fit?", "scoring_rule": "Exactly one."},
                                      {"id": "G2", "requirement": "Review local clues.",
                                       "question": "Does one adjacent clue settle the answer?",
                                       "scoring_rule": None, "applies_when": "vocabulary"}],
                     "preferences": []}
        self.spec["scoring_sheet"] = build_scoring_sheet(self.spec)
        self.case = {"id": "example", "input": "vocabulary", "expected": "blue"}
        self.question = "Can one adjacent clue suffice?"
        self.reply = {"score": None, "readiness": "unscorable", "reason": "One key, policy unclear.",
                      "violations": [], "rubric_gaps": [self.question],
                      "assessments": [{"id": "G1", "observation": "Only blue fits.", "status": "met"},
                                      {"id": "G2", "observation": "The next word selects blue.",
                                       "status": "cannot_assess", "cause": "policy", "question": self.question}]}

    async def test_independent_observations_survive_policy_hold_and_reach_audit(self):
        grade = await grade_output(AsyncMock(return_value=self.reply), self.spec, self.case, "blue")
        self.assertEqual(grade["assessments"], self.reply["assessments"])
        judge = AsyncMock(return_value={"proposals": [], "reason": "Missing permission", "unresolved": [
            {"question": self.question, "case_ids": ["example"]}]})
        _, report = await audit(judge, self.spec, [], [self.case], {"example": {"output": "blue", "grade": grade}}, {}, [])
        self.assertEqual(report["status"], "unresolved")
        view = judge.await_args.args[1]["development"][0]["observations"][0]["grading"]
        self.assertEqual(view["assessments"][0]["status"], "met")
        self.assertNotIn("score", view)

    async def test_evidence_abstention_is_not_a_missing_policy(self):
        reply = deepcopy(self.reply)
        reply["assessments"].pop(1)
        reply["assessments"][0].update(status="cannot_assess", cause="evidence", question="Where is the source?")
        reply["assessments"].append({"id": "G2", "status": "not_applicable", "observation": "Different task."})
        reply.update(rubric_gaps=[], evidence_gaps=["Where is the source?"])
        grade = await grade_output(AsyncMock(return_value=reply), self.spec, self.case, "blue")
        self.assertIsNone(grade["score"])
        self.assertEqual(grade["rubric_gaps"], [])

    async def test_abstention_question_matches_its_gap_after_trimming(self):
        weighted = {**self.spec, "weights": {"G1": 0.5, "G2": 0.5}}
        for row_question, gap in ((self.question + "\n", self.question + "\n"), (self.question, f" {self.question} ")):
            reply = deepcopy(self.reply)
            reply["rubric_gaps"] = [gap]
            reply["assessments"][1]["question"] = row_question
            call = AsyncMock(return_value=reply)
            grade = await grade_output(call, weighted, self.case, "blue")
            self.assertEqual((call.await_count, len(grade["rubric_gaps"])), (1, 1))

    async def test_validation_rejects_missing_duplicated_or_invented_dispositions(self):
        a, b = self.reply["assessments"]
        for change in ({"assessments": [a]}, {"assessments": [a, a]}, {"assessments": [a, {**b, "id": "fake"}]},
                       {"assessments": [a, {**b, "status": "met"}]}, {"score": 1, "readiness": "ready"},
                       {"score": 0.5, "readiness": "edit", "violations": ["G1"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                await grade_output(AsyncMock(return_value={**self.reply, **change}), self.spec, self.case, "blue")

    async def test_supported_scoped_clarification_rescores_original_criterion(self):
        proposal = {"clarifies_id": "G2", "criterion": "A local clue is permitted.", "check": "Is a local clue sufficient?",
                    "scope": "vocabulary", "source": "guide", "quote": self.spec["guide"], "case_ids": ["example"]}

        async def r10(role, payload):
            if payload["mode"] == "audit":
                return {"reason": "found the clause", "proposals": [proposal], "unresolved": []}
            return {"verdicts": [{"id": payload["proposals"][0]["id"], "status": "supported", "reason": "Scoped in guide."}]}

        revised, report = await audit(r10, self.spec, [], [self.case], {"example": {"output": "blue", "grade": self.reply}}, {}, [])
        self.assertEqual(report["status"], "revised")
        rule = revised["scoring_sheet"][1]["clarifications"][0]
        self.assertEqual(rule["scope"], "vocabulary")
        self.assertNotIn("clarifications", self.spec["scoring_sheet"][1])
        known = {**self.reply, "score": 1, "readiness": "ready", "rubric_gaps": [],
                 "assessments": [self.reply["assessments"][0], {"id": "G2", "observation": "One clue.",
                                                                "status": "met", "rule_id": rule["id"]}]}
        await grade_output(AsyncMock(return_value=known), revised, self.case, "blue")
        other = deepcopy(known)
        other["assessments"][1] = {"id": "G2", "observation": "Type exempt.", "status": "not_applicable"}
        self.assertEqual(repeat_status(known, other), "unstable")

    async def test_required_rows_are_the_only_source_of_violation_ids(self):
        spec = {**self.spec, "preferences": [{"id": "P1", "preference": "Use one word."}],
                "rubric_additions": [
                    {"id": "RC-detail", "clarifies_id": "G2", "scope": "local", "criterion": "Check clues.",
                     "check": "Is a clue present?"},
                    {"id": "RC-independent", "scope": "all", "criterion": "Credit the source.",
                     "check": "Is a source credited?"}]}
        spec["scoring_sheet"] = build_scoring_sheet(spec)
        rows = [{"id": k, "status": "unmet", "observation": "missing evidence"} for k in
                ("RC-independent", "P1", "G2", "G1")]
        rows[2]["rule_id"] = "RC-detail"
        raw = {"score": 0.2, "readiness": "edit", "reason": "required evidence missing", "assessments": rows}
        for old_fields in ({}, {"violations": ["RC-detail", "P1"]}):
            grade = await grade_output(AsyncMock(return_value={**raw, **old_fields}), spec, self.case, "blue")
            self.assertEqual(grade["violations"], ["G1", "G2", "RC-independent"])
            self.assertEqual(grade["assessments"], rows)

        for wrong in (None, "G1", "RC-independent"):
            invalid = deepcopy(raw)
            invalid["assessments"][2]["rule_id"] = wrong
            with self.subTest(rule=wrong), self.assertRaises(GradeValidationError) as caught:
                await grade_output(AsyncMock(return_value=invalid), spec, self.case, "blue")
            record = caught.exception.record
            self.assertEqual(record["scoring_sheet"], spec["scoring_sheet"])
            self.assertEqual(json.loads(record["response_json"]), invalid)
            self.assertEqual(record["expected_violations"], ["G1", "G2", "RC-independent"])

    async def test_custom_score_exception_does_not_override_readiness(self):
        quote = "The top band can contain a minor required formatting defect."
        spec = {**self.spec, "guide": quote}
        reply = {"score": 1, "readiness": "edit", "reason": "minor formatting defect",
                 "assessments": [{"id": "G1", "status": "unmet", "observation": "Wrong format."},
                                 {"id": "G2", "status": "not_applicable", "observation": "Outside scope."}]}
        call = AsyncMock(return_value=reply)
        with self.assertRaisesRegex(ValueError, "full score"):
            await grade_output(call, spec, self.case, "blue")
        call.reset_mock()
        with self.assertRaisesRegex(ValueError, "quote"):
            await grade_output(call, {**spec, "full_score_exception": "invented"}, self.case, "blue")
        call.assert_not_awaited()
        spec["full_score_exception"] = quote
        grade = await grade_output(call, spec, self.case, "blue")
        self.assertEqual((grade["score"], grade["violations"]), (1, ["G1"]))
        call.return_value = {**reply, "readiness": "ready"}
        with self.assertRaisesRegex(ValueError, "cannot be ready"):
            await grade_output(call, spec, self.case, "blue")

    def test_gold_only_and_duplicate_criteria(self):
        self.assertEqual(build_scoring_sheet({"requirements": [], "preferences": []})[0]["id"], "REFERENCE")
        with self.assertRaisesRegex(ValueError, "unique"):
            build_scoring_sheet({**self.spec, "preferences": [{"id": "G1", "preference": "brief"}]})

    async def test_uncertain_single_reviewer_preference_does_not_block_known_requirements(self):
        spec = {**self.spec, "requirements": self.spec["requirements"][:1],
                "preferences": [{"id": "P1", "preference": "Avoid blue.", "uncertainty": "One reviewer only."}]}
        spec["scoring_sheet"] = build_scoring_sheet(spec)
        reply = {**self.reply, "score": 1, "readiness": "ready", "rubric_gaps": [],
                 "assessments": [self.reply["assessments"][0],
                                 {"id": "P1", "observation": "No independent support.", "status": "cannot_assess",
                                  "cause": "policy", "question": "Does the preference generalize?"}]}
        grade = await grade_output(AsyncMock(return_value=reply), spec, self.case, "blue")
        self.assertEqual(grade["readiness"], "ready")
