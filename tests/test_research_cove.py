import unittest

from rsi.rubric import audit


class SourceVerificationTests(unittest.IsolatedAsyncioTestCase):
    spec = {
        "guide": "Preserve label order when priority is explicit. Otherwise, ordering is optional.",
        "metric": "semantic",
        "research_features": {"cove": True},
    }
    proposal = {
        "criterion": "Keep input order in every list",
        "scope": "Every list",
        "check": "Compare output and input label indexes",
        "source": "guide",
        "quote": "Preserve label order",
        "case_ids": ["dev-1"],
    }
    question = "When does the material require a specific ordering?"
    answer = {
        "status": "grounded",
        "answer": "Order is required when priority is explicit and optional otherwise.",
        "citations": [{"source": "guide", "quote": "Otherwise, ordering is optional."}],
    }

    async def run_audit(self, *, proposal=None, answers=None, verdict="supported", plan_ids=None):
        payloads = []
        proposal = self.proposal if proposal is None else proposal

        async def call(role, payload):
            self.assertEqual(role, "R10")
            payloads.append(payload)
            match payload["mode"]:
                case "audit":
                    return {"reason": "Observation", "proposals": [proposal], "unresolved": []}
                case "plan_source_checks":
                    key = payload["proposals"][0]["id"]
                    ids = [key] if plan_ids is None else [key if v == "expected" else v for v in plan_ids]
                    return {"questions": [{"id": key, "question": self.question} for key in ids]}
                case "answer_source_check":
                    if isinstance(answers, Exception):
                        raise answers
                    return self.answer if answers is None else answers
                case "verify":
                    key = payload["proposals"][0]["id"]
                    return {"verdicts": [{"id": key, "status": verdict, "reason": "Original scope checked",
                                          "affected_scopes": ["labels"], "scope_reason": "Scope reviewed"}]}
            self.fail(f"Unexpected mode {payload['mode']}")

        result, report = await audit(
            call, self.spec, [{"id": "source", "review": "Order applies to priorities."}],
            [{"id": "dev-1", "input": "DEVELOPMENT_INPUT"}],
            {"dev-1": {"output": "BASE_OUTPUT", "grade": {"reason": "BASE_REASON"}}},
            {"candidate": {"dev-1": {"output": "CANDIDATE_OUTPUT", "grade": {"reason": "CANDIDATE_REASON"}}}}, [],
        )
        return result, report, payloads

    async def test_masked_answer_and_grounded_revision(self):
        result, report, payloads = await self.run_audit(
            proposal={**self.proposal, "criterion": "Keep input order when priorities are explicit",
                      "scope": "Only inputs with explicit priorities"},
        )
        self.assertEqual([p["mode"] for p in payloads],
                         ["audit", "plan_source_checks", "answer_source_check", "verify"])
        self.assertEqual(payloads[2], {"mode": "answer_source_check", "question": self.question,
                                       "sources": {"guide": self.spec["guide"],
                                                   "design:source": {"review": "Order applies to priorities."}}})
        self.assertEqual(payloads[3]["source_checks"], report["source_checks"])
        self.assertEqual(report["status"], "revised")
        self.assertNotIn("source_checks", result)

    async def test_grounded_answer_does_not_override_verifier_scope(self):
        result, report, _ = await self.run_audit(verdict="unresolved")
        self.assertIs(result, self.spec)
        self.assertEqual(report["status"], "unresolved")
        self.assertEqual(report["unresolved"][0]["case_ids"], ["dev-1"])
        self.assertEqual(report["unresolved"][0]["affected_scopes"], ["labels"])

    async def test_ungrounded_answers_cannot_approve_proposals(self):
        for answer in (
            {"status": "insufficient", "answer": "The rule is unclear."},
            {**self.answer, "citations": []},
            {**self.answer, "citations": [{"source": "guide", "quote": "Invented quote"}]},
        ):
            with self.subTest(answer=answer):
                result, report, _ = await self.run_audit(answers=answer)
                self.assertIs(result, self.spec)
                self.assertEqual(report["status"], "unresolved")
                self.assertEqual(report["verdicts"][0]["status"], "unresolved")
                self.assertNotIn("affected_scopes", report["unresolved"][0])

    async def test_bad_plan_ids_and_exhausted_budget_leave_spec_unchanged(self):
        for options in ({"plan_ids": []}, {"plan_ids": ["unexpected"]},
                        {"plan_ids": ["expected", "expected"]}, {"answers": RuntimeError("budget")}):
            with self.subTest(options=options):
                result, report, payloads = await self.run_audit(**options)
                self.assertIs(result, self.spec)
                self.assertEqual(report["status"], "error")
                self.assertNotIn("verify", [p["mode"] for p in payloads])
