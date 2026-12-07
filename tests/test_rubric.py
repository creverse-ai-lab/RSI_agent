import json
import unittest
from unittest.mock import AsyncMock

from rsi.rubric import audit


class RubricAuditTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.spec = {"guide": "Preserve both case and order.", "metric": "semantic",
                     "requirements": [{"id": "G1", "requirement": "Preserve case"}], "preferences": []}
        self.design = [{"id": "source-A", "input": "dev-only-looking input",
                        "expected": {"labels": ["Z", "B"]}, "review": "Follow the input order."}]
        self.dev = [{"id": "d1", "input": ["Z", "B"], "expected": ["Z", "B"], "review": "order lost"}]
        self.good = {"output": ["Z", "B"], "grade": {"score": 1, "violations": [], "reason": "case ok"}}
        self.bad = {"output": ["B", "Z"], "grade": {"score": 1, "violations": [], "reason": "case ok"}}
        self.proposal = {"source": "design:source-A", "quote": "Follow the input order.",
                         "criterion": "Preserve sequence", "scope": "Ordered label inputs",
                         "check": "Compare output label indexes to input label indexes", "case_ids": ["d1"]}

    def detection(self, proposals=None, unresolved=None):
        return {"reason": "coverage assessment", "proposals": proposals or [], "unresolved": unresolved or []}

    async def test_source_verified_revision_is_immutable_and_idempotent(self):
        payloads = []

        async def call(role, payload):
            self.assertEqual(role, "R10")
            payloads.append(payload)
            if payload["mode"] == "verify":
                return {"verdicts": [{"id": p["id"], "status": "supported", "reason": "specified by human"}
                                     for p in payload["proposals"]]}
            return self.detection([self.proposal, self.proposal])

        async def run(spec):
            return await audit(call, spec, self.design, self.dev, {"d1": self.good},
                               {"pipeline_candidate_abc": {"d1": self.bad}}, [])

        revised, report = await run(self.spec)
        self.assertEqual([p["mode"] for p in payloads], ["audit", "verify"])
        self.assertEqual(report["status"], "revised")
        self.assertEqual(revised["rubric_version"], 2)
        self.assertNotIn("rubric_version", self.spec)
        self.assertEqual(revised["requirements"], self.spec["requirements"])
        self.assertEqual(len(report["added_ids"]), 1)
        self.assertEqual(revised["rubric_additions"][0]["id"], report["added_ids"][0])
        self.assertNotIn("case_ids", revised["rubric_additions"][0])
        self.assertNotIn("quote", revised["rubric_additions"][0])
        encoded = json.dumps(payloads)
        self.assertNotIn("pipeline_candidate_abc", encoded)
        self.assertNotIn('"score"', encoded)
        self.assertEqual(len(payloads[0]["development"][0]["observations"]), 2)
        same, duplicate = await run(revised)
        self.assertIs(same, revised)
        self.assertEqual(duplicate["status"], "unchanged")
        self.assertEqual(len(payloads), 3)

    async def test_precedence_evidence_must_be_present_in_the_guide(self):
        guide = "The owner has supplied no precedence rule."
        spec = {**self.spec, "guide": guide}
        issue = {"question": "Which rule wins?", "case_ids": ["d1"]}
        for quote in (guide, "invented quote", ""):
            with self.subTest(quote=quote):
                call = AsyncMock(return_value=self.detection(unresolved=[{**issue, "precedence_quote": quote}]))
                _, report = await audit(call, spec, self.design, self.dev, {"d1": self.good}, {}, [])
                finding, = report["unresolved"]
                self.assertEqual(report["status"], "unresolved")
                self.assertEqual(finding.get("precedence_quote"), guide if quote == guide else None)

    async def test_no_candidate_still_checks_coverage_exact_skips(self):
        call = AsyncMock(return_value=self.detection())
        _, report = await audit(call, self.spec, self.design, self.dev, {"d1": self.bad}, {}, [])
        self.assertEqual(report["status"], "unchanged")
        self.assertEqual(call.await_count, 1)
        exact = {**self.spec, "metric": "exact"}
        result, report = await audit(call, exact, self.design, self.dev, {}, {}, [])
        self.assertIs(result, exact)
        self.assertEqual(report["status"], "exact")
        self.assertEqual(call.await_count, 1)

    async def test_unverified_quotes_and_human_questions_block_whole_batch(self):
        variants = [
            self.detection([self.proposal, {**self.proposal, "source": "dev:d1", "quote": "order lost"}]),
            self.detection([{**self.proposal, "quote": "dev-only-looking input"}]),
            self.detection([self.proposal], [{"question": "Which sequence?", "case_ids": ["d1"]}]),
        ]
        for result in variants:
            with self.subTest(result=result):
                call = AsyncMock(return_value=result)
                spec, report = await audit(call, self.spec, self.design, self.dev, {"d1": self.bad}, {}, [])
                self.assertEqual(report["status"], "unresolved")
                self.assertIs(spec, self.spec)
                self.assertEqual(call.await_count, 1)
                self.assertTrue(report["unresolved"])
                self.assertFalse(report["added_ids"])

    async def test_verifier_requires_all_ids_and_justification(self):
        for second, expected in [({"verdicts": []}, "error"), (RuntimeError("budget"), "error")]:
            call = AsyncMock(side_effect=[self.detection([self.proposal]), second])
            spec, report = await audit(call, self.spec, self.design, self.dev, {"d1": self.bad}, {}, [])
            self.assertIs(spec, self.spec)
            self.assertEqual(report["status"], expected)

        async def refuse(role, payload):
            if payload["mode"] == "audit":
                return self.detection([self.proposal])
            return {"verdicts": [{"id": payload["proposals"][0]["id"], "status": "unresolved",
                                  "reason": "single-example preference has ambiguous scope"}]}

        result, report = await audit(refuse, self.spec, self.design, self.dev, {"d1": self.bad}, {}, [])
        self.assertIs(result, self.spec)
        self.assertEqual(report["status"], "unresolved")
        self.assertEqual(report["unresolved"][0]["case_ids"], ["d1"])

    async def test_operational_errors_and_experiment_plans_are_not_grading_evidence(self):
        call = AsyncMock(return_value=self.detection())
        failures = {"d1": {"execution_error": "irrelevant trace", "output": None,
                           "grade": {"reason": "infra error"}}}
        broken = {"d1": {"error": "grading unavailable"}}
        await audit(call, self.spec, [], self.dev, failures, {"private-arm-id": broken},
                    [{"case_id": "d1", "experiment": "hidden suggestion"}])
        payload = call.await_args.args[1]
        self.assertEqual(payload["development"][0]["observations"], [])
        self.assertNotIn("private-arm-id", json.dumps(payload))
        self.assertNotIn("hidden suggestion", json.dumps(payload))


if __name__ == "__main__":
    unittest.main()
