import unittest
from unittest.mock import AsyncMock

from rsi.judgment import judge_evidence
from rsi.model import PROMPT_DIR, ROLES


EVIDENCE = {"counts": {"expected": 12, "observed": 9}, "note": "Three invoices were omitted."}
CRITERION = "Determine whether the observed count is at least two below the expected count."


def judgment(status="supported", *, citations=None, verify=False):
    if citations is None:
        citations = [{"path": ["counts", "expected"], "value": 12},
                     {"path": ["counts", "observed"], "value": 9}]
    return {"status": status, "reason": "The observed count is three below its reference.",
            "citations": citations, "request_verification": verify}


class DiagnosticJudgmentTest(unittest.IsolatedAsyncioTestCase):
    def test_model_role_is_registered(self):
        self.assertIn("DIAGNOSTIC_JUDGE", ROLES)
        self.assertTrue((PROMPT_DIR / "DIAGNOSTIC_JUDGE.md").is_file())

    async def test_excerpt_boundaries_in_korean_and_chinese(self):
        for source, quote in [("정답은 서울입니다", "정답은 서울"), ("首都是北京。", "北京")]:
            with self.subTest(source=source):
                call = AsyncMock(return_value=judgment(citations=[{"path": ["result"], "quote": quote}]))
                result = await judge_evidence(call, criterion="The capital is named.", evidence={"result": source})
                self.assertEqual(result["status"], "supported")

    async def test_clear_evidence_needs_one_call(self):
        call = AsyncMock(return_value=judgment())
        result = await judge_evidence(call, criterion=CRITERION, evidence=EVIDENCE)
        self.assertEqual(result["status"], "supported")
        self.assertFalse(result["incomplete"])
        self.assertEqual(len(result["judgments"]), 1)
        call.assert_awaited_once_with("DIAGNOSTIC_JUDGE", {"mode": "assess", "criterion": CRITERION, "evidence": EVIDENCE})

    async def test_borderline_request_gets_an_independent_read_of_the_same_snapshot(self):
        first = judgment(citations=[{"path": ["note"], "quote": "invoices were omitted"}], verify=True)
        second = judgment(citations=[{"path": ["note"], "quote": "Three invoices were omitted"}])

        async def assess(role, payload):
            if payload["mode"] == "assess":
                payload["evidence"]["note"] = "An accidental change by an observer"
                return first
            self.assertEqual(payload, {"mode": "verify", "criterion": CRITERION, "evidence": EVIDENCE})
            return second
        call = AsyncMock(side_effect=assess)
        result = await judge_evidence(call, criterion=CRITERION, evidence=EVIDENCE)
        self.assertEqual(result["status"], "supported")
        self.assertEqual([r["mode"] for r in result["judgments"]], ["assess", "verify"])
        self.assertEqual(EVIDENCE["note"], "Three invoices were omitted.")

    async def test_partial_overlap_and_entire_value_do_not_verify_a_quote(self):
        evidence = {"note": "alpha beta gamma"}
        assess = judgment(citations=[{"path": ["note"], "quote": "alpha beta"}], verify=True)
        for citation in ({"quote": "beta gamma"}, {"value": "alpha beta gamma"}):
            verify = judgment(citations=[{"path": ["note"], **citation}])
            result = await judge_evidence(AsyncMock(side_effect=[assess, verify]), criterion="Both terms occur.",
                                          evidence=evidence)
            self.assertEqual((result["status"], result["incomplete"]), ("inconclusive", False))

    async def test_disagreement_or_unverified_evidence_holds(self):
        for second in (judgment("not_supported"), judgment("inconclusive", citations=[]),
                       judgment(citations=[{"path": ["counts", "expected"], "value": 12}]), judgment(verify=True)):
            with self.subTest(second=second):
                call = AsyncMock(side_effect=[judgment(verify=True), second])
                result = await judge_evidence(call, criterion=CRITERION, evidence=EVIDENCE)
                self.assertEqual(result["status"], "inconclusive")
                self.assertFalse(result["incomplete"])
                self.assertEqual(call.await_count, 2)

    async def test_missing_policy_is_not_a_negative_verdict(self):
        call = AsyncMock(return_value={**judgment("inconclusive", citations=[]), "reason": "Tolerance is unspecified."})
        result = await judge_evidence(call, criterion="Determine whether this shortfall is material.", evidence=EVIDENCE)
        self.assertEqual((result["status"], result["incomplete"]), ("inconclusive", False))
        call.assert_awaited_once()

    async def test_invalid_grounding_fails_closed(self):
        evidence = {"items": ["refund due; refund pending", False], "expected": {"total": 2}}
        for citations in ([], [{"path": ["missing"], "value": None}], [{"path": ["items", True], "value": False}],
                          [{"path": ["items", -1], "value": False}], [{"path": ["items", 1], "value": 0}],
                          [{"path": ["expected"], "value": {"total": 2}}],
                          [{"path": ["items", 0], "quote": "forfeit"}], [{"path": ["items", 0], "quote": "refund"}],
                          [{"path": ["items", 0], "quote": "endu"}], [{"path": ["items", 0], "quote": "fu"}]):
            with self.subTest(citations=citations):
                call = AsyncMock(return_value=judgment(citations=citations))
                result = await judge_evidence(call, criterion="Resolve claim", evidence=evidence)
                self.assertEqual((result["status"], result["incomplete"]), ("inconclusive", True))

    async def test_explicit_empty_or_null_observation_is_addressable(self):
        for value in ([], {}, "", None, False):
            with self.subTest(value=value):
                call = AsyncMock(return_value=judgment("not_supported", citations=[{"path": ["result"], "value": value}]))
                result = await judge_evidence(call, criterion="Is there a positive result?", evidence={"result": value})
                self.assertEqual(result["status"], "not_supported")

    async def test_budget_and_failed_calls_are_incomplete(self):
        async def first(role, payload):
            call.remaining -= 1
            return judgment(verify=True)
        for budget in (0, 1):
            with self.subTest(budget=budget):
                call = AsyncMock(side_effect=first)
                call.remaining = budget
                result = await judge_evidence(call, criterion=CRITERION, evidence=EVIDENCE)
                self.assertEqual(call.await_count, budget)
                self.assertEqual((result["status"], result["incomplete"]), ("inconclusive", True))
        call = AsyncMock(side_effect=OSError("offline"))
        result = await judge_evidence(call, criterion=CRITERION, evidence=EVIDENCE)
        self.assertTrue(result["incomplete"])
        self.assertIn("offline", result["judgments"][0]["error"])
