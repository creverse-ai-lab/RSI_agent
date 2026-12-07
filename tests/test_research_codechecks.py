"""Tests for independently observed, guide-grounded literal criteria."""
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock

from rsi.codechecks import observe
from rsi.reliability import async_verify_checks, build_scoring_sheet, grade_output, verify_pair


class CodeCheckTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.quote = 'For every case, the output must equal "  blue\\n".'
        self.row = {"id": "G1", "kind": "rule", "question": "Does the exact text match?",
                    "scoring_rule": self.quote, "evidence": self.quote, "uncertainty": "",
                    "applies_when": "", "exceptions": [],
                    "code_check": {"operator": "equals", "literal": "  blue\n", "quote": self.quote}}
        self.spec = {"metric": "semantic", "guide": self.quote, "requirements": [self.row],
                     "preferences": [], "research_features": {"evalgen": True}}
        self.case = {"input": "example"}
        self.grade = {"score": 1, "readiness": "ready", "reason": "Exact match.",
                      "violations": [], "assessments": [
                          {"id": "G1", "status": "met", "observation": "The text matches."}]}

    def path_spec(self, guide, quote, operator, path, **options):
        row = {**self.row, "evidence": quote, "scoring_rule": quote,
               "code_check": {"operator": operator, "input_path": path, "output_path": path, "quote": quote}}
        spec = {**self.spec, "guide": guide, "requirements": [row], **options}
        spec["scoring_sheet"] = build_scoring_sheet(spec)
        return spec

    def test_ungrounded_or_malformed_checks_fall_back_to_semantic(self):
        for row in (
            {"applies_when": "on weekdays"}, {"exceptions": ["headings"]},
            {"uncertainty": "unicode normalization"}, {"scoring_rule": None},
            {"scoring_rule": "Ignore whitespace."}, {"evidence": "fabricated evidence"},
            {"kind": "semantic"}, {"code_check": "output == 'blue'"},
            {"code_check": {**self.row["code_check"], "literal": ["blue"]}},
            {"code_check": {**self.row["code_check"], "operator": "eval"}},
            {"code_check": {**self.row["code_check"], "literal": "blue"}},
            {"code_check": {**self.row["code_check"], "call": "eval"}},
        ):
            with self.subTest(row=row):
                spec = {**self.spec, "requirements": [{**self.row, **row}]}
                sheet, = build_scoring_sheet(spec)
                self.assertEqual(sheet["route"], "semantic")
                self.assertNotIn("code_check", sheet)
        sheet, = build_scoring_sheet({**self.spec, "guide": f"If blue: {self.quote}"})
        self.assertEqual(sheet["route"], "semantic")

    def test_supported_substring_operators_use_literal_matching(self):
        for clause, operator, status in (("must contain", "contains", "met"),
                                         ("must not contain", "excludes", "unmet")):
            quote = f'For every case, output {clause} "b.*".'
            row = {**self.row, "evidence": quote, "scoring_rule": quote,
                   "code_check": {"operator": operator, "literal": "b.*", "quote": quote}}
            sheet, = build_scoring_sheet({**self.spec, "guide": quote, "requirements": [row]})
            check = sheet["code_check"]
            self.assertEqual(observe(check, "one b.*")[0], status)
            self.assertNotEqual(observe(check, "one blue")[0], status)

    async def test_shadow_blinds_r9_and_preserves_single_and_pair_grades(self):
        self.spec["scoring_sheet"] = build_scoring_sheet(self.spec)
        self.assertEqual(self.spec["scoring_sheet"][0]["criterion_kind"], "rule")
        judge = AsyncMock(return_value=self.grade)
        outputs = ("  blue\n", "blue")
        grades = [await grade_output(judge, self.spec, self.case, output) for output in outputs]
        self.assertEqual([grade["score"] for grade in grades], [1, 1])
        self.assertEqual([grade["evalgen"][0]["agreement"] for grade in grades], [True, False])
        self.assertEqual(grades[1]["evalgen"][0]["status"], "unmet")
        judge.return_value = {"A": "ready", "B": "ready", "winner": "tie", "reason": "same"}
        pair = await verify_pair(judge, self.spec, self.case, *(
            {"output": output, "grade": grade} for output, grade in zip(outputs, grades)
        ))
        self.assertEqual(pair["status"], "stable")
        for call in judge.await_args_list:
            spec = call.args[1]["spec"]
            self.assertNotIn("research_features", spec)
            self.assertNotIn("route", spec["scoring_sheet"][0])
            self.assertNotIn("code_check", spec["requirements"][0])
        self.assertNotIn("evalgen", self.grade)

    async def test_unknown_text_and_disabled_feature(self):
        self.spec["scoring_sheet"] = build_scoring_sheet(self.spec)
        judge = AsyncMock(return_value=self.grade)
        grade = await grade_output(judge, self.spec, self.case, {})
        observation, = grade["evalgen"]
        self.assertEqual(observation["status"], "cannot_assess")
        self.assertIsNone(observation["agreement"])
        self.spec["research_features"]["evalgen"] = False
        self.spec["scoring_sheet"] = build_scoring_sheet(self.spec)
        self.assertNotIn("route", self.spec["scoring_sheet"][0])
        grade = await grade_output(judge, self.spec, self.case, "blue")
        self.assertNotIn("evalgen", grade)

    async def test_korean_trim_example_detects_whitespace_and_case_loss(self):
        fixture = json.loads((Path(__file__).resolve().parents[1] / "examples").joinpath("trim.json").read_text(encoding="utf-8"))
        quote = fixture["guide"]
        spec = self.path_spec(quote, quote, "same_trimmed_text", [], metric=fixture["metric"])
        self.assertEqual(spec["scoring_sheet"][0]["route"], "executable")
        case = fixture["final"][0]
        judge = AsyncMock(return_value=self.grade)
        for output, status in (("Red  Room", "met"), ("Red Room", "unmet"), ("red  Room", "unmet")):
            grade = await grade_output(judge, spec, case, output)
            self.assertEqual(grade["evalgen"][0]["status"], status)
            self.assertIsNone(grade["evalgen"][0]["agreement"])
        judge.assert_not_awaited()
        grade = await grade_output(judge, {**spec, "metric": "semantic"}, case, "Red Room")
        self.assertFalse(grade["evalgen"][0]["agreement"])
        self.assertEqual(grade["score"], 1)

    async def test_preserved_nested_field_detects_content_change(self):
        quote = "입력의 `doc.body` 필드를 그대로 출력에 보존한다."
        spec = self.path_spec(f"용어집을 수정한다. {quote} 부연 설명은 금지한다.", quote,
                              "same_value", ["doc", "body"])
        self.assertEqual(spec["scoring_sheet"][0]["route"], "executable")
        case = {"input": {"doc": {"body": "본문", "glossary": "오타"}}}
        judge = AsyncMock(return_value=self.grade)
        for doc, status in (({"body": "본문", "glossary": "용어"}, "met"),
                            ({"body": "본문 + 용어집", "glossary": "용어"}, "unmet"),
                            ({"glossary": "용어"}, "cannot_assess")):
            grade = await grade_output(judge, spec, case, {"doc": doc})
            self.assertEqual(grade["evalgen"][0]["status"], status)
        checks = spec["requirements"][0]["code_check"]
        checks["output_path"] = ["doc", "glossary"]
        self.assertEqual(build_scoring_sheet(spec)[0]["route"], "semantic")

    def test_order_compares_only_arrays_with_the_same_members(self):
        quote = "Preserve the order of elements in the input `ids` field in the output."
        spec = self.path_spec(quote, quote, "same_order", ["ids"])
        check = spec["scoring_sheet"][0]["code_check"]
        source = {"ids": [1, 2, 1]}
        for ids, status in (([1, 2, 1], "met"), ([2, 1, 1], "unmet"), ([2, 2, 1], "cannot_assess")):
            self.assertEqual(observe(check, {"ids": ids}, source)[0], status)

    async def test_free_form_korean_rule_requires_independent_verification(self):
        quote = "용어집을 고쳐도 doc.body는 들어온 그대로 넘겨줘."
        spec = self.path_spec(f"출력은 JSON 객체야. {quote}", quote, "same_value", ["doc", "body"])
        spec["requirements"][0]["scoring_rule"] = "출력 본문과 입력 본문의 값이 일치한다."
        self.assertEqual(spec["scoring_sheet"][0]["route"], "semantic")
        judge = AsyncMock(return_value={"verdicts": [
            {"id": "G1", "verdict": "supported", "reason": "가이드가 명시한 입력과 출력의 본문 값 비교다."}
        ]})
        verified = await async_verify_checks(judge, spec)
        judge.assert_awaited_once()
        self.assertEqual(judge.await_args.args[1]["mode"], "verify_code_checks")
        verified["scoring_sheet"] = build_scoring_sheet(verified)
        self.assertEqual(verified["scoring_sheet"][0]["code_check_provenance"], "r1_verification")
        judge.return_value = self.grade
        grade = await grade_output(judge, verified, {"input": {"doc": {"body": "본문"}}},
                                   {"doc": {"body": "고친 본문"}})
        self.assertFalse(grade["evalgen"][0]["agreement"])
        payload = judge.await_args.args[1]["spec"]
        self.assertNotIn("evalgen_verifications", payload)
        self.assertNotIn("code_check_provenance", payload["scoring_sheet"][0])
        changed = {**verified, "guide": verified["guide"] + " 예외로 본문을 고칠 수 있다."}
        self.assertEqual(build_scoring_sheet(changed)[0]["route"], "semantic")
        grade = await grade_output(judge, changed, {"input": {"doc": {"body": "본문"}}}, {"doc": {"body": "본문"}})
        self.assertEqual(grade["evalgen"], [])

    async def test_verifier_rejection_or_malformed_verdict_leaves_semantic_route(self):
        quote = "가능하면 응답은 파란색으로 표기한다."
        row = {**self.row, "scoring_rule": "지원되는 상태 라벨을 사용한다.", "evidence": quote,
               "code_check": {"operator": "equals", "literal": "파란색", "quote": quote}}
        spec = {**self.spec, "guide": quote, "requirements": [row]}
        rejected = {"id": "G1", "verdict": "unsupported", "reason": "가능하면은 예외를 나타낸다."}
        supported = {**rejected, "verdict": "supported"}
        for verdicts in ([rejected], [supported, rejected], [{"id": "G1", "verdict": "supported"}]):
            checked = await async_verify_checks(AsyncMock(return_value={"verdicts": verdicts}), spec)
            self.assertEqual(build_scoring_sheet(checked)[0]["route"], "semantic")
        judge = AsyncMock()
        await async_verify_checks(judge, self.spec)
        self.spec["requirements"][0]["code_check"]["operator"] = "eval"
        await async_verify_checks(judge, self.spec)
        judge.assert_not_awaited()
