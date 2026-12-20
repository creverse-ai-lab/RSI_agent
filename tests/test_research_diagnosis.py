import json
import unittest

from .test_workflow import planning_reply
from unittest.mock import AsyncMock

from rsi.cases import diagnose, explore, extract_case_facts, extract_required_facts, recheck_fact_coverage, verify_item
from rsi.model import BudgetExceeded


class ResearchDiagnosisTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.spec = {"guide": "State that the park closes at 8.", "requirements": [], "metric": "semantic"}
        self.case = {"id": "park", "input": "park closes at 8", "review": "private review",
                     "expected": "Closing time: 8"}
        self.pipeline = {"steps": [{"id": "draft", "op": "llm", "arg": "Summarize", "sources": ["input"]},
                                   {"id": "finish", "op": "strip", "arg": "", "sources": ["draft"]}]}
        self.run = {"output": "The park opens at 7.", "trace": [
            {"id": "draft", "output": "The park opens at 7."},
            {"id": "finish", "output": "The park opens at 7."}],
            "grade": {"score": 0, "reason": "disclosed judge commentary"}}

    async def test_fixed_fact_pass_runs_without_overview_lenses(self):
        extract = AsyncMock(return_value={"facts": [
            {"text": "the park closes at 8", "guide_quote": "the park closes at 8"}]})
        facts = await extract_required_facts(extract, self.spec["guide"])
        extract.assert_awaited_once_with("R3", {"mode": "required_facts", "guide": self.spec["guide"]})
        spec = {**self.spec, "research_features": {"finesure": True}, "required_facts": facts}

        for status, output, locations in (
            ("missing", self.run["output"], []),
            ("not_applicable", self.run["output"], []),
            ("uncertain", self.run["output"], []),
            ("covered", ["Closing time", "8 p.m."], [{"path": [0], "excerpt": "Closing time"},
                                                      {"path": [1], "excerpt": "8 p.m."}]),
        ):
            coverage = []
            call = AsyncMock(side_effect=[{"lenses": []}, {"coverage": [
                {"fact_id": "F1", "status": status, "locations": locations, "reason": "checked full output"}]}])
            items, gaps = await diagnose(call, spec, self.case, self.pipeline, {**self.run, "output": output},
                                         [], coverage=coverage)
            self.assertEqual(call.await_args.args[1]["required_facts"], facts)
            self.assertEqual(gaps, [])
            self.assertEqual(coverage[0]["locations"], locations)
            self.assertEqual(len(items), int(status == "missing"))

    async def test_bad_fact_grounding_and_bad_coverage_cannot_create_items(self):
        call = AsyncMock(return_value={"facts": [{"text": "closes", "guide_quote": "made up"}]})
        with self.assertRaisesRegex(ValueError, "exact guide excerpt"):
            await extract_required_facts(call, self.spec["guide"])
        spec = {**self.spec, "research_features": {"finesure": True},
                "required_facts": [{"id": "F1", "text": "closes at 8", "guide_quote": "closes at 8"}]}
        call.side_effect = [RuntimeError("overview failed"), {"coverage": [
            {"fact_id": "F1", "status": "covered", "reason": "match",
             "locations": [{"path": [], "excerpt": "closes at 8"}]}]}]
        items, gaps = await diagnose(call, spec, self.case, self.pipeline, self.run, [])
        self.assertFalse(items)
        self.assertEqual(len(gaps), 3)

    async def test_non_text_step_need_or_excerpt_is_stored_as_absent(self):
        item = {"claim": "c", "evidence": "e", "alternative": "a", "step": ["draft"], "need": {"kind": "format"},
                "runtime_excerpt": 7}
        call = AsyncMock(side_effect=[{"lenses": ["content"]}, {"items": [item, {**item, "step": "draft", "need": "format"}]}])
        items, gaps = await diagnose(call, self.spec, self.case, self.pipeline, self.run, [])
        self.assertEqual(gaps, [])
        self.assertEqual([(i["step"], i["need"], i["runtime_excerpt"]) for i in items],
                         [(None, None, None), ("draft", "format", None)])

    async def test_case_facts_require_both_guide_and_source_provenance(self):
        guide = "Retain every stated closing time."
        case = {**self.case, "input": {"excerpt": ["The park closes at 8.", "The park closes at 8."]}}
        row = {"text": "The park closes at 8.", "guide_quote": "every stated closing time",
               "source_location": {"path": [0], "excerpt": "closes at 8"}}
        call = AsyncMock(return_value={"facts": [
            row, {**row, "text": "THE PARK closes at 8.", "source_location": {"path": [1], "excerpt": "closes at 8"}}]})
        facts = await extract_case_facts(call, guide, case, ["excerpt"])
        call.assert_awaited_once_with("R3", {"mode": "case_facts", "guide": guide, "source": case["input"]["excerpt"]})
        self.assertEqual(facts, [{"id": "C1", **row}])

        call.reset_mock()
        self.assertEqual(await extract_case_facts(call, guide, case, ["unavailable"]), [])
        call.assert_not_awaited()
        with self.assertRaisesRegex(ValueError, "absent from its cited location"):
            await extract_case_facts(call, guide, {**case, "reference": ["Explicit source takes priority."]},
                                     ["excerpt"])

        coverage = []
        response = {"coverage": [{"fact_id": "C1", "status": "missing", "locations": [], "reason": "absent"}]}
        call = AsyncMock(side_effect=[{"lenses": []}, response])
        spec = {**self.spec, "guide": guide, "research_features": {"finesure": True}}
        items, gaps = await diagnose(call, spec, case, self.pipeline, self.run, [], coverage=coverage, case_facts=facts)
        self.assertFalse(gaps)
        self.assertEqual(items[0]["required_fact"], facts[0])
        self.assertEqual(coverage[0]["fact_id"], "C1")

    async def test_blind_verdict_reference_claims_and_operational_prerequisites(self):
        case = {**self.case, "reference": "The park opens at 9."}
        spec = {**self.spec, "research_features": {"blind_verifier": True, "refchecker": True, "toolbh": True,
                                                   "evalgen": True},
                "requirements": [{"id": "G1", "code_check": {"operator": "equals"}}],
                "scoring_sheet": [{"id": "G1", "route": "executable", "code_check_provenance": "private"}]}
        item = {"claim": "The reported opening time disagrees with the source.", "step": "finish",
                "lens": "disclosed judge commentary", "evidence": "private review", "alternative": "private review"}
        claims = [{"claim": "The park opens at 7.", "status": "contradicted",
                   "output_location": {"path": [], "excerpt": "opens at 7"},
                   "reference_locations": [{"path": [], "excerpt": "opens at 9"}]}]
        prerequisites = {"subgoal": "read the opening time", "runtime_fact": "opening time missing",
                         "fact_status": "missing", "operation": "llm", "operation_status": "available"}

        async def call(role, payload):
            self.assertNotIn("private review", json.dumps(payload))
            self.assertNotIn("disclosed judge commentary", json.dumps(payload))
            if role == "R4":
                self.assertEqual(payload["reference_grounding"]["reference"], case["reference"])
                self.assertNotIn("grade", payload["actual"])
                self.assertEqual(payload["spec"]["requirements"], [{"id": "G1"}])
                self.assertEqual(payload["spec"]["scoring_sheet"], [{"id": "G1"}])
                return {"status": "confirmed", "reason": "explicit contradiction", "atomic_claims": claims}
            self.assertNotIn("reference", payload)
            self.assertNotIn("expected", payload)
            return {"status": "impossible", "reason": "opening time missing", "prerequisites": prerequisites}

        await verify_item(call, spec, case, self.pipeline, self.run, item, "")
        self.assertEqual(item["validity"]["atomic_claims"], claims)
        self.assertEqual(item["feasibility"]["prerequisites"], prerequisites)
        self.assertEqual(item["status"], "deferred")

    async def test_blind_path_retains_ordinary_r3_and_redacts_copied_grader_commentary(self):
        spec = {**self.spec, "research_features": {"blind_verifier": True, "refchecker": True},
                "reference_input_path": ["passage"], "rubric_additions": [{"id": "A1", "scope": "parks"}]}
        case = {**self.case, "input": {"passage": "closes at 8"}, "scope": "parks"}
        item = {"claim": "disclosed judge commentary", "evidence": "no closing time",
                "alternative": "source omitted it", "step": "finish", "need": "preserve_content"}
        diagnose_call = AsyncMock(side_effect=[{"lenses": ["content"]}, {"items": [item]}])
        items, _ = await diagnose(diagnose_call, spec, case, self.pipeline, self.run, [{"prior": "history"}])
        self.assertEqual(diagnose_call.await_args.args[1]["actual"]["grade"], self.run["grade"])
        self.assertEqual(diagnose_call.await_args.args[1]["history"], [{"prior": "history"}])
        for reference_path, source in ((["passage"], "closes at 8"), (["unavailable"], None)):
            spec["reference_input_path"] = reference_path
            call = AsyncMock(side_effect=[{"status": "unknown", "reason": "unclear", "atomic_claims": []},
                                          {"status": "unknown", "reason": "unclear"}])
            await verify_item(call, spec, case, self.pipeline, self.run, items[0], "")
            payload = call.await_args_list[0].args[1]
            self.assertNotIn("claim", payload["item"])
            self.assertEqual(payload["item"]["need"], "preserve_content")
            self.assertEqual(payload["case"]["scope"], "parks")
            self.assertEqual(payload["spec"]["rubric_additions"], spec["rubric_additions"])
            self.assertEqual(payload.get("reference_grounding", {}).get("reference"), source)

    async def test_backward_feedback_reaches_router_without_edit_authority(self):
        spec = {**self.spec, "research_features": {"textgrad": True}}
        raw = {"claim": "omits closing time", "evidence": "no closing time", "alternative": "lost upstream",
               "step": "finish"}
        feedback = {"item_id": "i1", "step": "draft", "evidence": {"path": ["output"], "excerpt": "opens at 7"},
                    "direction": "retain closing time when supplied", "alternative": "draft task might omit it"}

        async def call(role, payload):
            if role == "R3":
                if payload["mode"] == "backward":
                    return {"feedback": [{**feedback, "edits": ["untrusted"]}]}
                return {"lenses": ["content"]} if payload["mode"] == "overview" else {"items": [raw]}
            if role == "R4":
                return {"status": "confirmed", "reason": "omits closing time"}
            if role == "R5":
                return {"status": "impossible", "reason": "blocked independently"}
            if (reply := planning_reply(role, payload)) is not None:
                return reply
            self.assertEqual(role, "R6")
            self.assertEqual(payload["upstream_feedback"], [feedback])
            return {"route": "change", "ids": ["i1"], "reason": "retain closing time",
                    "hypothesis": "lost at draft", "falsifier": "draft preserves the time"}

        run_pipeline = AsyncMock()
        result = await explore(call, spec, self.case, self.pipeline, self.run, [], 10, run_pipeline)
        self.assertEqual(result["upstream_feedback"], [feedback])
        self.assertIsNone(result["candidate"])
        self.assertIn("confirmed and feasible", result["reason"])
        run_pipeline.assert_not_awaited()

    async def test_failed_backward_call_preserves_verified_items_and_routing(self):
        spec = {**self.spec, "research_features": {"textgrad": True}}
        item = {"claim": "omits closing time", "evidence": "no closing time", "alternative": "lost upstream",
                "step": "finish"}
        call = AsyncMock(side_effect=[{"lenses": ["content"]}, {"items": [item]},
                                      {"status": "confirmed", "reason": "observable"},
                                      {"status": "impossible", "reason": "input incomplete"},
                                      BudgetExceeded("request exhausted"),
                                      {"repair_plans": {"i1": {"step": "finish", "action": "Recover the missing input",
                                                               "expected_behavior": "Input is available",
                                                               "falsifier": "Input still missing"}}},
                                      {"items": [{"id": "i1", "status": "aligned", "reason": "Addresses the input"}]},
                                      {"route": "defer", "ids": [], "reason": "wait for source",
                                       "hypothesis": "missing source", "falsifier": "source was available"}])
        call.remaining = 10
        result = await explore(call, spec, self.case, self.pipeline, self.run, [], 10, AsyncMock())
        self.assertEqual(result["route"], "defer")
        self.assertEqual(result["items"][0]["validity"]["status"], "confirmed")
        self.assertTrue(result["incomplete"])
        self.assertEqual(result["diagnostic_gaps"][0]["lens"], "upstream diagnosis")

    async def test_repair_recheck_detects_restoration_of_unselected_fact(self):
        spec = {**self.spec, "research_features": {"finesure": True}}
        facts = [{"id": "C2", "text": "park closes at 8", "guide_quote": "park closes at 8",
                  "source_location": {"path": [], "excerpt": "park closes at 8"}}]
        present = "The park closes at 8."
        symptoms = [{"claim": "closing time missing", "evidence": "only opening time", "alternative": "lost upstream",
                     "step": "draft", "need": "preserve_content"}]
        route = {"route": "change", "ids": ["i1"], "reason": "retain closing time", "hypothesis": "lost at draft",
                 "falsifier": "draft retains it", "expected_behavior": "closure fact retained", "risk": "loss of text",
                 "component_roles": {"draft": "retain fact"}, "preserve": [],
                 "deferred_reasons": {"i2": "same omission will be addressed via i1"}}
        before = self.pipeline["steps"][0]

        for withheld in (False, True):
            async def call(role, payload):
                if (reply := planning_reply(role, payload)) is not None:
                    if "repair_plans" in reply:
                        reply["repair_plans"]["i2"]["duplicate_of"] = "i1"
                    return reply
                if role == "R3":
                    if payload["mode"] == "overview":
                        return {"lenses": ["content"]}
                    if "required_facts" not in payload:
                        return {"items": symptoms}
                    if payload["actual"]["output"] == self.run["output"]:
                        return {"coverage": [{"fact_id": "C2", "status": "missing", "locations": [], "reason": "omitted"}]}
                    self.assertEqual(payload, {"mode": "details", "lens": "required fact coverage",
                                               "required_facts": facts, "case": {"input": self.case["input"]},
                                               "actual": {"output": present}})
                    return {"coverage": [{"fact_id": "C2", "status": "covered", "reason": "explicit",
                                          "locations": [{"path": [], "excerpt": "closes at 8"}]}]}
                if role == "R4":
                    return {"status": "confirmed", "reason": "missing closing time"}
                if role == "R5":
                    return {"status": "possible", "reason": "present in input"}
                if role == "R6":
                    if payload.get("mode") == "plan_item_repair":
                        self.assertEqual([row["id"] for row in payload["checklist"]], ["i2"])
                        return {"route": "defer", "ids": [], "reason": "The same closure fact is covered by i1."}
                    return route
                if role == "R7":
                    return {"reason": "retain input fact", "check": "has closing time",
                            "edits": [{"index": 0, "before": before, "after": {**before, "arg": "Retain closure time"}}]}
                self.assertEqual(role, "R8")
                return {"items": [{"id": "i1", "status": "reflected", "reason": "restored"},
                                  {"id": "i2", "status": "deferred", "reason": "not selected"}],
                        "side_effects": ["Unrelated output was removed"] if withheld else []}

            result = await explore(call, spec, self.case, self.pipeline, self.run, [], 10,
                                   AsyncMock(return_value={"output": present, "trace": []}), case_facts=facts)
            self.assertEqual(result["candidate"] is None, withheld)
            self.assertEqual(result["items"][1]["status"], "deferred")
            self.assertFalse(result["items"][1]["repair_attempted"])
            self.assertEqual(result["post_repair_fact_coverage"]["status"], "checked")
            self.assertEqual(result["post_repair_fact_coverage"]["transitions"],
                             [{"fact_id": "C2", "before": "missing", "after": "covered", "status": "restored"}])

    async def test_recheck_skips_or_records_loss_without_changing_audit(self):
        facts = [{"id": "F1", "text": "park closes at 8", "guide_quote": "park closes at 8"}]
        before = [{"fact_id": "F1", "status": "covered"}]
        call = AsyncMock(return_value={"coverage": [{"fact_id": "F1", "status": "missing",
                                                     "locations": [], "reason": "closing time removed"}]})
        for probe, remaining in [({"output": "same"}, 10), ({"output": "changed"}, 1),
                                 ({"output": None, "execution_error": "failed"}, 10)]:
            call.remaining = remaining
            report = await recheck_fact_coverage(call, facts, "", before, "same", probe, remaining)
            self.assertEqual(report["status"], "skipped")
        call.assert_not_awaited()
        call.remaining = 10
        report = await recheck_fact_coverage(call, facts, "", before, "same", {"output": "changed"}, 10)
        self.assertEqual(report["transitions"][0]["status"], "lost")
