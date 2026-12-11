import unittest
from unittest.mock import AsyncMock

from rsi.cases import evaluator_audit, explore, repair_record
from rsi.model import BudgetExceeded
from rsi.pipeline import PipelineExecutionError
from rsi.rubric import audit
from .test_workflow import RoleFixture, planning_reply


class CaseRoutesTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.spec = {"metric": "semantic", "guide": "trim outer spaces", "requirements": [], "preferences": []}
        self.case = {"id": "leading", "input": " hi", "expected": "hi"}
        self.base = {"steps": [{"id": "draft", "op": "llm", "sources": ["input"], "arg": "trim"}]}
        self.run = {"trace": [{**self.base["steps"][0], "inputs": {"input": " hi"}, "output": " hi"}], "output": " hi",
                    "grade": {"score": 0, "readiness": "edit", "reason": "leading space", "violations": ["G1"]}}

    async def run_route(self, route, patch=None, run_pipeline=None, **details):
        roles = RoleFixture()
        async def call(role, payload):
            if (reply := planning_reply(role, payload)) is not None:
                return reply
            if role == "R6":
                return {"expected_behavior": "trim", "risk": "lose internal spaces", "component_roles": {},
                        "new_component_role": "trim", "preserve": [], "route": route, "ids": ["i1"] if route == "change" else [],
                        "reason": "check leading space", "hypothesis": "whitespace defect",
                        "falsifier": "leading space is intended", "deferred_reasons": {"i1": "await audit"},
                        **details}
            if role == "R7" and patch is not None:
                return await patch(role, payload)
            return await roles(role, payload)
        if run_pipeline is None:
            run_pipeline = AsyncMock(return_value={"output": "hi", "trace": []})
        return await explore(call, self.spec, self.case, self.base, self.run, [], 100, run_pipeline)

    async def test_failed_probe_keeps_step_and_trace_without_a_successful_output(self):
        trace = [{"id": "trim", "error": "strip needs string inputs"}]
        error = PipelineExecutionError("trim", trace[0]["error"], trace, {}, 0.01)
        result = await self.run_route("change", run_pipeline=AsyncMock(side_effect=error))
        log = repair_record(result)
        self.assertTrue(result["incomplete"])
        self.assertTrue(log["repair_attempted"])
        self.assertEqual(log["repair_stage"], "probe")
        self.assertEqual(log["probe_mode"], "frozen_parent")
        self.assertEqual(log["probe_error"]["step"], "trim")
        self.assertEqual(log["probe_error"]["trace"], trace)
        self.assertNotIn("after_output", log)

    async def test_eligible_repair_proceeds_after_hold_and_records_the_actual_outcome(self):
        deferred = await self.run_route("keep")
        self.assertEqual(deferred["route"], "change")
        self.assertTrue(deferred["repair_attempted"])
        self.assertEqual(deferred["verified_ids"], ["i1"])
        for proposal, expected in ((BudgetExceeded("no requests"), "unattempted"),
                                   ({"edits": [], "reason": "no reusable rule", "check": "spaces"}, "attempted_no_candidate")):
            patch = AsyncMock(side_effect=[proposal])
            result = await self.run_route("change", patch)
            self.assertEqual(result["repair_outcome"], expected)
            self.assertEqual(result["repair_attempted"], expected == "attempted_no_candidate")
        changed = await self.run_route("change")
        self.assertTrue(changed["repair_attempted"])
        self.assertEqual(changed["repair_outcome"], "candidate")

    async def test_rubric_question_goes_to_source_audit(self):
        result = await self.run_route("rubric_gap", ids=["i1"], rubric_question="Which boundaries count as spaces?")
        self.assertFalse(result["repair_attempted"])
        judge = AsyncMock(return_value={"proposals": [], "unresolved": [], "reason": "existing clause"})
        await audit(judge, self.spec, [], [self.case], {"leading": self.run}, {}, [result])
        evidence = judge.await_args.args[1]["development"][0]
        self.assertEqual(evidence["rubric_question"], "Which boundaries count as spaces?")
        self.assertNotIn("experiment", evidence)

    async def test_frozen_repeat_distinguishes_disagreement_from_failed_scoring(self):
        changed = {"score": 1, "readiness": "ready", "reason": "passes", "violations": []}
        for response, expected in [(self.run["grade"], "stable"), (changed, "unstable"),
                                   ({"score": True}, "error"), (RuntimeError("unavailable"), "error")]:
            call = AsyncMock(side_effect=[response])
            report = await evaluator_audit(call, self.spec, self.case, self.run)
            self.assertEqual(report["status"], expected)
            self.assertEqual(call.await_args.args[1]["output"], self.run["output"])
            self.assertNotIn("baseline_grade", call.await_args.args[1])

    async def test_fixed_metric_uses_no_judge(self):
        call = AsyncMock()
        result = await evaluator_audit(call, {**self.spec, "metric": "exact"}, self.case,
                                      {**self.run, "grade": {"score": 0, "reason": "output differs",
                                                             "violations": ["exact mismatch"]}})
        self.assertEqual(result["status"], "stable")
        call.assert_not_awaited()
