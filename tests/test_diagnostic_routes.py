import unittest

from .test_workflow import planning_reply
from unittest.mock import AsyncMock, patch

from rsi.cases import explore
from .stages import route_case
from rsi.pipeline import OPS


class FrozenRouteTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {"id": "local", "kind": "evidence_review", "repair_step": "design", "description": "A local context shortcut.",
                       "repair_hint": "Move the target to require distant clues."}
        self.spec = {"guide": "Use distant clues", "metric": "semantic", "frozen_diagnostic": self.config}
        self.plan = {"steps": [{"id": "design", "op": "llm", "sources": ["input"], "arg": "Make an item"}]}
        self.frozen = {"output": {"item": "original"}, "trace": [], "grade": {"score": .5, "readiness": "edit"}}
        self.case = {"id": "case", "input": "source"}
        self.item = {"id": "i1", "step": "design", "need": "transform", "claim": "Local evidence suffices.",
                     "evidence": "short clue", "status": "deferred", "repair_attempted": False,
                     "validity": {"status": "confirmed", "reason": "visible shortcut"},
                     "feasibility": {"status": "impossible", "reason": "no replacement identified"}}

    def planning_responses(self, items):
        return [planning_reply("R6", {"mode": "plan_confirmed_items", "pipeline": self.plan, "checklist": items}),
                planning_reply("PLAN_REVIEW", {"items": items})]

    async def route(self, first="diagnostic", blind=("supported", "not_supported"), feasible=True, operation="llm",
                    criterion_id=None):
        async def respond(role, p):
            if (reply := planning_reply(role, p)) is not None:
                return reply
            if role == "R6" and p.get("mode") == "match_frozen_diagnostic":
                return {"item_id": "i1", "reason": "Direct test of the claim"}
            if role == "R6":
                return {"route": first, "ids": ["i1"] if first == "diagnostic" else [], "criterion_id": criterion_id,
                        "reason": "inspect the output", "hypothesis": "local clue suffices",
                        "falsifier": "limited view cannot choose"}
            if role == "R5":
                return {"status": "possible" if feasible else "impossible", "reason": "runtime source checked",
                        "prerequisites": {"subgoal": "move target", "runtime_fact": "source text",
                                          "fact_status": "available" if feasible else "missing",
                                          "operation": operation, "operation_status": "available"}}
            if role == "R7":
                step = self.plan["steps"][0]
                return {"edits": [{"index": 0, "before": step, "after": {**step, "arg": "move target"}}],
                        "check": "only full view resolves", "reason": "change target only"}
            if role == "R8":
                return {"items": [{"id": "i1", "status": "reflected", "reason": "new target"}], "side_effects": []}
            self.fail(f"Unexpected role {role}")

        probe = AsyncMock(side_effect=[{"id": "local", "status": s, "reason": s} for s in blind])
        run_pipeline = AsyncMock(return_value={"output": {"item": "candidate"}, "trace": []})
        model = AsyncMock(side_effect=respond)
        model.remaining = 40
        with patch("rsi.cases.diagnose", AsyncMock(return_value=([self.item], []))), \
             patch("rsi.cases.verify_item", AsyncMock()), patch("rsi.cases.run_frozen_diagnostic", probe):
            result = await explore(model, self.spec, self.case, self.plan, self.frozen, [], 40, run_pipeline)
        return result, probe, run_pipeline, model

    async def test_observe_can_test_frozen_item_then_verify_authorized_patch(self):
        result, probe, generate, _ = await self.route(first="observe")
        self.assertEqual(result["repair_outcome"], "candidate")
        self.assertEqual(result["items"][0]["feasibility"]["status"], "impossible")
        self.assertEqual(result["trial_feasibility"]["status"], "possible")
        self.assertEqual([args.args[2] for args in probe.await_args_list],
                         [self.frozen["output"], {"item": "candidate"}])
        generate.assert_awaited_once()
        self.assertNotEqual(generate.await_args.args[0], self.plan)

    async def test_inconclusive_baseline_does_not_regenerate_or_edit(self):
        result, _, generate, model = await self.route(blind=["inconclusive"])
        self.assertEqual(result["route"], "diagnostic")
        self.assertEqual(result["diagnostic_decision"], "inconclusive")
        self.assertIsNone(result["candidate"])
        generate.assert_not_awaited()
        self.assertEqual([a.args[0] for a in model.await_args_list], ["R6", "PLAN_REVIEW", "R6"])

    async def test_confirmed_shortcut_does_not_grant_missing_runtime_inputs(self):
        result, _, generate, model = await self.route(blind=["supported"], feasible=False)
        self.assertEqual(result["diagnostic_decision"], "defer_repair")
        generate.assert_not_awaited()
        self.assertEqual([a.args[0] for a in model.await_args_list], ["R6", "PLAN_REVIEW", "R6", "R5"])

    async def test_inconclusive_candidate_diagnostic_records_unverified_patch(self):
        result, _, _, _ = await self.route(blind=["supported","inconclusive"])
        self.assertEqual(result["candidate_diagnostic"]["status"], "inconclusive")
        self.assertEqual(result["repair_outcome"], "unverified_candidate")
        self.assertTrue(result["incomplete"])

    async def test_supported_candidate_diagnostic_records_failed_patch(self):
        result, _, _, _ = await self.route(blind=["supported","supported"])
        self.assertEqual(result["repair_outcome"], "attempted_no_candidate")
        self.assertFalse(result["incomplete"])

    async def test_explicit_keep_preserves_control(self):
        result, probe, generate, _ = await self.route(first="keep", blind=[])
        self.assertEqual(result["route"], "keep")
        probe.assert_not_awaited()
        generate.assert_not_awaited()

    async def test_explicit_diagnostic_uses_selected_existing_semantic_rule(self):
        self.spec.pop("frozen_diagnostic")
        self.spec["scoring_sheet"] = [
            {"id": "r1", "kind": "requirement", "scoring_rule": "Keep both timestamps."},
            {"id": "r2", "kind": "rubric", "scoring_rule": "Preserve units."},
            {"id": "r3", "kind": "preference", "scoring_rule": "Be brief."}]
        result, probe, _, model = await self.route(criterion_id="r2")
        self.assertEqual(result["repair_outcome"], "candidate")
        payload = next(a.args[1] for a in model.await_args_list if "available_diagnostic" in a.args[1])
        self.assertEqual(payload["available_diagnostic"]["criteria"], ["r1", "r2"])
        self.assertEqual(probe.await_args_list[0].args[1]["id"], "evidence_review/r2")
        self.assertEqual(probe.await_args_list[1].args[1], probe.await_args_list[0].args[1])
        self.assertEqual(probe.await_args_list[0].kwargs["case_input"], self.case["input"])
        self.assertEqual(next(a.args[1]["allowed_operation_ids"] for a in model.await_args_list if a.args[0] == "R5"), sorted(OPS))
        result, probe, generate, _ = await self.route(criterion_id="r3")
        self.assertTrue(result["incomplete"])
        probe.assert_not_awaited()
        generate.assert_not_awaited()

    async def test_unconfigured_defer_never_triggers_derived_diagnostic(self):
        self.spec.pop("frozen_diagnostic")
        result, probe, generate, _ = await self.route(first="defer", blind=[])
        self.assertEqual(result["route"], "defer")
        probe.assert_not_awaited()
        generate.assert_not_awaited()

    async def test_unrecognized_operation_never_authorizes_patch(self):
        result, _, generate, _ = await self.route(blind=["supported"], operation="rewrite prompt")
        self.assertEqual(result["diagnostic_decision"], "defer_repair")
        self.assertTrue(result["incomplete"])
        generate.assert_not_awaited()

    async def test_change_matches_only_related_claim_and_preserves_entire_contract(self):
        items = [{**self.item, "id": key, "feasibility": {"status": "possible"}} for key in ("i1", "i2")]
        route = {"route": "change", "ids": ["i1", "i2"], "reason": "Change the shared step",
                 "hypothesis": "Both problems share a cause", "falsifier": "Second item still fails",
                 "expected_behavior": "Both required fields present", "risk": "Loss of units",
                 "component_roles": {"design": "Include both fields"}, "preserve": [{"path": ["unit"], "reason": "units"}]}
        for match in ("i1", "i2", None):
            with self.subTest(match=match):
                call = AsyncMock(side_effect=[*self.planning_responses(items), route, {"item_id": match, "reason": "compare scope"}])
                call.remaining = 20 if match else 1
                result = {"items": items, "candidate": None}
                async def change(*args, item_routes, verify_step):
                    row = args[7]
                    row["verified_ids"] = []
                    for item in args[6]:
                        self.assertEqual(item_routes[item["id"]]["preserve"], route["preserve"])
                        trial = {"candidate": self.plan, "probe": {"output": {"item": item["id"]}}}
                        if verify_step:
                            await verify_step(item, trial)
                        self.assertIsNotNone(trial["candidate"])
                        row["verified_ids"].append(item["id"])
                        row.update(trial)
                probe = AsyncMock(side_effect=[{"status": "supported", "reason": "before"},
                                               {"status": "not_supported", "reason": "after"},
                                               {"status": "not_supported", "reason": "still clear"}])
                with patch("rsi.cases.change_candidate", AsyncMock(side_effect=change)) as patcher, \
                     patch("rsi.cases.run_frozen_diagnostic", probe):
                    await route_case(call, self.spec, self.case, self.plan, self.frozen, [], AsyncMock(), {}, result, items)
                self.assertEqual(result["route"], "change")
                self.assertEqual(result["diagnostic_match"]["item_id"], match)
                self.assertEqual(patcher.await_args.args[6], items)
                actual = patcher.await_args.args[5]
                self.assertEqual(actual["preserve"], route["preserve"])
                self.assertEqual(actual["hypothesis"], items[0]["repair_plan"]["action"])
                tested = [args.args[2] for args in probe.await_args_list]
                expected = [self.frozen["output"]] if match else []
                if match == "i1":
                    expected.append({"item": "i1"})
                if match:
                    expected.append({"item": "i2"})
                self.assertEqual(tested, expected)

    async def test_inconclusive_diagnostic_holds_only_its_own_selected_repair(self):
        plan = {"steps": [*self.plan["steps"], {"id": "format", "op": "llm", "sources": ["design"], "arg": "Format"}]}
        items = [{**self.item, "id": key, "step": step, "feasibility": {"status": "possible"}}
                 for key, step in (("i1", "design"), ("i2", "format"))]
        change = {"route": "change", "ids": ["i1", "i2"], "reason": "Two known issues",
                  "hypothesis": "A targeted change repairs each defect", "falsifier": "Output still shows defects",
                  "expected_behavior": "Correct content and format", "risk": "Changing wording",
                  "component_roles": {"design": "Select target", "format": "Format text"}, "preserve": []}
        model = AsyncMock(side_effect=[*self.planning_responses(items), change, {"item_id": "i1", "reason": "Only the design item matches"}])
        model.remaining = 40
        result = {"items": items, "candidate": None}
        probe = AsyncMock(return_value={"status": "inconclusive", "reason": "Insufficient local evidence"})
        with patch("rsi.cases.change_candidate", AsyncMock()) as executor, patch("rsi.cases.run_frozen_diagnostic", probe):
            await route_case(model, self.spec, self.case, plan, self.frozen, [], AsyncMock(), {}, result, items)
        self.assertEqual(result["diagnostic_match"]["item_id"], "i1")
        self.assertEqual(result["frozen_diagnostic"]["status"], "inconclusive")
        self.assertEqual(items[0]["reason"], "Insufficient local evidence")
        self.assertEqual([i["id"] for i in executor.await_args.args[6]], ["i2"])
        probe.assert_awaited_once()

    async def test_rubric_question_takes_precedence_when_router_requests_it(self):
        # The ordinary evaluator route remains available despite the uncertain repair.
        with patch("rsi.cases.evaluator_audit", AsyncMock(return_value={"status": "stable"})):
            result, probe, _, _ = await self.route(first="evaluator", blind=[])
        self.assertEqual(result["route"], "evaluator")
        probe.assert_not_awaited()
