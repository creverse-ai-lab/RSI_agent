"""X-3-shaped fixture: attribution at plan, vocabulary and passage produced at draft."""
import unittest
from unittest.mock import AsyncMock

from rsi.cases import repair_record
from .stages import route_case
from rsi.pipeline import execute


class CrossStepRepairTest(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, *, blocked_plan=False, bad_edit=None, feasible=True, ambiguous=False):
        plan = {"id": "plan", "op": "select", "sources": ["input"], "arg": "concept"}
        draft = {"id": "draft", "op": "llm", "sources": ["plan"], "arg": "Write the item."}
        base = {"steps": [plan, draft]}
        instruction = "Try all five inflected verbs in context. Rewrite the sentence until exactly one fits."
        choices = ["hold", "carry", "sleep", "agree", "arrive"]
        before = {"passage": "She is ___ a parcel.", "choices": choices, "answer": "holding"}
        after = {**before, "passage": "She is ___ her breath underwater."}
        case = {"id": "X-3-like", "input": {"concept": "present progressive"}}
        spec = {"guide": "Create an English grammar item with exactly one natural completion.",
                "metric": "semantic", "pipeline_form": "preserve"}
        item = {"id": "i1", "step": "plan", "claim": "Holding and carrying both fit the blank.",
                "evidence": before["passage"], "runtime_excerpt": before["passage"], "need": "interpret",
                "validity": {"status": "confirmed", "reason": "Two ordinary completions"},
                "feasibility": {"status": "possible" if not feasible or blocked_plan == "proposal" else "impossible",
                                "reason": "Initial verdict for plan"}, "status": "deferred",
                "reason": "Finding under review", "repair_attempted": False}
        fix = {"step": "draft", "action": instruction, "expected_behavior": "Exactly one natural completion",
               "falsifier": "A second verb fits."}
        run = await execute(AsyncMock(return_value={"output": before}), base, case["input"])
        result = {"case_id": case["id"], "items": [item], "candidate": None}
        calls = []

        async def roles(role, payload):
            mode = payload.get("mode")
            calls.append((role, mode))
            if mode == "plan_confirmed_items":
                return {"repair_plans": {"i1": {**fix, "step": "plan" if blocked_plan else "draft"}}}
            if mode == "replan_blocked_item":
                if not blocked_plan:
                    return {"decision": "defer", "reason": "No new mechanism"}
                return {"decision": "test", "plan": {**fix, "wiring": {"step": "draft", "op": "llm", "sources": ["plan"]}}}
            if role == "PLAN_REVIEW":
                row, = payload["items"]
                self.assertEqual(row["finding"]["step"], "plan")
                return {"items": [{"id": "i1", "status": "aligned", "reason": "Addresses the given ambiguity"}]}
            if role == "R5":
                self.assertEqual(payload["repair_step"], "draft")
                self.assertEqual(payload["source_values"], {"plan": case["input"]["concept"]})
                self.assertEqual(payload["allowed_operation_ids"], ["llm"])
                return {"status": "possible" if feasible else "impossible", "reason": "Checked the draft inputs",
                        "prerequisites": {"subgoal": "Disambiguate", "runtime_fact": "Concept is available",
                                          "fact_status": "available" if feasible else "missing",
                                          "operation": "llm", "operation_status": "available"}}
            if role == "R6":
                if blocked_plan == "feasibility" or not feasible:
                    return {"route": "defer", "ids": [], "reason": "Current plan is blocked",
                            "hypothesis": "Wrong stage", "falsifier": "A feasible intervention"}
                return {"route": "change", "ids": ["i1"], "reason": "Draft controls both fields",
                        "hypothesis": fix["action"], "falsifier": fix["falsifier"],
                        "component_roles": {item["repair_plan"]["step"]: fix["action"]}, "preserve": [],
                        "expected_behavior": fix["expected_behavior"], "risk": "Changing the grammar concept"}
            if role == "R7":
                if blocked_plan == "proposal" and item["repair_plan"]["step"] == "plan":
                    return {"edits": [], "reason": "The concept selector cannot write the passage.", "check": "unique"}
                self.assertEqual(payload["intervention"]["component_roles"], {"draft": fix["action"]})
                edit = {"index": 1, "before": draft, "after": {**draft, "arg": instruction}}
                if bad_edit == "plan":
                    edit = {"index": 0, "before": plan, "after": {**plan, "arg": "other"}}
                if bad_edit == "sources":
                    edit["after"]["sources"] = ["input"]
                return {"edits": [edit], "reason": "Independently test distractors", "check": fix["expected_behavior"]}
            if role == "TASK":
                self.assertEqual(payload, {"sources": {"plan": case["input"]["concept"]}, "instruction": instruction})
                return {"output": before if ambiguous else after}
            if role == "R8":
                # A fixed language oracle for these two sentences, independent of the printed key.
                accepted = {before["passage"]: {"holding", "carrying"}, after["passage"]: {"holding"}}
                output = payload["after_output"]
                self.assertEqual(output["choices"], choices)
                unique = accepted[output["passage"]] == {output["answer"]}
                return {"items": [{"id": "i1", "status": "reflected" if unique else "deferred",
                                   "reason": "Checked natural completions against all five verbs"}], "side_effects": []}
            self.fail((role, mode))

        async def probe(candidate, value, **kwargs):
            return await execute(roles, candidate, value, **kwargs)

        await route_case(roles, spec, case, base, run, [], probe, {"checklist": [item]}, result, [])
        return base, item, result, calls

    async def test_draft_instruction_repairs_plan_finding_even_with_locked_pipeline(self):
        for blocked_plan in (False, "feasibility", "proposal"):
            with self.subTest(blocked_plan=blocked_plan):
                base, item, result, calls = await self.run_case(blocked_plan=blocked_plan)
                self.assertEqual(result["verified_ids"], ["i1"])
                self.assertEqual((item["step"], item["repair_plan"]["step"]), ("plan", "draft"))
                self.assertEqual(repair_record(result)["changes"][0]["repair_step"], "draft")
                self.assertEqual(len(result["candidate"]["steps"]), 2)
                plan, draft = result["candidate"]["steps"]
                self.assertEqual(plan, base["steps"][0])
                self.assertNotEqual(draft["arg"], base["steps"][1]["arg"])
                self.assertEqual({**draft, "arg": base["steps"][1]["arg"]}, base["steps"][1])
                self.assertEqual(calls[-3:], [("R7", "patch"), ("TASK", None), ("R8", None)])

    async def test_authorization_rejects_other_step_and_rewiring_before_probe(self):
        for edit in ("plan", "sources"):
            with self.subTest(edit=edit):
                _, _, result, calls = await self.run_case(bad_edit=edit)
                self.assertIsNone(result["candidate"])
                self.assertNotIn(("TASK", None), calls)
                self.assertIn("Only the draft instruction", result["repair_steps"][0]["reason"])

    async def test_old_positive_feasibility_cannot_authorize_different_target(self):
        _, item, result, calls = await self.run_case(feasible=False)
        self.assertEqual(item["initial_feasibility"]["status"], "possible")
        self.assertEqual(item["feasibility"]["status"], "impossible")
        self.assertIsNone(result["candidate"])
        self.assertNotIn(("R7", "patch"), calls)

    async def test_a_second_completion_vetoes_the_candidate_even_when_the_key_fits(self):
        _, _, result, calls = await self.run_case(ambiguous=True)
        self.assertIn(("R8", None), calls)
        self.assertIsNone(result["candidate"])
