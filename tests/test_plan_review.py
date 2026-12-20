import unittest
from copy import deepcopy
from unittest.mock import AsyncMock

from rsi.cases import plan_confirmed_items, reviewed_route
from .stages import route_case
from rsi.model import BudgetExceeded


class PlanReviewTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.base = {"steps": [{"id": "draft", "op": "expr", "arg": "@", "sources": ["input"]}]}
        self.case = {"id": "example", "input": "123", "expected": "PRIVATE_LABEL"}
        self.run = {"output": "1", "trace": [], "grade": {"score": 0, "reason": "PRIVATE_VERDICT"}}
        self.spec = {"guide": "Preserve the supplied digits.", "metric": "exact"}
        self.items = [{"id": key, "step": "draft", "claim": "A digit disappeared", "evidence": "1",
                       "runtime_excerpt": "1", "need": "preserve_content", "status": "deferred",
                       "repair_attempted": False, "validity": {"status": "confirmed"},
                       "feasibility": {"status": status, "reason": "Runtime input checked"}}
                      for key, status in [("i1", "possible"), ("i2", "impossible")]]
        self.plans = {item["id"]: {"step": "draft", "action": "Copy the original digit string",
                                   "expected_behavior": "All digits retained", "falsifier": "Output loses a digit"}
                      for item in self.items}
        self.reviews = [{"id": i["id"], "status": "aligned", "reason": self.spec["guide"]} for i in self.items]

    async def test_all_confirmed_planned_before_hold_and_independently_reviewed(self):
        model = AsyncMock(side_effect=[{"repair_plans": self.plans}, {"items": self.reviews},
                                       {"route": "observe", "ids": ["i1"], "reason": "Need another observation",
                                        "hypothesis": "Intermittent error", "falsifier": "Same output again"}])
        result = {"items": self.items, "candidate": None}
        await route_case(model, self.spec, self.case, self.base, self.run, [], AsyncMock(return_value=self.run),
                         {"checklist": self.items}, result, [self.items[0]])
        self.assertEqual([c.args[0] for c in model.await_args_list], ["R6", "PLAN_REVIEW", "R6"])
        self.assertIsNone(result["candidate"])
        self.assertEqual([i["repair_plan"] for i in self.items], list(self.plans.values()))
        self.assertTrue(all(i["plan_review"]["status"] == "aligned" for i in self.items))
        review = model.await_args_list[1].args[1]
        self.assertEqual(set(review), {"guide", "items"})
        self.assertNotIn("impossible", str(review))
        self.assertNotIn("PRIVATE_LABEL", str(model.await_args_list[0].args[1]))
        self.assertNotIn("PRIVATE_VERDICT", str(review))

    async def test_out_of_scope_plan_cannot_reach_r7_even_when_router_selects_it(self):
        self.reviews[0]["status"] = "out_of_scope"
        decision = {"route": "change", "ids": ["i1"], "hypothesis": "Try a repair", "falsifier": "Still fails",
                    "reason": "Confirmed and possible", "component_roles": {"draft": "Edit it"}, "preserve": []}
        call = AsyncMock(side_effect=[{"repair_plans": self.plans}, {"items": self.reviews}, decision,
                                      {"decision": "defer", "reason": "No runtime source for the other item"}])
        result = {"items": self.items, "candidate": None}
        await route_case(call, self.spec, self.case, self.base, self.run, [], AsyncMock(),
                         {"checklist": self.items}, result, self.items[:1])
        self.assertEqual(call.await_count, 4)
        self.assertEqual(call.await_args_list[-1].args[1]["id"], "i2")
        self.assertIsNone(result["candidate"])
        self.assertEqual(result["route"], "defer")
        self.assertFalse(self.items[0]["repair_attempted"])

    async def test_budget_or_invalid_review_cannot_authorize_any_plan(self):
        for last in (BudgetExceeded("exhausted"), {"items": [self.reviews[0], self.reviews[0]]}):
            items = deepcopy(self.items)
            await plan_confirmed_items(AsyncMock(side_effect=[{"repair_plans": self.plans}, last]),
                                       self.spec, self.case, self.base, self.run, items)
            for row in items:
                self.assertIn("repair_plan", row)
                self.assertEqual(row["plan_review"]["status"], "unavailable")

    async def test_partial_plans_and_duplicate_cycles_are_explicit(self):
        for plans in ({"i1": self.plans["i1"]},
                      {key: {**p, "duplicate_of": "i1" if key == "i2" else "i2"} for key, p in self.plans.items()}):
            items = deepcopy(self.items)
            call = AsyncMock(side_effect=[{"repair_plans": plans}, {"items": self.reviews[:1]}])
            call.remaining = 1  # Preserve the final call for a review of valid drafts.
            await plan_confirmed_items(call, self.spec, self.case, self.base, self.run, items)
            self.assertTrue(items[1]["plan_review"]["reason"])
            self.assertEqual(items[1]["plan_review"]["status"], "unavailable")
            self.assertEqual(call.await_count, 2 if len(plans) == 1 else 1)

    async def test_retries_only_missing_plans_and_reviews_both(self):
        call = AsyncMock(side_effect=[{"repair_plans": {"i1": self.plans["i1"]}},
                                      {"repair_plans": {"i2": self.plans["i2"]}}, {"items": self.reviews}])
        call.remaining = 3
        await plan_confirmed_items(call, self.spec, self.case, self.base, self.run, self.items)
        self.assertEqual([x["id"] for x in call.await_args_list[1].args[1]["checklist"]], ["i2"])
        self.assertEqual([i["plan_review"]["status"] for i in self.items], ["aligned", "aligned"])

    def test_router_cannot_expand_reviewed_surface_or_substitute_an_unreviewed_tool(self):
        item = {**self.items[0], "repair_plan": self.plans["i1"], "plan_review": self.reviews[0]}
        route = reviewed_route(item, {"component_roles": {"draft": "rewrite", "other": "rewrite"},
                                      "new_component_role": "add", "existing_tools": {"i1": {"op": "strip"}}})
        self.assertEqual(route["component_roles"], {"draft": self.plans["i1"]["action"]})
        self.assertNotIn("existing_tools", route)
        self.assertNotIn("new_component_role", route)
        tool = {"op": "strip", "arg": "", "sources": ["draft"], "id": "finish", "reason": "trim", "check": "clean"}
        item["repair_plan"] = {**item["repair_plan"], "existing_tool": tool, "new_component_role": "trim"}
        self.assertEqual(reviewed_route(item)["existing_tools"], {"i1": tool})
