import unittest
from copy import deepcopy

from rsi.cases import change_candidate, reviewed_route
from .stages import route_case
from rsi.pipeline import execute


class StructuralReplanTests(unittest.IsolatedAsyncioTestCase):
    async def run_repair(self, *, wrong_patch=False, source="copy", possible=True,
                         allow=True, accept=True, originally_blocked=False, rewire=False, extra_audit_id=False,
                         lose=None):
        raw = {"text": "  red blue ", "legacy": " stale "}
        case = {"id": "repair", "input": raw, "expected": "PRIVATE_LABEL"}
        plan = {"steps": [{"id": "copy", "sources": ["input"], "op": "select", "arg": "text"}]}
        if rewire:
            plan["steps"] += [{"id": "legacy", "sources": ["input"], "op": "select", "arg": "legacy"},
                              {"id": "finish", "sources": ["legacy"], "op": "strip", "arg": ""}]
        step = plan["steps"][-1]["id"]
        new = {"id": "finish", "sources": [source], "op": "strip", "arg": ""}
        baseline = await execute(None, plan, raw)
        original_plan = {"step": step, "action": "Clean the selected text at its current step.",
                         "expected_behavior": "Return the stripped text", "falsifier": "Whitespace remains"}
        item = {"id": "i1", "step": step, "claim": "Incorrect rendered text", "reason": "pending",
                "status": "deferred", "validity": {"status": "confirmed"},
                "feasibility": {"status": "impossible" if originally_blocked else "possible", "reason": "no input"},
                "repair_plan": original_plan, "plan_review": {"status": "aligned", "reason": "within guide"},
                "repair_attempted": False}
        spec = {"guide": "Return text stripped of outer whitespace.", "metric": "exact"}
        calls, probes = [], []
        async def call(role, payload):
            mode = payload.get("mode")
            calls.append((role, mode))
            replanned = "wiring" in (payload["items"][0]["plan"] if role == "PLAN_REVIEW" else payload)
            if lose in ((role, mode), (role, None)) and (replanned or role == "R6"):
                raise RuntimeError("connection reset")
            if role == "R6" and mode == "plan_confirmed_items":
                return {"repair_plans": {"i1":original_plan}}
            if role == "R6" and mode != "replan_blocked_item":
                return {"route":"defer","ids":[], "hypothesis":"missing source","falsifier":"source found",
                        "reason":"Current plan cannot run"}
            if role == "R6":
                self.assertNotIn("PRIVATE_LABEL", str(payload))
                candidate = {**original_plan, "action": "Clean the live upstream text",
                             "wiring": {"step":"finish","sources":[source],"op":"strip"}}
                if not rewire:
                    candidate["new_component_role"] = "Strip the live selection"
                return {"decision":"test","plan":candidate}
            if role == "PLAN_REVIEW":
                return {"items":[{"id":"i1","status":"aligned" if allow or not replanned else "out_of_scope",
                                  "reason":"scope"}]}
            if role == "R5":
                self.assertEqual(payload["source_values"], {"copy":raw["text"]})
                self.assertNotIn("PRIVATE_LABEL", str(payload))
                return {"status":"possible" if possible else "impossible", "reason":"checked accessible value",
                        "prerequisites":{"subgoal":"trim", "runtime_fact":"copy is text",
                        "fact_status":"available" if possible else "missing", "operation":"strip",
                        "operation_status":"available"}}
            if role == "R7":
                if "wiring" not in payload["experiment"]["reviewed_plan"]:
                    return {"edits":[], "reason":"Current consumer cannot read its own output", "check":"upstream text"}
                previous = plan["steps"][-1] if rewire else None
                return {"edits":[{"index":len(plan["steps"])-int(rewire),"before":previous,
                                  "after":{**new, "sources":["input"]} if wrong_patch else new}],
                        "reason":"Use the reviewed source","check":"trimmed output"}
            if role == "R8":
                self.assertEqual(payload["spec"]["guide"], spec["guide"])
                self.assertEqual(payload["required_item_ids"], ["i1"])
                if extra_audit_id and "response_format_error" not in payload:
                    return {"items": [{"id": key, "status": "reflected", "reason": "checked"}
                                      for key in ("i1", "outside")], "side_effects": []}
                return {"items":[{"id":"i1","status":"reflected" if accept else "deferred",
                                  "reason":"Checked candidate output"}], "side_effects":[]}
            raise AssertionError(role)
        async def probe(p, data, **kw):
            probes.append(deepcopy(p))
            return await execute(None,p,data,**kw)
        route=reviewed_route(item)
        result={"items":[item],"candidate":None,"case_id":case["id"],"reason":"pending","experiment":route}
        if originally_blocked:
            await route_case(call,spec,case,plan,baseline,[],probe,{"checklist":[item]},result,[])
        else:
            await change_candidate(call,spec,case,plan,baseline,route,[item],result,probe,[])
        return item,result,calls,probes

    async def test_same_refusal_reaches_independent_review_live_source_probe_and_audit(self):
        item,result,calls,probes=await self.run_repair()
        self.assertEqual([r for r,_ in calls],["R7","R6","PLAN_REVIEW","R5","R7","R8"])
        self.assertEqual(item["replanning"]["original_plan"]["step"],"copy")
        self.assertEqual(result["verified_ids"],["i1"])
        self.assertEqual(result["probe"]["output"],"red blue")
        self.assertEqual(result["probe_mode"],"frozen_parent")
        self.assertEqual(result["candidate"],probes[0])

    async def test_initially_impossible_rewires_an_existing_consumer(self):
        item,result,calls,_=await self.run_repair(originally_blocked=True,rewire=True)
        self.assertEqual(item["replanning"]["blocker"]["stage"],"feasibility")
        self.assertEqual(result["candidate"]["steps"][-1]["sources"],["copy"])
        self.assertEqual(result["probe_mode"],"frozen_prefix")
        self.assertEqual(calls[-1][0],"R8")

    async def test_malformed_audit_rechecks_frozen_probe_and_honors_valid_veto(self):
        _, result, calls, probes = await self.run_repair(extra_audit_id=True, accept=False)
        self.assertEqual([role for role, _ in calls][-2:], ["R8", "R8"])
        self.assertEqual(len(probes), 1)
        self.assertFalse(result["verified_ids"])
        self.assertEqual(result["items"][0]["audit"]["status"], "deferred")

    async def test_static_scope_feasibility_and_real_audit_veto(self):
        for kw, expected_last, count in [({"source":"finish"},"R6",0),({"allow":False},"PLAN_REVIEW",0),
                ({"possible":False},"R5",0),({"wrong_patch":True},"R7",0),({"accept":False},"R8",1)]:
            with self.subTest(kw=kw):
                _,result,calls,probes=await self.run_repair(**kw)
                self.assertEqual(len(probes),count)
                self.assertIsNone(result["candidate"])
                self.assertEqual(calls[-1][0],expected_last)
                self.assertEqual(calls.count(("R6","replan_blocked_item")),1)

    async def test_a_lost_replanning_request_leaves_the_case_incomplete(self):
        for lose in (("R6", "replan_blocked_item"), ("PLAN_REVIEW", None), ("R5", "trial_feasibility")):
            for blocked in (False, True):
                with self.subTest(lose=lose, originally_blocked=blocked):
                    item, result, _, probes = await self.run_repair(lose=lose, originally_blocked=blocked, rewire=blocked)
                    self.assertEqual((item["replanning"]["status"], item["replanning"]["incomplete"]), ("withheld", True))
                    self.assertIsNone(result["candidate"])
                    self.assertTrue(result["incomplete"])
                    self.assertFalse(probes)

    async def test_a_received_replanning_refusal_is_settled(self):
        for kw in ({"source": "finish"}, {"allow": False}, {"possible": False}):
            for blocked in (False, True):
                with self.subTest(kw=kw, originally_blocked=blocked):
                    item, result, _, _ = await self.run_repair(originally_blocked=blocked, rewire=blocked, **kw)
                    self.assertEqual(item["replanning"]["status"], "withheld")
                    self.assertNotIn("incomplete", item["replanning"])
                    self.assertFalse(result.get("incomplete"))

    async def test_too_few_requests_for_a_replan_leave_the_case_incomplete(self):
        from rsi.replanning import alternative_route

        class Short:
            remaining = 4

            async def __call__(self, role, payload):
                raise AssertionError(role)
        item = {"id": "i1", "step": "copy", "validity": {"status": "confirmed"}, "feasibility": {"status": "impossible"},
                "plan_review": {"status": "aligned"}, "repair_plan": {"step": "copy"}}
        self.assertIsNone(await alternative_route(Short(), {}, {}, {}, {}, item, {}, {}, [], {"stage": "feasibility"}))
        self.assertEqual((item["replanning"]["status"], item["replanning"]["incomplete"]), ("withheld", True))
        self.assertIn("Too few requests", item["replanning"]["reason"])
