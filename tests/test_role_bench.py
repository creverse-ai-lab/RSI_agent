import unittest

from rsi.pipeline import execute
from rsi.role_bench import builtin_cases, score_case


class RoleBenchTest(unittest.IsolatedAsyncioTestCase):
    async def test_diagnosis_separates_missed_defects_false_alarms_and_wrong_locations(self):
        cases = builtin_cases("R3")
        self.assertEqual(len(cases), 4)
        for case in cases:
            payload = case["payload"]
            observed = await execute(None, payload["pipeline"], payload["case"]["input"])
            self.assertEqual(observed["output"], payload["actual"]["output"])
            self.assertEqual(await score_case("R3", case, {"items": []}), case["location"] is None)
            item = {"step": case["location"], "need": "transform", "claim": "An output field differs",
                    "evidence": f"Returned {observed['output']}", "alternative": "Possible stale source",
                    "runtime_excerpt": observed["output"]}
            self.assertEqual(await score_case("R3", case, {"items": [item]}), case["location"] is not None)
            self.assertFalse(await score_case("R3", case, {"items": [{**item, "step": "unrelated"}]}))

    async def test_repair_requires_held_out_behavior_and_cannot_call_an_llm(self):
        cases = builtin_cases("R7")
        self.assertEqual(len(cases), 2)
        for case in cases:
            payload = case["payload"]
            step, = payload["pipeline"]["steps"]
            def patch(op, arg):
                return {"edits": [{"index": 0, "before": step, "after": {**step, "op": op, "arg": arg}}],
                        "reason": "Follow the selected data source", "check": "Inspect output"}
            if case["id"] == "published-field":
                good = patch("select", "published")
                bad = patch("expr", "'blue'")
            else:
                good = patch("expr", "[{k: enabled, v: override}, {k: !enabled, v: stored}][?k].v | [0]")
                bad = patch("select", "override")
            self.assertTrue(await score_case("R7", case, good))
            self.assertFalse(await score_case("R7", case, bad))
            self.assertFalse(await score_case("R7", case, patch("llm", "return the right value")))
            self.assertFalse(await score_case("R7", case, {"edits": None}))

    async def test_audit_frozen_outputs_and_acceptance(self):
        cases = builtin_cases("R8")
        self.assertEqual(len(cases), 4)
        for case in cases:
            payload = case["payload"]
            for stage, plan in [("before_output", "baseline_pipeline"), ("after_output", "candidate_pipeline")]:
                result = await execute(None, payload[plan], payload["input"])
                self.assertEqual(result["output"], payload[stage])
            accept = {"items": [{"id": "i1", "status": "reflected", "reason": "Status updated"}], "side_effects": []}
            self.assertEqual(await score_case("R8", case, accept), case["should_pass"])
            regression = {**accept, "side_effects": ["owner was overwritten"]}
            self.assertEqual(await score_case("R8", case, regression), case["faulty_field"] == "owner")
            deferred = {"items": [{"id": "i1", "status": "deferred", "reason": "Still reports old status"}],
                        "side_effects": []}
            self.assertEqual(await score_case("R8", case, deferred), case["faulty_field"] == "status")
            self.assertFalse(await score_case("R8", case, {}))
