"""Frozen local probes and authorizations for case-local repairs."""
import json
import unittest
from unittest.mock import AsyncMock

from rsi.cases import change_candidate, previous_patch_writer, prior_repairs, repair_record
from rsi.pipeline import execute


class InterventionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.base = {"steps": [{"id": "draft", "op": "llm", "arg": "generate item", "sources": ["input"]}]}
        self.case = {"id": "demo", "input": {"request": "mark pronoun"}, "expected": "private reference"}
        self.output = {"text": "Ann saw (d)her car", "answer": 2}
        self.edit = {"index": 1, "before": None, "after": {"id": "edit", "op": "llm",
                     "arg": "apply only required markup", "sources": ["draft", "input"]}}
        self.item = {"id": "i1", "claim": "underline missing", "step": "draft", "evidence": "(d)her",
                     "validity": {"status": "confirmed"}, "feasibility": {"status": "possible"},
                     "repair_attempted": False, "status": "deferred"}

    async def exercise(self, replacement, **route_changes):
        route = {"route": "change", "ids": ["i1"], "hypothesis": "apply markup locally",
                 "falsifier": "label moves", "risk": "referent changes", "reason": "missing underline",
                 "component_roles": {}, "new_component_role": "markup", "preserve": [
                     {"path": ["text"], "ignore_literals": ["<u>", "</u>"], "reason": "retain words and labels"},
                     {"path": ["answer"], "reason": "retain answer"}], **route_changes}
        result = {"candidate": None, "items": [self.item], "experiment": route}
        baseline = await execute(AsyncMock(return_value={"output": self.output}), self.base, self.case["input"])
        payloads = {}
        async def call(role, payload):
            payloads.setdefault(role, []).append(payload)
            if role == "R7":
                return {"edits": [self.edit], "reason": "edit markup only", "check": "pronoun is underlined"}
            if role == "R8":
                return {"items": [{"id": "i1", "status": "reflected", "reason": "underlined"}], "side_effects": []}
            return {"output": replacement}

        async def run_pipeline(plan, case_input, **kwargs):
            return await execute(call, plan, case_input, **kwargs)

        history = [{"round": 1, "rubric_version": 1, "own": {"repair_attempted": True,
                    "side_effects": ["the parent edit moved (d)"], "repair_outcome": "attempted_no_candidate"}}]
        await change_candidate(call, {"guide": "preserve content"}, self.case, self.base, baseline,
                               route, [self.item], result, run_pipeline, history)
        return result, payloads

    async def test_frozen_append_uses_verified_evidence_and_history(self):
        row, payloads = await self.exercise({"text": "Ann saw (d)<u>her</u> car", "answer": 2})
        self.assertIsNotNone(row["candidate"])
        self.assertEqual(row["probe_mode"], "frozen_parent")
        self.assertEqual(len(payloads["TASK"]), 1)
        self.assertEqual(payloads["TASK"][0]["sources"]["draft"], self.output)
        self.assertEqual(row["probe"]["usage"]["calls"], 1)
        self.assertEqual(row["intervention"]["case_evidence"][0]["trace_index"], 0)
        self.assertEqual(payloads["R7"][0]["prior_repairs"][0]["side_effects"], ["the parent edit moved (d)"])
        self.assertNotIn("expected", payloads["R7"][0])
        self.assertEqual(row["intervention"], payloads["R8"][0]["intervention"])

    async def test_failed_preservation_overrides_positive_model_verdict(self):
        row, _ = await self.exercise({"text": "Ann saw her (d)<u>car</u>", "answer": 2})
        self.assertIsNone(row["candidate"])
        self.assertFalse(row["preservation_checks"][0]["passed"])
        self.assertTrue(row["side_effects"])

    async def test_out_of_scope_change_withheld_before_execution(self):
        self.edit["before"] = self.base["steps"][0]
        self.edit["index"] = 0
        self.edit["after"] = {**self.base["steps"][0], "arg": "change base"}
        row, payloads = await self.exercise(self.output)
        self.assertIsNone(row["candidate"])
        self.assertNotIn("TASK", payloads)
        self.assertIn("Unauthorized", self.item["reason"])
        self.assertEqual(self.item["patch_failure"]["stage"], "authorization")

    async def test_conflicting_replacements_keep_order_and_evidence_for_retry(self):
        before = self.base["steps"][0]
        first = {**self.item, "id": "i2"}
        route = {"ids": ["i2", "i1"], "hypothesis": "repair the draft", "falsifier": "text changes",
                 "component_roles": {"draft": "generate item"}, "preserve": []}
        result = {"items": [self.item, first], "experiment": route, "candidate": None}
        baseline = {"trace": [], "output": self.output}

        async def call(role, payload):
            if role == "R7":
                key = payload["authorized_item"]["id"]
                return {"edits": [{"index": 0, "before": before, "after": {**before, "arg": key}}],
                        "check": "inspect the marked text", "reason": "local edit"}
            self.assertEqual(role, "R8")
            return {"items": [{"id": "i2", "status": "reflected", "reason": "mark present"},
                              {"id": "i1", "status": "deferred", "reason": "patch withheld"}],
                    "side_effects": []}

        await change_candidate(call, {}, self.case, self.base, baseline, route, [first, self.item],
                               result, AsyncMock(return_value={"output": "marked"}), [])
        self.assertIsNone(result["candidate"])
        result.update(repair_attempted=True, repair_outcome="attempted_no_candidate")
        log = repair_record(json.loads(json.dumps(result, sort_keys=True)))
        applied, withheld = log["changes"]
        self.assertEqual([applied["id"], withheld["id"]], route["ids"])
        self.assertEqual((applied["status"], withheld["status"]), ("applied", "deferred"))
        self.assertEqual(withheld["failure"], {"stage": "assembly", "type": "PatchPreconditionError",
                         "edit_offset": 0, "step_index": 0, "expected_before": before,
                         "actual_before": applied["edits"][0]["after"],
                         "previous_writer": {"item_id": "i2", "edit_offset": 0}})
        self.assertEqual(withheld["audit"]["status"], "deferred")
        self.assertEqual((log["before_output"], log["after_output"]), (self.output, "marked"))
        previous = prior_repairs([{"round": 1, "rubric_version": 1, "own": result}])
        self.assertEqual(previous[0]["changes"], log["changes"])

    def test_writer_uses_last_committed_edit_and_excludes_unrelated_steps(self):
        step = self.base["steps"][0]
        changed = {**step, "arg": "first"}
        latest = {**step, "arg": "second"}
        chain = [{"before": step, "after": changed}, {"before": changed, "after": latest}]
        failure = {"expected_before": step, "actual_before": latest, "edit_offset": 0}
        other = {**latest, "id": "other"}
        unrelated = [{"before": latest, "after": latest}, {"before": None, "after": other}]
        self.assertEqual(previous_patch_writer([("i1", chain), ("i2", unrelated)], [], failure),
                         {"item_id": "i1", "edit_offset": 1})
        for actual in (None, {**latest, "id": "shifted"}, {**latest, "arg": "unrecorded"}):
            self.assertIsNone(previous_patch_writer([("i1", chain)], [], {**failure, "actual_before": actual}))
        self.assertIsNone(previous_patch_writer([("i1", chain)], chain, {**failure, "edit_offset": 2}))
        self.assertIsNone(previous_patch_writer([("i1", chain)], [], {**failure, "expected_before": None}))

    async def test_replay_rejects_stale_parent_trace(self):
        baseline = await execute(AsyncMock(return_value={"output": self.output}), self.base, self.case["input"])
        composed = {"steps": [*self.base["steps"], self.edit["after"]]}
        call = AsyncMock()
        with self.assertRaisesRegex(ValueError, "Frozen trace"):
            await execute(call, composed, {"request": "different input"}, reuse_prefix=baseline["trace"])
        call.assert_not_awaited()

    async def test_frozen_prefix_preserves_order_after_json_checkpoint(self):
        steps = [{"id": name, "op": "select", "arg": name, "sources": ["input"]} for name in ("z", "a")]
        steps.append({"id": "joined", "op": "join", "arg": ":", "sources": ["z", "a"]})
        inputs = {"z": "Z", "a": "A"}
        baseline = await execute(None, {"steps": steps}, inputs)
        saved = json.loads(json.dumps(baseline["trace"], sort_keys=True))
        plan = {"steps": [*steps, {"id": "trim", "op": "strip", "arg": "", "sources": ["joined"]}]}
        self.assertEqual((await execute(None, plan, inputs, reuse_prefix=saved))["output"], "Z:A")
        plan["steps"][2] = {**steps[2], "sources": ["a", "z"]}
        with self.assertRaisesRegex(ValueError, "Frozen trace"):
            await execute(None, plan, inputs, reuse_prefix=saved)
