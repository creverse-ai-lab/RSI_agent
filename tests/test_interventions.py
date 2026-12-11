"""Frozen local probes and authorizations for case-local repairs."""
import json
import unittest
from unittest.mock import AsyncMock

from rsi.cases import change_candidate, previous_patch_writer, prior_repairs, repair_record, review_repair, verified_prefix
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
        self.assertEqual(payloads["R8"][0]["step_context"]["frozen_upstream_steps"], ["draft"])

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
                               result, AsyncMock(return_value={"output": "marked", "trace": []}), [])
        self.assertEqual(result["candidate"]["steps"][0]["arg"], "i2")
        self.assertEqual(result["verified_ids"], ["i2"])
        self.assertEqual([step["outcome"] for step in result["repair_steps"]], ["verified", "rejected"])
        result.update(repair_attempted=True, repair_outcome="candidate")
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

    async def test_downstream_edit_reuses_original_item_and_solver_result_only_in_local_probe(self):
        plan = {"steps": [
            {"id": "draft", "op": "llm", "sources": ["input"], "arg": "Write a question"},
            {"id": "solve", "op": "llm", "sources": ["draft"], "arg": "Solve the public question"},
            {"id": "item", "op": "select", "sources": ["solve"], "arg": "key"},
        ]}
        model = AsyncMock(side_effect=[{"output": "robot"}, {"output": {"key": "A", "valid": False}},
                                       {"output": "feeder"}, {"output": {"key": "B", "valid": True}}])
        baseline = await execute(model, plan, self.case["input"])
        candidate = {"steps": [*plan["steps"][:2], {**plan["steps"][2], "arg": "valid"}]}
        prefix = verified_prefix(plan, candidate, baseline)
        probe = await execute(model, candidate, self.case["input"], reuse_prefix=prefix)
        self.assertEqual([r["id"] for r in probe["trace"] if r.get("reused")], ["draft", "solve"])
        self.assertEqual(probe["trace"][-1]["inputs"], baseline["trace"][-1]["inputs"])
        self.assertIs(probe["output"], False)
        self.assertEqual(model.await_count, 2)
        fresh = await execute(model, candidate, self.case["input"])
        self.assertIs(fresh["output"], True)
        self.assertEqual(fresh["trace"][0]["output"], "feeder")
        with self.assertRaisesRegex(ValueError, "upstream trace"):
            verified_prefix(plan, candidate, {**baseline, "trace": baseline["trace"][:1]})

    async def test_removing_last_step_can_reuse_the_whole_remaining_pipeline(self):
        parent = {"steps": [*self.base["steps"], self.edit["after"]]}
        model = AsyncMock(side_effect=[{"output": self.output}, {"output": "marked"}])
        baseline = await execute(model, parent, self.case["input"])
        probe = await execute(model, self.base, self.case["input"], reuse_prefix=verified_prefix(parent, self.base, baseline))
        self.assertEqual(probe["output"], self.output)
        self.assertEqual(probe["usage"]["calls"], 0)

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

    async def test_unchanged_output_cannot_verify_a_new_formatting_patch(self):
        self.item["need"] = "format"
        row, payloads = await self.exercise(self.output)
        self.assertTrue(payloads["R8"])
        self.assertIsNone(row["candidate"])
        self.assertEqual(row["repair_steps"][0]["outcome"], "rejected")
        self.assertIn("identical output", row["reason"])

    async def test_unchanged_output_already_covered_by_audited_parent(self):
        first = {**self.item, "id": "i1", "need": "format"}
        second = {**first, "id": "i2"}
        route = {"ids": ["i1", "i2"], "hypothesis": "format", "falsifier": "unmarked",
                 "component_roles": {"draft": "format"}, "preserve": []}
        result = {"items": [first, second], "experiment": route, "candidate": None}
        async def call(role, payload):
            if role == "R7":
                step = payload["pipeline"]["steps"][0]
                return {"edits": [{"index": 0, "before": step, "after": {**step, "arg": payload["authorized_item"]["id"]}}],
                        "check": "check marks", "reason": "apply marking"}
            self.assertEqual(role, "R8")
            return {"items": [{"id": key, "status": "reflected", "reason": "Both marks are visible."}
                              for key in ("i1", "i2")], "side_effects": []}
        await change_candidate(call, {}, self.case, self.base, {"trace": [], "output": "missing marks"},
                               route, [first, second], result, AsyncMock(return_value={"output": "both marks", "trace": []}), [])
        self.assertEqual(result["verified_ids"], ["i1"])
        self.assertEqual(result["covered_ids"], ["i2"])
        self.assertEqual(result["candidate"]["steps"][0]["arg"], "i1")
        self.assertEqual(result["repair_steps"][1]["outcome"], "covered")
        self.assertEqual(result["repair_steps"][1]["covered_by"], "i1")

    async def test_later_protections_freeze_values_from_the_verified_parent(self):
        items = [{**self.item, "id": key} for key in ("i1", "i2", "i3")]
        plan = {"ids": ["i1", "i2", "i3"], "hypothesis": "repair each field", "falsifier": "fields regress",
                "component_roles": {"draft": "produce fields"}, "preserve": []}
        routes = {key: {**plan, "ids": [key]} for key in plan["ids"]}
        routes["i1"]["preserve"] = [{"path": ["record"], "reason": "preserve the record id"}]
        routes["i2"]["preserve"] = [{"path": ["fixed"], "reason": "retain the corrected value"},
                                    {"path": ["added"], "reason": "preserve the newly created field"}]
        original = {"record": "R", "fixed": "wrong"}
        fixed = {"record": "R", "fixed": "right", "added": None}
        improved = {**fixed, "second": True}
        outputs = {"i1": fixed, "i2": improved, "i3": {**improved, "record": "changed", "fixed": "wrong"}}
        result = {"items": items, "experiment": plan, "candidate": None}

        async def call(role, payload):
            if role == "R7":
                before = payload["pipeline"]["steps"][0]
                key = payload["authorized_item"]["id"]
                return {"edits": [{"index": 0, "before": before, "after": {**before, "arg": key}}],
                        "check": "inspect fields", "reason": "update one field"}
            self.assertEqual(role, "R8")
            return {"items": [{"id": i["id"], "status": "reflected", "reason": "checked fields"}
                              for i in items], "side_effects": []}

        async def execute_case(pipeline, _):
            return {"output": outputs[pipeline["steps"][0]["arg"]], "trace": []}

        await change_candidate(call, {}, self.case, self.base, {"output": original, "trace": []}, plan, items,
                               result, execute_case, [], item_routes=routes)
        self.assertEqual(result["verified_ids"], ["i1", "i2"])
        self.assertEqual([s["outcome"] for s in result["repair_steps"]], ["verified", "verified", "rejected"])
        rules = result["intervention"]["preserve"]
        self.assertEqual([r["frozen_value"] for r in rules], ["R", "right", None])
        self.assertNotIn("frozen_value", routes["i2"]["preserve"][0])
        failed = result["repair_steps"][2]["audit"]["preservation_checks"]
        self.assertEqual([r["path"] for r in failed if not r["passed"]], [["record"], ["fixed"]])

        # The composition gate is called with the original case and a deserialized contract.
        saved = json.loads(json.dumps(result))
        for probe, expected in [(improved, True), (original, False), ({**improved, "added": False}, False)]:
            audit = await review_repair(call, {}, self.case, self.base, result["candidate"], original, probe, saved)
            self.assertEqual(audit["passed"], expected)

    async def test_shipment_field_unlocks_only_for_its_reviewed_owner_on_adoption(self):
        original = {"quantity": 2, "state": "raw", "lot": "A"}
        quantity_fixed = {**original, "quantity": 1}
        both_fixed = {**quantity_fixed, "state": "packed"}
        for paths, reject_owner, owner_verified in [
                ([["state"]], False, True), ([["state"]], True, False), ([["lot"]], False, False)]:
            with self.subTest(paths=paths, reject_owner=reject_owner):
                items = [{**self.item, "id": key, "plan_review": {"status": "aligned"},
                          "repair_plan": {"output_paths": paths if key == "i2" else [["quantity"]]}}
                         for key in ("i1", "i2", "i3")]
                rules = [{"path": ["state"], "until_item": "i2", "reason": "Hold while correcting quantity"},
                         {"path": ["lot"], "reason": "The lot must always be preserved"}]
                shared = {"route": "change", "ids": ["i1", "i2"], "hypothesis": "Correct shipment",
                          "falsifier": "Wrong quantity or state", "component_roles": {"draft": "Format shipment"},
                          "preserve": rules}
                routes = {"i1": shared, "i2": shared, "i3": {**shared, "preserve": []}}
                result = {"items": items, "experiment": shared, "candidate": None}
                calls = []

                async def call(role, payload):
                    calls.append((role, payload))
                    if role == "R7":
                        before = payload["pipeline"]["steps"][0]
                        key = payload["authorized_item"]["id"]
                        return {"edits": [{"index": 0, "before": before, "after": {**before, "arg": key}}],
                                "check": "Check shipment fields", "reason": "Apply delta to verified parent"}
                    self.assertEqual(role, "R8")
                    return {"items": [{"id": i["id"], "status": "reflected", "reason": "Checked every field"}
                                      for i in items], "side_effects": []}

                async def verify_step(item, trial):
                    if reject_owner and item["id"] == "i2":
                        trial.update(candidate=None, reason="Independent diagnostic rejected the owner")

                async def run(pipeline, _):
                    # The third item tries to modify a lasting invariant, and on rollback also the locked state.
                    key = pipeline["steps"][0]["arg"]
                    output = {"i1": quantity_fixed, "i2": both_fixed, "i3": {**both_fixed, "lot": "X"}}[key]
                    return {"output": output, "trace": []}

                await change_candidate(call, {}, self.case, self.base, {"output": original, "trace": []}, shared,
                                       items, result, run, [], item_routes=routes, verify_step=verify_step)
                expected = ["i1", "i2"] if owner_verified else ["i1"]
                self.assertEqual(result["verified_ids"], expected)
                self.assertEqual(result["probe"]["output"], both_fixed if owner_verified else quantity_fixed)
                self.assertEqual(rules[0]["until_item"], "i2")
                checks = result["repair_steps"][2]["audit"]["preservation_checks"]
                failed = {tuple(c["path"]) for c in checks if not c["passed"]}
                self.assertEqual(failed, {("lot",)} if owner_verified else {("lot",), ("state",)})
                # Composition replays only the committed, independently verified contract.
                saved = json.loads(json.dumps(result))
                replay = await review_repair(call, {}, self.case, self.base, result["candidate"], original, both_fixed, saved)
                self.assertEqual(replay["passed"], owner_verified)
                if paths == [["state"]]:
                    second_payload = next(q for r, q in calls if r == "R7" and q["authorized_item"]["id"] == "i2")
                    self.assertTrue(all(rule["path"] != ["state"] for rule in second_payload["intervention"]["preserve"]))

    async def test_legacy_preservation_rules_compare_with_original_output(self):
        row, _ = await self.exercise({"text": "Ann saw (d)<u>her</u> car", "answer": 2})
        for rule in row["intervention"]["preserve"]:
            del rule["frozen_value"]
        judge = AsyncMock(return_value={"items": [{"id": "i1", "status": "reflected", "reason": "underlined"}],
                                        "side_effects": []})
        audit = await review_repair(judge, {}, self.case, self.base, row["candidate"], self.output,
                                    {**self.output, "answer": 3}, row)
        self.assertFalse(audit["passed"])
