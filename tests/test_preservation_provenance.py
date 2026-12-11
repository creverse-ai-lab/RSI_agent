import json
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock

from rsi.cases import audit_contract, change_candidate, intervention_contract, read_item_plan, review_repair, reviewed_route
from rsi.pipeline import execute
from rsi.preservation import reviewed_preservation


class PreservationProvenanceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pipeline = {"steps": [{"id": "emit", "op": "expr", "arg": "@", "sources": ["input"]}]}
        self.item = {"id": "i1", "step": "emit", "status": "applied"}
        self.before = {"position": "front", "entry": {"id": "keep"}, "verified": True, "legacy": 1}
        self.route = {"ids": ["i1"], "hypothesis": "Try a different placement", "falsifier": "Mismatch",
                      "component_roles": {"emit": "place output"}, "preserve": [
                          {"path": ["position"], "reason": "hold during experiment", "source": "experiment",
                           "source_evidence": "compare formatting with the placement fixed"},
                          {"path": ["entry", "id"], "reason": "retain ID", "source": "user_guide",
                           "source_evidence": "Preserve the original id."},
                          {"path": ["verified"], "reason": "retain repaired flag", "source": "verified_repair",
                           "source_evidence": "i0 restored the flag"},
                          {"path": ["legacy"], "reason": "earlier requirement with no source"}]}
        self.run = {"output": self.before, "trace": []}
        self.review = {"id": "i1", "status": "aligned", "reason": "Placement is chosen by the old trial",
                       "released_paths": [["position"]]}

    def contract(self, route=None):
        return intervention_contract(self.route if route is None else route, [self.item], self.pipeline, "case", self.run)

    async def test_scoped_paths_use_the_named_runtime_output(self):
        prior = [{"id": "plan", "output": {"style": "factual"}},
                 {"id": "draft", "output": {"rows": [{"usage": "present"}]}},
                 {"id": "solve", "output": {"matrix": [[True, False]]}},
                 {"id": "item", "output": {"matrix": [[False, True]]}}]
        pipeline = {"steps": [{"id": row["id"]} for row in prior]}
        rules = [{"step": "plan", "path": ["style"], "reason": "preserve style"},
                 {"step": "draft", "path": ["rows", 0, "usage"], "reason": "retain intended usage"},
                 {"step": "solve", "path": ["matrix"], "reason": "preserve independent review"},
                 {"path": ["matrix"], "reason": "retain final matrix"}]
        route = {**self.route, "preserve": rules, "component_roles": {"solve": "review"}}
        contract = intervention_contract(route, [self.item], pipeline, "case",
                                         {"output": prior[-1]["output"], "trace": prior})
        self.assertEqual([r["frozen_value"] for r in contract["preserve"]],
                         ["factual", "present", [[True, False]], [[False, True]]])
        audit_case = {"intervention": contract, "items": [self.item], "experiment": route}
        judge = AsyncMock(return_value={"items": [{"id": "i1", "status": "reflected", "reason": "OK"}],
                                        "side_effects": []})
        for trace, expected in ((prior, [True, True, True, True]),
                                (prior[:2] + prior[3:], [True, True, False, True]),
                                ([*prior[:2], {"id": "solve", "output": {"matrix": [[True, True]]}}, prior[-1]],
                                 [True, True, False, True])):
            report = await review_repair(judge, {}, {"input": {}}, pipeline, pipeline, prior[-1]["output"],
                                         prior[-1]["output"], audit_case, before_trace=prior, after_trace=trace)
            self.assertEqual([c["passed"] for c in report["preservation_checks"]], expected)
            self.assertEqual(report["preservation_checks"][2]["step"], "solve")
            self.assertEqual(report["passed"], all(expected))

    def test_scoped_releases_match_step_and_path(self):
        release = {"step": "plan", "path": ["position"]}
        own = {**self.route["preserve"][0], **release, "owner_item": "i1", "frozen_value": "front"}
        review = {**self.review, "released_paths": [release]}
        other = {**own, "step": "solve", "owner_item": "i2"}
        legacy = {k: v for k, v in other.items() if k != "step"}
        self.assertEqual(reviewed_preservation([own, other, legacy], [release], review, "i1"), [other, legacy])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            reviewed_preservation([own], [release], review, "i1", [{**own, "path": []}])
        with self.assertRaisesRegex(ValueError, "Independent"):
            reviewed_preservation([own], [release], self.review, "i1")
        temporary = {**own, "until_item": "i2"}
        contracts = {"i1": {"preserve": [temporary]}}
        self.assertEqual(audit_contract(contracts, ["i2"], reviewed_paths={"i2": [release]})["preserve"], [])
        for ref in (["position"], {"step": "solve", "path": ["position"]}):
            result = audit_contract(contracts, ["i2"], reviewed_paths={"i2": [ref]})
            self.assertEqual(result["preserve"], [temporary])

    def test_reviewed_item_freezes_survive_fallback_and_bind_narrower_router(self):
        experiment = deepcopy(self.route["preserve"][0])
        raw = {"step": "emit", "action": "place", "expected_behavior": "placed", "falsifier": "absent",
               "preserve": [experiment]}
        plan = read_item_plan(raw, "i1", self.item, {"emit"}, self.pipeline, {"i1"})
        self.assertIsNot(raw["preserve"][0], plan["preserve"][0])
        item = {**self.item, "repair_plan": plan, "plan_review": {"reason": "in scope"}}
        fallback = reviewed_route(item)
        self.assertEqual(fallback["preserve"], [experiment])
        user_rule = {**experiment, "source": "user_guide", "source_evidence": "Keep placement fixed"}
        narrow = reviewed_route(item, {**self.route, "preserve": [experiment, user_rule]})
        self.assertEqual(narrow["preserve"], [experiment, user_rule])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            reviewed_preservation(self.contract(narrow)["preserve"], [["position"]], self.review, "i1")
        for invalid in ({"owner_item": "other"}, {"frozen_value": "forged"}, {"path": [False]}, {"source_evidence": ""}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                read_item_plan({**raw, "preserve": [{**experiment, **invalid}]}, "i1", self.item,
                               {"emit"}, self.pipeline, {"i1"})

    async def test_independently_reviewed_trial_changes_self_imposed_freeze_only(self):
        contract = self.contract()
        self.assertEqual([rule["source"] for rule in contract["preserve"]],
                         ["experiment", "user_guide", "verified_repair", "unspecified"])
        saved = deepcopy(contract["preserve"])
        remaining = reviewed_preservation(saved, [["position"]], self.review, "i1")
        self.assertEqual(saved, contract["preserve"])
        self.assertEqual([rule["path"] for rule in remaining], [["entry", "id"], ["verified"], ["legacy"]])
        contract["preserve"] = remaining
        case_result = {"intervention": json.loads(json.dumps(contract)), "experiment": self.route, "items": [self.item]}
        judge = AsyncMock(return_value={"items": [{"id": "i1", "status": "reflected", "reason": "moved"}],
                                        "side_effects": []})
        for after, should_pass in [({**self.before, "position": "back"}, True),
                                   ({**self.before, "position": "back", "entry": {"id": "new"}}, False)]:
            report = await review_repair(judge, {"guide": "Preserve the original id."}, {"input": self.before},
                                         self.pipeline, self.pipeline, self.before, after, case_result)
            self.assertEqual(report["passed"], should_pass)
            self.assertEqual(report["preservation_checks"][0]["source"], "user_guide")

    def test_requires_matching_review_and_only_active_experiment_can_be_relaxed(self):
        rules = self.contract()["preserve"]
        for paths, review, owner in [([["position"]], {**self.review, "status": "unclear"}, "i1"),
                                     ([["position"]], {**self.review, "released_paths": []}, "i1"),
                                     ([["position"]], {**self.review, "id": "i2"}, "i2"),
                                     ([["position"]], {**self.review, "reason": ""}, "i1")]:
            with self.subTest(paths=paths, review=review, owner=owner), self.assertRaises(ValueError):
                reviewed_preservation(rules, paths, review, owner)
        for path in (["legacy"], ["verified"], ["entry", "id"], ["invalid"], [], ["position", 0]):
            with self.subTest(path=path), self.assertRaises(ValueError):
                reviewed_preservation(rules, [path], {**self.review, "released_paths": [path]}, "i1")

    def test_previously_verified_rules_cannot_be_discarded_through_parent_or_child(self):
        rules = self.contract()["preserve"]
        for prior_path in ([], ["position"], ["position", "name"]):
            with self.subTest(prior_path=prior_path), self.assertRaisesRegex(ValueError, "overlaps"):
                reviewed_preservation(rules, [["position"]], self.review, "i1",
                                      prior_rules=[{"path": prior_path, "reason": "prior verification"}])
        legacy = [{"path": ["position"], "reason": "legacy", "frozen_value": "front"}]
        with self.assertRaises(ValueError):
            reviewed_preservation(legacy, [["position"]], self.review, "i1")
        self.assertEqual(reviewed_preservation(legacy, [], {}, "i1"), legacy)

    def test_model_cannot_assign_ownership_or_unlock_guide_with_until_item(self):
        bogus = {**self.route["preserve"][0], "owner_item": "i2"}
        with self.assertRaises(ValueError):
            self.contract({**self.route, "preserve": [bogus]})
        rule = {**self.route["preserve"][1], "until_item": "i1"}
        contract = intervention_contract({**self.route, "preserve": [rule]}, [self.item], self.pipeline,
                                         "case", self.run, release_paths={"i1": [["entry", "id"]]})
        self.assertEqual(contract["preserve"][0]["owner_item"], "i1")
        self.assertNotIn("until_item", contract["preserve"][0])

    async def test_failed_probe_releases_only_experimental_path_on_next_probe(self):
        guide = "Mark the entry verified, place it last, and preserve its original id."
        case = {"id": "case", "input": {**self.before, "verified": False}}
        baseline = await execute(None, self.pipeline, case["input"])
        original = self.pipeline["steps"][0]
        verify = {**original, "arg": "merge(@, {verified: `true`})"}
        place = {**original, "arg": "merge(@, {verified: `true`, position: 'back'})"}
        items = []
        for key, action, target in [("i0", "Mark verified", "verified"), ("i1", "Place last", "position")]:
            plan = {"step": "emit", "action": action, "expected_behavior": action, "falsifier": "unchanged",
                    "output_paths": [[target]], "preserve": [] if key == "i0" else self.route["preserve"]}
            items.append({"id": key, "step": "emit", "claim": action, "repair_plan": plan,
                          "validity": {"status": "confirmed"}, "feasibility": {"status": "possible"},
                          "status": "deferred", "plan_review": {"status": "aligned", "reason": "guide"}})
        routes = {item["id"]: reviewed_route(item) for item in items}
        replacement = {**items[1]["repair_plan"], "preserve": [], "release_paths": [["position"]],
                       "wiring": {"step": "emit", "sources": ["input"], "op": "expr"}}
        def patch(before, after):
            return {"edits": [{"index": 0, "before": before, "after": after}],
                    "reason": "Apply the finding", "check": "Compare observed fields"}

        def audit(second):
            return {"items": [{"id": "i0", "status": "reflected", "reason": "verified"},
                              {"id": "i1", "status": second, "reason": "checked position"}], "side_effects": []}

        call = AsyncMock(side_effect=[
            patch(original, verify), audit("deferred"), patch(verify, place), audit("reflected"),
            {"decision": "test", "plan": replacement}, {"items": [self.review]},
            {"status": "possible", "reason": "Input contains the entry", "prerequisites": {
                "subgoal": "set placement", "runtime_fact": "entry", "fact_status": "available",
                "operation": "expr", "operation_status": "available"}},
            patch(verify, place), audit("reflected")])
        result = {"items": items, "experiment": routes["i1"], "candidate": None}

        async def probe(pipeline, value, **kwargs):
            return await execute(None, pipeline, value, **kwargs)

        await change_candidate(call, {"guide": guide}, case, self.pipeline, baseline, routes["i1"], items,
                               result, probe, [], item_routes=routes)
        self.assertEqual([c.args[0] for c in call.await_args_list],
                         ["R7", "R8", "R7", "R8", "R6", "PLAN_REVIEW", "R5", "R7", "R8"])
        self.assertEqual(result["verified_ids"], ["i0", "i1"])
        prior, failed, retried = result["repair_steps"]
        self.assertEqual([row["outcome"] for row in (prior, failed, retried)], ["verified", "rejected", "verified"])
        self.assertEqual([r["path"] for r in failed["audit"]["preservation_checks"] if not r["passed"]], [["position"]])
        self.assertEqual(failed["after_output"], retried["after_output"])
        self.assertEqual(result["probe"]["output"], {**self.before, "position": "back"})
        replan = call.await_args_list[4].args[1]
        self.assertEqual(replan["blocker"]["stage"], "preservation")
        self.assertIn(["verified"], [rule["path"] for rule in replan["prior_preserve"]])
        final_audit = call.await_args_list[-1].args[1]
        self.assertEqual(final_audit["spec"]["guide"], guide)
        self.assertEqual(final_audit["step_context"]["prior_verified_ids"], ["i0"])
        self.assertEqual([r["path"] for r in final_audit["preservation_checks"] if r["passed"]],
                         [["entry", "id"], ["verified"], ["legacy"]])

    async def test_replanner_must_obtain_independent_release_before_trial(self):
        from rsi.replanning import alternative_route

        for approved in (True, False):
            with self.subTest(approved=approved):
                goal = "Place the entry last while keeping its id."
                plan = {"step": "emit", "action": "change placement", "expected_behavior": "entry last",
                        "falsifier": "entry first", "release_paths": [["position"]],
                        "wiring": {"step": "emit", "sources": ["input"], "op": "expr"}}
                item = {**self.item, "validity": {"status": "confirmed"}, "feasibility": {"status": "possible"},
                        "claim": "entry is first", "repair_plan": {"step": "emit", "action": "fix layout"},
                        "plan_review": {"status": "aligned"}}
                scope = self.review if approved else {**self.review, "released_paths": []}
                call = AsyncMock(side_effect=[{"decision": "test", "plan": plan}, {"items": [scope]},
                                              {"status": "possible", "reason": "input contains the entry",
                                               "prerequisites": {"subgoal": "move", "runtime_fact": "entry",
                                                                 "fact_status": "available", "operation": "expr",
                                                                 "operation_status": "available"}}])
                contract = self.contract()
                snapshot = deepcopy(contract)
                candidate = await alternative_route(call, {"guide": goal}, {"input": self.before}, self.pipeline,
                                                    self.run, item, self.route, contract, [],
                                                    {"reason": "old experiment holds position fixed"})
                review_payload = call.await_args_list[1].args[1]
                self.assertEqual(review_payload["guide"], goal)
                self.assertEqual(review_payload["items"][0]["current_preserve"], contract["preserve"])
                self.assertEqual(contract, snapshot)
                if approved:
                    self.assertEqual([x.args[0] for x in call.await_args_list], ["R6", "PLAN_REVIEW", "R5"])
                    rebuilt = self.contract(candidate)
                    self.assertEqual([r["path"] for r in rebuilt["preserve"]], [["entry", "id"], ["verified"], ["legacy"]])
                else:
                    self.assertIsNone(candidate)
                    self.assertEqual(call.await_count, 2)
