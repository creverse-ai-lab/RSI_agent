"""Run two separately diagnosed defects through the graph and inspect the surviving candidate."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.cases import repair_record
from rsi.model import BudgetExceeded
from rsi.store import Store
from rsi.workflow import build_graph
from .test_workflow import RoleFixture, planning_reply


class PunctuationRoles(RoleFixture):
    def __init__(self, second="both", select_one=False, fail_audit=False, first="dashes",
                 initial_route="change", trial=None):
        super().__init__()
        self.first = first
        self.second = second
        self.select_one = select_one
        self.initial_route = initial_route
        self.trial = trial
        self.fail_audit = fail_audit
        self.audit_count = 0

    async def __call__(self, role, payload):
        if (role in {"TASK", "R6", "R7", "R8"} or role == "R3" and payload["mode"] == "details"
                or role == "R5" and self.trial is not None):
            self.calls.append((role, deepcopy(payload)))
        if (reply := planning_reply(role, payload)) is not None:
            return reply
        if role == "TASK":
            output = payload["sources"]["input"]
            operation = payload["instruction"]
            if operation in {"dashes", "unresolved", "both"}:
                output = output.replace("--", "-")
            if operation in {"dots", "both"}:
                output = output.replace("..", ".")
            return {"output": output}
        if role == "R3" and payload["mode"] == "details":
            return {"items": [
                {"claim": "Duplicate " + name, "step": "draft", "evidence": mark,
                 "need": "format", "alternative": "Source intentionally repeated the punctuation"}
                for name, mark in [("dash", "--"), ("dot", "..")]
            ]}
        if role == "R5" and self.trial is not None:
            if payload.get("mode") != "trial_feasibility":
                return {"status": "unknown", "reason": "No targeted repair proposed yet"}
            return {"status": self.trial, "reason": "Checked facts accessible at runtime",
                    "prerequisites": {"subgoal": "Normalize the reported punctuation", "runtime_fact": "input text",
                                      "fact_status": "available" if self.trial == "possible" else "missing",
                                      "operation": "replace", "operation_status": "available"}}
        if role == "R6":
            if self.initial_route != "change" and payload.get("mode") != "plan_item_repair":
                return {"route": self.initial_route, "ids": [], "reason": "No initial change",
                        "hypothesis": "A narrower repair might be possible", "falsifier": "No factual basis"}
            ids = [item["id"] for item in payload["checklist"]]
            if self.select_one and len(ids) > 1:
                ids = ids[:1]
            return {"route": "propose_trial" if payload.get("phase") == "propose_trial" else "change", "ids": ids,
                    "reason": "Normalize repeated punctuation", "hypothesis": "Each mark is doubled",
                    "falsifier": "A required mark disappears", "risk": "Losing a single mark",
                    "expected_behavior": "Collapse duplicate marks only",
                    "component_roles": {"draft": "Normalize punctuation"}, "preserve": []}
        if role == "R7":
            before = payload["pipeline"]["steps"][0]
            key = payload["authorized_item"]["id"]
            operation = self.first if key == "i1" else self.second
            return {"edits": [{"index": 0, "before": before, "after": {**before, "arg": operation}}],
                    "check": "Inspect punctuation in output", "reason": "Collapse identified repeated mark"}
        if role == "R8":
            self.audit_count += 1
            if self.fail_audit and self.audit_count == 2:
                raise BudgetExceeded("No budget for the second item's audit")
            after = payload["after_output"]
            marks = {"i1": "--", "i2": ".."}
            return {"items": [{"id": item["id"],
                               "status": "deferred" if marks[item["id"]] in after else "reflected",
                               "reason": "Checked for repeated " + marks[item["id"]]}
                              for item in payload["checklist"]], "side_effects": []}
        return await super().__call__(role, payload)


class SequentialRepairTest(unittest.IsolatedAsyncioTestCase):
    async def run_graph(self, model):
        plan = {"steps": [{"id": "draft", "op": "llm", "arg": "copy", "sources": ["input"]}]}
        manifest = {"project": "punctuation", "guide": "Collapse repeated dots and dashes.",
                    "metric": "exact", "research_features": "baseline", "pipeline": plan,
                    "design": [{"id": "example", "input": "x--", "expected": "x-"}],
                    "dev": [{"id": "both", "input": "a--b..", "expected": "a-b.",
                             "review": "private per-case reviewer note"}],
                    "final": [{"id": "held-out", "input": "c..d--", "expected": "c.d-"}]}
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            run = store.begin("punctuation", manifest, {})
            await build_graph(model, manifest, store, run["id"], None, 1).ainvoke({"checkpoint": {}})
            cp = store.get(run["id"])["checkpoint"]
            self.assertIsNone(store.approved("punctuation"))
        return cp["rounds"][0]["cases"][0], cp

    def assert_steps(self, row, ids, outcomes):
        self.assertEqual(row["verified_ids"], ids)
        steps = row["repair_steps"]
        self.assertEqual([step["id"] for step in steps], ["i1", "i2"])
        self.assertEqual([step["outcome"] for step in steps], outcomes)
        self.assertTrue(all(step["reason"] for step in steps))
        self.assertEqual(repair_record(row)["repair_steps"], steps)

    async def test_same_component_sees_last_verified_plan_and_output(self):
        model = PunctuationRoles()
        row, cp = await self.run_graph(model)
        calls = [(role, payload) for role, payload in model.calls if role in {"R7", "R8"}]
        self.assertEqual([role for role, _ in calls], ["R7", "R8", "R7", "R8"], row.get("reason"))
        self.assertEqual(calls[2][1]["pipeline"]["steps"][0]["arg"], "dashes")
        self.assertEqual(calls[2][1]["actual_output"], "a-b..")
        self.assert_steps(row, ["i1", "i2"], ["verified", "verified"])
        self.assertEqual(cp["pipeline"]["steps"][0]["arg"], "both")
        self.assertEqual(cp["final"]["working"]["held-out"]["output"], "c.d-")

    async def test_failed_item_or_regression_cannot_overwrite_verified_item(self):
        for change in ("unresolved", "dots"):
            with self.subTest(change=change):
                row, _ = await self.run_graph(PunctuationRoles(second=change))
                self.assert_steps(row, ["i1"], ["verified", "rejected"])
                self.assertEqual(row["candidate"]["steps"][0]["arg"], "dashes")
                self.assertEqual(row["probe"]["output"], "a-b..")

    async def test_rejected_first_item_never_becomes_the_next_workers_input(self):
        model = PunctuationRoles(first="unchanged", second="dots")
        row, _ = await self.run_graph(model)
        second = next(payload for role, payload in model.calls
                      if role == "R7" and payload["authorized_item"]["id"] == "i2")
        self.assertEqual(second["pipeline"]["steps"][0]["arg"], "copy")
        self.assertEqual(second["actual_output"], "a--b..")
        self.assert_steps(row, ["i2"], ["rejected", "verified"])
        self.assertEqual(row["candidate"]["steps"][0]["arg"], "dots")

    async def test_exhaustion_before_second_audit_keeps_only_verified_work(self):
        row, _ = await self.run_graph(PunctuationRoles(fail_audit=True))
        self.assertEqual(row["verified_ids"], ["i1"])
        self.assertEqual(row["candidate"]["steps"][0]["arg"], "dashes")
        self.assertNotEqual(row["repair_steps"][1]["outcome"], "verified")
        self.assertIn("budget", row["repair_steps"][1]["reason"].lower())

    async def test_router_returns_for_eligible_item_missing_from_change(self):
        model = PunctuationRoles(select_one=True)
        row, _ = await self.run_graph(model)
        router_scopes = [[item["id"] for item in payload["checklist"]]
                         for role, payload in model.calls if role == "R6"]
        self.assertTrue(all(ids == ["i1", "i2"] for ids in router_scopes))
        self.assert_steps(row, ["i1", "i2"], ["verified", "verified"])

    async def test_bare_keep_does_not_abandon_confirmed_feasible_items(self):
        model = PunctuationRoles(initial_route="keep")
        row, _ = await self.run_graph(model)
        self.assert_steps(row, ["i1", "i2"], ["verified", "verified"])
        focused = [p for role, p in model.calls if role == "R6" and p.get("mode") == "plan_confirmed_items"]
        self.assertEqual([[item["id"] for item in p["checklist"]] for p in focused], [["i1", "i2"]])

    async def test_primary_observation_holds_only_the_named_finding(self):
        class ObserveDash(PunctuationRoles):
            async def __call__(self, role, payload):
                if role == "R6" and not payload.get("mode"):
                    return {"route": "observe", "ids": ["i1"], "reason": "Replay the dash finding",
                            "hypothesis": "Dash varies by run", "falsifier": "Stable dash",
                            "deferred_reasons": {"i2": "Lower priority than the dash"}}
                return await super().__call__(role, payload)

        row, _ = await self.run_graph(ObserveDash(second="dots"))
        self.assertIn("observation", row)
        self.assertEqual(row["verified_ids"], ["i2"])
        self.assertFalse(row["items"][0]["repair_attempted"])
        self.assertEqual(row["probe"]["output"], "a--b.")

    async def test_ineligible_finding_in_same_change_does_not_block_verified_sibling(self):
        class RejectDot(PunctuationRoles):
            async def __call__(self, role, payload):
                if role == "R4" and payload["item"]["id"] == "i2":
                    return {"status": "rejected", "reason": "Dot finding contradicts the source"}
                return await super().__call__(role, payload)

        row, _ = await self.run_graph(RejectDot())
        self.assertEqual(row["verified_ids"], ["i1"])
        self.assertFalse(row["items"][1]["repair_attempted"])
        self.assertEqual(row["items"][1]["validity"]["status"], "rejected")
        self.assertEqual(row["probe"]["output"], "a-b..")

    async def test_case_wide_observation_keeps_all_eligible_repairs(self):
        row, _ = await self.run_graph(PunctuationRoles(initial_route="observe"))
        self.assertIn("observation", row)
        self.assert_steps(row, ["i1", "i2"], ["verified", "verified"])
        self.assertFalse(row["diagnostic_gaps"])

    async def test_out_of_scope_proposal_gets_one_retry_with_unchanged_authorization(self):
        for repeat in (True, False):
            with self.subTest(repeat=repeat):
                class ScopeRetry(PunctuationRoles):
                    async def __call__(self, role, payload):
                        if role == "R7" and payload["authorized_item"]["id"] == "i1":
                            if repeat or "rejected_proposal" not in payload:
                                self.calls.append((role, deepcopy(payload)))
                                extra = {"id": "extra", "op": "strip", "sources": ["draft"], "arg": ""}
                                return {"reason": "Append an editor", "check": "Check dash",
                                        "edits": [{"index": 1, "before": None, "after": extra}]}
                        return await super().__call__(role, payload)

                model = ScopeRetry(second="dots")
                row, _ = await self.run_graph(model)
                proposals = [p for role, p in model.calls if role == "R7" and p["authorized_item"]["id"] == "i1"]
                self.assertEqual(len(proposals), 2)
                self.assertIn("No new component", proposals[1]["rejected_proposal"]["reason"])
                self.assertEqual(proposals[0]["intervention"], proposals[1]["intervention"])
                self.assertEqual(row["repair_steps"][0]["outcome"], "rejected" if repeat else "verified")
                self.assertEqual(row["repair_steps"][0]["rejected_proposal"], proposals[1]["rejected_proposal"])

    async def test_deferred_unknown_requires_runtime_prerequisites(self):
        for trial in ("possible", "impossible"):
            with self.subTest(trial=trial):
                model = PunctuationRoles(initial_route="defer", trial=trial)
                row, _ = await self.run_graph(model)
                roles = [(role, p) for role, p in model.calls if p.get("mode") in {"trial_feasibility", "plan_confirmed_items"}]
                self.assertEqual(sum(role == "R5" for role, _ in roles), 2)
                self.assertEqual(sum(role == "R6" for role, _ in roles), 1)
                for _, payload in roles:
                    serialized = json.dumps(payload)
                    self.assertNotIn("private per-case reviewer note", serialized)
                    self.assertNotIn('"expected":', serialized)
                    self.assertNotIn('"baseline_grade":', serialized)
                patches = [p for role, p in model.calls if role == "R7" and p.get("mode") == "patch"]
                redesigns = [p for role, p in model.calls if role == "R7" and p.get("mode") == "redesign"]
                if trial == "possible":
                    self.assertEqual([p["authorized_item"]["id"] for p in patches], ["i1", "i2"])
                    self.assert_steps(row, ["i1", "i2"], ["verified", "verified"])
                else:
                    self.assertFalse(patches)
                    self.assertIsNone(row["candidate"])
                    # A blocked item repair leaves one whole-pipeline redesign request for the round.
                    self.assertEqual([p["trigger"] for p in redesigns], ["stagnation"])
                    self.assertNotIn('"expected":', json.dumps(redesigns))
