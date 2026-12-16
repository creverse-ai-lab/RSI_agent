"""A verified composition change can revisit measured inputs without rediscovering their edits."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from rsi.__main__ import review
from rsi.composition import COMPOSITION_POLICY, carry_repairs, composition_choice
from rsi.sandbox import CodeStepError
from rsi.store import Store
from rsi.v2 import decisions, replay_v2, run_v2
from rsi.workflow import exploration_queue, metrics
from tests.test_v2_modules import (
    BENCH,
    JOINT,
    MARKS,
    Marks,
    project,
    proposals,
    propose,
    run,
)


class RejectCarried(Marks):
    async def __call__(self, role, payload):
        reply = await super().__call__(role, payload)
        if role == "R8" and payload.get("composition_scope", {}).get("own_origin", "").startswith("p"):
            reply["side_effects"].append("Combination breaks a protected relationship")
        return reply


class PhaseHandoffTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(MARKS, {"plus": "+"}))
        self.task = project("limited", ["a--", "b..", "c!!", "d++", "e"], ["all--..!!++", "pair--!!", "pair..++", "ok"])
        for case in self.task["dev"] + self.task["final"]:
            case["expected"] = case["expected"].replace("++", "+")
        self.task["case_slots_per_round"] = 2
        self.change = propose("composition", JOINT)

    async def test_same_budget_reaches_the_last_failure_and_rechecks_every_source(self):
        with patch("rsi.workflow.carry_repairs", return_value={}):
            control, _, _ = await run(Marks, self.change, self.task, [BENCH])
        record, call, _ = await run(Marks, self.change, self.task, [BENCH])
        cp = record["checkpoint"]
        first, second = cp["v2"]["phases"][0]["round_log"][0], cp["rounds"][0]
        self.assertEqual(first["selected"], control["checkpoint"]["v2"]["phases"][0]["round_log"][0]["selected"])
        self.assertEqual([metrics(r["checkpoint"]["final"]["working"])["mean_score"] for r in (control, record)], [0.5, 1])
        self.assertEqual([c["case_id"] for c in second["cases"] if c["route"] == "change"], ["dev-2", "dev-3"])
        report = second["composition"]
        [old] = report["carried"]
        self.assertEqual(review(record)["rounds"][-1]["composition"]["carried"], [old])
        self.assertEqual(set(report["sources"]), {"1/dev-2", "1/dev-3", old})
        self.assertTrue(all(report["audits"][key]["passed"] for key in report["sources"]))
        self.assertEqual(report["pipeline_id"], second["selected"])
        self.assertEqual(len(proposals(call)), 1)
        self.assertNotIn("carried_repairs", cp)
        [audit] = [p for role, p in call.calls if role == "R8" and p.get("composition_scope", {}).get("own_origin") == old]
        self.assertEqual(audit["baseline_pipeline"], cp["initial"])
        self.assertEqual(audit["candidate_pipeline"], cp["pipeline"])
        self.assertEqual(len(audit["composition_scope"]["approved_changes"]), 4)
        self.assertNotIn("all--..!!++", json.dumps(call.calls))

    async def test_unverified_change_never_displaces_a_fresh_attempt(self):
        neutral = project("no-gain", ["u--", "v.."], ["w"])
        record, _, _ = await run(Marks, self.change, self.task, [neutral])
        cp = record["checkpoint"]
        self.assertEqual(cp["v2"]["changes"][0]["status"], "rejected")
        [rd] = cp["rounds"]
        self.assertNotIn("carried", rd["composition"])
        self.assertIn("dev-2", [c["case_id"] for c in rd["cases"] if c["route"] == "change"])
        self.assertEqual(rd["cases"][3]["route"], "unscheduled")

    async def test_policy_contract_covers_prior_phase_ids_before_benchmarking(self):
        broken = JOINT.replace("    order", '    assert all(r["id"].startswith("r") for r in repairs)\n    order')
        record, _, arms = await run(Marks, propose("composition", broken), self.task, [BENCH])
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertFalse(arms)
        self.assertEqual(change["verification"][-1], {"stage": "contract", "status": "failed"})

    async def test_policy_runtime_failure_falls_back_to_local_sources_only(self):
        async def fail_in_phase_two(policy, rows):
            if any(row["id"].startswith("p") for row in rows):
                raise CodeStepError("failed after adoption")
            return await composition_choice(policy, rows)

        with patch("rsi.composition.composition_choice", fail_in_phase_two):
            record, _, _ = await run(Marks, self.change, self.task, [BENCH])
        cp = record["checkpoint"]
        report = cp["rounds"][0]["composition"]
        self.assertTrue(report["carried"])
        self.assertTrue(set(report["carried"]).isdisjoint(report["sources"]))
        self.assertEqual(report["audit"], "separate")
        self.assertEqual(cp["v2"]["changes"][-1]["status"], "rolled_back")

    async def test_without_another_failure_to_schedule_it_saves_a_diagnosis(self):
        task = {**self.task, "dev": [*self.task["dev"][:3], self.task["dev"][-1]],
                "final": [{"id": "end", "input": {"text": "fresh--..!!"}, "expected": "fresh-.!"}]}
        with patch("rsi.workflow.carry_repairs", return_value={}):
            before, old, _ = await run(Marks, self.change, task, [BENCH])
        after, new, _ = await run(Marks, self.change, task, [BENCH])
        self.assertEqual(before["checkpoint"]["pipeline"], after["checkpoint"]["pipeline"])
        self.assertEqual(metrics(after["checkpoint"]["final"]["working"])["mean_score"], 1)
        self.assertLess(len(new.calls), len(old.calls))
        [rd] = after["checkpoint"]["rounds"]
        self.assertEqual([c["case_id"] for c in rd["cases"] if c["route"] != "unscheduled"], ["dev-2"])
        self.assertEqual(len(rd["composition"]["audits"]), 2)

    async def test_one_audit_short_preserves_the_fresh_merge(self):
        class Metered(Marks):
            used = 0
            cap = 200

            @property
            def remaining(self):
                return self.cap - self.used

            async def __call__(self, role, payload):
                self.used += 1
                return await super().__call__(role, payload)

        with patch("rsi.workflow.carry_repairs", return_value={}):
            control, calls, _ = await run(Metered, self.change, self.task, [BENCH], arm=Marks)
        Metered.cap = calls.used
        record, limited, _ = await run(Metered, self.change, self.task, [BENCH], arm=Marks)
        rd = review(record)["rounds"][-1]
        self.assertEqual(rd["composition"]["carry_skipped"], "insufficient_budget")
        self.assertEqual(rd["selected"], rd["composition"]["pipeline_id"])
        self.assertEqual(rd["composition"]["sources"], ["1/dev-2", "1/dev-3"])
        self.assertEqual(limited.used, limited.cap)
        self.assertEqual(metrics(record["checkpoint"]["runs"])["mean_score"],
                         metrics(control["checkpoint"]["runs"])["mean_score"])

    async def test_weighted_run_keeps_the_rubric_and_blind_checks(self):
        task = {**self.task, "metric": "semantic", "weights": {"G1": 1}, "research_features": "baseline"}
        record, _, _ = await run(Marks, self.change, task, [BENCH])
        cp = record["checkpoint"]
        [rd] = cp["rounds"]
        self.assertTrue(rd["composition"]["carried"])
        self.assertEqual(cp["spec"]["weights"], task["weights"])
        self.assertEqual(rd["selected"], rd["composition"]["pipeline_id"])
        checks = rd["evaluator_checks"][rd["selected"]]
        self.assertEqual(set(checks), {c["id"] for c in task["dev"]})
        self.assertTrue(all(check["status"] == "stable" for check in checks.values()))
        self.assertFalse(cp["release_blocked"])

    async def test_stale_unsafe_and_unneeded_inputs_do_not_take_slots(self):
        record, _, _ = await run(Marks, self.change, self.task, [BENCH])
        state = record["checkpoint"]["v2"]
        first = state["phases"][0]["round_log"][0]
        at_boundary = {**first["candidates"][first["selected"]], "spec": record["checkpoint"]["spec"], "rounds": [],
                       "v2": {**state, "phases": state["phases"][:1]}}
        ranked = exploration_queue(self.task["dev"], at_boundary, 5)
        [key] = carry_repairs(at_boundary, ranked, 2)
        self.assertFalse(carry_repairs(at_boundary, ranked[:1], 1))
        case_id = key.split("/", 1)[1]
        for reason in ("uncited", "unchanged", "held", "not eligible", "incomplete", "rubric", "output", "conflict", "later round"):
            with self.subTest(reason):
                cp = deepcopy(at_boundary)
                previous = cp["v2"]["phases"][0]["round_log"][0]
                source = next(c for c in previous["cases"] if c["case_id"] == case_id)
                change = cp["v2"]["changes"][0]
                if reason == "uncited":
                    change["replay"][0]["cited"] = False
                elif reason == "unchanged":
                    change["replay"][0]["changed"] = False
                elif reason == "held":
                    cp["held_scopes"] = ["review"]
                elif reason == "not eligible":
                    previous["candidates"][source["repair_origin"]["candidate_id"]]["comparison"]["eligible"] = False
                elif reason == "incomplete":
                    source["incomplete"] = True
                elif reason == "rubric":
                    cp["spec"]["rubric_version"] += 1
                elif reason == "output":
                    cp["runs"][case_id]["output"] = "changed"
                elif reason == "conflict":
                    steps = source["candidate"]["steps"]
                    before = source["repair_origin"]["parent"]["steps"]
                    i = next(i for i, step in enumerate(steps) if step != before[i])
                    cp["pipeline"]["steps"][i]["arg"] = '["?", "!"]'
                else:
                    cp["rounds"] = [first]
                self.assertFalse(carry_repairs(cp, ranked, 2))

    async def test_failed_reaudit_blocks_the_merge_and_its_input_can_be_replayed(self):
        def propose_twice(payload):
            if not payload["history"]:
                return self.change(payload)
            return propose("composition", COMPOSITION_POLICY)(payload)

        record, call, _ = await run(RejectCarried, propose_twice, self.task, [BENCH], phases=3, arm=Marks)
        cp = record["checkpoint"]
        second = cp["v2"]["phases"][1]["round_log"]
        report = second[0]["composition"]
        [old] = report["carried"]
        self.assertFalse(report["audits"][old]["passed"])
        self.assertEqual(report["status"], "withheld")
        self.assertNotIn(report["pipeline_id"], second[0]["candidates"])
        [incident] = decisions(2, second)["composition"]
        self.assertEqual(len(incident["merge"][1]), 3)
        seen = json.dumps(proposals(call)[1])
        for hidden in (old, "all--..!!++", "dev-0", "d++", "candidate_id", "carried", "before_output"):
            self.assertNotIn(hidden, seen)
        self.assertEqual([r["result"] for r in await replay_v2(cp)], ["changed", "changed"])
        report["policy"]["carried"][old]["candidate_id"] = "corrupt"
        self.assertEqual((await replay_v2(cp))[1]["result"], "mismatch")

    async def test_resume_at_composition_does_not_redo_exploration_or_the_policy_trial(self):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "run.sqlite")) as store:
            rec = store.begin(self.task["project"], self.task, {})
            save = store.save

            def interrupt(run_id, cp):
                save(run_id, cp)
                if cp["phase"] == "compose" and cp.get("carried_repairs"):
                    raise RuntimeError("stop before merge")

            with patch.object(store, "save", interrupt), self.assertRaisesRegex(RuntimeError, "stop before merge"):
                await run_v2(Marks(self.change), self.task, store, rec, phases=2, rounds=1, tasks=[BENCH], bench_call=Marks)
            resumed = Marks()
            record = await run_v2(resumed, self.task, store, store.get(rec["id"]), phases=2, rounds=1,
                                  tasks=[BENCH], bench_call=lambda: self.fail("paid twice"))
            self.assertFalse(any(role in {"POLICY", "R3", "R7"} for role, _ in resumed.calls))
            self.assertEqual(record["status"], "pending")
            self.assertEqual(metrics(record["checkpoint"]["final"]["working"])["mean_score"], 1)
