"""v2.1 through the real graph: Layer 2 picks one module from development evidence and the next phase uses it.

Role replies are fixed, so these tests show that decisions change and gates hold. They say nothing about a real model.
"""
import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock

from rsi.__main__ import review
from rsi.cases import PLANNING_POLICY, planning_order, planning_rows, review_repair
from rsi.composition import COMPOSITION_POLICY, compose_candidate, composition_choice, composition_scope
from rsi.model import AzureModel
from rsi.sandbox import CodeStepError
from rsi.store import Store
from rsi.v2 import MODULES, cost_saving, decisions, run_v2, validate_v2
from rsi.workflow import build_graph, comparison, digest
from tests.test_extended_graph import replace
from tests.test_workflow import RoleFixture

JOINT = COMPOSITION_POLICY.replace('"separate"', '"joint"')
REVERSED = 'def run(plans):\n    return [plan["id"] for plan in plans][::-1]\n'
MARKS = {"dash": "-", "dots": ".", "bang": "!"}


def project(name, dev, final):
    """Each step of the pipeline should collapse one doubled mark and does nothing yet."""
    def cases(split, texts):
        return [{"id": f"{split}-{n}", "input": {"text": text},
                 "expected": text.replace("--", "-").replace("..", ".").replace("!!", "!")} for n, text in enumerate(texts)]
    steps = [{"id": "draft", "op": "select", "sources": ["input"], "arg": "text"}]
    for step, mark in MARKS.items():
        steps.append(replace(step, steps[-1]["id"], mark * 2, mark * 2))
    return {"project": name, "guide": "Collapse every doubled mark.", "metric": "exact", "pipeline": {"steps": steps},
            "dev": cases("dev", dev), "final": cases("final", final)}


class Phases(RoleFixture):
    """Shared proposal handling: `reply` gets the POLICY payload and returns the model's answer."""
    remaining = 2000

    def __init__(self, reply=None):
        super().__init__()
        self.reply = reply

    @property
    def stats(self):
        return {"attempts": len(self.calls), "input_tokens": 10 * len(self.calls), "output_tokens": len(self.calls),
                "attempts_without_usage": 0}

    async def __call__(self, role, p):
        if role == "POLICY":
            self.calls.append((role, deepcopy(p)))
            return self.reply(p)
        return await super().__call__(role, p)


def propose(module, source, **changes):
    def reply(p):
        rows = p["modules"].get(module, {}).get("incidents", [])
        return {"module": module, "incidents": [row["id"] for row in rows], "hypothesis": "cause", "expected_effect": "gain",
                "regression_risk": "loss", "falsifier": "no gain", "source": source, **changes}
    return reply


class Marks(Phases):
    """One finding per case, on the step that should have collapsed its mark. R8 objects to any unexplained step."""

    async def __call__(self, role, p):
        if role == "R3" and p.get("mode") == "details":
            step = next(step for step, mark in MARKS.items() if mark * 2 in p["actual"]["output"])
            return {"items": [{"claim": "A mark is doubled", "evidence": "two marks", "alternative": "intended",
                               "need": "format", "step": step}]}
        if role == "R7" and p.get("mode") == "patch":
            step = p["authorized_item"]["step"]
            index = next(i for i, s in enumerate(p["pipeline"]["steps"]) if s["id"] == step)
            before = p["pipeline"]["steps"][index]
            return {"edits": [{"index": index, "before": before, "after": {
                **before, "arg": json.dumps([MARKS[step] * 2, MARKS[step]])}}], "check": "single mark", "reason": "collapse"}
        if role == "R8":
            self.calls.append((role, deepcopy(p)))
            old = {s["id"]: s for s in p["baseline_pipeline"]["steps"]}
            allowed = {row["step"] for row in p["checklist"]}
            if "composition_scope" in p:
                allowed |= {row["step"] for row in p["composition_scope"]["approved_changes"] if row["origins"]}
            effects = [f"Step {s['id']} changed outside the scope" for s in p["candidate_pipeline"]["steps"]
                       if s != old.get(s["id"]) and s["id"] not in allowed]
            return {"items": [{"id": i["id"], "status": "reflected", "reason": "single mark"} for i in p["checklist"]],
                    "side_effects": effects}
        return await super().__call__(role, p)


class Orders(Phases):
    """Two findings per case compete for one step. The first repair passes its audit but misses the expected text."""

    async def __call__(self, role, p):
        if role == "R3" and p.get("mode") == "details":
            return {"items": [{"claim": claim, "evidence": "two marks", "alternative": "intended", "need": need, "step": "dash"}
                              for claim, need in (("The marks are noise", "format"), ("A mark is doubled", "transform"))]}
        if role == "R7" and p.get("mode") == "patch":
            before = p["pipeline"]["steps"][1]
            new = "" if p["authorized_item"]["id"] == "i1" else "-"
            return {"edits": [{"index": 1, "before": before, "after": {**before, "arg": json.dumps(["--", new])}}],
                    "check": "marks", "reason": "edit the step"}
        if role == "R8" and p["step_context"]["prior_verified_ids"]:
            return {"items": [{"id": i["id"], "status": "reflected", "reason": "seen"} for i in p["checklist"]],
                    "side_effects": ["The verified repair was overwritten"]}
        return await super().__call__(role, p)


USER = project("user", ["a--", "b..", "c!!"], ["d--..!!"])
BENCH = project("bench", ["e--", "f.."], ["g--.."])
ORDER_USER = project("order-user", ["a--"], ["b--"])
ORDER_BENCH = project("order-bench", ["c--"], ["d--"])
# Nothing on the held-back case needs a repair, so only the cost of the search can differ.
ORDER_COST = project("order-cost", ["e--"], ["f"])


async def run(world, reply, manifest, tasks, *, phases=2, rounds=1, arm=None, **options):
    call, arms = world(reply), []

    def bench_call():
        arms.append((arm or world)())
        return arms[-1]

    with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
        record = store.begin(manifest["project"], manifest, {})
        record = await run_v2(call, manifest, store, record, phases=phases, rounds=rounds, tasks=tasks,
                              bench_call=bench_call, **options)
    return record, call, arms


def proposals(call):
    return [p for role, p in call.calls if role == "POLICY"]


class ModuleChangeTest(unittest.IsolatedAsyncioTestCase):
    async def test_joint_composition_is_adopted_and_merges_the_next_phase(self):
        record, call, arms = await run(Marks, propose("composition", JOINT), USER, [BENCH])
        cp = record["checkpoint"]
        state, [change] = cp["v2"], cp["v2"]["changes"]
        self.assertEqual((change["status"], change["outcome"], change["module"]), ("adopted", "quality_improved", "composition"))
        self.assertEqual({k: row["version"] for k, row in state["policies"].items()},
                         {"composition": 1, "planning": 0, "selection": 0})
        first, second = state["phases"][0]["round_log"][0], cp["rounds"][0]
        # Phase 1: every repair passed alone, and each audit rejected the others as out of scope.
        self.assertEqual((first["composition"]["status"], len(first["candidates"])), ("withheld", 3))
        self.assertTrue(all(not audit["passed"] for audit in first["composition"]["audits"].values()))
        # Phase 2 merges the two remaining repairs under the adopted code, and the final case needs all three.
        self.assertEqual((second["composition"]["status"], second["composition"]["audit"]), ("compared", "joint"))
        self.assertEqual(second["selected"], second["composition"]["pipeline_id"])
        self.assertEqual(cp["final"]["comparison"]["mean_gain"], 1)
        [bench] = change["benchmark"]
        self.assertEqual(bench["decisions"], {"module": "composition", "current": 1, "proposed": 1, "changed": 1})
        # The joint audit names each foreign change with its own case, although every item is called i1.
        scope = next(p["composition_scope"] for role, p in call.calls if role == "R8" and "composition_scope" in p)
        ids = [item["id"] for row in scope["repairs"].values() for item in row["items"]]
        self.assertEqual((len(ids), len(set(ids))), (2, 2))
        self.assertEqual({row["step"]: len(row["origins"]) for row in scope["approved_changes"]},
                         {row["step"]: 1 for row in scope["approved_changes"]})
        [payload] = proposals(call)
        seen = json.dumps(payload)
        self.assertFalse(any(text in seen for text in ("a--", "dev-", "final-", "g--", "bench", "outside the scope")))
        [incident] = payload["modules"]["composition"]["incidents"]
        self.assertEqual(incident["outcome"]["audits"][0]["side_effects"], 2)
        summary = review(record)["v2"]
        self.assertEqual(summary["versions"], {"composition": 1, "planning": 0, "selection": 0})
        self.assertEqual((summary["changes"][0]["module"], summary["changes"][0]["incidents"]), ("composition", [incident["id"]]))
        self.assertNotIn("after_source", summary["changes"][0])

    async def test_planning_order_is_adopted_after_a_phase_without_any_selection(self):
        record, call, _ = await run(Orders, propose("planning", REVERSED), ORDER_USER, [ORDER_BENCH])
        cp = record["checkpoint"]
        [change] = cp["v2"]["changes"]
        first, second = cp["v2"]["phases"][0]["round_log"][0], cp["rounds"][0]
        self.assertNotIn("selection_policy", first)
        self.assertEqual(change["diagnosis"]["rounds"][0]["selected"], "kept")
        self.assertEqual(set(proposals(call)[0]["modules"]), {"planning"})
        self.assertEqual((change["status"], change["to_version"], change["benchmark"][0]["decisions"]["changed"]), ("adopted", 1, 1))
        self.assertEqual([step["id"] for step in second["cases"][0]["repair_steps"]], ["i2", "i1"])
        self.assertEqual(cp["final"]["working"]["final-0"]["output"], "b-")
        # The recorded decision never reaches the roles that read a case's history.
        self.assertFalse(any("planning_policy" in json.dumps(p) for role, p in call.calls if role != "POLICY"))

    async def test_default_modules_decide_as_v1_does(self):
        for world, manifest in ((Marks, USER), (Orders, ORDER_USER)):
            rounds = []
            for policies in (None, {name: source for name, (source, _) in MODULES.items()}):
                with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
                    rec = store.begin("p", manifest, {})
                    await build_graph(world(), manifest, store, rec["id"], None, 2, policies=policies).ainvoke({"checkpoint": {}})
                    rounds.append(store.get(rec["id"])["checkpoint"]["rounds"])
            self.assertNotIn("policy", rounds[0][0]["composition"])
            self.assertFalse(any("planning_policy" in case for rd in rounds[0] for case in rd["cases"]))
            self.assertEqual([(rd["selected"], rd["composition"]["status"], list(rd["candidates"])) for rd in rounds[0]],
                             [(rd["selected"], rd["composition"]["status"], list(rd["candidates"])) for rd in rounds[1]])

    async def test_a_refused_proposal_spends_no_benchmark_and_changes_nothing(self):
        def selection_evidence(p):
            reply = propose("composition", JOINT)(p)
            return {**reply, "incidents": [p["modules"]["selection"]["incidents"][0]["id"]]}
        cases = {
            "abstains": (lambda p: {"module": None, "reason": "No clear cause"}, "skipped", "abstained"),
            "other module's evidence": (selection_evidence, "rejected", "invalid_proposal"),
            "no evidence": (propose("composition", JOINT, incidents=[]), "rejected", "invalid_proposal"),
            "module without a decision": (propose("planning", REVERSED), "rejected", "invalid_proposal"),
            "unknown module": (propose("evaluator", JOINT), "rejected", "invalid_proposal"),
            "no falsifier": (propose("composition", JOINT, falsifier=" "), "rejected", "invalid_proposal"),
            "forbidden code": (propose("composition", "import os\n" + JOINT), "rejected", "invalid_proposal"),
            "invented repair": (propose("composition", JOINT.replace('r["id"] for', '"r9c9" for')), "rejected", "invalid_proposal"),
            "same decisions": (propose("composition", COMPOSITION_POLICY + "\n# same\n"), "rejected", "decision_unchanged"),
        }
        for name, (reply, status, outcome) in cases.items():
            with self.subTest(name):
                record, call, arms = await run(Marks, reply, USER, [BENCH])
                [change] = record["checkpoint"]["v2"]["changes"]
                self.assertEqual((change["status"], change["outcome"]), (status, outcome), change["reason"])
                self.assertEqual((arms, len(proposals(call))), ([], 1))
                self.assertEqual({row["version"] for row in record["checkpoint"]["v2"]["policies"].values()}, {0})

    async def test_the_next_boundary_sees_the_failed_hypothesis_and_cannot_repeat_it(self):
        # Nothing held back needs both repairs, so the joint audit changes a decision without a gain.
        neutral = project("neutral", ["e--", "f.."], ["g"])
        user = project("user-4", ["a--", "b..", "c!!", "d--x", "h..x", "k!!x"], ["m--..!!"])
        record, call, arms = await run(Marks, propose("composition", JOINT), user, [neutral], phases=3)
        changes = record["checkpoint"]["v2"]["changes"]
        self.assertEqual([row["status"] for row in changes][0], "rejected")
        self.assertEqual([row["outcome"] for row in changes][1], "repeated")
        self.assertEqual(len(arms), 2)
        [entry] = proposals(call)[1]["history"]
        self.assertEqual((entry["module"], entry["hypothesis"], entry["benchmark"]), ("composition", "cause", ["tie"]))
        self.assertNotIn("neutral", json.dumps(entry))

    async def test_an_adopted_module_that_fails_is_rolled_back(self):
        # The code accepts every replayed and benchmarked input. Phase 2 no longer offers the first case's repair.
        broken = JOINT.replace("def run(repairs):\n", "def run(repairs):\n    assert repairs[0]['id'] == 'r1c1'\n")
        user = project("user-r", ["a--", "h--", "b..", "c!!"], ["d--..!!"])
        record, _, _ = await run(Marks, propose("composition", broken), user, [BENCH])
        state = record["checkpoint"]["v2"]
        second = record["checkpoint"]["rounds"][0]["composition"]
        self.assertIn("policy code failed", second["policy"]["error"])
        self.assertEqual([row["status"] for row in state["changes"]], ["adopted", "rolled_back"])
        self.assertEqual((state["policies"]["composition"]["version"], second["audit"]), (0, "separate"))

    async def test_a_checkpoint_with_only_a_selection_policy_resumes(self):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin("user", USER, {})
            old = {"stage": "layer1", "policy": {"version": 3, "source": MODULES["selection"][0]}, "phases": [], "changes": []}
            self.assertEqual(review({**rec, "checkpoint": {"v2": old, "rounds": []}})["v2"]["versions"], {"selection": 3})
            store.save(rec["id"], {"v2": old})
            done = await run_v2(Marks(), USER, store, store.get(rec["id"]), phases=1, rounds=1)
        policies = done["checkpoint"]["v2"]["policies"]
        self.assertEqual({k: row["version"] for k, row in policies.items()}, {"composition": 0, "planning": 0, "selection": 3})

    async def test_equal_quality_is_adopted_only_for_a_repeated_metered_saving(self):
        class Unmetered(Orders):
            stats = None

        # The default order spends its rounds on the wrong repair; the other order solves the development case at once.
        for repeats, arm, status, outcome, count in ((0, None, "held", "cost_unverified", 2), (2, None, "adopted", "cost_reduced", 6),
                                                     (2, Unmetered, "held", "cost_unverified", 2)):
            with self.subTest(repeats=repeats, arm=arm):
                record, _, arms = await run(Orders, propose("planning", REVERSED), ORDER_USER, [ORDER_COST], rounds=2,
                                            arm=arm, cost_repeats=repeats)
                [change] = record["checkpoint"]["v2"]["changes"]
                self.assertEqual((change["status"], change["outcome"], len(arms)), (status, outcome, count), change["reason"])
                self.assertEqual(record["checkpoint"]["v2"]["policies"]["planning"]["version"], int(status == "adopted"))
        with self.assertRaisesRegex(ValueError, "repeats"):
            validate_v2(ORDER_USER, [ORDER_COST], 2, 1, 1)

    def test_a_saving_must_exceed_the_variation_without_more_tokens(self):
        def runs(current, proposed, tokens=0):
            return [[{"cost": {"current": {"requests": a, "tokens": 100}, "proposed": {"requests": b, "tokens": 100 + tokens}}}]
                    for a, b in zip(current, proposed)]
        for name, data, saved in (("steady", runs([50, 50, 50], [40, 40, 41]), True), ("noisy", runs([50, 60, 50], [45, 45, 45]), False),
                                  ("more tokens", runs([50, 50, 50], [40, 40, 40], 1), False), ("unmetered", [[{"cost": None}]], None)):
            with self.subTest(name):
                self.assertIs(cost_saving(data)["saved"], saved)

    async def test_interrupted_control_audit_cannot_justify_promotion(self):
        class OfflineControl(Marks):
            async def __call__(self, role, p):
                if role == "R8" and "step_context" not in p and "composition_scope" not in p:
                    raise RuntimeError("connection failed")
                return await super().__call__(role, p)

        record, _, _ = await run(Marks, propose("composition", JOINT), USER, [BENCH], arm=OfflineControl)
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertEqual((change["status"], change["benchmark"][0]["status"]), ("rejected", "incomplete"))

    async def test_an_unsettled_failure_is_no_evidence(self):
        class Offline(Marks):
            async def __call__(self, role, p):
                if role == "R8" and "step_context" not in p:
                    raise RuntimeError("connection failed")
                return await super().__call__(role, p)
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin("user", USER, {})
            policies = {name: source for name, (source, _) in MODULES.items()}
            await build_graph(Offline(), USER, store, rec["id"], None, 1, policies=policies).ainvoke({"checkpoint": {}})
            [incident] = decisions(1, store.get(rec["id"])["checkpoint"]["rounds"])["composition"]
        self.assertTrue(incident["uncertain"])


class PlanningRuleTest(unittest.IsolatedAsyncioTestCase):
    async def test_an_order_keeps_every_plan_and_each_stated_dependency(self):
        base = {"steps": [{"id": "draft", "op": "strip", "sources": ["input"], "arg": ""}]}
        items = [{"id": f"i{n}", "step": "draft", "need": ["odd"], "repair_plan": {"step": "draft", "action": action}}
                 for n, action in ((1, "fix"), (2, "fix after i1 is corrected"), (3, "fix"))]
        rows = planning_rows({item["id"]: {"preserve": []} for item in items}, items, base)
        self.assertEqual([row["after"] for row in rows], [[], ["i1"], []])
        self.assertEqual(rows[0]["need"], "unknown")
        self.assertEqual(await planning_order(PLANNING_POLICY, rows), ["i1", "i2", "i3"])
        for source in (REVERSED, 'def run(plans):\n    return ["i1", "i2"]\n', 'def run(plans):\n    return ["i1", "i2", "i3", "i3"]\n',
                       'def run(plans):\n    return ["i1", "i2", "i4"]\n', "def run(plans):\n    return None\n"):
            with self.subTest(source), self.assertRaises(CodeStepError):
                await planning_order(source, rows)


class JointAuditTest(unittest.IsolatedAsyncioTestCase):
    """A route repair froze the observed summary while it was tested; the reply repair changes that summary."""

    def setUp(self):
        self.base = {"steps": [{"id": "summary", "op": "expr", "arg": "text", "sources": ["input"]},
                               {"id": "route", "op": "expr", "arg": "@", "sources": ["summary"]}]}
        self.freeze = {"step": "summary", "path": [], "reason": "hold while routing is tested", "source": "experiment",
                       "source_evidence": "routing is tested alone", "owner_item": "i1", "frozen_value": "old"}
        self.status = "aligned"
        self.calls = []

    def source(self, case_id, step, preserve=()):
        steps = [{**s, "arg": s["arg"] + " || ''"} if s["id"] == step else s for s in self.base["steps"]]
        item = {"id": "i1", "step": step, "claim": f"{step} is wrong", "status": "applied",
                "plan_review": {"status": "aligned", "reason": "in scope"},
                "repair_plan": {"step": step, "action": "fix", "expected_behavior": f"{step} is right"}}
        return {"parent": self.base, "candidate": {"steps": steps}, "candidate_id": step, "before_output": "old",
                "evidence": {"round": 1, "case_id": case_id, "origin_result": {"delta": 1}},
                "case": {"case_id": case_id, "items": [item], "verified_ids": ["i1"], "experiment": {"ids": ["i1"]},
                         "intervention": {"preserve": list(preserve), "component_roles": {step: "fix"}}}}

    async def call(self, role, p):
        self.calls.append((role, p))
        if role == "PLAN_REVIEW":
            return {"items": [{"id": row["id"], "status": self.status, "reason": "The summary was held only for that test",
                               "released_paths": row["plan"]["release_paths"]} for row in p["items"]]}
        return {"items": [{"id": "i1", "status": "reflected", "reason": "right"}], "side_effects": []}

    async def compose(self, freeze, **changes):
        sources = {"1/a": self.source("a", "route", [freeze]), "1/b": self.source("b", "summary")}
        sources["1/a"]["case"]["items"][0]["repair_plan"].update(changes)
        runs = {key: {"output": "new", "trace": [{"id": "summary", "output": "new"}, {"id": "route", "output": "new"}],
                      "usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0}, "elapsed_seconds": 0,
                      "grade": {"score": 1, "violations": []}} for key in "ab"}
        cp = {"spec": {"guide": "Route and answer."}, "rounds": [], "pipeline": self.base, "candidates": {}, "runs": runs,
              "cases": [{"case_id": "a"}, {"case_id": "b"}]}
        with mock.patch("rsi.composition.composition_sources", return_value=sources):
            return await compose_candidate(self.call, cp, [{"id": "a", "input": {}}, {"id": "b", "input": {}}],
                                           mock.AsyncMock(return_value=runs), review_repair, digest, comparison, policy=JOINT)

    async def test_joint_instructions_are_local_to_the_composed_request(self):
        with mock.patch.dict(os.environ, AZURE_OPENAI_ENDPOINT="https://example.org", AZURE_OPENAI_API_KEY="unused"):
            model = AzureModel(max_calls=6)
        model.request = mock.AsyncMock()
        for role in ("R8", "PLAN_REVIEW"):
            for joint in (False, True, False):
                item = {"composition_scope": {}} if joint else {}
                await model(role, item if role == "R8" else {"items": [item]})
                instructions = model.request.call_args.args[1]["instructions"]
                self.assertEqual("composition_scope" in instructions, joint)
                if not joint:
                    self.assertEqual(instructions, model.prompts[role])

    async def test_an_experimental_freeze_is_lifted_only_by_an_independent_review(self):
        report, arms = await self.compose(self.freeze)
        self.assertEqual((report["status"], len(arms)), ("compared", 1))
        self.assertEqual(report["audits"]["1/a"]["preservation_release"]["status"], "released")
        self.assertEqual([role for role, _ in self.calls], ["PLAN_REVIEW", "R8", "R8"])
        self.status = "unclear"
        report, arms = await self.compose(self.freeze)
        self.assertEqual((report["status"], arms, report["audits"]["1/a"]["preservation_release"]["status"]), ("withheld", {}, "kept"))
        self.assertFalse(report["audits"]["1/a"]["preservation_checks"][0]["passed"])

    async def test_other_protections_are_never_offered_for_release(self):
        for name, rule in {"user": {**self.freeze, "source": "user_guide"}, "verified": {**self.freeze, "source": "verified_repair"},
                           "unattributed": {k: v for k, v in self.freeze.items() if k != "owner_item"},
                           "unspecified": {**self.freeze, "source": "unspecified"}}.items():
            with self.subTest(name):
                self.calls.clear()
                report, arms = await self.compose(rule)
                self.assertEqual((report["status"], arms), ("withheld", {}))
                self.assertNotIn("PLAN_REVIEW", [role for role, _ in self.calls])
        # An approval cannot lift a freeze that overlaps what the repair itself verified.
        report, arms = await self.compose(self.freeze, output_paths=[{"step": "summary", "path": ["text"]}])
        self.assertEqual((report["status"], arms), ("withheld", {}))

    def test_a_change_no_approved_repair_explains_stops_the_audit(self):
        sources = {"1/a": self.source("a", "route"), "1/b": self.source("b", "summary")}
        plan = {"steps": [*self.base["steps"], replace("extra", "route", "x", "y")]}
        with self.assertRaisesRegex(ValueError, "extra"):
            composition_scope("1/a", sources, self.base, plan)

    async def test_composition_code_returns_offered_repairs_and_a_known_audit(self):
        rows = [{"id": key, "gain": 1} for key in ("r1c1", "r1c2")]
        self.assertEqual((await composition_choice(COMPOSITION_POLICY, rows))["repairs"], ["r1c1", "r1c2"])
        for answer in ('{"repairs": ["r1c1", "r1c1"], "audit": "joint"}', '{"repairs": [], "audit": "joint"}',
                       '{"repairs": ["r1c1"], "audit": "none"}', '{"repairs": ["r1c1"]}', '["r1c1"]', '{"repairs": ["r1c1"], "audit": []}'):
            with self.subTest(answer), self.assertRaises(CodeStepError):
                await composition_choice(f"def run(repairs):\n    return {answer}\n", rows)


if __name__ == "__main__":
    unittest.main()
