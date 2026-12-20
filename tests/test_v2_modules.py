"""v2.1 through the real graph: Layer 2 picks one module from development evidence and the next phase uses it.

Role replies are fixed, so these tests show that decisions change and gates hold. They say nothing about a real model.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock

from rsi.__main__ import optimizer_version, review
from rsi.cases import PLANNING_POLICY, planning_order, planning_rows, review_repair
from rsi.composition import COMPOSITION_POLICY, compose_candidate, composition_choice, composition_scope
from rsi import model
from rsi.model import AzureModel
from rsi.sandbox import CodeStepError
from rsi.store import Store
from rsi.v2 import CONTRACT_INPUTS, MODULES, _diff, _sha256, cost_saving, decisions, layer2, run_v2, validate_v2
from rsi.workflow import build_graph, comparison, digest
from tests.test_extended_graph import replace
from tests.test_workflow import RoleFixture

ROOT = Path(__file__).resolve().parents[1]
JOINT = COMPOSITION_POLICY.replace('"separate"', '"joint"')
# Tries the latest plan first wherever the stated dependencies allow it.
LATEST = """def run(plans):
    order, left = [], list(plans)
    while left:
        plan = next(p for p in reversed(left) if all(key in order for key in p["after"]))
        order.append(plan["id"])
        left.remove(plan)
    return order
"""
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


def propose(module, after, before=None, **changes):
    """Replace `before` (by default the whole current function) with `after`."""
    def reply(p):
        current = p["modules"].get(module, {"version": 0, "source_sha256": "", "source": "x", "incidents": []})
        return {"module": module, "base_version": current["version"], "base_sha256": current["source_sha256"],
                "before": current["source"] if before is None else before, "after": after,
                "incidents": [row["id"] for row in current["incidents"]], "hypothesis": "cause", "expected_effect": "gain",
                "regression_risk": "loss", "falsifier": "no gain", **changes}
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


class Clash(Marks):
    """Every repair rewrites the first step for its own mark, so no two of them can be merged."""

    async def __call__(self, role, p):
        if role == "R3" and p.get("mode") == "details":
            return {"items": [{"claim": "A mark is doubled", "evidence": "two marks", "alternative": "intended",
                               "need": "format", "step": "dash"}]}
        if role == "R7" and p.get("mode") == "patch":
            before = p["pipeline"]["steps"][1]
            mark = next(mark for mark in MARKS.values() if mark * 2 in p["actual_output"])
            return {"edits": [{"index": 1, "before": before, "after": {**before, "arg": json.dumps([mark * 2, mark])}}],
                    "check": "single mark", "reason": "collapse"}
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
        installed = ROOT / "rsi/policies/composition.py"
        stat = installed.stat()
        record, call, _ = await run(Marks, propose("composition", '"joint"', '"separate"'), USER, [BENCH])
        self.assertEqual((installed.stat().st_mtime_ns, installed.read_text()), (stat.st_mtime_ns, COMPOSITION_POLICY))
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
        self.assertEqual(bench["decisions"], {"module": "composition", "current": 1, "proposed": 1, "matched": 1,
                                              "mismatched": 0, "changed": 1, "unattributed": 0})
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
        self.assertFalse({"before_source", "after_source", "diff"} & summary["changes"][0].keys())
        # The record identifies both sources and every check they went through; the full review holds the edit itself.
        self.assertEqual((change["file"], change["before_sha256"], change["after_sha256"]),
                         ("rsi/policies/composition.py", _sha256(COMPOSITION_POLICY), _sha256(JOINT)))
        self.assertEqual(change["verification"], [{"stage": stage, "status": "passed"}
                                                  for stage in ("edit", "static", "contract", "replay", "benchmark")])
        self.assertEqual(state["policies"]["composition"]["source"], JOINT)
        self.assertIn('+    return {"repairs": [r["id"] for r in order], "audit": "joint"}',
                      review(record, full=True)["checkpoint"]["v2"]["changes"][0]["diff"])
        self.assertEqual(change["replay"][0]["proposed"], {"repairs": ["r1c1", "r1c2", "r1c3"], "audit": "joint"})
        self.assertNotIn("merge", incident)

    async def test_planning_order_is_adopted_after_a_phase_without_any_selection(self):
        record, call, _ = await run(Orders, propose("planning", LATEST), ORDER_USER, [ORDER_BENCH])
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

        def without_base(p):
            return {k: v for k, v in propose("composition", JOINT)(p).items() if k != "base_sha256"}
        # Answers that follow the contract on every recorded input of this run, but not in general.
        unstable = JOINT.replace("for r in order]", "for r in order if r['id'] in {x['id'] for x in repairs}]").replace(
            "order = sorted(repairs, key=lambda r: -r[\"gain\"])", "order = [r for i in {x['id'] for x in repairs} for r in repairs if r['id'] == i]")
        by_id = JOINT.replace("    order", "    assert repairs[0]['id'] == 'r1c1'\n    order")
        invalid = {
            "other module's evidence": (selection_evidence, "edit"),
            "no evidence": (propose("composition", JOINT, incidents=[]), "edit"),
            "module without a decision": (propose("planning", LATEST), "edit"),
            "unknown module": (propose("evaluator", JOINT), "edit"),
            "no falsifier": (propose("composition", JOINT, falsifier=" "), "edit"),
            "full source": (propose("composition", JOINT, source=JOINT), "edit"),
            "path": (propose("composition", JOINT, file="rsi/v2.py"), "edit"),
            "no base": (without_base, "edit"),
            "stale version": (propose("composition", JOINT, base_version=1), "edit"),
            "other source": (propose("composition", JOINT, base_sha256=_sha256(JOINT)), "edit"),
            "no match": (propose("composition", "x", '"together"'), "edit"),
            "several matches": (propose("composition", "x", "order"), "edit"),
            "overlapping matches": (propose("composition", " ", "   "), "edit"),
            "empty match": (propose("composition", "x", ""), "edit"),
            "no change": (propose("composition", '"separate"', '"separate"'), "edit"),
            "forbidden code": (propose("composition", "import os\n" + JOINT), "static"),
            "another function": (propose("composition", JOINT + "\ndef helper(x):\n    return x\n"), "static"),
            "a constant outside run": (propose("composition", "LIMIT = 2\n" + JOINT), "static"),
            "invented repair": (propose("composition", JOINT.replace('r["id"] for', '"r9c9" for')), "contract"),
            "only known ids": (propose("composition", by_id), "contract"),
            "changing answer": (propose("composition", unstable), "contract"),
        }
        cases = {"abstains": (lambda p: {"module": None, "reason": "No clear cause"}, "skipped", "abstained", None),
                 "same decisions": (propose("composition", COMPOSITION_POLICY + "\n# same\n"), "rejected", "decision_unchanged", "replay"),
                 **{name: (reply, "rejected", "invalid_proposal", stage) for name, (reply, stage) in invalid.items()}}
        for name, (reply, status, outcome, stage) in cases.items():
            with self.subTest(name):
                record, call, arms = await run(Marks, reply, USER, [BENCH])
                [change] = record["checkpoint"]["v2"]["changes"]
                self.assertEqual((change["status"], change["outcome"]), (status, outcome), change["reason"])
                self.assertEqual((arms, len(proposals(call))), ([], 1))
                self.assertEqual([row["stage"] for row in change.get("verification", []) if row["status"] != "passed"],
                                 [stage] if stage else [])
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
        # The code accepts every contract, replayed and benchmarked input. Phase 2 starts with the third case's repair.
        broken = JOINT.replace("def run(repairs):\n", "def run(repairs):\n    assert repairs[0]['id'] != 'r1c3'\n")
        user = project("user-r", ["a--", "h--", "b..", "c!!"], ["d--..!!"])
        record, _, _ = await run(Marks, propose("composition", broken), user, [BENCH])
        state = record["checkpoint"]["v2"]
        second = record["checkpoint"]["rounds"][0]["composition"]
        self.assertIn("policy code failed", second["policy"]["error"])
        self.assertEqual([row["status"] for row in state["changes"]], ["adopted", "rolled_back"])
        self.assertEqual((state["policies"]["composition"], second["audit"]), ({"version": 0, "source": COMPOSITION_POLICY}, "separate"))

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
                record, _, arms = await run(Orders, propose("planning", LATEST), ORDER_USER, [ORDER_COST], rounds=2,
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

    async def test_a_repair_no_changed_order_explains_cannot_justify_promotion(self):
        class Single(Orders):
            """The y-- case gets one plan, so it has no order to decide."""
            better = False

            async def __call__(self, role, p):
                reply = await super().__call__(role, p)
                if role == "R3" and p.get("mode") == "details" and "y--" in json.dumps(p["case"]):
                    reply["items"] = reply["items"][:1]
                return reply

        class Drift(Single):
            """Only the y-- repair differs between the arms, and the proposed arm's is the right one."""
            async def __call__(self, role, p):
                reply = await super().__call__(role, p)
                if role == "R7" and p.get("mode") == "patch":
                    reply["edits"][0]["after"]["arg"] = json.dumps(
                        ["--", "-" if "y--" in json.dumps(p) and self.better else ""])
                return reply

        class Wired(Drift):
            """The y-- case keeps two plans, and the proposed code leaves their order as it was."""
            async def __call__(self, role, p):
                if role == "R3" and p.get("mode") == "details" and "y--" in json.dumps(p["case"]):
                    reply = await Orders.__call__(self, role, p)
                    reply["items"][0]["need"] = "wiring"
                    return reply
                return await super().__call__(role, p)

        def better(world):
            return type(world.__name__, (world,), {"better": True})

        guarded = LATEST.replace("    order, left", '    if any(p["need"] == "wiring" for p in plans):\n'
                                 '        return [p["id"] for p in plans]\n    order, left')
        task = {**project("nocause", ["x--", "y--"], ["a-9--"]), "meta_modules": ["planning"]}
        # The x-- order changes and leaves the same repair in both arms; only the y-- repair decides the held-back case.
        for world, source, expected in ((Drift, LATEST, ("held", "unverified", "unverified", 1)),
                                        (Wired, guarded, ("held", "unverified", "unverified", 1)),
                                        (Single, LATEST, ("adopted", "quality_improved", "improved", 0))):
            with self.subTest(world.__name__):
                arms = iter((better(world), world))
                record, _, _ = await run(Orders, propose("planning", source), ORDER_USER, [task],
                                         arm=lambda arms=arms: next(arms)())
                [change] = record["checkpoint"]["v2"]["changes"]
                [bench] = change["benchmark"]
                self.assertEqual((change["status"], change["outcome"], bench["status"], bench["decisions"]["unattributed"]),
                                 expected, bench)
                self.assertEqual(bench["decisions"]["changed"], 1)
                self.assertEqual(record["checkpoint"]["v2"]["policies"]["planning"]["version"], int(world is Single))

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


class ActualMergeTest(unittest.IsolatedAsyncioTestCase):
    """A composition choice is a decision only through the merge that reaches an audit."""

    async def test_repairs_that_cannot_be_merged_are_diagnosed_but_not_offered(self):
        record, call, _ = await run(Clash, lambda p: {"module": None}, USER, [BENCH])
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertEqual(record["checkpoint"]["v2"]["phases"][0]["round_log"][0]["composition"]["status"], "kept")
        self.assertEqual((change["diagnosis"]["decisions"]["composition"], change["diagnosis"]["testable"]), (1, {"selection": 1}))
        self.assertEqual(set(proposals(call)[0]["modules"]), {"selection"})

    async def test_an_audit_mode_that_never_ran_is_no_changed_decision_on_a_benchmark(self):
        record, _, _ = await run(Marks, propose("composition", JOINT), USER, [BENCH], arm=Clash)
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertEqual(change["benchmark"][0]["decisions"], {"module": "composition", "current": 1, "proposed": 1,
                                                               "matched": 1, "mismatched": 0, "changed": 0, "unattributed": 0})
        self.assertEqual((change["outcome"], change["verification"][-1]), ("unverified", {"stage": "benchmark", "status": "held"}))

    def decision(self, repairs, order):
        """`repairs` maps a case to the step texts its candidate changes; every candidate starts from the same pipeline."""
        base = {"steps": [{"id": "a", "op": "select", "sources": ["input"], "arg": "text"},
                          replace("b", "a", "1", "1"), replace("c", "b", "1", "1")]}
        cases = []
        for case, edits in repairs.items():
            candidate = {"steps": [{**s, "arg": edits.get(s["id"], s["arg"])} for s in base["steps"]]}
            cases.append({"case_id": case, "route": "change", "candidate": candidate,
                          "repair_origin": {"parent": base, "candidate_id": digest(candidate)}})
        ids = {f"r1c{n}": f"1/{case}" for n, case in enumerate(repairs, 1)}
        policy = {"offered": [{"id": key, "conflicts_with": []} for key in ids], "sources": ids,
                  "chosen": {"repairs": order, "audit": "separate"}}
        [found] = decisions(1, [{"round": 1, "cases": cases, "composition": {"status": "kept", "policy": policy}}])["composition"]
        return found

    async def test_alternatives_follow_the_real_merge(self):
        one, two, other = {"b": '["1", "2"]'}, {"b": '["1", "3"]'}, {"c": '["1", "4"]'}
        self.assertEqual(self.decision({"x": one, "y": two}, ["r1c1", "r1c2"])["alternatives"], [])
        # One candidate that repairs two cases is still one candidate.
        self.assertEqual(self.decision({"x": one, "y": one}, ["r1c1", "r1c2"])["alternatives"], [])
        # The merge of a repair with one that contains it was already compared.
        self.assertEqual(self.decision({"x": one, "y": {**one, **other}}, ["r1c1", "r1c2"])["alternatives"], [])
        self.assertEqual(self.decision({"x": one, "y": two, "z": other}, ["r1c1", "r1c2", "r1c3"])["alternatives"],
                         [{"repairs": ["r1c1", "r1c2", "r1c3"], "audit": "joint"}, {"repairs": ["r1c2", "r1c1", "r1c3"], "audit": "separate"}])
        # The chosen answer reached no audit, although the same input allowed one.
        self.assertEqual(self.decision({"x": one, "y": two, "z": other}, ["r1c1", "r1c2"])["alternatives"][0],
                         {"repairs": ["r1c1", "r1c2", "r1c3"], "audit": "separate"})

    async def test_another_order_of_compatible_repairs_is_no_change(self):
        found = self.decision({"x": {"b": '["1", "2"]'}, "y": {"c": '["1", "4"]'}}, ["r1c1", "r1c2"])
        call = Phases(propose("composition", 'r["gain"]', '-r["gain"]'))
        for gain, row in enumerate(found["offered"], 1):
            row["gain"] = gain
        rounds = [{"round": 1, "cases": [], "candidates": {}}]
        policies = {name: {"version": 0, "source": source} for name, (source, _) in MODULES.items()}
        with mock.patch("rsi.v2.decisions", return_value={"composition": [found]}):
            change = await layer2(call, policies, {"phase": 1, "stop": "round_limit"}, rounds, [BENCH], Marks, 1, 2, 0)
        self.assertEqual((change["outcome"], change["verification"][-1]["stage"]), ("decision_unchanged", "replay"), change["reason"])


class PolicySourceTest(unittest.IsolatedAsyncioTestCase):
    async def test_installed_sources_pass_the_contract_inputs(self):
        for name, (source, choose) in MODULES.items():
            self.assertEqual(Path(ROOT, f"rsi/policies/{name}.py").read_text(), source)
            for offered in CONTRACT_INPUTS[name]:
                with self.subTest(name, size=len(offered)):
                    await choose(source, offered)

    async def test_contract_inputs_have_the_fields_of_recorded_inputs(self):
        found = {}
        for world, manifest in ((Marks, USER), (Orders, ORDER_USER)):
            record, _, _ = await run(world, None, manifest, [], phases=1)
            for name, rows in decisions(1, record["checkpoint"]["rounds"]).items():
                found.update({name: row["offered"][0] for row in rows})
        for name, inputs in CONTRACT_INPUTS.items():
            self.assertEqual({frozenset(row) for offered in inputs for row in offered}, {frozenset(found[name])})

    async def test_planning_contract_includes_dependencies(self):
        choose = MODULES["planning"][1]
        with self.assertRaisesRegex(CodeStepError, "after"):
            for offered in CONTRACT_INPUTS["planning"]:
                await choose(REVERSED, offered)

    def test_the_recorded_diff_rebuilds_the_edited_source(self):
        file = "rsi/policies/composition.py"
        for name, before, after in (("edit", COMPOSITION_POLICY, JOINT), ("no last newline", COMPOSITION_POLICY, JOINT.rstrip("\n")),
                                    ("newline restored", COMPOSITION_POLICY.rstrip("\n"), JOINT),
                                    ("separators", COMPOSITION_POLICY, JOINT + "# a\x0cb\u2028c\n")):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                path = Path(d, file)
                path.parent.mkdir(parents=True)
                path.write_text(before, newline="")
                subprocess.run(["git", "apply", "-"], input=_diff(file, before, after).encode(), cwd=d, check=True,
                               env={**os.environ, "GIT_CEILING_DIRECTORIES": str(Path(d).parent)})
                self.assertEqual(path.read_bytes(), after.encode())

    def test_each_policy_file_is_part_of_the_optimizer_version(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(ROOT / "rsi", Path(d, "rsi"), ignore=shutil.ignore_patterns("__pycache__"))
            for name in ("requirements.txt", "constraints.txt"):
                shutil.copy(ROOT / name, d)
            with mock.patch("rsi.__main__.PROMPT_DIR", Path(d, "rsi/prompts")):
                seen = {optimizer_version()}
                for name in (*(f"policies/{module}.py" for module in MODULES), "composition.py", "v2.py", "policy_memory.py", "prompts/V2_R6.md"):
                    with Path(d, "rsi", name).open("a") as file:
                        file.write("# changed\n")
                    seen.add(optimizer_version())
        self.assertEqual(len(seen), 8)

    def test_every_module_a_run_executes_is_part_of_the_optimizer_version(self):
        # Converting input before a run, presenting runs and the benchmark tool are not part of a run.
        outside = {"__init__.py", "importer.py", "casefile.py", "report.py", "research_report.py", "dashboard.py",
                   "scenario_benchmark.py"}
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(ROOT / "rsi", Path(d, "rsi"), ignore=shutil.ignore_patterns("__pycache__"))
            for name in ("requirements.txt", "constraints.txt"):
                shutil.copy(ROOT / name, d)
            with mock.patch("rsi.__main__.PROMPT_DIR", Path(d, "rsi/prompts")):
                for path in sorted(Path(d, "rsi").glob("*.py")):
                    before = optimizer_version()
                    with path.open("a") as file:
                        file.write("# changed\n")
                    with self.subTest(path.name):
                        self.assertEqual(optimizer_version() == before, path.name in outside)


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
        self.lose = None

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
            if self.lose:
                self.lose()
            return {"items": [{"id": row["id"], "status": self.status, "reason": "The summary was held only for that test",
                               "released_paths": row["plan"]["release_paths"]} for row in p["items"]]}
        return {"items": [{"id": "i1", "status": "reflected", "reason": "right"}], "side_effects": []}

    async def compose(self, freeze, **changes):
        sources = {"1/a": self.source("a", "route", [freeze]), "1/b": self.source("b", "summary")}
        sources["1/a"]["case"]["items"][0]["repair_plan"].update(changes)
        runs = {key: {"output": "new", "trace": [{"id": "summary", "op": "llm", "output": "new"},
                                                {"id": "route", "op": "llm", "output": "new"}],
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

    async def test_a_release_review_that_never_arrived_decides_nothing(self):
        def lost():
            raise RuntimeError("connection reset")
        cases = [{"case_id": case_id, "route": "change", "candidate": self.source(case_id, step)["candidate"],
                  "repair_origin": {"parent": self.base, "candidate_id": step}} for case_id, step in (("a", "route"), ("b", "summary"))]
        for name, lose in (("lost", lost), ("incomplete", lambda: model._content({"model": "stub", "status": "incomplete"}, "stub"))):
            with self.subTest(name):
                self.lose = lose
                report, arms = await self.compose(self.freeze)
                self.assertEqual((report["status"], arms), ("withheld", {}))
                [incident] = decisions(1, [{"round": 1, "cases": cases, "candidates": {}, "composition": report}])["composition"]
                self.assertTrue(incident["uncertain"])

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
