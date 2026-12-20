"""v2.4: verified module changes of finished runs inform, and never replace, the checks of a run on another task.

Every source is a real v2 run with fixed role replies. These tests show which evidence is used and which gates hold.
"""
import argparse
import contextlib
import json
import os
import sqlite3
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock

from rsi.__main__ import review, run_two_layer
from rsi.model import AzureModel
from rsi.optimization_layers import resolve_layers
from rsi.policy_memory import check_policy_memory, load_policy_memory
from rsi.store import Store
from rsi.v2 import fingerprint, incident_pattern, overlaps, replay_v2, run_v2
from rsi.workflow import digest
from tests.test_v2 import BENCH as SELECT_BENCH, SMALLEST, USER as SELECT_USER, World, task as select_task
from tests.test_v2_modules import (BENCH, JOINT, LATEST, ORDER_BENCH, ORDER_COST, ORDER_USER, ROOT, USER, Marks, Orders, project,
                                   proposals, propose)

SECRET = "A hypothesis with words from the other project"
PLAN_TARGET = project("second-user", ["k--"], ["l--"])
PLAN_BENCH = project("second-bench", ["m--"], ["n--"])
MERGE_TARGET = project("second-marks", ["k--", "l..", "m!!"], ["n--..!!"])
MERGE_BENCH = project("second-marks-bench", ["o--", "p.."], ["q--.."])


ROLES_TASK = project("roles-task", ["y--"], ["z--"])


def optimas(data, check=None):
    """The task with a role search that is validated on `check`, or on the built-in project."""
    if check is not None:  # Without a source_id the case IDs must differ too.
        check = {**check, **{split: [{**case, "id": f"roles-{case['id']}"} for case in check[split]] for split in ("dev", "final")}}
    return {**data, "rsi_model_search": ["one", "two"],
            "optimization_layers": {"optimas": True if check is None else {"validation_project": check}}}


class FirstIsRight(Orders):
    """The opposite task: the repair listed first is the correct one, so trying the latest first does harm."""

    async def __call__(self, role, p):
        reply = await super().__call__(role, p)
        if role == "R7" and p.get("mode") == "patch":
            new = "-" if p["authorized_item"]["id"] == "i1" else ""
            reply["edits"][0]["after"]["arg"] = json.dumps(["--", new])
        return reply


def reuse(**changes):
    """Take the first offered edit, as a model that follows POLICY_TRANSFER.md would."""
    def reply(p):
        row = next(row for row in p["transfer"] if "reuse_id" in row)
        current = p["modules"][row["module"]]
        return {"module": row["module"], "base_version": current["version"], "base_sha256": current["source_sha256"],
                "reuse_id": row["reuse_id"], "incidents": [effect["incident"] for effect in row["decisions"]],
                "hypothesis": "same cause", "expected_effect": "gain", "regression_risk": "loss", "falsifier": "no gain", **changes}
    return reply


def abstain(p):
    return {"module": None, "reason": "no case"}


class PolicyMemoryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "runs.sqlite")
        self.store = Store(self.path)
        self.addCleanup(self.store.close)

    async def run_v2(self, world, manifest, tasks, *, sources=(), arm=None, phases=2):
        memory = await load_policy_memory(self.store, sources, manifest, tasks) if sources else None
        record = self.store.begin(manifest["project"], manifest, {})
        return await run_v2(world, manifest, self.store, record, phases=phases, rounds=1, tasks=tasks,
                            bench_call=arm or type(world), memory=memory)

    async def planning_source(self, n=1, bench=ORDER_BENCH, arm=Orders, after=LATEST):
        manifest = ORDER_USER if n == 1 else project(f"order-user-{n}", [f"a{n}--"], [f"b{n}--"])
        record = await self.run_v2(Orders(propose("planning", after, hypothesis=SECRET)), manifest, [bench], arm=arm)
        return record["id"]

    def edit(self, run_id, change=None, **columns):
        """Alter a stored run behind the program's back."""
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:
            checkpoint = json.loads(db.execute("SELECT checkpoint FROM runs WHERE id=?", (run_id,)).fetchone()[0])
            if change:
                change(checkpoint)
            for name, value in {"checkpoint": json.dumps(checkpoint), **columns}.items():
                db.execute(f"UPDATE runs SET {name}=? WHERE id=?", (value, run_id))

    async def test_the_documented_example_reuses_the_patch_on_new_inputs(self):
        def example(name):
            return json.loads((ROOT / "examples" / f"{name}.json").read_text())

        # Use the same per-stage repair fixture on the four independent example manifests.
        marks = {"dash": "-", "star": "*", "tilde": "~", "slash": "/", "pipe": "|", "dot": ".", "plus": "+",
                 "colon": ":", "hash": "#"}
        with mock.patch.dict("tests.test_v2_modules.MARKS", marks, clear=True):
            source = await self.run_v2(Marks(propose("composition", JOINT)), example("v2-voucher"), [example("meta-flight")])
            target = await self.run_v2(Marks(reuse()), example("v2-tracks"), [example("meta-samples")], sources=[source["id"]])
        for record in (source, target):
            cp = record["checkpoint"]
            [change] = cp["v2"]["changes"]
            self.assertEqual(change["outcome"], "quality_improved")
            self.assertEqual([phase["dev_mean_score"] for phase in cp["v2"]["phases"]], [0.5, 1])
            self.assertEqual(cp["rounds"][0]["composition"]["audit"], "joint")
            self.assertEqual(cp["final"]["comparison"]["mean_gain"], 0.75)
        self.assertEqual(change["reuse_id"], change["transfer"][0]["reuse_id"])
        self.assertEqual(change["after_sha256"], source["checkpoint"]["v2"]["changes"][0]["after_sha256"])

    async def test_an_edit_of_each_module_transfers_and_is_verified_again(self):
        select_target = select_task("second-select", "xzp", ["z5", "z6", "z7", "p8", "p9", "x1"], ["x2"], ["x3"])
        select_bench = select_task("second-select-bench", "pq", ["p5", "p6", "q9"], ["q1", "q2"], ["q4"])
        for module, world, source, target, after in (
                ("planning", Orders, (ORDER_USER, ORDER_BENCH), (PLAN_TARGET, PLAN_BENCH), LATEST),
                ("composition", Marks, (USER, BENCH), (MERGE_TARGET, MERGE_BENCH), JOINT),
                ("selection", World, (SELECT_USER, SELECT_BENCH), (select_target, select_bench), SMALLEST)):
            with self.subTest(module):
                first = world(SMALLEST) if world is World else world(propose(module, after, hypothesis=SECRET))
                old = await self.run_v2(first, source[0], [source[1]])
                kept = self.store.get(old["id"])
                call = Marks(reuse()) if world is Marks else Orders(reuse()) if world is Orders else World(SMALLEST)
                if world is World:
                    plain = call.__class__.__call__

                    class Reusing(World):
                        async def __call__(self, role, p):
                            if role == "POLICY":
                                self.calls.append((role, p))
                                return reuse()(p)
                            return await plain(self, role, p)
                    call = Reusing()
                record = await self.run_v2(call, target[0], [target[1]], sources=[old["id"]], arm=world)
                [change] = record["checkpoint"]["v2"]["changes"]
                self.assertEqual((change["status"], change["outcome"], change["module"]), ("adopted", "quality_improved", module),
                                 change["reason"])
                self.assertEqual([row["stage"] for row in change["verification"]], ["edit", "static", "contract", "replay", "benchmark"])
                self.assertGreater(change["benchmark"][0]["decisions"]["changed"], 0)
                self.assertEqual(record["checkpoint"]["v2"]["policies"][module], {"version": 1, "source": after})
                self.assertEqual(self.store.get(old["id"]), kept)
                [payload] = proposals(call)
                [row] = payload["transfer"]
                self.assertEqual((row["improved_tasks"], row["regressed_tasks"], row["rolled_back"]), (1, 0, 0))
                self.assertTrue(all(effect["current"] != effect["earlier_edit"] for effect in row["decisions"]))
                self.assertEqual(payload["history"], [])
                # Neither the names, IDs, text, code nor words of the other run reach the proposer.
                seen = json.dumps(payload)
                texts = [case["input"]["text"] for data in source for split in ("design", "dev", "final") for case in data.get(split, [])]
                for text in (old["id"], source[0]["project"], source[1]["project"], SECRET, "A smaller repair",
                             json.dumps(after)[1:-1], change["after_sha256"], *(json.dumps(text) for text in texts)):
                    self.assertNotIn(text, seen)
                # The reviewer sees where the offered edit came from and what became of it.
                shown = review(record)["v2"]
                self.assertEqual(shown["changes"][0]["transfer"], [{"run_id": old["id"], "phase": 1, "module": module, "use": "offered",
                                                                    "reuse_id": change["reuse_id"]}])
                self.assertEqual(shown["policy_memory"]["edits"][0]["use"], "reusable")
                self.assertNotIn("after_source", json.dumps(shown))

    async def test_a_transferred_edit_that_fails_on_the_new_tasks_is_rejected_and_becomes_a_warning(self):
        good = await self.planning_source()
        record = await self.run_v2(Orders(reuse()), PLAN_TARGET, [PLAN_BENCH], sources=[good], arm=FirstIsRight)
        state = record["checkpoint"]["v2"]
        self.assertEqual((state["changes"][0]["status"], state["changes"][0]["benchmark"][0]["status"]), ("rejected", "regressed"))
        self.assertEqual(state["policies"]["planning"]["version"], 0)
        # Alone, the regression can only warn. Together with the gain it qualifies the offer.
        for n, (sources, counts, offered) in enumerate((([record["id"]], (0, 1), False), ([good, record["id"]], (1, 1), True))):
            with self.subTest(offered=offered):
                call = Orders(abstain)
                target = project(f"third-{n}", [f"r{n}--"], [f"s{n}--"])
                await self.run_v2(call, target, [project(f"third-bench-{n}", [f"t{n}--"], [f"u{n}--"])], sources=sources)
                [row] = proposals(call)[0]["transfer"]
                self.assertEqual(((row["improved_tasks"], row["regressed_tasks"]), "reuse_id" in row), (counts, offered))
        # What a source had itself inherited stays off limits for a later run.
        with self.assertRaisesRegex(ValueError, "shares"):
            await load_policy_memory(self.store, [record["id"]], project("fourth", ["a--"], ["v--"]), [])

    async def test_a_rolled_back_edit_is_a_warning(self):
        broken = JOINT.replace("def run(repairs):\n", "def run(repairs):\n    assert repairs[0]['id'] != 'r1c3'\n")
        user = project("user-r", ["a--", "h--", "b..", "c!!"], ["d--..!!"])
        old = await self.run_v2(Marks(propose("composition", broken)), user, [BENCH])
        call = Marks(abstain)
        record = await self.run_v2(call, MERGE_TARGET, [MERGE_BENCH], sources=[old["id"]])
        [row] = proposals(call)[0]["transfer"]
        self.assertEqual((row["rolled_back"], row["improved_tasks"], "reuse_id" in row), (1, 0, False))
        self.assertEqual(record["checkpoint"]["v2"]["policy_memory"]["edits"][0]["use"], "warning")

    async def test_an_edit_of_the_version_a_rollback_restored_replays_and_is_a_source(self):
        broken = JOINT.replace("def run(repairs):\n", "def run(repairs):\n    assert repairs[0]['id'] != 'r1c3'\n")
        user = project("user-r", ["a--", "h--", "b..", "c!!", "k--x", "m..x", "n!!x"], ["d--..!!"])
        # Phase 1 adopts the broken code, phase 2 restores version 0 and adopts its replacement as version 2.
        world = Marks(lambda p: propose("composition", JOINT if p["history"] else broken)(p))
        old = await self.run_v2(world, user, [BENCH], phases=3)
        changes = old["checkpoint"]["v2"]["changes"]
        self.assertEqual([(row["status"], row["from_version"]) for row in changes],
                         [("adopted", 0), ("rolled_back", 1), ("adopted", 0)])
        self.assertEqual([row["result"] for row in await replay_v2(old["checkpoint"])], ["changed", "unavailable", "changed"])
        memory = await load_policy_memory(self.store, [old["id"]], MERGE_TARGET, [MERGE_BENCH])
        self.assertEqual([(edit["phase"], edit["use"]) for edit in memory["edits"]], [(1, "warning"), (2, "reusable")])
        # A phase restored to another version than the edit's base is still a mismatch.
        changes[2]["from_version"] = 1
        self.assertEqual((await replay_v2(old["checkpoint"]))[2]["result"], "mismatch")

    async def test_one_benchmark_counts_once_and_equal_effects_are_one_entry(self):
        renamed = {**ORDER_BENCH, "project": "renamed-bench"}
        sources = [await self.planning_source(1), await self.planning_source(2, renamed),
                   await self.planning_source(3, project("other-bench", ["w--"], ["x--"]), after=LATEST + "# same effect\n")]
        call = Orders(abstain)
        record = await self.run_v2(call, PLAN_TARGET, [PLAN_BENCH], sources=sources)
        [row] = proposals(call)[0]["transfer"]
        self.assertEqual(row["improved_tasks"], 2)
        self.assertEqual(sorted(entry["use"] for entry in record["checkpoint"]["v2"]["changes"][0]["transfer"]),
                         ["evidence", "evidence", "offered"])
        with mock.patch("rsi.v2.MAX_TRANSFERS", 0):
            call = Orders(abstain)
            record = await self.run_v2(call, {**PLAN_TARGET, "project": "limited"}, [PLAN_BENCH], sources=sources)
        self.assertNotIn("transfer", proposals(call)[0])
        self.assertEqual({entry["reason"] for entry in record["checkpoint"]["v2"]["changes"][0]["transfer"]}, {"over_limit"})

    async def test_without_fitting_evidence_the_request_is_the_same_as_without_memory(self):
        source = await self.planning_source()
        payloads = []
        for sources in ((), [source]):
            call = Marks(abstain)
            # This task has no planning decision, so nothing of the source applies.
            record = await self.run_v2(call, {**MERGE_TARGET, "project": f"marks-{len(payloads)}"}, [MERGE_BENCH], sources=sources)
            payloads.append(proposals(call))
        self.assertEqual(*payloads)
        self.assertEqual(record["checkpoint"]["v2"]["changes"][0]["transfer"][0]["reason"], "no_matching_incident")
        # Without the option nothing of another run is looked up or recorded.
        with mock.patch("rsi.v2._transfers", side_effect=AssertionError("memory")):
            record = await self.run_v2(Orders(abstain), PLAN_TARGET, [PLAN_BENCH])
        self.assertNotIn("transfer", record["checkpoint"]["v2"]["changes"][0])
        self.assertNotIn("policy_memory", record["checkpoint"]["v2"])
        self.assertIn("provenance", record["checkpoint"]["v2"])

    async def test_an_invalid_reuse_spends_no_benchmark(self):
        source = await self.planning_source()
        fresh = propose("planning", LATEST)
        for n, (name, reply) in enumerate({
                "unknown id": reuse(reuse_id="0" * 16), "no text": reuse(reuse_id=["x"]), "other module": reuse(module="selection"),
                "other incident": reuse(incidents=["phase1.r9c1.planning"]), "no incident": reuse(incidents=[]),
                "other version": reuse(base_version=1), "other source": reuse(base_sha256="0" * 64),
                "both choices": reuse(before="x", after="y"), "edit with id": lambda p: {**fresh(p), "reuse_id": "x"}}.items()):
            with self.subTest(name):
                arm = mock.Mock(side_effect=AssertionError("benchmark"))
                target = {**PLAN_TARGET, "project": f"target-{n}"}
                record = await self.run_v2(Orders(reply), target, [PLAN_BENCH], sources=[source], arm=arm)
                [change] = record["checkpoint"]["v2"]["changes"]
                self.assertEqual((change["outcome"], change["verification"]), ("invalid_proposal", [{"stage": "edit", "status": "failed"}]))
        # An id means nothing in a request that offered none, and a fresh edit stays possible beside an offer.
        record = await self.run_v2(Orders(lambda p: {**fresh(p), "reuse_id": "x"}), {**PLAN_TARGET, "project": "none"}, [PLAN_BENCH])
        self.assertEqual(record["checkpoint"]["v2"]["changes"][0]["outcome"], "invalid_proposal")
        record = await self.run_v2(Orders(fresh), {**PLAN_TARGET, "project": "fresh"}, [PLAN_BENCH], sources=[source])
        self.assertEqual(record["checkpoint"]["v2"]["changes"][0]["status"], "adopted")
        self.assertNotIn("reuse_id", record["checkpoint"]["v2"]["changes"][0])

    async def test_reuse_id_is_bound_to_the_decision_input_not_just_the_incident_name(self):
        source = await self.planning_source()
        initial = Orders(abstain)
        await self.run_v2(initial, PLAN_TARGET, [PLAN_BENCH], sources=[source])
        saved = reuse()(proposals(initial)[0])
        # A new round also has phase1.r1c1.planning, but its starting pipeline differs.
        target = project("different-parent", ["r--"], ["s--"])
        target["pipeline"]["steps"][-1]["arg"] = json.dumps(["??", "??"])
        call = Orders(lambda p: saved)
        record = await self.run_v2(call, target, [PLAN_BENCH], sources=[source])
        offered = reuse()(proposals(call)[0])
        self.assertEqual(offered["incidents"], saved["incidents"])
        self.assertNotEqual(offered["reuse_id"], saved["reuse_id"])
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertEqual(change["outcome"], "invalid_proposal")
        self.assertNotIn("benchmark", change)

    async def test_preloaded_evidence_cannot_be_used_with_its_own_benchmark(self):
        source = await self.planning_source()
        memory = await load_policy_memory(self.store, [source], PLAN_TARGET, [PLAN_BENCH])
        record = self.store.begin(PLAN_TARGET["project"], PLAN_TARGET, {})
        call = Orders(reuse())
        with self.assertRaisesRegex(ValueError, "tasks"):
            await run_v2(call, PLAN_TARGET, self.store, record, phases=2, rounds=1,
                         tasks=[ORDER_BENCH], bench_call=Orders, memory=memory)
        self.assertEqual(call.calls, [])

    async def test_sources_that_cannot_be_trusted_are_refused(self):
        source = await self.planning_source()
        good = self.store.get(source)

        def v2(change):
            return lambda cp: change(cp["v2"])
        altered = {
            "predates": (v2(lambda s: s.pop("provenance")), {}), "not a v2 run": (lambda cp: cp.pop("v2"), {}),
            "final evaluation": (lambda cp: cp["final"].update(status="budget_exhausted"), {}),
            "status is running": (None, {"status": "running"}), "status is rejected": (None, {"status": "rejected"}),
            "status is superseded": (None, {"status": "superseded"}),
            "own record": (v2(lambda s: s["changes"][0].update(after_source=LATEST + "# x\n")), {}),
            "task record": (v2(lambda s: s["provenance"]["target"].update(inputs=[])), {}),
            "its manifest": (None, {"manifest": json.dumps({**good["manifest"], "guide": "x"})}),
            "unreadable": (v2(lambda s: s["changes"][0].pop("verification")), {}),
        }
        columns = {"status": good["status"], "manifest": json.dumps(good["manifest"])}
        for reason, (change, changed) in altered.items():
            with self.subTest(reason):
                self.edit(source, change, **changed)
                with self.assertRaisesRegex(ValueError, reason):
                    await load_policy_memory(self.store, [source], PLAN_TARGET, [PLAN_BENCH])
                self.edit(source, lambda cp: (cp.clear(), cp.update(good["checkpoint"])), **columns)
        # Approval of the pipeline is a separate matter and does not change the evidence.
        before = await load_policy_memory(self.store, [source], PLAN_TARGET, [PLAN_BENCH])
        self.edit(source, status="approved")
        self.assertEqual(await load_policy_memory(self.store, [source], PLAN_TARGET, [PLAN_BENCH]), before)
        for ids, reason in (([source, source], "distinct"), ([str(n) for n in range(6)], "1 to 5"), (["missing"], "Unknown run")):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                await load_policy_memory(self.store, ids, PLAN_TARGET, [PLAN_BENCH])

    async def test_tasks_of_both_sides_must_differ(self):
        def tagged(data, name):
            return {**data, "dev": [{**data["dev"][0], "source_id": name}]}
        old = await self.run_v2(Orders(propose("planning", LATEST)), tagged(ORDER_USER, "doc-1"), [tagged(ORDER_BENCH, "doc-2")])
        same_name = {"project": "order-bench"}
        for name, target, tasks in (
                ("target and target input", project("t", ["a--"], ["l--"]), [PLAN_BENCH]),
                ("target and their benchmark input", project("t", ["k--"], ["d--"]), [PLAN_BENCH]),
                ("benchmark and their target input", PLAN_TARGET, [project("b", ["m--"], ["b--"])]),
                ("both benchmarks", PLAN_TARGET, [project("b", ["c--"], ["n--"])]),
                ("target name", {**PLAN_TARGET, **same_name}, [PLAN_BENCH]), ("benchmark name", PLAN_TARGET, [{**PLAN_BENCH, **same_name}]),
                ("source id of the target", tagged(PLAN_TARGET, "doc-2"), [PLAN_BENCH]),
                ("source id of a benchmark", PLAN_TARGET, [tagged(PLAN_BENCH, "doc-1")])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "shares"):
                await load_policy_memory(self.store, [old["id"]], target, tasks)
        self.assertEqual(len((await load_policy_memory(self.store, [old["id"]], PLAN_TARGET, [PLAN_BENCH]))["tasks"]), 2)

    async def test_memory_read_before_its_source_changed_is_refused_before_any_request(self):
        source = await self.planning_source()
        fresh = {**PLAN_TARGET, "project": "fresh"}
        memories = {name: await load_policy_memory(self.store, [source], target, [PLAN_BENCH])
                    for name, target in (("resumed", PLAN_TARGET), ("new", fresh))}
        memory = memories["resumed"]
        # Unchanged, the memory the command line has just loaded is not replayed again.
        with mock.patch("rsi.policy_memory.replay_v2", side_effect=AssertionError("replay")):
            self.assertEqual(await check_policy_memory(self.store, memory, PLAN_TARGET, [PLAN_BENCH]), memory)
        options = {"phases": 2, "rounds": 1, "tasks": [PLAN_BENCH], "bench_call": Orders}
        record = self.store.begin(PLAN_TARGET["project"], PLAN_TARGET, {})
        # Edits passed with the memory are compared with what the store gives, not trusted.
        altered = deepcopy(memory)
        altered["edits"][0]["improved"] = ["forged"]
        call = Orders(reuse())
        with self.assertRaisesRegex(ValueError, "does not match its sources"):
            await run_v2(call, PLAN_TARGET, self.store, record, memory=altered, **options)
        self.assertEqual(call.calls, [])
        with mock.patch("rsi.v2._compare", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
            await run_v2(Orders(reuse()), PLAN_TARGET, self.store, record, memory=memory, **options)
        self.store.decide(source, "reject")
        for name, target in (("resumed", PLAN_TARGET), ("new", fresh)):
            with self.subTest(name):
                run = self.store.get(record["id"]) if name == "resumed" else self.store.begin(fresh["project"], fresh, {})
                call = Orders(reuse())
                with self.assertRaisesRegex(ValueError, f"Run {source} cannot be a policy memory source"):
                    await run_v2(call, target, self.store, run, memory=memories[name], **options)
                self.assertEqual(call.calls, [])
        self.assertNotIn("transfer", json.dumps(self.store.get(record["id"])["checkpoint"]["v2"]["changes"]))

    async def test_a_source_decided_against_during_the_run_is_no_longer_used(self):
        store = self.store

        def rejecting(source, world):
            class Rejecting(world):
                async def __call__(self, role, p):
                    if store.get(source)["status"] == "pending":
                        store.decide(source, "reject")
                    return await super().__call__(role, p)
            return Rejecting
        # Before the phase boundary: no evidence of it reaches the proposer.
        source = await self.planning_source()
        call = rejecting(source, Orders)(reuse())
        record = await self.run_v2(call, PLAN_TARGET, [PLAN_BENCH], sources=[source])
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertEqual((change["status"], change["outcome"], proposals(call)), ("skipped", "memory_changed", []))
        # During the comparison of an offered edit: the edit is not adopted.
        source = await self.planning_source(2)
        call = Orders(reuse())
        target = {**PLAN_TARGET, "project": "second"}
        record = await self.run_v2(call, target, [PLAN_BENCH], sources=[source], arm=rejecting(source, Orders))
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertEqual((change["status"], change["outcome"], change["benchmark"][0]["status"]),
                         ("held", "memory_changed", "improved"))
        self.assertEqual(record["checkpoint"]["v2"]["policies"]["planning"]["version"], 0)

    async def test_a_source_id_naming_a_case_without_one_is_shared_in_both_directions(self):
        def named(data, source_id):
            return {**data, "dev": [{**data["dev"][0], "source_id": source_id}]}
        # Their target has the plain case dev-0 and their benchmark names doc-9.
        old = await self.run_v2(Orders(propose("planning", LATEST)), ORDER_USER, [named(ORDER_BENCH, "doc-9")])
        plain = {**PLAN_TARGET, "dev": [{**PLAN_TARGET["dev"][0], "id": "doc-9"}]}
        for name, target, tasks in (("mine names their case", named(PLAN_TARGET, "dev-0"), [PLAN_BENCH]),
                                    ("my benchmark names their case", PLAN_TARGET, [named(PLAN_BENCH, "final-0")]),
                                    ("theirs names my case", plain, [PLAN_BENCH]),
                                    ("theirs names my benchmark case", PLAN_TARGET,
                                     [{**PLAN_BENCH, "dev": [{**PLAN_BENCH["dev"][0], "id": "doc-9"}]}])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "shares"):
                await load_policy_memory(self.store, [old["id"]], target, tasks)
        self.assertTrue(overlaps(fingerprint(named(PLAN_TARGET, "dev-0"), True), fingerprint(ORDER_USER, True)))
        # The same local IDs on both sides, dev-0 and final-0, are no shared case.
        self.assertFalse(overlaps(fingerprint(PLAN_TARGET, True), fingerprint(ORDER_USER, True)))
        await load_policy_memory(self.store, [old["id"]], named(PLAN_TARGET, "doc-1"), [PLAN_BENCH])
        # A source recorded before fingerprints kept case IDs: any source_id here might name one of its cases.
        def legacy(cp):
            known = cp["v2"]["provenance"]
            for task in [known["target"], *known["meta"]]:
                task.pop("case_ids")
        self.edit(old["id"], legacy)
        memory = await load_policy_memory(self.store, [old["id"]], PLAN_TARGET, [PLAN_BENCH])
        self.assertIn("reusable", {edit["use"] for edit in memory["edits"]})
        with self.assertRaisesRegex(ValueError, "shares"):
            await load_policy_memory(self.store, [old["id"]], named(PLAN_TARGET, "doc-1"), [PLAN_BENCH])

    async def searched_source(self, manifest, tasks, sources=()):
        """A run whose role search is settled without requests, so only its records matter."""
        class Profiled(Orders):
            role_parameters = {}

        async def settled(_call, _manifest, _store, record, _config, **_):
            return {**record["checkpoint"], "effective_role_parameters": {}}
        with mock.patch("rsi.v2.configure_run_roles", settled):
            record = await self.run_v2(Profiled(propose("planning", LATEST)), manifest, tasks, sources=sources)
        return record["id"]

    async def test_role_validation_data_is_kept_apart_from_tasks_in_both_directions(self):
        plain = await self.planning_source()
        with_roles = await self.searched_source(optimas(project("user-2", ["e--"], ["f--"]), ROLES_TASK),
                                                [project("bench-2", ["g--"], ["h--"])])
        # This run validates no roles itself and inherits both kinds of data.
        heir = await self.searched_source(project("user-3", ["i--"], ["j--"]), [project("bench-3", ["o--"], ["p--"])],
                                          sources=[plain, with_roles])

        async def load(source, target=PLAN_TARGET, tasks=(PLAN_BENCH,)):
            return await load_policy_memory(self.store, [source], target, list(tasks))
        renamed = {**ROLES_TASK, "project": "renamed"}
        for name, source, target, tasks in (
                ("its target validates roles", plain, optimas(PLAN_TARGET, ORDER_USER), [PLAN_BENCH]),
                ("its benchmark validates roles", plain, optimas(PLAN_TARGET, {**ORDER_BENCH, "project": "renamed"}), [PLAN_BENCH]),
                ("its validation is the target", with_roles, renamed, [PLAN_BENCH]),
                ("its validation is a benchmark", with_roles, PLAN_TARGET, [renamed]),
                ("inherited target validates roles", heir, optimas(PLAN_TARGET, ORDER_USER), [PLAN_BENCH]),
                ("inherited validation is the target", heir, renamed, [PLAN_BENCH]),
                ("inherited validation is a benchmark", heir, PLAN_TARGET, [ROLES_TASK])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "shares"):
                await load(source, target, tasks)
        # Roles may be validated on the same project again.
        for source in (with_roles, heir):
            memory = await load(source, optimas(PLAN_TARGET, ROLES_TASK))
            self.assertIn("reusable", {edit["use"] for edit in memory["edits"]})
            self.assertNotRegex(json.dumps(memory["tasks"]), "roles-task|y--|z--")
        # Evidence loaded for one validation project does not fit a run with another.
        record = self.store.begin(PLAN_TARGET["project"], PLAN_TARGET, {})
        with self.assertRaisesRegex(ValueError, "Policy memory must match"):
            await run_v2(Orders(), optimas(PLAN_TARGET), self.store, record, phases=2, rounds=1, tasks=[PLAN_BENCH],
                         bench_call=Orders, memory=memory)

        saved = self.store.get(with_roles)["checkpoint"]
        self.edit(with_roles, lambda cp: cp["v2"]["changes"][0]["benchmark"][0].update(project=ROLES_TASK["project"]))
        [edit] = (await load(with_roles))["edits"]
        self.assertEqual(edit["use"], "excluded")  # A gain on the validation project is no evidence.
        self.edit(with_roles, lambda cp: (cp.clear(), cp.update(saved), cp["v2"]["provenance"].pop("role_validation")))
        with self.assertRaisesRegex(ValueError, "task record"):
            await load(with_roles)

    async def test_role_case_payloads_are_kept_apart_from_case_inputs_in_both_directions(self):
        def probed(data, payload):
            cases = {"R7": [{"payload": payload, "checks": [{"path": ["ok"], "equals": True}]}]}
            return {**optimas(data), "rsi_model_search": {"strategy": "exhaustive", "roles": ["R7"], "models": ["one", "two"],
                                                          "reasoning_efforts": ["low"], "role_cases": cases}}

        def given(data, split, value):
            return {**data, split: [{**data[split][0], "input": value}, *data[split][1:]]}
        sent = {"probe": 1, "text": "y5--"}  # Sent whole, under no input key.
        source = await self.searched_source(probed(ORDER_USER, sent), [ORDER_BENCH])
        heir = await self.searched_source(project("user-4", ["q--"], ["r--"]), [project("bench-4", ["s--"], ["t--"])],
                                          sources=[source])
        theirs = ORDER_BENCH["final"][0]["input"]
        for name, run, target, tasks in (
                ("their payload is the target input", source, given(PLAN_TARGET, "final", sent), [PLAN_BENCH]),
                ("their payload is a benchmark input", source, PLAN_TARGET, [given(PLAN_BENCH, "dev", sent)]),
                ("the payload is their benchmark input", source, probed(PLAN_TARGET, theirs), [PLAN_BENCH]),
                ("the payload nests their input", source, probed(PLAN_TARGET, {"probe": 1, "rows": [theirs]}), [PLAN_BENCH]),
                ("inherited payload is the target input", heir, given(PLAN_TARGET, "final", sent), [PLAN_BENCH]),
                ("the payload is an inherited input", heir, probed(PLAN_TARGET, theirs), [PLAN_BENCH])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "shares"):
                await load_policy_memory(self.store, [run], target, tasks)
        # Equal probes of two role searches, and inputs that only resemble a payload, are no shared case.
        for target in (probed(PLAN_TARGET, sent), probed(PLAN_TARGET, {"probe": 1}), given(PLAN_TARGET, "final", {"text": "y5--"}),
                       given(PLAN_TARGET, "final", {**sent, "text": "y5-"})):
            for run in (source, heir):
                memory = await load_policy_memory(self.store, [run], target, [PLAN_BENCH])
                self.assertIn("reusable", {edit["use"] for edit in memory["edits"]})
        self.assertNotRegex(json.dumps(memory), "y5")
        # Evidence loaded for one payload does not fit a run that sends another.
        leaking = probed(PLAN_TARGET, theirs)
        record = self.store.begin(leaking["project"], leaking, {})
        with self.assertRaisesRegex(ValueError, "Policy memory must match"):
            await run_v2(Orders(), leaking, self.store, record, phases=2, rounds=1, tasks=[PLAN_BENCH],
                         bench_call=Orders, memory=await load_policy_memory(self.store, [source], probed(PLAN_TARGET, sent), [PLAN_BENCH]))

    async def test_two_role_searches_may_calibrate_on_the_same_inputs_and_source_ids(self):
        def probed(data, payload):
            cases = {"R7": [{"payload": payload, "checks": [{"path": ["ok"], "equals": True}]}]}
            return {**optimas(data), "rsi_model_search": {"strategy": "exhaustive", "roles": ["R7"], "models": ["one", "two"],
                                                          "reasoning_efforts": ["low"], "role_cases": cases}}
        mine = ORDER_USER["dev"][0]
        for name, payload in (("input", {"mode": "patch", "input": {"text": "calib--"}}),
                              ("example input", {"examples": [{"sources": {"input": "calib.."}, "output": "calib."}]}),
                              ("source_id", {"case": {"source_id": "calibration-doc-1"}})):
            with self.subTest(name):
                source = await self.searched_source(probed({**ORDER_USER, "project": f"calibrated-{name}"}, payload), [ORDER_BENCH])
                memory = await load_policy_memory(self.store, [source], probed(PLAN_TARGET, payload), [PLAN_BENCH])
                self.assertIn("reusable", {edit["use"] for edit in memory["edits"]})
        source = await self.searched_source(probed({**ORDER_USER, "project": "calibrated"}, {"input": {"text": "calib--"},
                                                                                             "source_id": "doc-9"}), [ORDER_BENCH])
        named = {**PLAN_TARGET, "dev": [{**PLAN_TARGET["dev"][0], "id": "doc-9"}]}
        for name, target, tasks in (
                ("their calibration input is the target input", {**PLAN_TARGET, "final": [{"id": "x", "input": {"text": "calib--"}}]}, [PLAN_BENCH]),
                ("their calibration input is a benchmark input", PLAN_TARGET, [{**PLAN_BENCH, "dev": [{"id": "x", "input": {"text": "calib--"}}]}]),
                ("the calibration input is their case input", probed(PLAN_TARGET, {"input": mine["input"]}), [PLAN_BENCH]),
                ("the calibration source_id is their case ID", probed(PLAN_TARGET, {"case": {"source_id": mine["id"]}}), [PLAN_BENCH]),
                ("their calibration source_id is the target case ID", named, [PLAN_BENCH]),
                ("both calibrate on it and the target holds it", probed({**PLAN_TARGET, "final": [{"id": "x", "input": {"text": "calib--"}}]},
                                                                        {"input": {"text": "calib--"}}), [PLAN_BENCH])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "shares"):
                await load_policy_memory(self.store, [source], target, tasks)

    async def test_a_source_that_inherited_the_same_calibration_may_be_read(self):
        def probed(data, payload):
            cases = {"R7": [{"payload": payload, "checks": [{"path": ["ok"], "equals": True}]}]}
            return {**optimas(data), "rsi_model_search": {"strategy": "exhaustive", "roles": ["R7"], "models": ["one", "two"],
                                                          "reasoning_efforts": ["low"], "role_cases": cases}}
        payload = {"mode": "patch", "input": {"text": "calib--"}, "case": {"source_id": "calibration-doc-1"}}
        first = await self.searched_source(probed({**ORDER_USER, "project": "calibrated-first"}, payload), [ORDER_BENCH])
        heir = await self.searched_source(probed(project("user-6", ["u--"], ["v--"]), payload),
                                          [project("bench-6", ["w--"], ["x--"])], sources=[first])
        reader = probed(PLAN_TARGET, payload)
        memory = await load_policy_memory(self.store, [heir], reader, [PLAN_BENCH])
        self.assertIn("reusable", {edit["use"] for edit in memory["edits"]})
        # A calibration value that is an input or a case ID of the reading run is still shared.
        held = probed({**PLAN_TARGET, "final": [{"id": "x", "input": {"text": "calib--"}}]}, payload)
        named = probed({**PLAN_TARGET, "dev": [{**PLAN_TARGET["dev"][0], "id": "calibration-doc-1"}]}, payload)
        for target in (held, named):
            with self.assertRaisesRegex(ValueError, "shares"):
                await load_policy_memory(self.store, [heir], target, [PLAN_BENCH])

        # An heir recorded before fingerprints carried their calibration stays a source, and is refused here as before.
        def uncalibrated(cp):
            known = cp["v2"]["provenance"]
            for task in [known["target"], *known["inherited"]]:
                task.pop("calibration", None)
            return known
        self.edit(heir, uncalibrated)
        memory = await load_policy_memory(self.store, [heir], PLAN_TARGET, [PLAN_BENCH])
        self.assertIn("reusable", {edit["use"] for edit in memory["edits"]})
        with self.assertRaisesRegex(ValueError, "shares"):
            await load_policy_memory(self.store, [heir], reader, [PLAN_BENCH])

    async def test_the_built_in_role_validation_is_shared_by_runs_but_not_with_their_tasks(self):
        builtin = resolve_layers(optimas(PLAN_TARGET))["optimization_layers"]["optimas"]["validation_project"]
        source = await self.searched_source(optimas(ORDER_USER), [ORDER_BENCH])
        self.assertTrue(await load_policy_memory(self.store, [source], optimas(PLAN_TARGET), [PLAN_BENCH]))
        with self.assertRaisesRegex(ValueError, "shares"):
            await load_policy_memory(self.store, [source], {**builtin, "project": "mine"}, [PLAN_BENCH])

    async def test_only_a_matched_verified_gain_is_reusable(self):
        source = await self.planning_source()
        saved = self.store.get(source)["checkpoint"]

        def bench(**fields):
            return lambda change: change["benchmark"][0].update(fields)

        def counts(**fields):
            return lambda change: change["benchmark"][0]["decisions"].update(fields)
        for name, alter in {
                "cost only": lambda change: change.update(outcome="cost_reduced"), "held": lambda change: change.update(status="held"),
                "missing version": lambda change: change.pop("to_version"),
                "wrong version": lambda change: change.update(to_version=12),
                "missing input hash": lambda change: change["replay"][0].pop("input_sha256"),
                "wrong score": lambda change: change["benchmark"][0]["proposed"].update(mean_score=0),
                "wrong gain": bench(mean_gain=0.2),
                "unknown benchmark": bench(project="elsewhere"), "tie": bench(status="tie"), "unverified": bench(status="unverified"),
                "no quality signal": bench(improvements=["fewer_calls"]), "same decision": counts(changed=0),
                "inputs differed": counts(matched=0), "interrupted": counts(interrupted={"current": ["r1c1"], "proposed": []}),
                "unmatched before the change": counts(unattributed=1),
                # Recorded before each arm received the same plans: the matched order says nothing about the gain.
                "plans made per arm": lambda change: change["benchmark"][0]["decisions"].pop("unattributed"),
                "unfinished check": lambda change: change["verification"][-1].update(status="running"),
                "no rounds": None}.items():
            with self.subTest(name):
                self.edit(source, lambda cp: alter(cp["v2"]["changes"][0]) if alter else cp["v2"]["phases"][0].pop("round_log"))
                [edit] = (await load_policy_memory(self.store, [source], PLAN_TARGET, [PLAN_BENCH]))["edits"]
                self.assertEqual((edit["use"], "after_source" in edit), ("excluded", False), edit)
                self.edit(source, lambda cp: (cp.clear(), cp.update(saved)))

    async def test_older_composition_comparisons_stay_reusable(self):
        # Composition and selection part where they decide, so their older counts need no shared plans.
        old = await self.run_v2(Marks(propose("composition", JOINT)), USER, [BENCH])
        self.edit(old["id"], lambda cp: cp["v2"]["changes"][0]["benchmark"][0]["decisions"].pop("unattributed"))
        [edit] = (await load_policy_memory(self.store, [old["id"]], MERGE_TARGET, [MERGE_BENCH]))["edits"]
        self.assertEqual(edit["use"], "reusable")

    async def test_adoption_requires_the_recorded_source_and_next_phase_version(self):
        source = await self.planning_source()
        saved = self.store.get(source)["checkpoint"]
        for change in (lambda state: state["policies"]["planning"].update(source="different"),
                       lambda state: state["phases"][1]["policy_versions"].update(planning=0)):
            self.edit(source, lambda cp: change(cp["v2"]))
            [edit] = (await load_policy_memory(self.store, [source], PLAN_TARGET, [PLAN_BENCH]))["edits"]
            self.assertEqual(edit["use"], "excluded")
            self.edit(source, lambda cp: (cp.clear(), cp.update(saved)))

    async def test_only_the_same_structure_matches(self):
        def plans(steps, outcomes=("verified", "rejected"), after=()):
            return {"chosen": ["i1", "i2"], "offered": [{"id": f"i{n}", "edit_step_index": step, "after": list(after) if n == 2 else []}
                                                        for n, step in enumerate(steps, 1)],
                    "outcome": {"repairs": [{"id": f"i{n}", "outcome": outcome, "stage": "audit"} for n, outcome in enumerate(outcomes, 1)]}}
        base = incident_pattern("planning", plans((2, 2)))
        self.assertEqual(base, incident_pattern("planning", plans((5, 5))))
        for other in (plans((1, 2)), plans((None, None)), plans((2, 2), after=["i1"]), plans((2, 2), ("rejected", "rejected")),
                      plans((2, 2), ("verified", "verified"))):
            self.assertNotEqual(base, incident_pattern("planning", other))


class CommandTest(unittest.IsolatedAsyncioTestCase):
    async def command(self, store, folder, reply, manifest, bench, sources=(), arm=Orders):
        """run-v2 with stored requests, as the CLI calls it."""
        paths = []
        for data in (manifest, bench):
            paths.append(Path(folder, data["project"] + ".json"))
            paths[-1].write_text(json.dumps(data))
        self.calls = []

        def client(**options):
            self.calls.append((Orders if "on_profile_attempt" in options else arm)(reply))
            return self.calls[-1]
        args = argparse.Namespace(manifest=paths[0], meta_task=[paths[1]], phases=2, rounds=1, patience=2, max_calls=200, meta_max_calls=100,
                                  meta_cost_repeats=0, concurrency=2, env_file=None, model="stub", policy_memory_from=list(sources))
        with mock.patch("rsi.__main__.AzureModel", client):
            return await run_two_layer(args, store)

    async def test_the_evidence_is_fixed_for_the_run_and_bad_sources_do_not_replace_it(self):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            old = await self.command(store, d, propose("planning", LATEST), ORDER_USER, ORDER_BENCH)
            other = await self.command(store, d, propose("planning", LATEST), project("o", ["e--"], ["f--"]), project("ob", ["g--"], ["h--"]))
            sources = [old["id"], other["id"]]
            second = (PLAN_TARGET, PLAN_BENCH)
            with mock.patch("rsi.v2._compare", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
                await self.command(store, d, reuse(), *second, sources)
            [started] = store.runs(PLAN_TARGET["project"])
            config = store.get(started["id"])["config"]["v2"]
            self.assertEqual([row["run_id"] for row in config["policy_memory"]], sorted(sources))
            store._release(started["id"])
            # A source that changed or no longer qualifies stops the command before the interrupted run is superseded.
            saved = store.get(old["id"])["checkpoint"]
            for name, value in (("checkpoint", json.dumps({**saved, "note": 1})), ("status", "rejected")):
                with self.subTest(name):
                    before = store.db.execute(f"SELECT {name} FROM runs WHERE id=?", (old["id"],)).fetchone()[0]
                    store.db.execute(f"UPDATE runs SET {name}=? WHERE id=?", (value, old["id"]))
                    with self.assertRaisesRegex(ValueError, "changed since|rejected"):
                        await self.command(store, d, reuse(), *second, sources)
                    store.db.execute(f"UPDATE runs SET {name}=? WHERE id=?", (before, old["id"]))
                    self.assertEqual((store.runs(PLAN_TARGET["project"]), self.calls), ([started], []))
            done = await self.command(store, d, reuse(), *second, sources[::-1])
            self.assertEqual((done["id"], done["status"]), (started["id"], "pending"))
            [change] = done["v2"]["changes"]
            self.assertEqual((change["outcome"], change["transfer"][0]["use"]), ("interrupted", "offered"))
            self.assertFalse(any(role == "POLICY" for call in self.calls for role, _ in call.calls))
            # The sources are part of what a run is, so leaving them out starts another one.
            plain = await self.command(store, d, abstain, *second)
            self.assertNotEqual(plain["id"], done["id"])
            self.assertNotIn("policy_memory", store.get(plain["id"])["config"]["v2"])

    async def test_a_run_interrupted_before_case_ids_were_kept_resumes_under_its_configuration(self):
        from rsi.store import _digest, _encode
        from rsi.v2 import legacy_provenance
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            with mock.patch("rsi.v2._compare", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
                await self.command(store, d, propose("planning", LATEST), PLAN_TARGET, PLAN_BENCH)
            [started] = store.runs(PLAN_TARGET["project"])
            store._release(started["id"])
            # Written as the earlier version wrote it: no case IDs, no settings, the configuration hashed to match.
            record = store.get(started["id"])
            cp, config = record["checkpoint"], record["config"]
            cp["v2"].pop("settings")
            cp["v2"]["provenance"] = legacy_provenance(cp["v2"]["provenance"])
            config["v2"]["provenance"] = digest(cp["v2"]["provenance"])
            store.db.execute("UPDATE runs SET checkpoint=?, config=?, config_hash=? WHERE id=?",
                             (json.dumps(cp), _encode(config), _digest(_encode(config)), started["id"]))
            store.db.commit()
            done = await self.command(store, d, abstain, PLAN_TARGET, PLAN_BENCH)
            self.assertEqual((done["id"], done["status"]), (started["id"], "pending"))
            self.assertEqual(done["v2"]["changes"][0]["outcome"], "interrupted")
            # Once that run is settled, the next one records case IDs again.
            again = await self.command(store, d, abstain, {**PLAN_TARGET, "guide": "Collapse every doubled mark!"}, PLAN_BENCH)
            self.assertIn("case_ids", store.get(again["id"])["checkpoint"]["v2"]["provenance"]["target"])

    async def test_a_run_interrupted_before_its_target_carried_its_calibration_resumes_under_its_configuration(self):
        from rsi.store import _digest, _encode
        from rsi.v2 import uncalibrated
        cases = {"R7": [{"payload": {"input": {"text": "calib--"}}, "checks": [{"path": ["ok"], "equals": True}]}]}
        target = {**optimas(PLAN_TARGET), "rsi_model_search": {"strategy": "exhaustive", "roles": ["R7"], "models": ["one", "two"],
                                                               "reasoning_efforts": ["low"], "role_cases": cases}}

        async def settled(_call, _manifest, _store, record, _config, **_):
            return {**record["checkpoint"], "effective_role_parameters": {}}
        with (tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store,
              mock.patch("rsi.v2.configure_run_roles", settled)):
            with mock.patch("rsi.v2._compare", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
                await self.command(store, d, propose("planning", LATEST), target, PLAN_BENCH)
            [started] = store.runs(PLAN_TARGET["project"])
            store._release(started["id"])
            record = store.get(started["id"])
            cp, config = record["checkpoint"], record["config"]
            self.assertIn("calibration", cp["v2"]["provenance"]["target"])
            # Written as the earlier version wrote it: the target without its calibration, the configuration to match.
            cp["v2"]["provenance"] = uncalibrated(cp["v2"]["provenance"])
            config["v2"]["provenance"] = digest(cp["v2"]["provenance"])
            store.db.execute("UPDATE runs SET checkpoint=?, config=?, config_hash=? WHERE id=?",
                             (json.dumps(cp), _encode(config), _digest(_encode(config)), started["id"]))
            store.db.commit()
            done = await self.command(store, d, abstain, target, PLAN_BENCH)
            self.assertEqual((done["id"], done["status"]), (started["id"], "pending"))
            self.assertNotIn("calibration", store.get(done["id"])["checkpoint"]["v2"]["provenance"]["target"])

    async def test_a_checkpoint_continues_only_with_its_own_memory(self):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            old = await self.command(store, d, propose("planning", LATEST), ORDER_USER, ORDER_BENCH)
            memory = await load_policy_memory(store, [old["id"]], PLAN_TARGET, [PLAN_BENCH])
            record = store.begin(PLAN_TARGET["project"], PLAN_TARGET, {})
            options = dict(phases=2, rounds=1, tasks=[PLAN_BENCH], bench_call=Orders)
            with mock.patch("rsi.v2._compare", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
                await run_v2(Orders(reuse()), PLAN_TARGET, store, record, memory=memory, **options)
            for other in ({}, {"memory": memory, "tasks": [ORDER_COST]}):
                with self.assertRaisesRegex(ValueError, "started with"):
                    await run_v2(Orders(), PLAN_TARGET, store, store.get(record["id"]), **{**options, **other})

    async def test_instructions_for_earlier_results_are_sent_only_with_them(self):
        with mock.patch.dict(os.environ, AZURE_OPENAI_ENDPOINT="https://example.org", AZURE_OPENAI_API_KEY="unused"):
            model = AzureModel()
        model.request = mock.AsyncMock()
        text = (ROOT / "rsi/prompts/POLICY_TRANSFER.md").read_text()
        for payload, extra in (({"modules": {}}, ""), ({"modules": {}, "transfer": []}, "\n" + text)):
            await model("POLICY", payload)
            self.assertEqual(model.request.call_args.args[1]["instructions"], model.prompts["POLICY"] + extra)


if __name__ == "__main__":
    unittest.main()
