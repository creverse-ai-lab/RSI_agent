"""v2.3: benchmark arms that face the same decision, what counts as a tested change, metering, and offline replay.

Role replies are fixed, so these tests show that decisions are matched and gates hold, not how a real model performs.
"""
import argparse
import asyncio
import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rsi.__main__ import main, run_two_layer
from rsi.model import AzureModel
from rsi.store import Store
from rsi.v2 import MODULES, _benchmark, _paired_decisions, _unverified, layer2, run_v2, validate_v2
from tests.test_v2 import BENCH as SELECT_BENCH, SMALLEST, USER as SELECT_USER, World
from tests.test_v2_modules import (BENCH, JOINT, LATEST, ORDER_BENCH, ORDER_USER, ROOT, USER, Marks, Orders, Phases,
                                   project, propose, run)

SOURCES = {name: source for name, (source, _) in MODULES.items()}
EXAMPLES = {name: json.loads((ROOT / f"examples/meta-{name}.json").read_text()) for name in MODULES}
NARROWEST = 'def run(candidates):\n    return min(candidates, key=lambda c: (c["mean_gain"], c["id"]))["id"]\n'
CHANGED = {"composition": JOINT, "planning": LATEST, "selection": NARROWEST}


class Example(Marks):
    """One finding for every doubled mark that is left, on the step for that mark or else on the only editable one."""

    async def __call__(self, role, p):
        if role == "R3" and p.get("mode") == "details":
            steps = {s["id"] for s in p["pipeline"]["steps"]}
            return {"items": [{"claim": f"A doubled {mark} remains", "evidence": "two marks", "alternative": "intended",
                               "need": "format", "step": step if step in steps else "marks"}
                              for step, mark in (("dash", "-"), ("dots", ".")) if mark * 2 in p["actual"]["output"]]}
        if role == "R7" and p.get("mode") == "patch":
            item, steps = p["authorized_item"], p["pipeline"]["steps"]
            index = next(i for i, s in enumerate(steps) if s["id"] == item["step"])
            mark = "-" if "doubled -" in item["claim"] else "."
            return {"edits": [{"index": index, "before": steps[index], "after": {
                **steps[index], "arg": json.dumps([mark * 2, mark])}}], "check": "single mark", "reason": "collapse"}
        if role == "R8" and p.get("step_context", {}).get("prior_verified_ids"):
            return {"items": [{"id": i["id"], "status": "reflected", "reason": "seen"} for i in p["checklist"]],
                    "side_effects": ["The verified repair was overwritten"]}
        return await super().__call__(role, p)


async def compare(module, source, world=Example, task=None, rounds=1):
    """`world` is one role fixture, or the fixtures of the proposed and the current arm."""
    arms = []
    worlds = iter(world if isinstance(world, tuple) else (world, world))

    def bench_call():
        arms.append(next(worlds)())
        return arms[-1]
    [row] = await _benchmark([task or EXAMPLES[module]], module, SOURCES, {**SOURCES, module: source}, bench_call, rounds, 2)
    return row, arms


class MatchedComparisonTest(unittest.IsolatedAsyncioTestCase):
    def test_examples_are_independent_and_name_their_module(self):
        shared = json.loads((ROOT / "examples/code-step.json").read_text())
        validate_v2(json.loads((ROOT / "examples/trim.json").read_text()), [*EXAMPLES.values(), shared], 2, 5)
        self.assertEqual({name: task["meta_modules"] for name, task in EXAMPLES.items()}, {name: [name] for name in MODULES})
        for bad in ([], ["evaluator"], ["planning", "planning"], "planning", [["planning"]], None, {"planning": 1}):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "meta_modules"):
                validate_v2(USER, [{**BENCH, "meta_modules": bad}], 2, 1)

    async def test_each_example_puts_one_decision_before_both_versions(self):
        for module, source in CHANGED.items():
            with self.subTest(module):
                row, (proposed, current) = await compare(module, source)
                self.assertEqual((row["status"], row["mean_gain"]), ("improved", 1), row)
                self.assertEqual(row["decisions"], {"module": module, "current": 1, "proposed": 1, "matched": 1,
                                                    "mismatched": 0, "changed": 1})
                # Only planning decides inside the round, so only its arms diagnose the cases separately.
                self.assertEqual(any(role == "R3" for role, _ in current.calls), module == "planning")
                self.assertFalse(any(role == "R1" for role, _ in current.calls))
                cost = row["cost"]
                self.assertEqual(cost["current"]["requests"], len(current.calls))
                self.assertEqual(sum(cost[part]["requests"] for part in ("shared", "proposed", "checks")), len(proposed.calls))
                self.assertEqual(cost["total"], {"requests": len(proposed.calls) + len(current.calls), "complete": True,
                                                 "tokens": 11 * (len(proposed.calls) + len(current.calls)), "requests_without_usage": 0})
                # Code that decides the same way is untested here, which is not a tie.
                row, _ = await compare(module, SOURCES[module] + "\n# same\n")
                self.assertEqual((row["status"], row["reason"], row["decisions"]["changed"]), ("unverified", "same_decision", 0))

    async def test_a_higher_score_after_an_unmatched_decision_is_no_gain(self):
        class NoPlan(Orders):
            async def __call__(self, role, p):
                if role == "R6" and p.get("mode") == "plan_confirmed_items":
                    raise RuntimeError("connection failed")
                return await super().__call__(role, p)

        class OneFinding(Orders):
            async def __call__(self, role, p):
                reply = await super().__call__(role, p)
                return {"items": reply["items"][:1]} if role == "R3" and p.get("mode") == "details" else reply

        class OtherNeed(Orders):
            async def __call__(self, role, p):
                reply = await super().__call__(role, p)
                if role == "R3" and p.get("mode") == "details":
                    reply["items"][0]["need"] = "wiring"
                return reply

        for world, reason in ((NoPlan, "interrupted"), (OneFinding, "reached_by_one_arm"), (OtherNeed, "input_mismatch")):
            with self.subTest(reason):
                row, _ = await compare("planning", LATEST, (Orders, world), ORDER_BENCH)
                self.assertEqual((row["mean_gain"], row["status"], row["reason"]), (1, "unverified", reason), row)
                self.assertEqual(row["decisions"]["changed"], 0)
        self.assertEqual((await compare("planning", LATEST, Orders, ORDER_BENCH))[0]["status"], "improved")

        # End to end, the version in force stays and the failure in the control arm is named.
        arms = iter((Orders, NoPlan))
        record, _, _ = await run(Orders, propose("planning", LATEST), ORDER_USER, [ORDER_BENCH], arm=lambda: next(arms)())
        state = record["checkpoint"]["v2"]
        self.assertEqual((state["changes"][0]["status"], state["changes"][0]["outcome"]), ("held", "unverified"))
        self.assertIn("interrupted", state["changes"][0]["reason"])
        self.assertEqual(state["policies"]["planning"]["version"], 0)

    async def test_an_interruption_in_one_arm_outweighs_a_changed_decision(self):
        class LosesAnotherCase(Orders):
            async def __call__(self, role, p):
                if role == "R3" and p.get("mode") == "details" and "y--" in json.dumps(p["case"]):
                    raise RuntimeError("connection failed")
                return await super().__call__(role, p)
        row, _ = await compare("planning", LATEST, (Orders, LosesAnotherCase), project("two", ["x--", "y--"], ["z--"]))
        self.assertEqual((row["decisions"]["changed"], row["status"], row["reason"]), (1, "unverified", "interrupted"))
        self.assertEqual(row["decisions"]["interrupted"], {"current": ["r1c2"], "proposed": []})

    def test_decisions_are_matched_by_place_pipeline_and_input(self):
        def decision(key="r1", chosen="a", offered=("a", "b"), parent="p"):
            return {"id": key, "parent": parent, "offered": list(offered), "chosen": chosen}
        for name, current, proposed, counts, reason in (
                ("changed", [decision()], [decision(chosen="b")], (1, 0, 1), None),
                ("same", [decision()], [decision()], (1, 0, 0), "same_decision"),
                ("other input", [decision()], [decision(chosen="b", offered=("b", "c"))], (0, 1, 0), "input_mismatch"),
                ("other pipeline", [decision()], [decision(chosen="b", parent="q")], (0, 1, 0), "input_mismatch"),
                ("other round", [decision()], [decision("r2", "b")], (0, 0, 0), "reached_by_one_arm"),
                ("neither", [], [], (0, 0, 0), "not_reached")):
            with self.subTest(name):
                found = _paired_decisions("selection", current, proposed)
                self.assertEqual((found["matched"], found["mismatched"], found["changed"]), counts)
                self.assertEqual(_unverified(found, False), reason)


def outcome(status, current=10, proposed=10, **fields):
    total = {"requests": current + proposed, "tokens": 0, "requests_without_usage": 0, "complete": True}
    return {"status": status, "cost": {"current": {"requests": current, "tokens": 0},
                                       "proposed": {"requests": proposed, "tokens": 0}, "total": total}, **fields}


class VerdictTest(unittest.IsolatedAsyncioTestCase):
    """How layer2 combines task results. `results` holds, per project, the outcome of each repetition."""

    @classmethod
    def setUpClass(cls):
        cls.record, _, _ = asyncio.run(run(Marks, None, USER, [], phases=1))

    async def decide(self, tags, results, repeats=0):
        tasks = [{**BENCH, "project": name, **({"meta_modules": tags[name]} if tags.get(name) else {})} for name in results]
        left, self.ran = {name: iter(rows) for name, rows in results.items()}, []

        async def fake(task, *_):
            self.ran.append(task["project"])
            return {"project": task["project"], **next(left[task["project"]])}
        self.call = Phases(propose("composition", JOINT))
        with mock.patch("rsi.v2._compare", fake):
            return await layer2(self.call, {name: {"version": 0, "source": source} for name, source in SOURCES.items()},
                                {"phase": 1, "stop": "round_limit"}, self.record["checkpoint"]["rounds"], tasks, None, 1, 2, 0,
                                cost_repeats=repeats)

    async def test_untested_tasks_neither_support_nor_hide(self):
        untested = outcome("unverified", reason="not_reached", mean_gain=1)
        better, tie, worse = outcome("improved"), outcome("tie"), outcome("regressed")
        target = {"target": ["composition"]}
        for name, tags, results, verdict, ran in (
                ("a shared task may be untested", target, {"shared": [untested], "target": [better]}, ("adopted", "quality_improved"), 2),
                ("a target may not", target, {"target": [untested], "shared": [better]}, ("held", "unverified"), 1),
                ("nothing tested", {}, {"a": [untested], "b": [untested]}, ("held", "unverified"), 2),
                ("a regression rejects", target, {"target": [better], "shared": [worse]}, ("rejected", "benchmark_failed"), 2),
                ("a tested tie", target, {"target": [tie]}, ("rejected", "no_gain"), 1),
                ("an unstable gain", target, {"target": [outcome("unconfirmed")]}, ("rejected", "benchmark_failed"), 1),
                ("only other modules", {"target": ["planning"]}, {"target": [better]}, ("held", "no_benchmark"), 0)):
            with self.subTest(name):
                change = await self.decide(tags, results)
                self.assertEqual((change["status"], change["outcome"], len(self.ran)), (*verdict, ran), change["reason"])
                self.assertEqual("to_version" in change, verdict[0] == "adopted")
                # The proposer learns neither which tasks exist nor what they cover.
                seen = json.dumps(self.call.calls)
                self.assertFalse(any(word in seen for word in ("meta_modules", "target", "g--..", "shared")))

    async def test_only_tested_tasks_can_show_a_lower_cost(self):
        cheap, flat = outcome("tie", 20, 10), outcome("tie", 10, 10)
        lucky = outcome("unverified", 90, 10, reason="not_reached")
        for name, results, verdict in (
                ("luck elsewhere", {"a": [flat], "b": [lucky]}, ("rejected", "no_gain")),
                ("repeated", {"a": [cheap] * 3, "b": [lucky] * 3}, ("adopted", "cost_reduced")),
                ("not tested again", {"a": [cheap, {**lucky}], "b": [lucky] * 2}, ("held", "cost_unverified")),
                ("regressed later", {"a": [cheap, outcome("regressed")]}, ("rejected", "cost_not_repeated"))):
            with self.subTest(name):
                change = await self.decide({}, results, repeats=2)
                self.assertEqual((change["status"], change["outcome"]), verdict, change["reason"])
                if name == "repeated":
                    self.assertEqual((change["cost"]["reduction"], change["cost"]["totals"]["current"]["requests"]), (10, [20] * 3))
                    self.assertEqual([change["meta_usage"][part]["requests"] for part in ("comparison", "repeats", "total")],
                                     [130, 260, 390])


class ReplayTest(unittest.IsolatedAsyncioTestCase):
    async def save(self, path, world, manifest, task, arm):
        with Store(path) as store:
            record = store.begin(manifest["project"], manifest, {})
            await run_v2(world, manifest, store, record, phases=2, rounds=1, tasks=[task], bench_call=arm)
            return record["id"]

    def replay(self, path, run_id):
        out, code = io.StringIO(), 0
        with mock.patch("sys.argv", ["rsi", "--db", str(path), "replay-v2", run_id]), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()), mock.patch("rsi.__main__.AzureModel", side_effect=AssertionError("model")), \
                mock.patch("rsi.v2._compare", side_effect=AssertionError("benchmark")):
            try:
                main()
            except SystemExit as stop:
                code = stop.code
        return code, json.loads(out.getvalue())["changes"]

    def tamper(self, path, run_id, change):
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            [[saved]] = db.execute("SELECT checkpoint FROM runs WHERE id=?", (run_id,)).fetchall()
            checkpoint = json.loads(saved)
            change(checkpoint["v2"])
            db.execute("UPDATE runs SET checkpoint=? WHERE id=?", (json.dumps(checkpoint), run_id))
        return saved

    def test_stored_edits_of_every_module_replay_without_writing(self):
        for module, world, manifest, task, arm in (
                ("composition", Marks(propose("composition", JOINT)), USER, BENCH, Marks),
                ("planning", Orders(propose("planning", LATEST)), ORDER_USER, ORDER_BENCH, Orders),
                ("selection", World(SMALLEST), SELECT_USER, SELECT_BENCH, World)):
            with self.subTest(module), tempfile.TemporaryDirectory() as d:
                path = Path(d, "runs.sqlite")
                run_id = asyncio.run(self.save(path, world, manifest, task, arm))
                before = path.read_bytes()
                files = sorted(os.listdir(d))
                code, [change] = self.replay(path, run_id)
                self.assertEqual((code, change["module"], change["result"]), (0, module, "changed"), change)
                self.assertTrue(all(change["checks"].values()))
                self.assertTrue(all(row["result"] == "changed" for row in change["decisions"] if row["cited"]))
                self.assertEqual((path.read_bytes(), sorted(os.listdir(d))), (before, files))

    def test_altered_and_older_records_are_told_apart(self):
        def edit(**fields):
            return lambda v2: v2["changes"][0].update(fields)

        def log(v2):
            return v2["phases"][0]["round_log"][0]["composition"]["policy"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "runs.sqlite")
            run_id = asyncio.run(self.save(path, Marks(propose("composition", JOINT)), USER, BENCH, Marks))
            for name, change, result, code, detail in (
                    ("source", edit(after_source=JOINT + "# x\n"), "mismatch", 2, "after_sha256"),
                    ("base version", edit(from_version=17), "mismatch", 2, "base_version"),
                    ("file", edit(file="rsi/policies/planning.py"), "mismatch", 2, "file"),
                    ("offered", lambda v2: log(v2)["offered"][0].update(gain=0.77), "mismatch", 2, "input_sha256"),
                    ("merge source", lambda v2: log(v2)["sources"].update(r1c1="1/missing"), "mismatch", 2, "incident"),
                    ("citation", edit(incidents=["phase1.r9.composition"]), "mismatch", 2, "cited_incidents"),
                    ("incident", lambda v2: v2["changes"][0]["replay"][0].update(incident="phase1.r9.composition") or
                     v2["changes"][0].update(incidents=["phase1.r9.composition"]), "mismatch", 2, "incident"),
                    ("actual decision", lambda v2: log(v2)["chosen"].update(audit="joint"), "mismatch", 2, "actual_decision"),
                    ("recorded replay", lambda v2: v2["changes"][0]["replay"][0].update(changed=False), "mismatch", 2, "changed"),
                    ("v2.1 record", lambda v2: v2["changes"][0].pop("before_sha256"), "unavailable", 0, "predates"),
                    ("no rounds", lambda v2: v2["phases"][0].pop("round_log"), "unavailable", 0, "not stored"),
                    ("no edit", lambda v2: v2.update(changes=[{"phase": 1, "status": "skipped", "outcome": "abstained"}]),
                     "unavailable", 0, "no edit")):
                with self.subTest(name):
                    saved = self.tamper(path, run_id, change)
                    found, [row] = self.replay(path, run_id)
                    self.assertEqual((found, row["result"]), (code, result), row)
                    self.assertIn(detail, json.dumps(row))
                    if name in ("source", "citation"):
                        self.assertFalse(row["checks"][detail])
                        self.assertNotIn("decisions", row)  # An edit that fails its own hashes is not executed.
                    self.tamper(path, run_id, lambda v2: (v2.clear(), v2.update(json.loads(saved)["v2"])))


class PlanningInstructionTest(unittest.IsolatedAsyncioTestCase):
    async def test_arms_use_their_own_pipeline_constraint(self):
        forms = []

        def client(**options):
            forms.append(options["pipeline_form"])
            return Marks(propose("composition", JOINT))

        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            main_task, meta = Path(d, "main.json"), Path(d, "meta.json")
            main_task.write_text(json.dumps({**USER, "pipeline_form": "preserve"}))
            meta.write_text(json.dumps(BENCH))
            args = argparse.Namespace(manifest=main_task, meta_task=[meta], phases=2, rounds=1, patience=2,
                                      max_calls=200, meta_max_calls=100, meta_cost_repeats=0, concurrency=2,
                                      env_file=None, model="stub")
            with mock.patch("rsi.__main__.AzureModel", client):
                await run_two_layer(args, store)
            self.assertEqual(forms, ["preserve", "free", "free"])

    async def test_only_v2_planning_requests_state_the_plan_format(self):
        with mock.patch.dict(os.environ, AZURE_OPENAI_ENDPOINT="https://example.org", AZURE_OPENAI_API_KEY="unused"):
            models = {v2: AzureModel(v2_planning=v2) for v2 in (False, True)}
        text = (ROOT / "rsi/prompts/V2_R6.md").read_text()
        for v2, model in models.items():
            model.request = mock.AsyncMock()
            for role, mode, planning in (("R6", "plan_confirmed_items", True), ("R6", "replan_blocked_item", True),
                                         ("R6", "match_frozen_diagnostic", False), ("R6", None, False), ("R7", "patch", False)):
                with self.subTest(v2=v2, role=role, mode=mode):
                    payload = {"checklist": [{"id": "b-7"}, {"id": "b-18"}], "mode": mode}
                    await model(role, payload)
                    request = model.request.call_args.args[1]
                    instructions = request["instructions"]
                    sent = json.loads(request["input"].split("\n", 1)[1])
                    if v2 and role == "R6" and mode == "plan_confirmed_items":
                        shape = sent.pop("required_response_shape")
                        self.assertEqual(list(shape["repair_plans"]), ["b-7", "b-18"])
                    self.assertEqual(sent, payload)
                    self.assertNotIn("required_response_shape", payload)
                    self.assertEqual(instructions, model.prompts[role] + ("\n" + text if v2 and planning else ""))


if __name__ == "__main__":
    unittest.main()
