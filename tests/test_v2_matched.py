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
from contextvars import ContextVar

from rsi.v2 import MODULES, _benchmark, _inherited, _interrupted, _paired_decisions, _unverified, layer2, run_v2, validate_v2
from rsi.workflow import digest, validate_manifest
from tests.test_v2 import BENCH as SELECT_BENCH, SMALLEST, USER as SELECT_USER, World, task as select_task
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
            with self.subTest(target=bad), self.assertRaisesRegex(ValueError, "meta_modules"):
                validate_manifest({**USER, "meta_modules": bad})

    async def test_each_example_puts_one_decision_before_both_versions(self):
        for module, source in CHANGED.items():
            with self.subTest(module):
                row, (proposed, current) = await compare(module, source)
                self.assertEqual((row["status"], row["mean_gain"]), ("improved", 1), row)
                self.assertEqual(row["decisions"], {"module": module, "current": 1, "proposed": 1, "matched": 1,
                                                    "mismatched": 0, "changed": 1, "unattributed": 0})
                # Planning decides inside the round, but its findings and plans are asked once before the arms part.
                self.assertFalse(any(role in ("R3", "R6") for role, _ in current.calls))
                if module == "planning":
                    self.assertEqual(sum(role == "R6" and p.get("mode") == "plan_confirmed_items"
                                         for role, p in proposed.calls), 1)
                self.assertFalse(any(role == "R1" for role, _ in current.calls))
                cost = row["cost"]
                self.assertEqual(cost["current"]["requests"], len(current.calls))
                self.assertEqual(sum(cost[part]["requests"] for part in ("shared", "proposed", "checks")), len(proposed.calls))
                self.assertEqual(cost["total"], {"requests": len(proposed.calls) + len(current.calls), "complete": True,
                                                 "tokens": 11 * (len(proposed.calls) + len(current.calls)), "requests_without_usage": 0})
                # Code that decides the same way is untested here, which is not a tie.
                row, _ = await compare(module, SOURCES[module] + "\n# same\n")
                self.assertEqual((row["status"], row["reason"], row["decisions"]["changed"]), ("unverified", "same_decision", 0))

    async def test_both_arms_order_the_same_findings_and_plans(self):
        class NoPlan(Orders):
            async def __call__(self, role, p):
                if role == "R6" and p.get("mode") == "plan_confirmed_items":
                    raise RuntimeError("connection failed")
                return await super().__call__(role, p)

        class OtherNeed(Orders):
            async def __call__(self, role, p):
                reply = await super().__call__(role, p)
                if role == "R3" and p.get("mode") == "details" and "y--" in json.dumps(p["case"]):
                    reply["items"][0]["need"] = "wiring"
                return reply

        class OtherText(Orders):
            async def __call__(self, role, p):
                reply = await super().__call__(role, p)
                if role == "R6" and p.get("mode") == "plan_confirmed_items" and "y--" in json.dumps(p["input"]):
                    for plan in reply["repair_plans"].values():
                        plan["action"] += ", phrased otherwise"
                return reply

        two = project("two", ["x--", "y--"], ["z--"])
        # What the control arm's model would have said before the order is decided is never asked.
        for world in (NoPlan, OtherNeed, OtherText):
            with self.subTest(world.__name__):
                row, (_, current) = await compare("planning", LATEST, (Orders, world), two)
                self.assertEqual((row["status"], row["decisions"]["matched"], row["decisions"]["changed"],
                                  row["decisions"]["unattributed"]), ("improved", 2, 2, 0), row)
                self.assertFalse(any(role in ("R3", "R6") for role, _ in current.calls))
        # Without the shared plans each arm asks for its own. A changed order in one case then cannot vouch for a gain
        # that a different need or a different plan text in the other case may have caused.
        for world in (OtherNeed, OtherText):
            with self.subTest(world.__name__, shared=False), mock.patch("rsi.v2.shared_plans", ContextVar("off", default=None)):
                row, _ = await compare("planning", LATEST, (Orders, world), two)
                self.assertEqual((row["status"], row["reason"]), ("unverified", "unmatched_before_change"), row)
                self.assertEqual((row["decisions"]["matched"], row["decisions"]["mismatched"]), (1, 1))

        # End to end, the control arm's model failing at planning no longer decides the comparison.
        arms = iter((Orders, NoPlan))
        record, _, _ = await run(Orders, propose("planning", LATEST), ORDER_USER, [ORDER_BENCH], arm=lambda: next(arms)())
        [change] = record["checkpoint"]["v2"]["changes"]
        self.assertEqual((change["status"], change["outcome"]), ("adopted", "quality_improved"))

    async def test_only_an_interruption_of_the_shared_state_is_inherited(self):
        class LosesAnotherCase(Orders):
            async def __call__(self, role, p):
                if role == "R3" and p.get("mode") == "details" and "y--" in json.dumps(p["case"]):
                    raise RuntimeError("connection failed")
                return await super().__call__(role, p)
        two = project("two", ["x--", "y--"], ["z--"])
        # The findings were asked once, so both arms received the same unfinished case.
        row, _ = await compare("planning", LATEST, (LosesAnotherCase, Orders), two)
        self.assertEqual((row["status"], row["decisions"]["changed"]), ("improved", 1), row)
        self.assertNotIn("interrupted", row["decisions"])
        # The same failure met by each arm on its own, at the same place, is two interruptions, not an inheritance.
        with mock.patch("rsi.v2.shared_plans", ContextVar("off", default=None)):
            row, _ = await compare("planning", LATEST, (LosesAnotherCase, LosesAnotherCase), two)
        self.assertEqual((row["decisions"]["changed"], row["status"], row["reason"]), (1, "unverified", "interrupted"))
        self.assertEqual(row["decisions"]["interrupted"], {"current": ["r1c2"], "proposed": ["r1c2"]})

    async def test_a_repair_request_that_did_not_complete_decides_nothing(self):
        def failing(error, base=Orders):
            class Late(base):
                async def __call__(self, role, p):
                    if role == "R7" and p.get("mode") == "patch" and "y--" in json.dumps(p):
                        raise error
                    return await super().__call__(role, p)
            return Late

        class Gap(Orders):
            """The shared findings of y-- leave one lens unread, so both arms inherit an unfinished case."""
            async def __call__(self, role, p):
                if role == "R3" and "y--" in json.dumps(p["case"]):
                    if p.get("mode") == "overview":
                        return {"lenses": ["format", "extra"]}
                    if p.get("lens") == "extra":
                        raise RuntimeError("connection failed")
                return await super().__call__(role, p)

        two = project("two", ["x--", "y--"], ["z--"])
        for error in (RuntimeError("connection failed"), OSError("connection reset")):
            late = failing(error)
            for world, stopped in (((Orders, late), ([], ["r1c2"])), ((late, late), (["r1c2"], ["r1c2"])),
                                   ((late, Orders), (["r1c2"], []))):
                with self.subTest(type(error).__name__, proposed=world[0].__name__, current=world[1].__name__):
                    row, _ = await compare("planning", LATEST, world, two)
                    self.assertEqual(row["status"], "incomplete", row)
                    self.assertEqual(row["decisions"]["interrupted"], dict(zip(("proposed", "current"), stopped)))
        # An unfinished shared diagnosis is inherited; a repair request lost after the arms parted is still each arm's own.
        row, _ = await compare("planning", LATEST, (Gap, Gap), two)
        self.assertEqual(row["status"], "improved", row)
        row, _ = await compare("planning", LATEST, (Gap, failing(RuntimeError("connection failed"), Gap)), two)
        self.assertEqual((row["status"], row["decisions"]["interrupted"]), ("incomplete", {"current": ["r1c2"], "proposed": []}))

        # A reply that proposes nothing or an edit that cannot apply is a rejected repair, which the arms may differ on.
        def replying(reply):
            class Replies(Orders):
                async def __call__(self, role, p):
                    if role == "R7" and p.get("mode") == "patch" and "y--" in json.dumps(p):
                        return reply
                    return await super().__call__(role, p)
            return Replies
        for reply in ({"edits": [], "check": "none", "reason": "nothing to change"},
                      {"edits": [{"index": 1, "before": {"id": "other"}, "after": {}}], "check": "x", "reason": "y"},
                      {"edits": [], "check": "x"}):
            with self.subTest(reply=reply):
                row, _ = await compare("planning", LATEST, (Orders, replying(reply)), two)
                self.assertEqual(row["status"], "improved", row)
                self.assertNotIn("interrupted", row["decisions"])

        # End to end, the lost request in either arm leaves the code in force.
        arms = iter((Orders, failing(OSError("connection reset"))))
        for arm in (failing(RuntimeError("connection failed")), lambda: next(arms)()):
            record, _, _ = await run(Orders, propose("planning", LATEST), ORDER_USER, [two], arm=arm)
            [change] = record["checkpoint"]["v2"]["changes"]
            self.assertEqual((change["status"], change["outcome"], change["reason"]), ("rejected", "benchmark_failed", "two: incomplete"))

    async def test_an_unsettled_decision_both_arms_received_is_not_their_own(self):
        """Selection parts after the round's repairs: a repair request lost before that is the same in both arms."""
        def world(plans):
            class Lost(World):
                async def __call__(self, role, p):
                    if role == "R3" and p.get("mode") == "details" and plans == 2 and "q4x" in json.dumps(p["case"]):
                        reply = await super().__call__(role, p)
                        return {"items": [reply["items"][0], {**reply["items"][0], "claim": "second finding"}]}
                    if (role == "R7" and p.get("mode") == "patch" and "q4x" in json.dumps(p["input"])
                            and p["authorized_item"]["id"] == f"i{plans}"):
                        raise RuntimeError("connection reset")
                    return await super().__call__(role, p)
            return Lost
        bench = select_task("bench-task-2", "pq", ["p1", "p2", "q3", "q4x"], ["q7", "q8"], ["q6"])
        for plans in (1, 2):
            with self.subTest(plans=plans):
                row, (proposed, current) = await compare("selection", SMALLEST, world(plans), bench)
                self.assertFalse(any(role == "R7" for role, _ in current.calls))
                self.assertEqual((row["status"], row["decisions"]["changed"]), ("improved", 1), row)
                self.assertNotIn("interrupted", row["decisions"])

    def test_inherited_cases_are_those_of_the_shared_state(self):
        def case(key, **fields):
            return {"case_id": key, "route": "change", **fields}
        rounds = [{"round": 1, "cases": [case("a", incomplete=True), case("b", route="error"), case("c")]},
                  {"round": 2, "cases": [case("a", incomplete=True)]}]
        start = {"rounds": [], "cases": [case("a", incomplete=True), case("b"), case("c")]}
        # Composition and selection part after the round's cases: only those unfinished then are inherited.
        self.assertEqual(_inherited(start, None), {(1, "a")})
        self.assertEqual(_interrupted(rounds, _inherited(start, None)), ["r1c2", "r2c1"])
        # Planning parts before them: an unfinished shared diagnosis is inherited, a later failure is not.
        plans = {"cases": {"a": {"state": {"result": {"items": [], "diagnostic_gaps": [{"lens": "x"}]}}},
                           "b": {"state": {"result": {"items": [], "incomplete": True}, "failed": True}},
                           "c": {"state": {"result": {"items": []}}}}}
        self.assertEqual(_inherited({"phase": "swarm"}, plans), {(1, "a"), (1, "b")})
        self.assertEqual(_interrupted(rounds, _inherited({}, plans)), ["r2c1"])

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

    def test_a_difference_before_the_first_changed_decision_leaves_it_untested(self):
        def plan(case, round_=1, chosen=("i1", "i2"), context="same"):
            return {"id": f"phase1.r{round_}c{case}.planning", "parent": "p", "chosen": list(chosen), "context": context,
                    "offered": [{"id": "i1", "after": []}, {"id": "i2", "after": []}]}
        latest = ("i2", "i1")
        for name, current, proposed, unattributed in (
                # Only the order changed in one case; the other case was planned differently in each arm.
                ("other plan in the same round", [plan(1), plan(2)], [plan(1, chosen=latest), plan(2, context="other")], 1),
                ("plan text only", [plan(1, context="text")], [plan(1, chosen=latest)], 0),
                ("reached by one arm in the same round", [plan(1)], [plan(1, chosen=latest), plan(2)], 1),
                ("a difference that followed the change", [plan(1), plan(1, 2)], [plan(1, chosen=latest), plan(1, 2, context="x")], 0),
                ("one arm went on", [plan(1)], [plan(1, chosen=latest), plan(1, 2)], 0)):
            with self.subTest(name):
                found = _paired_decisions("planning", current, proposed)
                self.assertEqual(found["unattributed"], unattributed, found)
                expected = ("unmatched_before_change" if unattributed else
                            "input_mismatch" if name == "plan text only" else None)
                self.assertEqual(_unverified(found, False), expected)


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
                ("only other modules", {"target": ["planning"]}, {"target": [better]}, ("held", "no_benchmark"), 0),
                ("one of the modules", {"target": ["selection"]}, {"target": [better]}, ("held", "no_benchmark"), 0)):
            with self.subTest(name):
                change = await self.decide(tags, results)
                self.assertEqual((change["status"], change["outcome"], len(self.ran)), (*verdict, ran), change["reason"])
                # No task covers a module with evidence, so no proposal is requested. Otherwise every module is offered.
                requested = [p for role, p in self.call.calls if role == "POLICY"]
                self.assertEqual([sorted(p["modules"]) for p in requested],
                                 [] if name == "only other modules" else [["composition", "selection"]])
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


class SettingsTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_run_continues_only_with_the_settings_it_started_with(self):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            # A patience of zero is refused before the role search spends a request.
            searched = {**ORDER_USER, "project": "searched", "rsi_model_search": ["one", "two"]}
            call = Orders()
            with mock.patch("rsi.v2.configure_run_roles", side_effect=AssertionError("roles")), \
                    self.assertRaisesRegex(ValueError, "patience"):
                await run_v2(call, searched, store, store.begin("searched", searched, {}), phases=1, rounds=1, patience=0)
            self.assertEqual(call.calls, [])
            # The configuration the command line records for these settings.
            config = {"rounds": 1, "patience": 2, "v2": {"phases": 2, "meta_cost_repeats": 0}}
            record = store.begin(ORDER_USER["project"], ORDER_USER, config)
            options = {"phases": 2, "rounds": 1, "tasks": [ORDER_BENCH], "bench_call": Orders, "patience": 2, "cost_repeats": 0}
            with mock.patch("rsi.v2.layer2", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
                await run_v2(Orders(propose("planning", LATEST)), ORDER_USER, store, record, **options)
            state = store.get(record["id"])["checkpoint"]["v2"]
            self.assertEqual((state["stage"], state["settings"]),
                             ("testing_policy", {"phases": 2, "rounds": 1, "patience": 2, "cost_repeats": 0}))
            changed = {"phases": 1, "rounds": 2, "patience": 3, "cost_repeats": 2}

            async def refused():
                for name, value in changed.items():
                    call = Orders()
                    with self.subTest(name), self.assertRaisesRegex(ValueError, "started with"):
                        await run_v2(call, ORDER_USER, store, store.get(record["id"]), **{**options, name: value})
                    self.assertEqual(call.calls, [])
            await refused()
            # A checkpoint written before the settings and the case IDs were kept is held to its configuration.
            cp = store.get(record["id"])["checkpoint"]
            del cp["v2"]["settings"]
            for task in [cp["v2"]["provenance"]["target"], *cp["v2"]["provenance"]["meta"]]:
                del task["case_ids"]
            store.save(record["id"], cp)
            await refused()
            done = await run_v2(Orders(abstain), ORDER_USER, store, store.get(record["id"]), **options)
            self.assertEqual([phase["phase"] for phase in done["checkpoint"]["v2"]["phases"]], [1, 2])
            self.assertEqual(done["checkpoint"]["v2"]["changes"][0]["outcome"], "interrupted")


class SetupReserveTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_v2_run_without_design_cases_reserves_only_r1(self):
        from rsi.__main__ import prepare_run
        from rsi.optimization_layers import configure_run_roles
        from rsi.role_search import minimum_trials, validate_role_search
        manifest = {**ORDER_USER, "rsi_model_search": ["one", "two"]}
        config = validate_role_search(manifest["rsi_model_search"])
        need = minimum_trials(config) + 1
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            path = Path(d, "user.json")
            path.write_text(json.dumps(manifest))
            args = argparse.Namespace(manifest=path, rounds=1, max_calls=need, concurrency=1, env_file=None, model="stub")
            prepare_run(args, store, weighted=True)
            for data, weighted in ((manifest, False), ({**manifest, "design": [{"id": "design-0", "input": {"text": "w--"}, "expected": "w-"}]}, True)):
                path.write_text(json.dumps(data))
                with self.subTest(weighted=weighted), self.assertRaisesRegex(ValueError, f"at least {need + 1}"):
                    prepare_run(args, store, weighted=weighted)
            # The same reserve when the role search starts.
            model = mock.Mock(remaining=need, role_parameters={}, default_parameters={},
                              role_search_identity=lambda: "fixture",
                              measure_role_profile=mock.AsyncMock(side_effect=InterruptedError("searched")))
            record = store.begin("reserve", manifest, {})
            with self.assertRaisesRegex(ValueError, f"at least {need + 1}"):
                await configure_run_roles(model, manifest, store, record, {**config, "reuse": False})
            await configure_run_roles(model, manifest, store, record, {**config, "reuse": False}, weighted=True)
            self.assertTrue(model.measure_role_profile.await_count)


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


class ResumeTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_run_continues_only_with_the_references_it_was_started_with(self):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            record = store.begin(ORDER_USER["project"], ORDER_USER, {})
            options = {"phases": 2, "rounds": 1, "tasks": [ORDER_BENCH], "bench_call": Orders}
            with mock.patch("rsi.v2._compare", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
                await run_v2(Orders(propose("planning", LATEST)), ORDER_USER, store, record, **options)
            run_id = record["id"]

            def stored(column, change):
                [[saved]] = store.db.execute(f"SELECT {column} FROM runs WHERE id=?", (run_id,)).fetchall()
                data = json.loads(saved)
                change(data)
                store.db.execute(f"UPDATE runs SET {column}=? WHERE id=?", (json.dumps(data), run_id))

            async def resume(manifest=ORDER_USER, tasks=(ORDER_BENCH,)):
                return await run_v2(Orders(abstain), manifest, store, store.get(run_id), **{**options, "tasks": list(tasks)})

            for name, manifest, tasks, message in (("manifest", relabelled(ORDER_USER), [ORDER_BENCH], "manifest"),
                                                   ("task", ORDER_USER, [relabelled(ORDER_BENCH)], "tasks")):
                with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                    await resume(manifest, tasks)
            # A checkpoint written before the tasks were kept in it cannot show them; refuse rather than guess.
            stored("checkpoint", lambda cp: cp["v2"].pop("tasks"))
            with self.assertRaisesRegex(ValueError, "did not record its benchmark tasks"):
                await resume()
            # run-v2 kept their digest in the configuration, so its older runs still continue, with those tasks only.
            stored("config", lambda config: config.update(v2={"meta_tasks": digest([ORDER_BENCH])}))
            with self.assertRaisesRegex(ValueError, "tasks"):
                await resume(tasks=[relabelled(ORDER_BENCH)])
            done = await resume()
            self.assertEqual((done["status"], done["checkpoint"]["v2"]["changes"][0]["outcome"]), ("pending", "interrupted"))

    async def test_a_copy_of_the_record_read_before_an_interruption_changes_nothing(self):
        options = {"phases": 2, "rounds": 1, "bench_call": Orders}
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            record = store.begin(ORDER_USER["project"], ORDER_USER, {})
            with mock.patch("rsi.v2.run_to_review", side_effect=InterruptedError("stop")), self.assertRaises(InterruptedError):
                await run_v2(Orders(propose("planning", LATEST)), ORDER_USER, store, record, tasks=[ORDER_BENCH], **options)
            self.assertEqual(record["checkpoint"], {})  # What the caller still holds.
            call = Orders(abstain)
            with self.assertRaisesRegex(ValueError, "tasks"):
                await run_v2(call, ORDER_USER, store, record, tasks=[relabelled(ORDER_BENCH)], **options)
            self.assertEqual(call.calls, [])
            # With its own tasks the run goes on from the stored stage: the phases are not run again.
            done = await run_v2(call, ORDER_USER, store, record, tasks=[ORDER_BENCH], **options)
            self.assertEqual((done["status"], len(done["checkpoint"]["v2"]["phases"])), ("pending", 2))
            self.assertFalse(any(role in ("R3", "R6", "R7", "POLICY") for role, _ in call.calls))

    async def test_a_run_stopped_in_its_role_search_keeps_its_tasks(self):
        manifest = {**ORDER_USER, "rsi_model_search": {
            "strategy": "exhaustive", "roles": ["R7"], "models": ["one", "two"], "reasoning_efforts": ["low"],
            "role_cases": {"R7": [{"payload": {"probe": 1}, "checks": [{"path": ["ok"], "equals": True}]}]}}}
        call = Orders(abstain)
        call.role_parameters, call.default_parameters, call.role_search_identity = {}, {}, lambda: "fixture"
        call.measure_role_profile = mock.AsyncMock(side_effect=asyncio.CancelledError)
        options = {"phases": 2, "rounds": 1, "bench_call": Orders}
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            record = store.begin(manifest["project"], manifest, {})
            with self.assertRaises(asyncio.CancelledError):
                await run_v2(call, manifest, store, record, tasks=[ORDER_BENCH], **options)
            self.assertEqual(store.get(record["id"])["checkpoint"]["phase"], "rsi_model_search")
            for held in (record, store.get(record["id"])):
                with self.assertRaisesRegex(ValueError, "tasks"):
                    await run_v2(call, manifest, store, held, tasks=[relabelled(ORDER_BENCH)], **options)
            self.assertEqual(call.measure_role_profile.await_count, 1)


def relabelled(data):
    """The same inputs with another reference answer, which the input fingerprints do not tell apart."""
    return {**data, "final": [{**case, "expected": case["expected"] + "!"} for case in data["final"]]}


def abstain(p):
    return {"module": None, "reason": "no case"}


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
