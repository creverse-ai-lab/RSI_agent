"""Worked examples that R7 writes during a v2 run are shown data, as those of a supplied or approved pipeline are.

A policy memory source may not have shown an input of the run that reads it, and a run that reads one may not show an
input of the source's tasks. Examples that only equal each other are no case of either run.
"""
import asyncio
import contextlib
import json
import sqlite3
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.policy_memory import load_policy_memory
from rsi.profile_guard import EXAMPLES
from rsi.store import Store
from rsi.v2 import run_v2
from rsi.workflow import digest

from .test_fewshot import DRAFT, Learner
from .test_held_out_isolation import punctuation
from .test_policy_memory import PLAN_BENCH, PLAN_TARGET
from .test_v2 import BENCH, SMALLEST, USER, World

REFUSED = "shares a project, an input"
# Learner options under which R7 is asked for patches.
REPAIRS = {"initial_route": "change", "trial": None}


def example(value):
    return [{"sources": {"input": value}, "output": "x"}]


class Copies(World):
    """tests.test_v2_integration.CommandTest's world without a supplied pipeline: R7 designs a model step that shows
    `shown` as a worked example, and TASK copies the text it is given."""

    def __init__(self, proposal=None, shown=None, guide=None):
        super().__init__(proposal)
        self.shown, self.guide = shown, guide

    async def __call__(self, role, p):
        if role == "R7" and p.get("mode") == "initial":
            self.calls.append((role, deepcopy(p)))
            shows = self.shown is not None and (self.guide is None or self.guide in json.dumps(p))
            return {"pipeline": {"steps": [{**DRAFT, **({"examples": example(self.shown)} if shows else {})}]}}
        if role == "TASK" and p.get("instruction") == "copy":
            self.calls.append((role, deepcopy(p)))
            return {"output": p["sources"]["input"]["text"]}
        return await super().__call__(role, p)


class Shows(Learner):
    """R7 shows the next of `shown[mode]` as a worked example in the modes named, then answers as Learner does."""

    def __init__(self, shown, **options):
        super().__init__(**options)
        self.shown = {mode: list(values) for mode, values in shown.items()}

    async def __call__(self, role, payload):
        mode = payload.get("mode") if role == "R7" else None
        if not self.shown.get(mode):
            return await super().__call__(role, payload)
        self.calls.append((role, deepcopy(payload)))
        rows = example(self.shown[mode].pop(0))
        if mode == "initial":
            return {"pipeline": {"steps": [{**DRAFT, "examples": rows}]}}
        if mode == "redesign":
            return {"reason": "Show the rule", "candidates": [
                {"pipeline": {"steps": [{**DRAFT, "arg": "both", "examples": rows}]}, "changes": ["examples"], "check": "c"}]}
        before = payload["pipeline"]["steps"][0]
        return {"edits": [{"index": 0, "before": before, "after": {**before, "examples": rows}}],
                "check": "Inspect punctuation", "reason": "Show the rule"}


def designed(name, dev, final, **options):
    """A punctuation project without a supplied pipeline, so R7 designs the first one."""
    return {**punctuation(name, dev, final), "pipeline": None, **options}


class GeneratedMemoryTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "db")
        self.store = Store(self.path)
        self.addCleanup(self.store.close)

    async def start(self, call, manifest, *, sources=(), tasks=(), phases=1, bench_call=None):
        memory = await load_policy_memory(self.store, sources, manifest, tasks) if sources else None
        record = self.store.begin(manifest["project"], manifest, {})
        return await run_v2(call, manifest, self.store, record, phases=phases, rounds=1, tasks=tasks,
                            bench_call=bench_call, memory=memory)

    async def assertRefused(self, run_id, manifest, tasks=()):
        with self.assertRaisesRegex(ValueError, REFUSED):
            await load_policy_memory(self.store, [run_id], manifest, tasks)

    async def test_an_improvement_found_while_showing_a_held_out_input_of_the_reader_is_not_offered(self):
        user = {key: value for key, value in USER.items() if key != "pipeline"}
        held = PLAN_TARGET["final"][0]["input"]
        records = {}
        for name, shown in (("leaks", held), ("control", {"text": "w--"})):
            manifest = {**user, "project": f"user-{name}"}
            records[name] = await self.start(Copies(SMALLEST, shown), manifest, tasks=[BENCH], phases=2, bench_call=World)
            [change] = records[name]["checkpoint"]["v2"]["changes"]
            self.assertEqual((change["status"], change["outcome"]), ("adopted", "quality_improved"))
        await self.assertRefused(records["leaks"]["id"], PLAN_TARGET, [PLAN_BENCH])
        # The same run with an example of no input of the reader is still evidence the reader may use.
        memory = await load_policy_memory(self.store, [records["control"]["id"]], PLAN_TARGET, [PLAN_BENCH])
        self.assertEqual([edit["use"] for edit in memory["edits"]], ["reusable"])
        # Only digests are kept.
        self.assertEqual(records["leaks"]["checkpoint"]["v2"]["shown"], [digest(held)])

    async def test_patch_and_redesign_examples_and_those_of_a_benchmark_graph_are_kept(self):
        # Two patches in a row: the last pipeline shows only the first example.
        patched = await self.start(Shows({"patch": ["p..", "s.."]}, **REPAIRS), punctuation("patched", "a--", "b.."))
        self.assertEqual(patched["checkpoint"]["pipeline"]["steps"][0]["examples"], example("p.."))
        # Both patches show a held-out input of their own project and are refused; the redesign that follows is kept.
        redesigned = await self.start(Shows({"patch": ["b..", "b.."], "redesign": ["r.."]}, **REPAIRS),
                                      {**punctuation("redesigned", "a--", "b.."), "redesign": {"candidates": 1}})
        self.assertEqual(redesigned["checkpoint"]["rounds"][0]["redesign"]["status"], "compared")
        # A benchmark project is repaired in graphs of its own.
        benched = await self.start(World(SMALLEST), {**USER, "project": "benched"}, tasks=[punctuation("m", "c--", "d..")],
                                   phases=2, bench_call=lambda: Shows({"patch": ["m.."]}, **REPAIRS))
        self.assertIn("benchmark", benched["checkpoint"]["v2"]["changes"][0])
        for record, values in ((patched, ["p..", "s.."]), (redesigned, ["r.."]), (benched, ["m.."])):
            self.assertEqual(record["checkpoint"]["v2"]["shown"], sorted(map(digest, values)))
        for value in ("p..", "s.."):
            await self.assertRefused(patched["id"], punctuation("cur", "c--", value))
        await self.assertRefused(redesigned["id"], punctuation("cur", "c--", "r.."))
        await self.assertRefused(benched["id"], punctuation("cur", "k--", "m.."))
        # Examples of a run's own inputs are in its fingerprint already.
        call = Shows({"patch": ["a--"]}, **REPAIRS)
        own = await self.start(call, punctuation("own", "a--", "b.."))
        self.assertEqual(own["checkpoint"]["pipeline"]["steps"][0]["examples"], example("a--"))
        self.assertNotIn("shown", own["checkpoint"]["v2"])

    async def test_a_source_recorded_before_examples_were_kept_shows_its_first_and_last_pipelines(self):
        for name, call, manifest, key in (
                ("first", Shows({"initial": ["q.."]}), designed("legacy-first", "a--", "b.."), "initial"),
                ("last", Shows({"patch": ["q.."]}, **REPAIRS), punctuation("legacy-last", "a--", "b.."), "pipeline")):
            with self.subTest(name):
                record = await self.start(call, manifest)
                cp = record["checkpoint"]
                self.assertEqual(cp[key]["steps"][0]["examples"], example("q.."))
                cp["v2"].pop("shown", None)
                with contextlib.closing(sqlite3.connect(self.path)) as db, db:
                    db.execute("UPDATE runs SET checkpoint=? WHERE id=?", (json.dumps(cp), record["id"]))
                await self.assertRefused(record["id"], punctuation("cur", "c--", "q.."))
                await load_policy_memory(self.store, [record["id"]], punctuation("cur", "c--", "d.."), [])

    async def test_an_interrupted_run_keeps_what_it_showed_and_continues_with_it(self):
        class Cancelled(Shows):
            """Cancelled as the first patch arrives, before anything of the round is saved."""

            async def __call__(self, role, payload):
                reply = await super().__call__(role, payload)
                if role == "R7":
                    # LangGraph can execute this node in its own task. Interrupt the run that owns the graph.
                    running.cancel()
                return reply

        manifest = punctuation("src", "a--", "b..")
        record = self.store.begin("src", manifest, {})
        running = asyncio.create_task(run_v2(Cancelled({"patch": ["p.."]}, **REPAIRS), manifest,
                                             self.store, record, phases=1, rounds=1))
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertIsNone(EXAMPLES.get())
        stored = self.store.get(record["id"])
        self.assertEqual((stored["checkpoint"]["v2"]["shown"], stored["checkpoint"]["rounds"]), ([digest("p..")], []))
        done = await run_v2(Shows({"patch": ["s.."]}, **REPAIRS), manifest, self.store, stored, phases=1, rounds=1)
        self.assertEqual(done["status"], "pending")
        self.assertEqual(done["checkpoint"]["v2"]["shown"], sorted([digest("p.."), digest("s..")]))
        for value in ("p..", "s.."):
            await self.assertRefused(done["id"], punctuation("cur", "c--", value))
        # A run that reads it passes what it showed on to its own readers.
        later = await self.start(Learner(), punctuation("later", "e--", "f.."), sources=[done["id"]])
        await self.assertRefused(later["id"], punctuation("cur", "c--", "p.."))

    async def test_concurrent_runs_keep_only_their_own_examples(self):
        first, second = await asyncio.gather(self.start(Shows({"initial": ["q.."]}), designed("one", "a--", "b..")),
                                             self.start(Shows({"initial": ["r.."]}), designed("two", "c--", "d..")))
        self.assertEqual((first["checkpoint"]["v2"]["shown"], second["checkpoint"]["v2"]["shown"]),
                         ([digest("q..")], [digest("r..")]))

    async def test_a_reader_may_not_show_an_input_of_the_tasks_its_memory_comes_from(self):
        earlier = (await self.start(Learner(), punctuation("earlier", "e--", "f..")))["id"]
        source = (await self.start(Learner(), punctuation("src", "a--", "b..", ["z.."]), sources=[earlier],
                                 tasks=[punctuation("src-m", "g--", "h..")]))["id"]
        for value in ("a--", "b..", "g--", "h..", "e--", "f.."):
            with self.subTest(initial=value):
                call = Shows({"initial": [value]})
                with self.assertRaisesRegex(ValueError, "repeats a held-out input") as refused:
                    await self.start(call, designed(f"cur-{value}", "c--", "d.."), sources=[source])
                self.assertNotIn(value, str(refused.exception))
                self.assertEqual([role for role, _ in call.calls if role == "TASK"], [])
        call = Shows({"patch": ["a--", "e--"], "redesign": ["g--"]}, **REPAIRS)
        record = await self.start(call, {**punctuation("cur", "c--", "d.."), "redesign": {"candidates": 1}}, sources=[source])
        rd = record["checkpoint"]["rounds"][0]
        self.assertEqual(rd["redesign"]["status"], "withheld")
        self.assertRegex(rd["redesign"]["reason"], "repeats a held-out input")
        self.assertEqual(record["checkpoint"]["pipeline"], {"steps": [DRAFT]})
        shown = [p for role, p in call.calls if role == "TASK" and "examples" in p]
        self.assertEqual(shown, [])
        self.assertNotIn("shown", record["checkpoint"]["v2"])
        # An example that the source also shows, which is an input of neither run, is allowed.
        record = await self.start(Shows({"initial": ["z.."]}), designed("same-example", "c--", "d.."), sources=[source])
        self.assertEqual(record["checkpoint"]["initial"]["steps"][0]["examples"], example("z.."))


if __name__ == "__main__":
    unittest.main()
