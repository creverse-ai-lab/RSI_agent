"""Held-out cases must not reach a role or the optimized task before they are evaluated."""
import asyncio
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rsi.__main__ import begin_run
from rsi.fewshot import (
    HELD_ELSEWHERE,
    HeldOutExample,
    canonical,
    check_held_out_examples,
    held_elsewhere,
)
from rsi.optimization_layers import resolve_layers
from rsi.policy_memory import load_policy_memory
from rsi.profile_guard import guard_task_profiles
from rsi.role_search import check_held_out_role_cases
from rsi.store import Store
from rsi.v2 import fingerprint, overlaps, provenance, run_v2, validate_v2
from rsi.workflow import baseline_pipeline, build_graph, digest, validate_manifest

from .test_fewshot import DRAFT, Learner
from .test_workflow import RoleFixture

ROOT = Path(__file__).resolve().parents[1]
FINAL = {"text": "Red  Room\t"}
DESIGN = {"text": "  Home  "}


def trim():
    return json.loads((ROOT / "examples/trim.json").read_text())


def with_examples(*inputs):
    return {"steps": [{"id": "draft", "op": "llm", "sources": ["input"], "arg": "Trim the text.",
                       "examples": [{"sources": {"input": value}, "output": "x"} for value in inputs]}]}


def searching(*payloads):
    return {"models": ["one"], "roles": ["R6"],
            "role_cases": {"R6": [{"id": "dev-0", "payload": payload, "checks": [{"path": ["ok"], "equals": True}]}
                                  for payload in payloads]}}


class ExampleTest(unittest.TestCase):
    def test_an_example_of_a_held_out_input_is_refused(self):
        validation = {**trim(), "design_validation": [{"id": "v1", "input": {"text": " Blue "}, "expected": "Blue"}],
                      "frozen_controls": [{"id": "c1", "input": {"text": " Cold "}, "expected": "Cold"}]}
        for held in (FINAL, {"Room": 1, "text": "Red"}, {"text": " Blue "}, {"text": " Cold "}):
            manifest = deepcopy(validation)
            manifest["final"].append({"id": "keyed", "input": {"text": "Red", "Room": 1}, "expected": "Red"})
            with self.subTest(held=held), self.assertRaisesRegex(ValueError, "worked example repeats"):
                check_held_out_examples(with_examples(DESIGN, held), manifest)

    def test_design_examples_and_values_that_are_only_alike_are_kept(self):
        manifest = {**trim(), "final": [{"id": "n", "input": {"n": 1}, "expected": 1}]}
        for value in (DESIGN, {"n": 1.0}, {"n": True}, {"n": "1"}):
            check_held_out_examples(with_examples(value), manifest)
        # A bootstrapped example of a later step shows that step's sources, not the project input.
        later = {"steps": [{"id": "draft", "op": "select", "sources": ["input"], "arg": "text"},
                           {"id": "polish", "op": "llm", "sources": ["draft"], "arg": "Polish.",
                            "examples": [{"sources": {"draft": {"n": 1}}, "output": 1}]}]}
        check_held_out_examples(later, manifest)


class RoleCaseTest(unittest.TestCase):
    def manifest(self, *payloads, **extra):
        return {**trim(), "rsi_model_search": searching(*payloads), **extra}

    def test_inputs_and_sources_of_held_out_cases_are_refused(self):
        source = {**trim(), "final": [{"id": "held-out", "source_id": "book-7", "input": FINAL, "expected": "Red  Room"}]}
        for payload in ({"input": FINAL}, {"case": {"id": "c", "input": FINAL}},
                        {"examples": [{"sources": {"input": FINAL}, "output": "x"}]},
                        {"trace": [{"inputs": {"input": FINAL}}]}, {"case": {"source_id": "book-7"}}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "role_cases repeats"):
                check_held_out_role_cases({**source, "rsi_model_search": searching({"probe": 1}, payload)})
        validation = self.manifest({"input": {"text": " Blue "}},
                                   design_validation=[{"id": "v1", "input": {"text": " Blue "}, "expected": "Blue"}])
        with self.assertRaisesRegex(ValueError, "design_validation case 'v1'"):
            check_held_out_role_cases(validation)

    def test_text_local_ids_and_other_splits_are_not_matches(self):
        check_held_out_role_cases(trim())
        check_held_out_role_cases({**trim(), "rsi_model_search": ["one"]})
        # The held-out text inside other fields, a case ID shared with a held-out case, and a design input.
        check_held_out_role_cases(self.manifest({"note": FINAL["text"], "case": {"id": "held-out", "input": DESIGN}},
                                                {"input": {"text": FINAL["text"], "extra": 1}}, {"input": FINAL["text"]}))

    def test_an_empty_object_or_array_in_a_payload_is_no_copy_of_an_empty_input(self):
        from rsi.v2 import calibration as _calibration
        for empty in ([], {}):
            source = {**trim(), "final": [{"id": "held-out", "input": empty, "expected": 0}]}
            payload = {"mode": "plan", "prior_repairs": [], "experiment": {}, "items": [{"id": "i1"}]}
            with self.subTest(empty=empty):
                validate_manifest({**source, "rsi_model_search": searching(payload)})
                self.assertNotIn(digest(empty), _calibration({**trim(), "rsi_model_search": searching(payload)}))
        with self.assertRaisesRegex(ValueError, "role_cases repeats"):
            validate_manifest({**trim(), "final": [{"id": "held-out", "input": [0], "expected": 0}],
                               "rsi_model_search": searching({"items": [0]})})
        task = {"project": "bench", "guide": "Count.", "metric": "exact", "pipeline": trim()["pipeline"],
                "design": [], "dev": [{"id": "dev-0", "input": [], "expected": 0}],
                "final": [{"id": "final-0", "input": [1], "expected": 1}]}
        validate_v2({**trim(), "rsi_model_search": searching({"mode": "plan", "prior_repairs": []})}, [task], 1, 1)

    def test_optimas_validation_shares_no_role_case_input_but_may_reuse_local_ids(self):
        def layers(target, validation):
            return validate_manifest({**target, "optimization_layers": {"optimas": {"validation_project": validation}}})

        validation = trim()
        validation.update(project="other", pipeline={"steps": [{"id": "draft", "op": "select", "sources": ["input"], "arg": "text"}]})
        for split in ("design", "dev", "final"):
            for n, case in enumerate(validation[split]):
                case["input"] = {"text": f"other {split} {n}"}
        layers(self.manifest({"probe": 1}), validation)  # The same local case IDs, nothing else shared.
        with self.assertRaisesRegex(ValueError, "overlap"):
            layers(self.manifest({"input": validation["dev"][0]["input"]}), validation)
        with self.assertRaisesRegex(ValueError, "overlap"):
            layers(self.manifest({"case": {"source_id": "leading"}}), validation)


class StartTest(unittest.IsolatedAsyncioTestCase):
    """Wiring: validate_manifest, baseline_pipeline and the v2 fingerprint call the checks above."""

    def test_a_manifest_is_refused_and_the_demos_still_validate(self):
        for name, change in (("pipeline", {"pipeline": with_examples(FINAL)}),
                             ("role_cases", {"rsi_model_search": searching({"input": FINAL})})):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "repeat"):
                validate_manifest({**trim(), **change})
        validate_manifest({**trim(), "pipeline": with_examples(DESIGN), "few_shot": False})
        for path in sorted((ROOT / "examples").glob("*.json")):
            data = json.loads(path.read_text())
            if isinstance(data, dict) and "project" in data and "dev" in data:
                with self.subTest(path.name):
                    validate_manifest(data)

    async def test_an_approved_pipeline_with_a_held_out_example_keeps_the_pending_run(self):
        manifest = {**trim(), "few_shot": False}
        args = SimpleNamespace(max_calls=10)
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            first = store.begin("trim-example", {"older": True}, {})
            store.pending(first["id"], {"pipeline": with_examples(FINAL)})
            store.decide(first["id"], "approve")
            waiting = store.begin("trim-example", {"waiting": True}, {})
            store.pending(waiting["id"], {"pipeline": with_examples(DESIGN)})
            with self.assertRaisesRegex(ValueError, "final case 'held-out'"):
                begin_run(lambda **_: self.fail("no client before the check"), args, store, manifest, {})
            self.assertEqual(store.get(waiting["id"])["status"], "pending")
            self.assertEqual([row["id"] for row in store.runs("trim-example")], [waiting["id"], first["id"]])
            # The Python API reaches the same check before any role or task request.
            call = RoleFixture()
            run = store.begin("trim-example", manifest, {})
            graph = build_graph(call, manifest, store, run["id"], store.approved("trim-example"), 1)
            with self.assertRaisesRegex(ValueError, "worked example repeats"):
                await graph.ainvoke({"checkpoint": {}})
            self.assertEqual(call.calls, [])
            # run_v2 checks the approved pipeline of the stored run before its role search asks anything.
            searched = {**manifest, "rsi_model_search": searching({"probe": 1})}
            call.role_parameters, call.default_parameters, call.role_search_identity = {}, {}, lambda: "fixture"
            call.measure_role_profile = mock.AsyncMock(side_effect=AssertionError("probe"))
            run = store.begin("trim-example", searched, {})
            with self.assertRaisesRegex(ValueError, "worked example repeats"):
                await run_v2(call, searched, store, run, phases=1, rounds=1)
            self.assertEqual((call.calls, call.measure_role_profile.await_count), ([], 0))
        self.assertEqual(baseline_pipeline(manifest, with_examples(DESIGN)), with_examples(DESIGN))

    def test_meta_tasks_and_policy_memory_see_role_case_inputs(self):
        def old(project):
            cases = [case for split in ("design", "dev", "final", "frozen_controls", "design_validation")
                     for case in project.get(split, [])]
            return {"project": digest(project["project"]), "inputs": sorted({digest(case["input"]) for case in cases}),
                    "source_ids": sorted({digest(case["source_id"]) for case in cases if "source_id" in case})}

        for unchanged in (trim(), {**trim(), "rsi_model_search": ["one"]}, {**trim(), "rsi_model_search": searching({"probe": 1})}):
            self.assertEqual(fingerprint(unchanged), old(unchanged))
        task = {"project": "bench", "guide": "Trim.", "metric": "exact", "pipeline": trim()["pipeline"],
                "design": [], "dev": [{"id": "dev-0", "input": {"text": " probe "}, "expected": "probe"}],
                "final": [{"id": "final-0", "input": {"text": " other "}, "expected": "other"}]}
        target = {**trim(), "rsi_model_search": searching({"case": {"input": {"text": " probe "}}})}
        self.assertTrue(overlaps(provenance(target, [])["target"], fingerprint(task)))
        with self.assertRaisesRegex(ValueError, "independent"):
            validate_v2(target, [task], 1, 1)
        validate_v2({**target, "rsi_model_search": searching({"probe": 1})}, [task], 1, 1)

    def test_meta_tasks_see_a_source_id_that_names_a_case_of_another_project(self):
        def task(name, *, dev_source=None):
            return {"project": name, "guide": "Trim.", "metric": "exact", "pipeline": trim()["pipeline"], "design": [],
                    "dev": [{"id": "dev-0", "input": {"text": f" {name} dev "}, "expected": f"{name} dev",
                             **({"source_id": dev_source} if dev_source else {})}],
                    "final": [{"id": f"{name}-final", "input": {"text": f" {name} final "}, "expected": f"{name} final"}]}
        for name, target, tasks in (
                ("META source_id names another META case", trim(), [task("a", dev_source="b-final"), task("b")]),
                ("and the other way round", trim(), [task("b"), task("a", dev_source="b-final")]),
                ("META source_id names a target case", trim(), [task("a", dev_source="held-out")]),
                ("a role case source_id names a META case",
                 {**trim(), "rsi_model_search": searching({"case": {"source_id": "b-final"}})}, [task("b")])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "independent"):
                validate_v2(target, tasks, 1, 1)
        # Local IDs alone, such as dev-0 in every project here, name nothing outside their project.
        validate_v2({**trim(), "rsi_model_search": searching({"probe": 1})}, [task("a"), task("b")], 1, 1)


def punctuation(name, dev, final, shown=()):
    """A project for tests.test_fewshot.Learner; `shown` are inputs its pipeline shows as worked examples."""
    examples = {"examples": [{"sources": {"input": text}, "output": text[:-1]} for text in shown]} if shown else {}
    return {"project": name, "guide": "Collapse doubled marks.", "metric": "exact", "research_features": "baseline",
            "pipeline": {"steps": [{**DRAFT, **examples}]}, "few_shot": False, "redesign": False,
            "dev": [{"id": "dev-0", "input": dev, "expected": dev[:-1]}],
            "final": [{"id": "final-0", "input": final, "expected": final[:-1]}]}


class CrossProjectTest(unittest.IsolatedAsyncioTestCase):
    """The projects of one run, and the runs a policy memory reads, never show one another's held-out inputs."""

    def test_a_supplied_pipeline_may_not_show_a_held_out_input_of_another_project(self):
        target, meta, other = punctuation("t", "a--", "b.."), punctuation("m", "c--", "d.."), punctuation("o", "e--", "f..")
        for name, manifest, tasks in (
                ("META shows the target's", target, [punctuation("m", "c--", "d..", ["b.."])]),
                ("the target shows META's", punctuation("t", "a--", "b..", ["d.."]), [meta]),
                ("META shows a later META's", target, [punctuation("m", "c--", "d..", ["f.."]), other]),
                ("META shows an earlier META's", target, [meta, punctuation("o", "e--", "f..", ["d.."])])):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "worked example repeats"):
                validate_v2(manifest, tasks, 1, 1)
        # Examples of a project's own inputs, the same shown input in two projects, and shared local IDs are allowed.
        validate_v2(punctuation("t", "a--", "b..", ["a--", "z.."]), [punctuation("m", "c--", "d..", ["c--", "z.."]), other], 1, 1)

    def test_the_role_validation_project_and_the_target_are_checked_both_ways(self):
        def target(project, shown=()):
            return {**punctuation("t", "a--", "b..", shown), "rsi_model_search": searching({"probe": 1}),
                    "optimization_layers": {"optimas": {"validation_project": project}}}
        clean = {key: value for key, value in punctuation("v", "c--", "d..").items() if key not in ("few_shot", "redesign")}
        leaking = {**clean, "pipeline": punctuation("v", "c--", "d..", ["b.."])["pipeline"]}
        for manifest in (target(leaking), target(clean, ["d.."])):
            with self.subTest(manifest["pipeline"]), self.assertRaisesRegex(ValueError, "worked example repeats"):
                validate_v2(manifest, [], 1, 1)
        validate_v2(target(clean), [], 1, 1)
        # An approved pipeline is checked against the role validation project as the run starts.
        with self.assertRaisesRegex(ValueError, "of project 'v'"):
            baseline_pipeline(target(clean), punctuation("t", "a--", "b..", ["d.."])["pipeline"])

    async def test_an_approved_pipeline_that_shows_a_meta_held_out_input_keeps_the_pending_run(self):
        manifest, meta = punctuation("t", "a--", "b.."), punctuation("m", "c--", "d..")
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            first = store.begin("t", {"older": True}, {})
            store.pending(first["id"], {"pipeline": punctuation("t", "a--", "b..", ["d.."])["pipeline"]})
            store.decide(first["id"], "approve")
            waiting = store.begin("t", {"waiting": True}, {})
            store.pending(waiting["id"], {"pipeline": manifest["pipeline"]})
            args = SimpleNamespace(max_calls=10)
            with self.assertRaisesRegex(ValueError, "final case 'final-0' of project 'm'"):
                begin_run(lambda **_: self.fail("no client before the check"), args, store, manifest, {}, [meta])
            self.assertEqual(store.get(waiting["id"])["status"], "pending")
            run = store.begin("t", manifest, {})
            call = Learner()
            with self.assertRaisesRegex(ValueError, "of project 'm'"):
                await run_v2(call, manifest, store, run, phases=1, rounds=1, tasks=[meta], bench_call=Learner)
            self.assertEqual(call.calls, [])

    def test_a_malformed_target_gets_the_same_message_with_optimas(self):
        for change, message in (({"dev": [{"id": "leading"}]}, "dev cases need id and input"),
                                ({"design": None}, "design must contain evaluation cases"),
                                ({"final": ["x"]}, "final cases need id and input")):
            for layers in ({}, {"rsi_model_search": ["one"], "optimization_layers": {"optimas": True}}):
                with self.subTest(change=change, layers=layers), self.assertRaisesRegex(ValueError, message):
                    validate_manifest({**trim(), **change, **layers})

    async def test_a_stored_run_the_validation_project_check_now_refuses_can_still_be_decided(self):
        from rsi.session import decide, open_checkpointer, run_to_review
        from .test_graph_structure import trim_manifest
        validation = {"project": "roles-check", "guide": "Trim.", "metric": "exact", "design": [],
                      "pipeline": with_examples({"text": " held "}),
                      "dev": [{"id": "rv-dev", "input": {"text": " other "}, "expected": "other"}],
                      "final": [{"id": "rv-final", "input": {"text": " held "}, "expected": "held"}]}
        manifest = {**trim_manifest(), "rsi_model_search": ["one"],
                    "optimization_layers": {"optimas": {"validation_project": validation}}}
        with self.assertRaisesRegex(ValueError, "worked example repeats"):
            validate_manifest(manifest)
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            run_id = store.begin("test", manifest, {"rounds": 2})["id"]
            with mock.patch("rsi.workflow.check_held_out_examples", lambda *_a, **_k: None):  # as an earlier version accepted it
                async with open_checkpointer(store.path) as saver:
                    graph = build_graph(RoleFixture(), manifest, store, run_id, None, 2, checkpointer=saver)
                    self.assertIsNotNone(await run_to_review(graph, run_id, {}, persistent=True))
            self.assertEqual((await decide(store, store.path, run_id, "approve"))["status"], "approved")

    async def test_r7_examples_are_refused_for_the_held_out_inputs_of_every_project_of_the_run(self):
        target, meta = punctuation("t", "a--", "b.."), punctuation("m", "c--", "d..")

        class Reply:
            async def __call__(self, role, payload):
                return {"pipeline": {"steps": [{**DRAFT, "examples": [{"sources": {"input": "b.."}, "output": "b."}]}]}}

        await guard_task_profiles(Reply(), meta, None)("R7", {})  # The META task alone does not know "b..".
        with held_elsewhere(target):
            guard = guard_task_profiles(Reply(), meta, None)
            with self.assertRaisesRegex(HeldOutExample, "repeats a held-out input") as refused:
                await guard("R7", {})
            self.assertNotIn("final-0", str(refused.exception))
            with self.assertRaises(KeyError), held_elsewhere(meta):
                raise KeyError("a failed run")
            self.assertEqual(set(HELD_ELSEWHERE.get()), {canonical("b..")})
        self.assertEqual(HELD_ELSEWHERE.get(), {})

        async def seen(project):
            with held_elsewhere(project):
                await asyncio.sleep(0)
                return set(HELD_ELSEWHERE.get())
        self.assertEqual(await asyncio.gather(seen(target), seen(meta)), [{canonical("b..")}, {canonical("d..")}])

        async def inner(*_args, **_options):
            return set(HELD_ELSEWHERE.get())
        with mock.patch("rsi.v2._run_v2", inner):
            self.assertEqual(await run_v2(None, target, None, None, phases=1, tasks=[meta]), {canonical("b.."), canonical("d..")})


class PolicyMemoryExampleTest(unittest.IsolatedAsyncioTestCase):
    """An example input is shown data: a policy memory source and this run may not show each other's cases in one."""

    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(Path(folder.name, "db"))
        self.addCleanup(self.store.close)

    def approve(self, name, shown):
        run = self.store.begin(name, {"approved": name}, {})
        self.store.pending(run["id"], {"pipeline": punctuation(name, "x--", "y..", shown)["pipeline"]})
        self.store.decide(run["id"], "approve")

    async def source(self, manifest, sources=(), tasks=()):
        memory = await load_policy_memory(self.store, sources, manifest, tasks) if sources else None
        record = self.store.begin(manifest["project"], manifest, {})
        return (await run_v2(Learner(), manifest, self.store, record, phases=1, rounds=1, tasks=tasks, memory=memory))["id"]

    async def assertRefused(self, run_id, manifest):
        with self.assertRaisesRegex(ValueError, "shares a project, an input"):
            await load_policy_memory(self.store, [run_id], manifest, [])

    async def test_a_source_that_shows_a_held_out_input_of_this_task_is_refused(self):
        shows = await self.source(punctuation("src", "a--", "b..", ["q.."]))
        await self.assertRefused(shows, punctuation("cur", "c--", "q.."))
        self.approve("only-approved", ["r.."])
        approved = await self.source(punctuation("only-approved", "e--", "f.."))
        await self.assertRefused(approved, punctuation("cur", "c--", "r.."))
        # Inherited: a run that read the source passes what the source showed on to its own readers.
        later = await self.source(punctuation("later", "g--", "h.."), [shows])
        await self.assertRefused(later, punctuation("cur", "c--", "q.."))
        # Two runs that show the same example input, which is a case of neither, stay independent.
        await load_policy_memory(self.store, [shows], punctuation("cur", "c--", "d..", ["q.."]), [])

    async def test_this_task_may_not_show_an_input_of_a_source(self):
        plain = await self.source(punctuation("plain", "a--", "b.."))
        await self.assertRefused(plain, punctuation("cur", "c--", "d..", ["b.."]))
        with self.assertRaisesRegex(ValueError, "shares a project, an input"):
            await load_policy_memory(self.store, [plain], punctuation("cur", "c--", "d.."), [punctuation("m", "e--", "f..", ["a--"])])
        self.approve("cur", ["a--"])
        await self.assertRefused(plain, punctuation("cur", "c--", "d.."))
        await load_policy_memory(self.store, [plain], punctuation("other", "c--", "d.."), [])

    async def test_benchmark_and_role_validation_examples_and_a_later_approval_are_checked(self):
        # A source's META task is not stored with it, so the inputs its pipeline shows are kept in its provenance.
        meta = await self.source(punctuation("src", "a--", "b.."), tasks=[punctuation("src-m", "c--", "d..", ["q.."])])
        await self.assertRefused(meta, punctuation("cur", "e--", "q.."))
        plain = await self.source(punctuation("plain", "g--", "h.."))
        # This run's role validation project shows a source's held-out input; a source's own one is recorded alike.
        validation = {key: value for key, value in punctuation("v", "i--", "j..", ["h.."]).items()
                      if key not in ("few_shot", "redesign")}
        optimas = {**punctuation("cur", "e--", "f.."), "rsi_model_search": searching({"probe": 1}),
                   "optimization_layers": {"optimas": {"validation_project": validation}}}
        await self.assertRefused(plain, optimas)
        self.assertEqual(provenance(optimas, [])["role_validation"]["sent"], [digest("h..")])
        self.assertNotIn("sent", provenance(punctuation("cur", "e--", "f.."), [punctuation("m", "k--", "l..")])["meta"][0])
        # A pipeline approved after the memory was read is checked when the run starts, before any request.
        manifest = punctuation("late", "e--", "f..")
        memory = await load_policy_memory(self.store, [plain], manifest, [])
        self.approve("late", ["h.."])
        call = Learner()
        with self.assertRaisesRegex(ValueError, "approved pipeline shows an input"):
            await run_v2(call, manifest, self.store, self.store.begin("late", manifest, {}), phases=1, rounds=1, memory=memory)
        self.assertEqual(call.calls, [])


if __name__ == "__main__":
    unittest.main()
