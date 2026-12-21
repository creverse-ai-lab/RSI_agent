"""run-v2 takes every option of run, adds the role and TASK model searches, and reports all phases as one history."""
import argparse
import asyncio
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from rsi.dashboard import run_report
from rsi.__main__ import export_frozen_pool, main, read_fact_labels, review, run, run_two_layer
from rsi.model import PRESERVE_PIPELINE_FORM, PRESERVE_PROMPT_FORM, PROMPT_DIR, ROLES, AzureModel
from rsi.store import Store
from rsi.v2 import run_v2, validate_v2
from rsi.workflow import validate_manifest
from tests import test_v2_matched as matched
from tests.test_joint_workflow import CHEAP, DEFAULT, JointFixture
from tests.test_v2 import BENCH, SMALLEST, USER, World, task

RATES = {"uncached_input": 1, "cached_input": 0.1, "output": 2}
CHECK = task("role-check", "p", ["p21"], ["p22"], ["p23"])
SEARCH = {"rsi_model_search": {"strategy": "exhaustive", "roles": ["R7"], "models": ["one", "two"], "reasoning_efforts": ["low"],
                               "role_cases": {"R7": [{"payload": {"probe": 1}, "checks": [{"path": ["ok"], "equals": True}]}]}},
          "optimization_layers": {"optimas": {"validation_project": CHECK, "calls_per_trial": 64}}}


def validated_on(**changes):
    """SEARCH with a changed role validation project."""
    return {**SEARCH, "optimization_layers": {"optimas": {"validation_project": {**CHECK, **changes}, "calls_per_trial": 64}}}


JOINT_SEARCH = {"joint_search": {"profiles": [DEFAULT, CHEAP], "max_candidates": 4}}


class CommandTest(unittest.TestCase):
    """The real command and client. Only the HTTP request is replaced."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.db = self.path / "runs.sqlite"
        self.prompts = {role: (PROMPT_DIR / f"{role}.md").read_text().rstrip("\n") for role in ROLES}
        self.world, self.good, self.sent, self.clients = World(SMALLEST), "two", [], []
        self.enterContext(mock.patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://example.invalid",
                                                       "AZURE_OPENAI_API_KEY": "test"}))
        self.enterContext(mock.patch("rsi.model._post", side_effect=self.reply))

        def client(**options):
            self.clients.append(AzureModel(**options))
            return self.clients[-1]
        self.enterContext(mock.patch("rsi.__main__.AzureModel", client))

    def reply(self, endpoint, key, request, timeout):
        role = next(role for role, text in self.prompts.items() if request["instructions"].startswith(text))
        payload = json.loads(request["input"].split("\n", 1)[1])
        self.sent.append((role, request["model"], request["instructions"], payload))
        if "probe" in payload:
            content = {"ok": request["model"] == self.good}
        elif role == "R7" and self.good and request["model"] != self.good:
            content = {"edits": [], "check": "none", "reason": "no idea"}
        elif payload.get("mode") == "replan_blocked_item":
            content = {}  # No other plan.
        else:
            content = asyncio.run(self.world(role, payload))
        return {"model": request["model"], "status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(content)}]}],
            "usage": {"input_tokens": 48, "output_tokens": 6, "input_tokens_details": {"cached_tokens": 0}}}

    def file(self, data, name=None):
        path = self.path / f"{name or data['project']}.json"
        path.write_text(json.dumps(data))
        return str(path)

    def command(self, *args, code=0):
        output, error = io.StringIO(), io.StringIO()
        with mock.patch("sys.argv", ["rsi", "--db", str(self.db), *map(str, args)]), \
             redirect_stdout(output), redirect_stderr(error):
            try:
                main()
                status = 0
            except SystemExit as stop:
                status = stop.code
        self.assertEqual(status, code, error.getvalue())
        self.stderr = error.getvalue()
        return error.getvalue() if code == 1 else json.loads(output.getvalue())

    def v2(self, manifest, *flags, tasks=(BENCH,), **options):
        metas = [part for data in tasks for part in ("--meta-task", self.file(data, f"meta-{data['project']}"))]
        return self.command("run-v2", self.file(manifest), "--rounds", 1, "--model", "stub", *metas, *flags, **options)

    def test_invalid_settings_leave_the_pending_run_in_place(self):
        plan = {"steps": [{"id": "kept", "op": "select", "sources": ["input"], "arg": "text"}]}
        spec = {"guide": USER["guide"], "metric": "semantic", "requirements": [], "preferences": [], "weights": {"G1": 1}}
        with Store(self.db) as store:
            source = store.begin("source", USER, {})["id"]
            store.pending(source, {"pipeline": plan, "spec": spec})
            store.pending(store.begin(USER["project"], USER, {})["id"], {"pipeline": plan})
            store.decide(store.runs(USER["project"])[0]["id"], "approve")
            store.pending(store.begin(USER["project"], USER, {"rounds": 2})["id"], {"pipeline": plan})
            before = store.runs(USER["project"])
        prices = self.file({"model_tariffs": {"stub": {"rates": RATES}}}, "prices")
        semantic = {**USER, "metric": "semantic"}
        overlap = {**CHECK, "project": "other-name"}
        for name, change, flags, meta, reason in (
                ("unknown spec", {}, ["--spec-from", "missing"], BENCH, "Unknown run"),
                ("other metric", {}, ["--spec-from", source], BENCH, "different guide or metric"),
                ("frozen weights", {**semantic, "weights": {"G1": 0.5, "G2": 0.5}}, ["--spec-from", source], BENCH, "conflict"),
                # The manifest's own pipeline has this step, but the approved one that the run would start from has not.
                ("revision", {}, ["--revise-on-rejection", "draft", "check"], BENCH, "missing from the baseline"),
                ("prompt form", {"prompt_form": "strict"}, [], BENCH, "prompt_form"),
                ("pipeline form", {"pipeline_form": "strict"}, [], BENCH, "pipeline_form"),
                ("long prices", {}, ["--long-usd-per-million", 1, 1, 1, 1], BENCH, "--long-context-above"),
                ("other tariff", {}, ["--parameters", prices, "--usd-per-million", 5, 5, 5], BENCH, "Conflicting"),
                ("search budget", SEARCH, ["--max-calls", 195], BENCH, "at least 196"),
                ("validation data", SEARCH, ["--max-calls", 400], overlap, "independent"),
                ("validation name", validated_on(project=USER["project"]), ["--max-calls", 400], BENCH, "other than the target"),
                ("validation criteria", validated_on(spec_from=source), ["--max-calls", 400], BENCH, "without spec_from"),
                ("validation revision", validated_on(revise_on_rejection=["none", "check"]), ["--max-calls", 400], BENCH,
                 "missing from the baseline"),
                ("patience", {}, ["--patience", 0], BENCH, "patience"),
                # Options that would be accepted and then do nothing.
                ("axis review of no sheet", {}, ["--axis-review"], BENCH, "axis_review"),
                ("empty focus", {}, ["--focus-axis", ""], BENCH, "focus_axis must be a nonempty"),
                ("empty source", {}, ["--spec-from", ""], BENCH, "spec_from must be a nonempty"),
                ("exact weights", {"weights": {"G1": "x"}}, [], BENCH, "exact metric"),
                ("benchmark exact weights", {}, [], {**BENCH, "weights": {"G1": 1}}, "exact metric"),
                ("memory without benchmark", {}, ["--policy-memory-from", source], None, "needs --meta-task"),
                ("benchmark form", {}, [], {**BENCH, "prompt_form": "strict"}, "prompt_form"),
                ("benchmark revision", {}, [], {**BENCH, "revise_on_rejection": ["none", "check"]}, "missing from the baseline"),
                ("benchmark weights", {}, [], {**BENCH, "metric": "semantic", "weights": {"G1": 2}}, "nonnegative"),
                ("benchmark search", {}, [], {**BENCH, **JOINT_SEARCH}, "search of their own")):
            with self.subTest(name):
                self.assertIn(reason, self.v2({**USER, **change}, *flags, tasks=[meta] if meta else [], code=1))
        with Store(self.db, read_only=True) as store:
            self.assertEqual(store.runs(USER["project"]), before)
        self.assertEqual((before[0]["status"], self.sent, self.clients), ("pending", [], []))

    def test_a_client_that_cannot_be_created_leaves_the_earlier_run_in_place(self):
        plan = {"steps": [{"id": "kept", "op": "select", "sources": ["input"], "arg": "text"}]}
        with Store(self.db) as store:
            store.pending(store.begin(USER["project"], USER, {})["id"], {"pipeline": plan})
            before = store.runs(USER["project"])
        manifest, bench = self.file(USER), self.file(BENCH)
        commands = (["run", manifest], ["run-v2", manifest, "--meta-task", bench])
        for flags, env, reason in (
                (["--model", "  "], {}, "deployment name"), (["--env-file", self.path / "absent.env"], {}, "No such file"),
                ([], {"AZURE_OPENAI_API_KEY": ""}, "are required"),
                ([], {"AZURE_OPENAI_ENDPOINT": "http://example.invalid"}, "HTTPS endpoint")):
            for command in commands:
                with self.subTest(command=command[0], reason=reason), mock.patch.dict(os.environ, env):
                    # An .env file of this checkout must not supply what the case leaves out.
                    given = flags or ["--env-file", os.devnull]
                    self.assertIn(reason, self.command(*command, *given, code=1))
        settings = dict(manifest=Path(manifest), meta_task=[Path(bench)], phases=2, rounds=1, patience=2, max_calls=90,
                        meta_max_calls=40, meta_cost_repeats=0, concurrency=2, env_file=None, model="stub")
        with Store(self.db) as store:
            for name, value in (("max_calls", 0), ("concurrency", 0), ("concurrency", 1.5), ("rounds", 0), ("patience", 1.5),
                                ("meta_max_calls", 0.5)):
                for start in (run, run_two_layer) if name != "meta_max_calls" else (run_two_layer,):
                    with self.subTest(name, start=start.__name__), self.assertRaises(ValueError):
                        asyncio.run(start(argparse.Namespace(**{**settings, name: value}), store))
            self.assertEqual(store.runs(USER["project"]), before)
        self.assertEqual((before[0]["status"], self.sent, self.clients), ("pending", [], []))

    def test_only_an_unfinished_run_needs_the_key_and_it_is_never_stored(self):
        self.good = None
        absent = ["--env-file", self.path / "absent.env"]
        for command in ("run", "run-v2"):
            with self.subTest(command), mock.patch.dict(os.environ, AZURE_OPENAI_API_KEY="never-stored-key"):
                flags = [command, self.file({**USER, "project": command}), "--rounds", 1, "--model", "stub"]
                with mock.patch("rsi.model._post", side_effect=KeyError("stop")):
                    self.command(*flags, code=1)
                with Store(self.db, read_only=True) as store:
                    [started], spent = store.runs(command), store.attempts(store.runs(command)[0]["id"])
                self.assertGreater(spent, 0)
                self.assertIn("No such file", self.command(*flags, *absent, code=1))
                with Store(self.db, read_only=True) as store:
                    self.assertEqual((store.runs(command), started["status"]), ([started], "running"))
                self.clients.clear()
                done = self.command(*flags)
                self.assertEqual((done["id"], done["status"], self.clients[0].max_calls), (started["id"], "pending", 300 - spent))
                count = len(self.sent), len(self.clients)
                with mock.patch.dict(os.environ, AZURE_OPENAI_API_KEY=""):
                    self.assertEqual(self.command(*flags, *absent), done)
                self.assertEqual((len(self.sent), len(self.clients)), count)
        for path in self.path.rglob("*"):
            self.assertFalse(path.is_file() and b"never-stored-key" in path.read_bytes(), path)

    def test_the_run_id_is_printed_also_when_an_existing_run_is_returned(self):
        self.good = None
        for command in ("run", "run-v2"):
            with self.subTest(command):
                flags = [command, self.file({**USER, "project": command}), "--rounds", 1, "--model", "stub"]
                done = self.command(*flags)
                self.assertEqual(self.stderr.splitlines()[0], f"run {done['id']} · version 1 · status running")
                count = len(self.sent)
                self.assertEqual(self.command(*flags)["id"], done["id"])
                self.assertEqual(self.stderr.splitlines(), [
                    f"run {done['id']} · version 1 · status pending",
                    "the same manifest and options returned this existing run; nothing was run"])
                self.assertEqual(len(self.sent), count)

    def test_the_dashboard_report_holds_every_phase_and_every_request(self):
        self.good = None
        done = self.v2(USER, "--phases", 2, "--max-calls", 90, "--meta-max-calls", 40, "--concurrency", 2)
        report = run_report(self.db, done["id"])
        with Store(self.db, read_only=True) as store:
            record = store.get(done["id"])
            usage = store.usage_report(record)
        rounds = [(row["round"], row["phase"], row["phase_round"]) for row in review(record)["rounds"]]
        self.assertEqual(rounds, [(1, 1, 1), (2, 2, 1)])
        self.assertEqual([(row["round"], row["phase"], row["phase_round"]) for row in report["flow"]["rounds"]], rounds)
        self.assertEqual({(row["round"], row["phase"]) for row in report["targets"]}, {(1, 1), (2, 2)})
        self.assertEqual([row["round"] for row in report["axes"]["rounds"]], [1, 2])
        cost = report["cost"]
        self.assertGreater(usage["meta"]["attempts"], 0)
        self.assertEqual(sum(row["requests"] for row in cost["by_phase"]), usage["all"]["attempts"])
        self.assertEqual((cost["requests"], sum(row["requests"] for row in cost["by_role"])), (usage["all"]["attempts"],) * 2)
        self.assertIn("정책 제안 (Phase 1)", [row["phase"] for row in cost["by_phase"]])
        self.assertIn("정책 비교 (Phase 1)", [row["phase"] for row in cost["by_phase"]])
        layer2 = report["v2"]
        self.assertEqual([(row["phase"], row["stop"]) for row in layer2["phases"]], [(1, "round_limit"), (2, "budget")])
        self.assertEqual([(row["phase"], row["module"], row["status"], row["outcome"]) for row in layer2["changes"]],
                         [(1, "selection", "adopted", "quality_improved")])
        self.assertTrue(layer2["changes"][0]["reason"])
        self.assertEqual(layer2["versions"]["selection"], 1)

    def test_unknown_keys_and_weights_of_run_are_reported_before_the_run(self):
        self.good = None
        target = self.file({**USER, "pipline_form": "preserve", "bogus": 1})
        bench = self.file({**BENCH, "extra": True}, "meta-bench")
        self.command("run", target, "--rounds", 1, "--model", "stub")
        warning, started = self.stderr.splitlines()[:2]
        self.assertEqual(warning, f"RSI warning: {target}: unknown manifest keys, ignored: bogus, pipline_form")
        self.assertTrue(started.startswith("run "))
        self.command("run-v2", target, "--meta-task", bench, "--rounds", 1, "--model", "stub")
        self.assertEqual(self.stderr.splitlines()[:3], [
            f"RSI warning: {target}: unknown manifest keys, ignored: bogus, pipline_form",
            f"RSI warning: {bench}: unknown manifest keys, ignored: extra", self.stderr.splitlines()[2]])
        self.assertTrue(self.stderr.splitlines()[2].startswith("run "))
        self.command("run", self.file({**USER, "project": "weighed", "weights": {"G1": 1}}), "--rounds", 1, "--model", "stub")
        self.assertEqual(self.stderr.splitlines()[0], "RSI warning: weights are used by run-v2 only; run ignores them")
        self.command("run", self.file({**USER, "project": "plain"}), "--rounds", 1, "--model", "stub")
        self.assertNotIn("RSI warning", self.stderr)
        # A target tagged like a benchmark task: the tag is checked, then reported as unused.
        tagged = self.file({**USER, "project": "tagged", "meta_modules": ["planning"]})
        for command in ("run", "run-v2"):
            self.command(command, tagged, "--rounds", 1, "--model", "stub")
            self.assertEqual(self.stderr.splitlines()[0],
                             "RSI warning: meta_modules applies only to --meta-task files; the optimized manifest ignores it")

    def test_role_validation_follows_the_forms_of_its_own_project(self):
        forms = {"prompt_form": "preserve", "pipeline_form": "preserve"}
        reports = []
        for name, target, check, locked in (("both free", {}, {}, None), ("target", forms, {}, "target"),
                                            ("validation", {}, forms, "validation")):
            with self.subTest(name):
                self.sent.clear()
                reports.append(self.v2({**USER, **target, **validated_on(**check), "project": name}, "--max-calls", 500))
                seen = {"target": set(), "validation": set()}
                for role, _, text, payload in self.sent:
                    if role in ("R6", "R7") and "probe" not in payload:
                        owner = "validation" if CHECK["guide"] in json.dumps(payload) else "target"
                        seen[owner].add((PRESERVE_PROMPT_FORM in text, PRESERVE_PIPELINE_FORM in text))
                if locked == "target":  # The benchmark clients are free, so ask only for the roles that decide on the target.
                    self.assertIn((True, True), seen.pop("target"))
                for owner, found in seen.items():
                    self.assertEqual(found, {(owner == locked,) * 2}, owner)
        # The constraints of the target change nothing in what its role validation measures or spends.
        free, target, _ = reports
        self.assertEqual(free["rsi_model_search"], target["rsi_model_search"])
        self.assertEqual(free["rsi_model_search"]["selection"]["R7"]["basis"], "end_to_end_gain")
        self.assertEqual(free["usage"]["role_validation"], target["usage"]["role_validation"])

    def test_both_forms_come_from_a_flag_or_the_manifest_of_each_task(self):
        self.good = None
        prices = self.file({"model_tariffs": {"stub": {"rates": RATES}}, "role_parameters": {"R3": {"max_output_tokens": 777}}}, "p")
        forms = {"prompt_form": "preserve", "pipeline_form": "preserve"}
        flags = ["--prompt-form", "preserve", "--pipeline-form", "preserve"]
        for name, manifest, extra, bench, expected in (
                ("flags", USER, flags, BENCH, ["preserve", "free", "free"]),
                ("manifest", {**USER, **forms, "project": "from-json"}, [], BENCH, ["preserve", "free", "free"]),
                ("benchmark", {**USER, "project": "bench-form"}, [], {**BENCH, **forms}, ["free", "preserve", "preserve"])):
            with self.subTest(name):
                self.clients.clear()
                self.sent.clear()
                # A locked structure leaves the user task no repair to decide on, so the comparison is started directly.
                with mock.patch("rsi.v2.layer2", wraps=self.forced) as forced:
                    report = self.v2(manifest, "--parameters", prices, *extra, tasks=[bench])
                self.assertTrue(forced.called)
                self.assertEqual([(c.prompt_form, c.pipeline_form) for c in self.clients], [(form, form) for form in expected])
                for client in self.clients:
                    self.assertEqual(client.role_parameters, self.clients[0].role_parameters)
                    self.assertEqual(client.model_tariffs, self.clients[0].model_tariffs)
                self.assertEqual(self.clients[0].role_parameters["R3"]["max_output_tokens"], 777)
                asked = [text for role, _, text, _ in self.sent if role in ("R6", "R7")]
                self.assertTrue(any(PRESERVE_PROMPT_FORM in text and PRESERVE_PIPELINE_FORM in text for text in asked))
                with Store(self.db, read_only=True) as store:
                    config = store.get(report["id"])["config"]
                self.assertEqual(config.get("prompt_form", "free"), expected[0])
                self.assertEqual(report["status"], "pending")

    @staticmethod
    async def forced(call, policies, phase, rounds_log, tasks, bench_call, *rest, **options):
        """Create the clients of both arms as a comparison would and let each design one repair."""
        for _ in ("proposed", "current"):
            await bench_call[tasks[0]["project"]]()("R7", {"mode": "patch", "pipeline": BENCH["pipeline"], "actual_output": "p1"})
        return {"phase": phase["phase"], "status": "skipped", "outcome": "abstained", "reason": "forced"}

    def test_v1_takes_the_prompt_form_of_its_manifest_too(self):
        self.good = None
        self.command("run", self.file({**USER, "prompt_form": "preserve"}), "--rounds", 1, "--model", "stub")
        self.assertEqual(self.clients[0].prompt_form, "preserve")
        for name in ("prompt_form", "pipeline_form"):
            with self.assertRaisesRegex(ValueError, name):
                validate_manifest({**USER, name: True})

    def test_measured_role_profiles_hold_for_every_phase_and_both_arms(self):
        prices = self.file({"model_tariffs": {model: {"rates": RATES} for model in ("stub", "one", "two")}}, "prices")
        flags = ["--parameters", prices, "--max-calls", 500]
        save = Store.save

        def stop_after_first_probe(store, run_id, cp):
            save(store, run_id, cp)
            if cp.get("role_search_observations"):
                raise RuntimeError("restart")
        with mock.patch.object(Store, "save", stop_after_first_probe):
            self.assertIn("restart", self.v2({**USER, **SEARCH}, *flags, code=1))
        self.clients.clear()
        report = self.v2({**USER, **SEARCH}, *flags)

        # One probe per model in all. The validation project then confirmed that the better patch fixes its final case.
        self.assertEqual([model for _, model, _, p in self.sent if "probe" in p], ["one", "two"])
        self.assertEqual(report["rsi_model_search"]["selection"]["R7"]["basis"], "end_to_end_gain")
        chosen = {"R7": {"model": "two", "reasoning_effort": "low", "max_output_tokens": 1500}}
        self.assertEqual(report["role_parameters"], chosen)
        self.assertEqual([client.role_parameters for client in self.clients], [chosen] * 3)
        self.assertTrue(all(client.model_tariffs == self.clients[0].model_tariffs for client in self.clients))
        # The same profile worked in both phases, and Layer 2 compared its change with it.
        self.assertEqual(([p["rounds"] for p in report["v2"]["phases"]], report["v2"]["changes"][0]["status"]), ([1, 1], "adopted"))
        usage = report["usage"]
        self.assertEqual(usage["rsi_model_search"]["attempts"], 2)
        self.assertGreater(usage["role_validation"]["attempts"], 0)
        for row in [usage["meta"], *(r["usage"] for r in usage["rounds"])]:
            self.assertEqual(row["by_role"]["R7"]["parameters"]["model"], "two")
        self.assertEqual(usage["total"]["attempts"] + usage["meta"]["attempts"], len(self.sent))
        self.assertIsNotNone(usage["all"]["estimated_cost_usd"])
        count = len(self.sent)
        self.assertEqual((self.v2({**USER, **SEARCH}, *flags)["id"], len(self.sent)), (report["id"], count))

    def test_a_later_run_reuses_the_validated_role_search(self):
        first = self.v2({**USER, **SEARCH}, "--max-calls", 500)
        self.sent.clear()
        second = self.v2({**USER, **SEARCH, "project": "same-inputs"}, "--max-calls", 500)
        # Neither the probes nor the role validation project is asked again.
        self.assertFalse([p for *_, p in self.sent if "probe" in p or CHECK["guide"] in json.dumps(p)])
        self.assertNotIn("rsi_model_search", second["usage"])
        self.assertNotIn("role_validation", second["usage"])
        self.assertEqual(second["rsi_model_search"]["reused_from"]["run_id"], first["id"])
        self.assertEqual(second["rsi_model_search"]["alignment"], first["rsi_model_search"]["alignment"])
        self.assertEqual(second["role_parameters"], first["role_parameters"])

    def test_no_qualified_role_profile_ends_the_run_before_the_graph(self):
        self.good = "absent"
        for attempt in (1, 2):  # A failed search has nothing to resume: the same command starts a new version.
            report = self.v2({**USER, **SEARCH}, "--max-calls", 300, code=2)
            self.assertEqual((report["status"], report["final_status"], report["version"], len(self.sent)),
                             ("search_failed", "role_search_failed", attempt, 2 * attempt))
        self.assertNotIn("v2", report)


class JointTest(unittest.IsolatedAsyncioTestCase):
    async def run_v2(self, instruction, extra=(), final_expensive=False, rounds=1, search=JOINT_SEARCH):
        call = JointFixture(final_expensive)
        call.initial_step = {"op": "llm", "id": "draft", "sources": ["input"], "arg": instruction}
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.update(search, pipeline={"steps": [call.initial_step]}, dev=[*manifest["dev"], *extra])
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory) / "db") as store:
            record = store.begin(manifest["project"], manifest, {})
            return (await run_v2(call, manifest, store, record, phases=2, rounds=rounds))["checkpoint"]

    async def test_phases_never_try_one_task_profile_twice_and_keep_the_joint_order(self):
        stuck = {"id": "stuck", "input": {"text": " Odd"}, "expected": "never"}
        cp = await self.run_v2("copy text", [stuck])
        [first], [second] = cp["v2"]["phases"][0]["round_log"], cp["rounds"]
        self.assertEqual(first["joint_search"]["selection_basis"], "quality_gain")
        self.assertEqual(cp["pipeline"]["steps"][0]["parameters"], CHEAP)
        # Phase 2 starts from the repaired step with the cheap profile. Every other combination was measured in phase 1.
        self.assertEqual((len(first["joint_search"]["variants"]), second["joint_search"]["variants"]), (2, {}))
        self.assertFalse(any("selection_policy" in rd for rd in (first, second)))

    async def test_a_solved_task_ends_the_phases_and_a_cost_choice_still_needs_the_final_cases(self):
        for rounds in (1, 4):
            cp = await self.run_v2("copy text", rounds=rounds)
            self.assertEqual(([p["stop"] for p in cp["v2"]["phases"]], cp["v2"]["changes"]), (["goal_reached"], []))
            self.assertNotIn("human_attention", cp)
            self.assertFalse(cp["release_blocked"])
        # The search for a lower cost may take longer than the patience for quality without calling a person.
        profiles = [CHEAP, *({**DEFAULT, "max_output_tokens": limit} for limit in (700, 800, 900))]
        cp = await self.run_v2("trim both ends", rounds=3, search={"joint_search": {"profiles": profiles, "max_candidates": 1}})
        self.assertEqual((len(cp["rounds"]), [p["stop"] for p in cp["v2"]["phases"]]), (3, ["goal_reached"]))
        self.assertNotIn("human_attention", cp)
        cp = await self.run_v2("trim both ends", final_expensive=True)
        self.assertEqual(cp["rounds"][0]["joint_search"]["selection_basis"], "lower_measured_cost")
        self.assertIn("cost saving", str(cp["final"]["release_reasons"]))

    async def test_a_run_started_from_code_does_not_ignore_the_search(self):
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory) / "db") as store:
            record = store.begin(USER["project"], {**USER, **SEARCH}, {})
            with self.assertRaises(AttributeError):  # This client cannot measure role profiles.
                await run_v2(World(), {**USER, **SEARCH}, store, record, phases=1, rounds=1)
        off = {"optimization_layers": {"cognify": False}}
        validate_v2({**USER, **JOINT_SEARCH}, [{**BENCH, **JOINT_SEARCH, **off}], 2, 1)


class HistoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_reports_labels_exports_and_lessons_number_every_phase_once(self):
        manifest = {**USER, "memory": True}
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory) / "db") as store:
            record = store.begin(manifest["project"], manifest, {})
            record = await run_v2(World(), manifest, store, record, phases=2, rounds=1)
            lessons = store.db.execute("SELECT round, record FROM lessons ORDER BY round, position").fetchall()
        rows = review(record)["rounds"]
        self.assertEqual([(r["round"], r["phase"], r["phase_round"]) for r in rows], [(1, 1, 1), (2, 2, 1)])
        self.assertEqual({row["round"] for row in lessons}, {1, 2})
        self.assertTrue(all(json.loads(row["record"])["round"] == row["round"] for row in lessons))
        names = {name.split("-")[0] for case in export_frozen_pool(record)["pool"] for name in case["outputs"]}
        self.assertLessEqual({"r1", "r2"}, names)
        # The stored rounds keep the number of their phase, which the offline replay reads.
        cp = record["checkpoint"]
        self.assertEqual([cp["v2"]["phases"][0]["round_log"][0]["round"], cp["rounds"][0]["round"]], [1, 1])
        cp["case_required_facts"] = {"dev-p3": [{"id": "F1"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "labels.json")
            path.write_text(json.dumps({"run_id": record["id"], "rounds": {"2": {"dev-p3": {"F1": "present"}}}}))
            labels = read_fact_labels(path, record)
        found = [row["research_metrics"] for row in review(record, fact_labels=labels)["rounds"]]
        self.assertEqual(found[0], rows[0]["research_metrics"])
        self.assertNotEqual(found[1], rows[1]["research_metrics"])


class ReasonTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        matched.VerdictTest.setUpClass()

    async def test_a_saving_judged_in_usd_is_reported_in_usd(self):
        verdicts, outcome = matched.VerdictTest(), matched.outcome

        def priced(current, proposed):
            row = outcome("tie")
            for arm, usd in (("current", current), ("proposed", proposed)):
                row["cost"][arm]["usd"] = {"min": usd, "max": usd}
            return row
        for rows, text in (([priced(0.5, 0.2)] * 3, "a cost at least 0.3 USD lower"),
                           ([outcome("tie", 20, 10)] * 3, "at least 10 fewer requests")):
            change = await verdicts.decide({}, {"t": rows}, repeats=2)
            self.assertEqual(change["outcome"], "cost_reduced", change["reason"])
            self.assertEqual(change["reason"], f"Equal quality with {text} in 3 comparisons.")


if __name__ == "__main__":
    unittest.main()
