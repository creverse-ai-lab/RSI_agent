"""The outer loop: strategy notes, proposal checks, paired verdicts and one full iteration without a model."""
import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from rsi import meta
from rsi.meta import (
    combine_baselines,
    request_spread,
    adopt,
    apply_proposals,
    compare,
    improve,
    inspect,
    read_findings,
    read_project_runs,
    read_proposals,
    read_run,
    run_digest,
    split_scenarios,
    tried_proposals,
)
from rsi.model import (
    MAX_NOTE_CHARS,
    PRESERVE_PROMPT_FORM,
    ROLES,
    STRATEGY_HEADER,
    STRATEGY_ROLES,
    AzureModel,
    check_strategy,
    load_strategy,
)
from rsi.scenario_benchmark import read_catalog

ENV = {"AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com", "AZURE_OPENAI_API_KEY": "unused"}
EMPTY = {"version": 0, "notes": {}}
NOTE = "When a finding names a step whose output already equals its input, plan the repair on the step that consumes it."


def add(role="R6", text=NOTE, **extra):
    return {"action": "add", "role": role, "text": text, **extra}


def scenario(name, kind="repair"):
    return {"kind": kind, "title": name, "manifest": {"project": name}}


def row(name, passed=True, requests=20):
    return {"project": name, "kind": "repair", "passed": passed, "requests": requests,
            "input_tokens": requests * 100, "output_tokens": requests * 10}


class StrategyTest(unittest.TestCase):
    def test_read_run_accepts_relative_baseline_directory(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "case.sqlite"
            with sqlite3.connect(path) as database:
                database.execute("CREATE TABLE runs (checkpoint TEXT)")
                database.execute("INSERT INTO runs VALUES (?)", (json.dumps({"rounds": []}),))
            checkpoint, usage = read_run(directory, "case")
            self.assertEqual(checkpoint, {"rounds": []})
            self.assertEqual(usage, {})

    def test_notes_extend_only_the_strategy_roles_and_precede_the_form_sentence(self):
        strategy = apply_proposals(EMPTY, [add(), add("R7", "When a rule is exact, write it as code.")])
        with patch.dict(os.environ, ENV):
            plain = AzureModel(max_calls=1, strategy=EMPTY)
            tuned = AzureModel(max_calls=1, strategy=strategy, prompt_form="preserve")
        self.assertEqual(STRATEGY_ROLES, ("R3", "R5", "R6", "R7"))
        for role in ROLES:
            with self.subTest(role=role):
                noted = role in strategy["notes"]
                self.assertEqual(STRATEGY_HEADER in tuned.prompts[role], noted)
                if not noted and role not in ("R6", "R7"):
                    self.assertEqual(tuned.prompts[role], plain.prompts[role])
        self.assertTrue(tuned.prompts["R6"].startswith(plain.prompts["R6"].rstrip("\n")))
        self.assertTrue(tuned.prompts["R6"].endswith(f"- {NOTE}\n\n{PRESERVE_PROMPT_FORM}\n"))
        self.assertEqual(load_strategy(), EMPTY)  # nothing is installed until a person adopts it

    def test_strategy_shape_is_checked(self):
        note = {"id": "a", "text": "x"}
        invalid = [
            {"version": -1, "notes": {}}, {"notes": {}}, {"version": 1, "notes": {"R9": [note]}},
            {"version": 1, "notes": {"R8": [note]}}, {"version": 1, "notes": {"R6": [note] * 2}},
            {"version": 1, "notes": {"R6": [{"id": str(i), "text": "x"} for i in range(4)]}},
            {"version": 1, "notes": {"R6": [{"id": "a", "text": "x" * (MAX_NOTE_CHARS + 1)}]}},
            {"version": 1, "notes": {"R6": [{"id": "a", "text": "two\nlines"}]}},
            {"version": 1, "notes": {"R6": [{"text": "x"}]}},
        ]
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(ValueError):
                check_strategy(data)

    def test_proposals_are_filtered_and_applied_as_a_new_version(self):
        current = apply_proposals(EMPTY, [add()])
        reply = {"proposals": [
            add("R7", "When a rule is exact, write it as code.", pattern="seen in 5 runs", runs=["a"]),
            add("R8", "Accept more."), add("R9", "Score higher."), add("R6", NOTE.upper()),
            add("R6", "두 번째 회차를 건너뛴다."), add("R6", "x" * (MAX_NOTE_CHARS + 1)), add("R6", "two\nlines"),
            {"action": "retire", "id": "v1-R6-1", "pattern": "never applied"}, {"action": "retire", "id": "missing"},
            {"action": "rewrite", "role": "R6", "text": "x"}, "nonsense",
            add("R3", "When the output is empty, check the trace first."),
        ]}
        accepted, rejected = read_proposals(reply, current, 3)
        self.assertEqual([(p["action"], p.get("role") or p["id"]) for p in accepted],
                         [("add", "R7"), ("retire", "v1-R6-1"), ("add", "R3")])
        self.assertEqual(len(rejected), 9)
        self.assertEqual(accepted[0]["pattern"], "seen in 5 runs")
        updated = apply_proposals(current, accepted)
        self.assertEqual((updated["version"], updated["parent"]), (2, 1))
        self.assertEqual({role: [n["id"] for n in rows] for role, rows in updated["notes"].items()},
                         {"R7": ["v2-R7-1"], "R3": ["v2-R3-1"]})
        full = apply_proposals(EMPTY, [add("R6", f"When {i}, do it.") for i in range(3)])
        with self.assertRaisesRegex(ValueError, "retire one first"):
            apply_proposals(full, [add("R6", "When full, add more.")])
        with self.assertRaises(ValueError):
            read_proposals({"proposals": "none"}, EMPTY, 2)


class VerdictTest(unittest.TestCase):
    def test_a_note_must_keep_every_pass_and_save_requests_or_gain_a_pass(self):
        base = [row("a"), row("b"), row("c", passed=False)]
        cases = {
            "saves": ([row("a", requests=15), row("b"), row("c", False)], True),
            "too small": ([row("a", requests=19), row("b"), row("c", False)], False),
            "regresses": ([row("a", False, 5), row("b", requests=5), row("c", False, 5)], False),
            "gains a pass at higher cost": ([row("a", requests=30), row("b"), row("c", True)], True),
        }
        for name, (trial, accepted) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(compare(base, trial, min_saving=0.05)["accepted"], accepted)
        result = compare(base, cases["saves"][0], min_saving=0.05)
        self.assertEqual((result["requests"], result["request_saving"]), ({"before": 60, "after": 55}, 0.0833))
        self.assertEqual(result["tokens"], {"before": 6600, "after": 6050})
        self.assertTrue(compare(base, base, min_saving=0.0)["accepted"])
        with self.assertRaises(ValueError):
            compare(base, base[:2], min_saving=0.05)

    def test_split_preserves_existing_membership_under_growth_reordering_and_subsets(self):
        catalog = read_catalog()
        tune, holdout = split_scenarios(catalog)
        names = lambda rows: [r["manifest"]["project"] for r in rows]  # noqa: E731
        self.assertEqual(sorted(names(tune) + names(holdout)), sorted(names(catalog)))
        self.assertEqual((names(tune), names(holdout)), tuple(map(names, split_scenarios(list(reversed(catalog))))))
        self.assertTrue({"initial-sort", "inventory"} <= set(names(tune)))
        self.assertTrue({"last-match", "zero-fallback", "semantic-trim-repair"} <= set(names(holdout)))
        previous = [row for row in catalog if row["manifest"]["project"] != "semantic-trim-repair"]
        self.assertEqual(tuple(map(names, split_scenarios(previous))),
                         (names(tune), [name for name in names(holdout) if name != "semantic-trim-repair"]))
        self.assertEqual(tuple(map(names, split_scenarios([holdout[0], tune[0]]))),
                         ([names(tune)[0]], [names(holdout)[0]]))
        generated = [scenario(f"new-{i}") for i in range(12)]
        memberships = [{*names(rows)} for rows in split_scenarios(generated)]
        after = [set(names(rows)) & set(names(generated)) for rows in split_scenarios([*catalog, *generated])]
        self.assertEqual(after, memberships)

    def test_split_retains_reported_tuning_when_legacy_history_conflicts(self):
        _, holdout = split_scenarios([scenario(f"custom-{i}") for i in range(12)])
        exposed, reserved = holdout[:2]
        exposed_name = exposed["manifest"]["project"]
        reserved_name = reserved["manifest"]["project"]
        history = [{"tune": [exposed_name]}, {"holdout": [exposed_name, reserved_name]}]
        self.assertEqual(split_scenarios([exposed, reserved], history=history), ([exposed], [reserved]))

    def test_digest_describes_behaviour_without_case_content(self):
        checkpoint = {"rounds": [{"round": 1, "selected": "cand", "candidates": {"cand": {"comparison": {"eligible": True}}},
                                  "redesign": {"status": "skipped", "reason": "long text", "pipeline": {"steps": []}},
                                  "few_shot": {"status": "skipped"},
                                  "cases": [{"case_id": "c1", "route": "change", "incomplete": True, "reason": "budget",
                                             "items": [{"id": "i1", "claim": "SECRET INPUT"}],
                                             "repair_steps": [{"id": "i1", "outcome": "rejected", "stage": "audit",
                                                               "reason": "R8 found a regression " + "x" * 400,
                                                               "rejected_proposal": {"reason": "code tests failed",
                                                                                     "edits": [{"after": "SECRET CODE"}]}}]},
                                            {"case_id": "c2", "route": "keep", "items": []}]}]}
        checkpoint["initial_dev"] = {"c1": {"grade": {"score": 0, "violations": ["G1"], "readiness": "edit"}},
                                     "c2": {"grade": {"score": 1, "violations": [], "readiness": "ready"}}}
        checkpoint["rounds"][0]["cases"][0]["items"][0].update(
            validity={"status": "confirmed"}, feasibility={"status": "possible"}, plan_review={"status": "aligned"},
            repair_plan={"duplicate_of": None}, repair_attempted=True, status="deferred")
        digest = run_digest({**row("s", requests=33), "requests_by_role": {"R3": 5}, "final_status": "complete",
                             "release_reasons": []}, checkpoint,
                            {"setup": {"R1": 1}, "round:1": {"R3": 3, "R4": 1}, "final": {"CONTROL": 1}})
        rd, = digest["rounds"]
        self.assertEqual((rd["routes"], rd["findings"], rd["candidates"], rd["eligible"], rd["selected_a_candidate"]),
                         ({"change": 1, "keep": 1}, 1, 1, 1, True))
        self.assertEqual(rd["repairs"][0]["proposal_rejected"], "code tests failed")
        self.assertLessEqual(len(rd["repairs"][0]["reason"]), 200)
        self.assertEqual(rd["redesign"], {"status": "skipped"})
        self.assertNotIn("SECRET", json.dumps(digest))
        self.assertEqual(rd["requests_by_role"], {"R3": 3, "R4": 1})
        self.assertEqual(digest["requests_outside_rounds"], {"setup": {"R1": 1}, "final": {"CONTROL": 1}})
        self.assertEqual([(c["route"], c["ready_at_start"]) for c in rd["cases"]], [("change", False), ("keep", True)])
        self.assertEqual(rd["cases"][0]["findings"], [{"validity": "confirmed", "feasibility": "possible",
                                                       "plan_review": "aligned", "duplicate": False,
                                                       "repair_attempted": True, "status": "deferred"}])


class AdoptionTest(unittest.TestCase):
    def legacy_candidate(self, directory):
        directory.mkdir()
        candidate = apply_proposals(EMPTY, [add()])
        (directory / "strategy.candidate.json").write_text(json.dumps(candidate))
        (directory / "meta-report.json").write_text(json.dumps({"status": "confirmed"}))
        return candidate

    def test_retry_records_interrupted_installation_for_its_original_report(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            target = parent / "strategy.json"
            original, competing = parent / "original", parent / "competing"
            candidate = self.legacy_candidate(original)
            self.legacy_candidate(competing)
            replace = meta._replace_json

            def interrupt_report(path, value):
                if path == target.resolve():
                    replace(path, value)
                else:
                    raise OSError("report write interrupted")

            with (patch.object(meta, "_replace_json", side_effect=interrupt_report),
                  self.assertRaisesRegex(OSError, "report write interrupted")):
                adopt(original, target)
            self.assertEqual(load_strategy(target), candidate)
            self.assertNotIn("adopted", json.loads((original / "meta-report.json").read_text()))
            with self.assertRaisesRegex(ValueError, "derived from version 0"):
                adopt(competing, target)
            self.assertEqual(adopt(original, target), candidate)
            self.assertTrue(json.loads((original / "meta-report.json").read_text())["adopted"])
            with self.assertRaisesRegex(ValueError, "derived from version 0"):
                adopt(original, target)

    def test_concurrent_adopters_of_one_parent_serialize_on_target(self):
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(2) as pool:
            parent = Path(directory)
            target = parent / "strategy.json"
            outputs = (parent / "first", parent / "second")
            for output in outputs:
                self.legacy_candidate(output)
            start = Barrier(2, timeout=5)

            def install(output):
                start.wait()
                try:
                    adopt(output, target)
                except ValueError as error:
                    return str(error)
                return None

            outcomes = list(pool.map(install, outputs))
            self.assertEqual(outcomes.count(None), 1)
            self.assertIn("derived from version 0", next(outcome for outcome in outcomes if outcome is not None))
            self.assertEqual(sum(bool(json.loads((output / "meta-report.json").read_text()).get("adopted"))
                                 for output in outputs), 1)


class Suite:
    """Stands in for the benchmark: requests per scenario depend on which notes are in force."""

    def __init__(self, cost, fail=()):
        self.cost, self.fail, self.runs = cost, dict(fail), []

    async def __call__(self, scenarios, config, directory, env_file=None):
        directory.mkdir(parents=True, exist_ok=True)
        notes = tuple(sorted(n["text"] for rows in config["strategy"]["notes"].values() for n in rows))
        self.runs.append((directory.name, [s["manifest"]["project"] for s in scenarios], notes))
        rows = []
        for item in scenarios:
            name = item["manifest"]["project"]
            failures = self.fail.get((directory.name, name), 0)
            rows.append(row(name, passed=not failures, requests=self.cost(name, notes)))
            database = sqlite3.connect(directory / f"{name}.sqlite")
            database.execute("CREATE TABLE runs (checkpoint TEXT)")
            database.execute("INSERT INTO runs VALUES (?)", (json.dumps({"rounds": []}),))
            database.commit()
            database.close()
        return {"scenarios": rows, "passed": sum(r["passed"] for r in rows), "requests": sum(r["requests"] for r in rows)}


class LoopTest(unittest.IsolatedAsyncioTestCase):
    GOOD, WEAK = "When a case is ready, keep it without planning.", "When unsure, diagnose once more."
    scenarios = [scenario(f"s{i}") for i in range(8)]

    async def loop(self, suite, proposals, directory, **options):
        seen = {}

        async def reflect(strategy, digests, limit, tried, project_runs):
            seen.update(digests=digests, limit=limit, tried=tried, project_runs=project_runs)
            return {"proposals": proposals, "reason": "read the runs"}

        report = await improve(self.scenarios, directory, run_suite=suite, reflect=reflect, config={"model": "m"},
                               strategy=EMPTY, log=lambda *_: None, **options)
        return report, seen

    def cost(self, name, notes):
        return 20 - 4 * (self.GOOD in notes) + 1 * (self.WEAK in notes)

    async def test_a_saving_note_is_probed_alone_composed_and_confirmed_on_unseen_scenarios(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = Suite(self.cost)
            report, seen = await self.loop(suite, [add(text=self.GOOD), add("R3", self.WEAK)], directory)
            tune, holdout = report["tune"], report["holdout"]
            self.assertEqual((len(tune) + len(holdout), set(tune) & set(holdout)), (len(self.scenarios), set()))
            self.assertEqual([d["scenario"] for d in seen["digests"]], tune)  # the reviewer never sees the held-out half
            self.assertEqual(report["status"], "confirmed")
            self.assertEqual([(p["accepted"], p["request_saving"]) for p in report["probes"]], [(True, 0.2), (False, -0.05)])
            self.assertNotIn("composed_tune", report)
            self.assertEqual(report["holdout_result"]["request_saving"], 0.2)
            labels = [label for label, _, _ in suite.runs]
            self.assertEqual(sorted(labels), ["baseline", "baseline-2", "holdout", "probe-1", "probe-2"])
            self.assertEqual({label: names for label, names, _ in suite.runs}["holdout"], holdout)
            candidate = json.loads(Path(directory, "strategy.candidate.json").read_text())
            self.assertEqual(candidate, report["candidate"])
            self.assertEqual([n["text"] for n in candidate["notes"]["R6"]], [self.GOOD])
            self.assertFalse(tried_proposals([report])[0]["adopted"])
            target = Path(directory, "installed.json")
            self.assertEqual(adopt(directory, target)["version"], 1)
            self.assertEqual(load_strategy(target)["notes"]["R6"][0]["id"], "v1-R6-1")
            persisted = json.loads(Path(directory, "meta-report.json").read_text())
            self.assertTrue(tried_proposals([persisted])[0]["adopted"])
            with self.assertRaisesRegex(ValueError, "derived from version 0"):
                adopt(directory, target)

    async def test_notes_that_help_alone_must_also_hold_together(self):
        other = "When a plan was rejected, change the mechanism."

        def clash(name, notes):
            return 20 - 4 * (self.GOOD in notes) - 2 * (other in notes) + 9 * (self.GOOD in notes and other in notes)

        with tempfile.TemporaryDirectory() as directory:
            report, _ = await self.loop(Suite(clash), [add("R7", other), add(text=self.GOOD)], Path(directory, "first"))
            self.assertFalse(report["composed_tune"]["accepted"])
            self.assertEqual(report["status"], "confirmed")
            self.assertEqual(report["candidate"]["notes"], {"R6": [{"id": "v1-R6-1", "text": self.GOOD}]})
            for source in (report, {key: value for key, value in report.items()
                                    if key not in ("candidate_proposals", "adopted")}):
                dropped, included = tried_proposals([source])
                self.assertEqual((dropped["probe_accepted"], dropped["included_in_candidate"],
                                  dropped["kept"], dropped["adopted"]), (True, False, False, False))
                self.assertTrue(included["included_in_candidate"])
                self.assertEqual(included["adopted"], source.get("adopted"))
            retried, _ = await self.loop(Suite(clash), [add("R7", other)], Path(directory, "second"), history=[report])
            self.assertEqual(retried["status"], "confirmed")

    async def test_single_partition_subset_stops_before_any_benchmark_runs(self):
        tune, _ = split_scenarios(self.scenarios)
        suite = Suite(self.cost)
        with (tempfile.TemporaryDirectory() as directory,
              self.assertRaisesRegex(ValueError, "requires both tuning and holdout")):
            await improve(tune, directory, run_suite=suite, reflect=None, config={}, strategy=EMPTY)
        self.assertEqual(suite.runs, [])

    async def test_regressions_stop_a_note_unless_they_do_not_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            tune, _ = split_scenarios(self.scenarios)
            victim = tune[0]["manifest"]["project"]
            twice = Suite(self.cost, {("probe-1", victim): 1, ("probe-1-recheck", victim): 1})
            report, _ = await self.loop(twice, [add(text=self.GOOD)], Path(directory, "twice"))
            self.assertEqual((report["status"], report["probes"][0]["regressions"]), ("no_probe_passed", [victim]))
            self.assertFalse(Path(directory, "twice", "strategy.candidate.json").exists())
            with self.assertRaisesRegex(ValueError, "No confirmed strategy"):
                adopt(Path(directory, "twice"))
            once = Suite(self.cost, {("probe-1", victim): 1})
            report, _ = await self.loop(once, [add(text=self.GOOD)], Path(directory, "once"))
            self.assertEqual(report["status"], "confirmed")
            self.assertEqual(report["probes"][0]["rechecked"], {"failed_first": [victim], "failed_again": []})

    async def test_holdout_failure_and_empty_proposals_leave_nothing_to_adopt(self):
        with tempfile.TemporaryDirectory() as directory:
            _, holdout = split_scenarios(self.scenarios)
            names = {s["manifest"]["project"] for s in holdout}

            def tuned_only(name, notes):
                return 20 + (6 if name in names else -6) * (self.GOOD in notes)

            report, _ = await self.loop(Suite(tuned_only), [add(text=self.GOOD)], Path(directory, "overfit"))
            self.assertEqual((report["status"], report["holdout_result"]["accepted"]), ("holdout_failed", False))
            self.assertEqual(report["reviewer_reason"], "read the runs")
            # The next iteration tells the reviewer what was measured and refuses a repeat of a rejected note.
            failed = Suite(self.cost)
            earlier, _ = await self.loop(failed, [add("R3", self.WEAK)], Path(directory, "earlier"))
            self.assertEqual(earlier["status"], "no_probe_passed")
            report, seen = await self.loop(Suite(self.cost), [add("R3", self.WEAK), add(text=self.GOOD)],
                                           Path(directory, "later"), history=[earlier])
            self.assertEqual(seen["tried"], [{"action": "add", "role": "R3", "text": self.WEAK, "kept": False,
                                             "probe_accepted": False, "included_in_candidate": False, "adopted": False,
                                             "regressions": 0, "request_saving": -0.05}])
            self.assertEqual([p["text"] for p in report["proposals"]], [self.GOOD])
            self.assertIn("already measured and rejected", report["malformed_proposals"][0]["reason"])
            self.assertEqual(report["status"], "confirmed")
            # A baseline measured under the same strategy can be reused; one from another strategy cannot.
            first = Suite(self.cost)
            await self.loop(first, [add(text=self.GOOD)], Path(directory, "first"))
            (Path(directory, "first", "baseline", "results.json")).write_text(json.dumps(
                {"config": {"strategy": EMPTY}, "scenarios": [row(s["manifest"]["project"]) for s in self.scenarios]}))
            again = Suite(self.cost)
            report, _ = await self.loop(again, [add(text=self.GOOD)], Path(directory, "second"),
                                        baseline_from=Path(directory, "first", "baseline"))
            self.assertEqual(report["status"], "confirmed")
            self.assertNotIn("baseline", [label for label, _, _ in again.runs])
            (Path(directory, "first", "baseline", "results.json")).write_text(json.dumps(
                {"config": {"strategy": {"version": 3, "notes": {}}}, "scenarios": []}))
            with self.assertRaisesRegex(ValueError, "different strategy"):
                await self.loop(Suite(self.cost), [], Path(directory, "third"),
                                baseline_from=Path(directory, "first", "baseline"))
            # A baseline from other optimizer code spends requests differently and cannot be reused.
            (Path(directory, "first", "baseline", "results.json")).write_text(json.dumps(
                {"config": {"strategy": EMPTY, "optimizer_version": "older"},
                 "scenarios": [row(s["manifest"]["project"]) for s in self.scenarios]}))
            with self.assertRaisesRegex(ValueError, "different optimizer version"):
                await self.loop(Suite(self.cost), [], Path(directory, "fourth"),
                                baseline_from=Path(directory, "first", "baseline"))
            report, seen = await self.loop(Suite(self.cost), [add("R9", "Score higher.")], Path(directory, "none"),
                                           max_proposals=1)
            self.assertEqual((report["status"], seen["limit"], len(report["malformed_proposals"])), ("no_proposals", 1, 1))
            self.assertEqual(json.loads(Path(directory, "none", "meta-report.json").read_text())["status"], "no_proposals")


class ProjectLogTest(unittest.IsolatedAsyncioTestCase):
    """Real runs in a run database are read as evidence; inspecting them runs nothing."""

    async def asyncSetUp(self):
        from rsi.store import Store

        from .test_dashboard import finished_run, trim_manifest
        self.directory = tempfile.TemporaryDirectory()
        self.db = Path(self.directory.name, "runs.sqlite")
        with Store(self.db) as store:
            await finished_run(store, trim_manifest())
            other = {**trim_manifest(), "project": "other"}
            for case in other["design"] + other["dev"] + other["final"]:
                case["id"] = "o-" + case["id"]
            await finished_run(store, other)
            store.begin("unfinished", {"project": "unfinished"}, {})

    async def asyncTearDown(self):
        self.directory.cleanup()

    def test_finished_runs_become_digests_with_how_they_ended(self):
        runs = read_project_runs(self.db)
        self.assertEqual([row["scenario"] for row in runs], ["other v1", "trim-example v1"])  # the running one is left out
        self.assertEqual([row["scenario"] for row in read_project_runs(self.db, "trim-example")], ["trim-example v1"])
        self.assertEqual(len(read_project_runs(self.db, limit=1)), 1)
        digest = runs[1]
        self.assertEqual(digest["outcome"], {"status": "pending", "release_blocked": False, "pipeline_changed": True,
                                             "dev_mean_score": {"first": 0.5, "last": 1.0},
                                             "final_mean_score": {"first": 0.0, "last": 1.0}, "stopped_for": None})
        self.assertEqual((digest["kind"], [rd["improved"] for rd in digest["rounds"]]), ("project", [True]))
        self.assertNotIn("passed", digest)
        text = json.dumps(digest, ensure_ascii=False)
        for private in ("Blue Door", "Red  Room", "Home"):
            self.assertNotIn(private, text)

    def test_v2_digests_cover_every_phase_and_count_each_request_of_the_run_once(self):
        from rsi.store import Store

        def rd(route):
            return {"round": 1, "selected": None, "cases": [{"case_id": "c", "route": route, "items": [{"claim": "SECRET INPUT"}]}]}

        def state(stage, archived=()):
            return {"stage": stage, "changes": [], "phases": [{"phase": n, "round_log": [row]} for n, row in enumerate(archived, 1)]}
        first, second = rd("change"), rd("keep")
        with Store(self.db) as store:
            rid = store.begin("two-phase", {"project": "two-phase"}, {"v2": {}})["id"]
            store.save(rid, {"phase": "rsi_model_search"})
            store.reserve_attempt(rid, "POLICY", 99)
            for cp in ({"phase": "swarm", "rounds": [], "v2": state("layer1")},
                       {"phase": "finalize", "rounds": [first], "v2": state("testing_policy")},
                       {"phase": "swarm", "rounds": [], "v2": state("layer1", [first])},
                       {"phase": "swarm", "rounds": [second], "v2": state("layer1", [first])}):
                store.save(rid, cp)
                if cp["v2"]["stage"] == "testing_policy":
                    store.reserve_attempt(rid, "POLICY", 99)
                    store.reserve_meta_attempt(rid, "R1")
                else:
                    store.reserve_attempt(rid, "R1", 99)
            store.begin("two-phase", {"project": "two-phase", "new": 1}, {})  # It stopped within its third round.
        digest, = read_project_runs(self.db, "two-phase")
        self.assertEqual([(row["routes"], row["requests_by_role"]) for row in digest["rounds"]], [({"change": 1}, {"R1": 1}), ({"keep": 1}, {"R1": 1})])
        outside = {"rsi_model_search": {"POLICY": 1}, "policy:1": {"POLICY": 1}, "round:3": {"R1": 1}}
        self.assertEqual((digest["requests_outside_rounds"], digest["requests"], digest["requests_by_role"]),
                         (outside, 5, {"POLICY": 2, "R1": 3}))
        self.assertNotIn("SECRET", json.dumps(digest))
        # Before v2.5 both phases logged their round as the first, so neither can claim the requests.
        with sqlite3.connect(self.db) as database:
            database.execute("UPDATE request_usage SET scope='round:1' WHERE scope LIKE 'round:%' AND run_id=?", (rid,))
            database.execute("UPDATE request_usage SET scope='final' WHERE scope LIKE 'policy%' AND run_id=?", (rid,))
        digest, = read_project_runs(self.db, "two-phase")
        self.assertEqual([row["requests_by_role"] for row in digest["rounds"]], [{}, {}])
        self.assertEqual(digest["requests_outside_rounds"],
                         {"rsi_model_search": {"POLICY": 1}, "policy": {"POLICY": 1}, "unattributed": {"R1": 3}})

    async def test_inspect_reports_findings_and_leaves_proposals_untested(self):
        seen = {}

        async def reflect(strategy, digests, limit, tried, project_runs):
            seen.update(digests=digests, project_runs=project_runs, limit=limit)
            return {"reason": "한 건만 보았다", "proposals": [add(), add("R9", "Score higher.")],
                    "findings": [{"verdict": "worked", "stage": "R7", "what": "수정이 검수를 통과했다", "evidence": "trim-example v1",
                                  "effect": "점수 0.5 → 1.0"},
                                 {"verdict": "great", "what": "x"}, {"verdict": "failed"}, "junk"]}

        report = await inspect(self.db, "trim-example", reflect=reflect, strategy=EMPTY)
        self.assertEqual((seen["digests"], [row["scenario"] for row in seen["project_runs"]]), ([], ["trim-example v1"]))
        self.assertEqual(report["findings"], [{"verdict": "worked", "stage": "R7", "what": "수정이 검수를 통과했다",
                                               "evidence": "trim-example v1", "effect": "점수 0.5 → 1.0"}])
        self.assertEqual(report["runs"][0]["run"], "trim-example v1")
        self.assertEqual(([p["role"] for p in report["untested_proposals"]], len(report["malformed_proposals"])), (["R6"], 1))
        self.assertEqual(load_strategy(), EMPTY)  # inspecting installs nothing
        with self.assertRaisesRegex(ValueError, "끝난 실행이 없습니다"):
            await inspect(self.db, "unfinished", reflect=reflect, strategy=EMPTY)
        self.assertEqual(read_findings({"findings": "none"}), [])

    async def test_an_iteration_shows_real_runs_to_the_reviewer_but_validates_on_the_benchmark(self):
        runs = read_project_runs(self.db, "trim-example")
        seen = {}

        async def reflect(strategy, digests, limit, tried, project_runs):
            seen.update(project_runs=project_runs, digests=digests)
            return {"proposals": [], "reason": "nothing recurs",
                    "findings": [{"verdict": "wasted", "stage": "R3", "what": "기각된 지적", "evidence": "1건", "effect": "요청 3회"}]}

        scenarios = [scenario(f"s{i}") for i in range(4)]
        suite = Suite(lambda name, notes: 20)
        report = await improve(scenarios, Path(self.directory.name, "meta"), run_suite=suite, reflect=reflect,
                               config={"model": "m"}, strategy=EMPTY, project_runs=runs, log=lambda *_: None)
        self.assertEqual(seen["project_runs"], runs)
        self.assertEqual([digest["scenario"] for digest in seen["digests"]], report["tune"])
        self.assertEqual((report["status"], report["project_runs"], report["findings"][0]["verdict"]),
                         ("no_proposals", ["trim-example v1"], "wasted"))
        self.assertEqual([label for label, _, _ in suite.runs], ["baseline", "baseline-2"])


if __name__ == "__main__":
    unittest.main()


class NoiseTest(unittest.TestCase):
    def test_repeated_baselines_set_the_required_saving_and_mark_flipping_scenarios(self):
        def run(**rows):
            return [{"project": name, "passed": passed, "requests": requests} for name, (passed, requests) in rows.items()]
        first = run(a=(True, 10), b=(True, 20), c=(True, 10))
        second = run(a=(True, 12), b=(False, 26), c=(True, 10))
        combined, unstable = combine_baselines([first, second])
        self.assertEqual(unstable, ["b"])
        self.assertEqual({row["project"]: (row["passed"], row["requests"]) for row in combined},
                         {"a": (True, 11.0), "b": (False, 23.0), "c": (True, 10.0)})
        self.assertEqual(request_spread([first, second], {"a", "b", "c"}), round(8 / 44, 4))
        # b flipped between repeats, so neither its pass nor its fail counts.
        trial = run(a=(True, 11), b=(True, 22), c=(True, 9))
        verdict = compare(combined, trial, min_saving=0.05, unstable=unstable)
        self.assertEqual((verdict["gains"], verdict["regressions"], verdict["accepted"]), ([], [], False))
        self.assertTrue(compare(combined, trial, min_saving=0.05)["accepted"])  # without repeats b looks like a gain
        with self.assertRaises(ValueError):
            combine_baselines([first, run(a=(True, 1))])
