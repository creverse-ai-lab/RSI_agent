"""v2 end to end against deterministic role replies: phases, the verified selection-code change, limits, weights."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rsi import workflow
from rsi.__main__ import review, run_two_layer
from rsi.model import BudgetExceeded
from rsi.reliability import apply_weights, check_weights, grade_output, verify_pair
from rsi.sandbox import CodeStepError
from rsi.session import decide
from rsi.store import Store
from rsi.v2 import run_v2, validate_v2
from rsi.workflow import DEFAULT_POLICY, comparison, policy_choice, policy_rows, selection_rank
from tests.test_tie_selection import BASE, run as graded
from tests.test_workflow import RoleFixture
from tests.test_workflow_rubric import RubricFixture

# Every task deletes marker characters. A failing case proposes deleting the first marker left in its own output.
# The repair of a BULKY marker carries a longer step, so candidates differ in size as well as in development gain.
BULKY = "zp"
# By default the bulky z repair wins phase 1 and the bulky p repair phase 2; SMALLEST would take x instead.
SMALLEST = """def run(candidates):
    best = min(candidates, key=lambda c: (c["pipeline_chars"], -c["mean_gain"], c["id"]))
    return best["id"]
"""
# Differs from the default only when a round offers three or more candidates, which no benchmark task does.
RUNNER_UP = """def run(candidates):
    order = sorted(candidates, key=lambda c: (-c["mean_gain"], c["id"]))
    return order[1 if len(order) > 2 else 0]["id"]
"""


def task(project, markers, dev, final, design):
    def cases(prefix, texts):
        return [{"id": f"{prefix}-{text}", "input": {"text": text},
                 "expected": "".join(ch for ch in text if ch not in markers)} for text in texts]
    return {"project": project, "guide": f"Delete every character among '{markers}' and keep the rest.",
            "metric": "exact", "pipeline": {"steps": [{"id": "draft", "op": "select", "sources": ["input"], "arg": "text"}]},
            "design": cases("design", design), "dev": cases("dev", dev), "final": cases("final", final)}


USER = task("user-task", "xzp", ["z0", "z1", "z2", "p3", "p4", "x5"], ["x9"], ["x8"])
# The bulky repair wins on development cases but only the small one carries over to the held-back cases.
BENCH = task("bench-task", "pq", ["p1", "p2", "q3"], ["q7", "q8"], ["q6"])
# Here the bulky repair is the one that carries over.
BENCH_BULKY = task("bench-bulky", "pq", ["p11", "p12", "q13"], ["p17"], ["q16"])


class World(RoleFixture):
    remaining = 400

    def __init__(self, proposal=None, markers="xyzpq", observe=False):
        super().__init__()
        self.proposal, self.markers, self.observe = proposal, markers, observe

    async def __call__(self, role, p):
        if role == "POLICY":
            self.calls.append((role, p))
            incidents = p["modules"].get("selection", {}).get("incidents", [])
            current = p["modules"].get("selection", {"version": 0, "source_sha256": "", "source": ""})
            return {"module": "selection", "incidents": [row["id"] for row in incidents],
                    "base_version": current["version"], "base_sha256": current["source_sha256"],
                    "before": current["source"], "after": self.proposal,
                    "hypothesis": "A smaller repair carries over to unseen cases more often.",
                    "expected_effect": "Held-back cases improve.", "regression_risk": "A larger gain is passed over.",
                    "falsifier": "Held-back cases do not improve."}
        if role == "R6" and self.observe and not p.get("mode"):
            return {"route": "observe", "ids": [i["id"] for i in p["checklist"]], "reason": "repeat probe",
                    "hypothesis": "intermittent issue", "falsifier": "stable output"}
        if role == "R7" and p["mode"] == "patch":
            self.calls.append((role, p))
            steps = p["pipeline"]["steps"]
            marker = next(ch for ch in p["actual_output"] if ch in self.markers)
            name = f"s{len(steps)}" + ("_bulky_repair_with_a_long_step_name" if marker in BULKY else "")
            step = {"id": name, "op": "replace", "sources": [steps[-1]["id"]], "arg": json.dumps([marker, ""])}
            return {"edits": [{"index": len(steps), "before": None, "after": step}], "check": "check output",
                    "reason": "delete the marker"}
        return await super().__call__(role, p)


def removed(pipeline):
    return [json.loads(step["arg"])[0] for step in pipeline["steps"][1:]]


async def run(proposal, *, tasks=(BENCH,), phases=2, rounds=1, manifest=USER, **options):
    """Returns (record, the user task's model, the benchmark models, the store's projects)."""
    call, arms = World(proposal, **options), []

    def bench_call():
        arms.append(World())
        return arms[-1]

    with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
        record = store.begin(manifest["project"], manifest, {"rounds": rounds})
        record = await run_v2(call, manifest, store, record, phases=phases, rounds=rounds, tasks=tasks,
                              bench_call=bench_call)
        return record, call, arms, store.projects()


class TwoPhaseTest(unittest.IsolatedAsyncioTestCase):
    async def test_benchmark_starts_with_same_evidence_budget_and_no_memory_from_other_arm(self):
        class Metered(World):
            max_calls = 300

            @property
            def remaining(self):
                return self.max_calls - len(self.calls)

            @property
            def stats(self):
                return {"attempts": len(self.calls), "input_tokens": 0, "output_tokens": 0, "attempts_without_usage": 0}

        clients = []

        def client():
            clients.append(Metered())
            return clients[-1]

        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin(USER["project"], USER, {})
            rec = await run_v2(World(SMALLEST), USER, store, rec, phases=2, rounds=1,
                               tasks=[{**BENCH, "memory": True}], bench_call=client)
        self.assertEqual(rec["checkpoint"]["v2"]["changes"][0]["status"], "adopted")
        # The selection arms part after the candidates are measured: one diagnosis, then equal remaining budgets.
        self.assertEqual(sum(role in ("R1", "R3") for role, _ in clients[1].calls), 0)
        [bench] = rec["checkpoint"]["v2"]["changes"][0]["benchmark"]
        self.assertGreater(bench["cost"]["shared"]["requests"], 0)
        self.assertEqual((clients[1].max_calls, bench["decisions"]["matched"]), (300 - bench["cost"]["shared"]["requests"], 1))
        self.assertFalse(any(p.get("experience") for role, p in clients[1].calls if role == "R7"))

    async def test_no_proposal_is_bought_when_the_next_phase_cannot_start_a_round(self):
        class Counted(World):
            def __init__(self, budget):
                super().__init__(SMALLEST)
                self.budget, self.sent = budget, 0

            @property
            def remaining(self):
                return self.budget - self.sent

            async def __call__(self, role, p):
                if self.remaining <= 0:
                    raise BudgetExceeded("Fixture request budget exhausted")
                self.sent += 1
                return await super().__call__(role, p)

        arms = []
        # The next phase needs one case's item repair besides the case overviews and routes before a round starts.
        for budget, expected in ((75, ("skipped", "insufficient_budget")), (80, ("adopted", "quality_improved"))):
            call = Counted(budget)
            with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
                rec = store.begin(USER["project"], USER, {})
                rec = await run_v2(call, USER, store, rec, phases=2, rounds=1, tasks=[BENCH],
                                   bench_call=lambda: arms.append(World()) or arms[-1])
            state = rec["checkpoint"]["v2"]
            with self.subTest(budget=budget):
                self.assertEqual((state["changes"][0]["status"], state["changes"][0]["outcome"]), expected)
                if budget == 75:
                    self.assertEqual((arms, [role for role, _ in call.calls].count("POLICY")), ([], 0))
                    self.assertIn("requests remain", state["changes"][0]["reason"])
                else:
                    self.assertEqual(state["phases"][1]["rounds"], 1)

    async def test_interrupted_policy_trial_is_not_submitted_again(self):
        call = World(SMALLEST)
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin(USER["project"], USER, {})
            options = dict(phases=2, rounds=1, tasks=[BENCH], bench_call=World)
            with mock.patch("rsi.v2._compare", side_effect=InterruptedError("interrupt")):
                with self.assertRaises(InterruptedError):
                    await run_v2(call, USER, store, rec, **options)
            resumed = await run_v2(call, USER, store, store.get(rec["id"]), **options)
        state = resumed["checkpoint"]["v2"]
        self.assertEqual(sum(role == "POLICY" for role, _ in call.calls), 1)
        self.assertEqual((state["policies"]["selection"]["version"], state["changes"][0]["status"]), (0, "rejected"))
        # The next phase still learns what the interrupted trial was about.
        self.assertEqual((state["changes"][0]["module"], state["changes"][0]["outcome"]), ("selection", "interrupted"))
        self.assertTrue(state["changes"][0]["hypothesis"])
        self.assertEqual(state["changes"][0]["verification"][-1], {"stage": "benchmark", "status": "interrupted"})
        self.assertNotIn("pending_change", state)

    async def test_adopted_selection_code_decides_the_next_phase(self):
        record, call, arms, projects = await run(SMALLEST)
        cp = record["checkpoint"]
        state, [change] = cp["v2"], cp["v2"]["changes"]
        self.assertEqual((change["status"], change["from_version"], change["to_version"]), ("adopted", 0, 1))
        self.assertEqual((change["before_source"], change["after_source"]), (DEFAULT_POLICY, SMALLEST))
        self.assertTrue(change["hypothesis"])
        [bench] = change["benchmark"]
        self.assertEqual((bench["status"], bench["current"]["mean_score"], bench["proposed"]["mean_score"]),
                         ("improved", 0, 1))
        self.assertEqual([(p["policy_versions"]["selection"], p["stop"], p["rounds"]) for p in state["phases"]],
                         [(0, "round_limit", 1), (1, "round_limit", 1)])
        # Phase 1 took the largest development gain. Phase 2, under the adopted code, took the smaller repair.
        self.assertEqual(removed(cp["pipeline"]), ["z", "x"])
        self.assertEqual(cp["rounds"][0]["selection_policy"]["chosen"], cp["rounds"][0]["selected"])
        self.assertEqual(len(state["phases"][0]["round_log"]), 1)
        # The final split is compared once, first pipeline against last, and the run waits for a person.
        self.assertEqual((record["status"], cp["initial"], cp["final"]["comparison"]["mean_gain"]),
                         ("pending", USER["pipeline"], 1))
        summary = review(record)["v2"]
        self.assertEqual(summary["selection_version"], 1)
        self.assertNotIn("after_source", summary["changes"][0])
        # Both arms started from the task's own pipeline, in a store of their own, with a client each.
        self.assertEqual((projects, len(arms)), (["user-task"], 2))
        [(_, proposal)] = [row for row in call.calls if row[0] == "POLICY"]
        self.assertEqual(set(proposal), {"modules", "stop", "rounds", "history"})
        self.assertTrue(all(set(row) == {"source", "source_sha256", "version", "incidents"} for row in proposal["modules"].values()))
        seen = json.dumps(proposal)
        self.assertFalse(any(text in seen for text in ("q7", "q8", "x9", "p1", "z0", "dev-")))
        self.assertFalse(any(role == "POLICY" for arm in arms for role, _ in arm.calls))

    async def test_a_proposal_without_a_verified_gain_leaves_the_next_phase_unchanged(self):
        cases = {
            "untested": (RUNNER_UP, (BENCH,), "bench-task (same_decision)", 2),
            "regression": (SMALLEST, (BENCH, BENCH_BULKY), "bench-bulky: regressed", 4),
            "forbidden import": ("import os\n" + SMALLEST, (BENCH,), "Invalid proposal", 0),
            "unoffered answer": ("def run(candidates):\n    return 'none'\n", (BENCH,), "Invalid proposal", 0),
            "no benchmark": (SMALLEST, (), "No independent benchmark task", 0),
        }
        for name, (proposal, tasks, reason, arm_count) in cases.items():
            with self.subTest(name):
                record, _, arms, _ = await run(proposal, tasks=tasks)
                cp = record["checkpoint"]
                [change] = cp["v2"]["changes"]
                self.assertEqual(change["status"], {"untested": "held", "no benchmark": "skipped"}.get(name, "rejected"))
                self.assertIn(reason, change["reason"])
                self.assertNotIn("to_version", change)
                self.assertEqual(len(arms), arm_count)
                self.assertEqual([p["policy_versions"]["selection"] for p in cp["v2"]["phases"]], [0, 0])
                self.assertEqual(removed(cp["pipeline"]), ["z", "p"])

    async def test_final_cases_are_run_only_after_the_last_phase(self):
        order, original = [], workflow.evaluate

        async def spy(call, spec, pipeline, cases):
            order.append({case["id"] for case in cases})
            return await original(call, spec, pipeline, cases)

        with mock.patch.object(workflow, "evaluate", spy):
            await run(SMALLEST)
        final = [index for index, ids in enumerate(order) if "final-x9" in ids]
        self.assertEqual(final, [len(order) - 2, len(order) - 1])

    async def test_phases_stop_early_and_at_the_round_limit(self):
        # Nothing improves: two rounds exhaust the patience, and the same selection code gets no second phase change.
        record, call, arms, _ = await run(SMALLEST, rounds=5, observe=True)
        state = record["checkpoint"]["v2"]
        self.assertEqual([(p["stop"], p["rounds"]) for p in state["phases"]], [("no_improvement", 2)] * 2)
        self.assertEqual([c["status"] for c in state["changes"]], ["skipped"])
        self.assertEqual((arms, [r for r, _ in call.calls if r == "POLICY"]), ([], []))
        # With patience out of the way a phase still ends at five rounds.
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin("user-task", USER, {})
            rec = await run_v2(World(observe=True), USER, store, rec, phases=1, rounds=5, patience=9)
        self.assertEqual([(p["stop"], p["rounds"]) for p in rec["checkpoint"]["v2"]["phases"]], [("round_limit", 5)])
        # Every development case solved: no second phase and no code change.
        record, _, arms, _ = await run(SMALLEST, rounds=5)
        state = record["checkpoint"]["v2"]
        self.assertEqual(([p["stop"] for p in state["phases"]], state["changes"], arms), (["goal_reached"], [], []))
        self.assertEqual(sorted(removed(record["checkpoint"]["pipeline"])), ["p", "x", "z"])

    async def test_the_command_runs_both_layers_and_keeps_the_approval_step(self):
        budgets = []

        def client(**options):
            budgets.append(options["max_calls"])
            self.assertTrue(options["v2_planning"])
            return World(SMALLEST)

        with tempfile.TemporaryDirectory() as d, Store(Path(d, "runs.sqlite")) as store:
            paths = []
            for data in (USER, BENCH):
                paths.append(Path(d, data["project"] + ".json"))
                paths[-1].write_text(json.dumps(data))
            args = argparse.Namespace(manifest=paths[0], meta_task=[paths[1]], phases=2, rounds=1, patience=2, max_calls=90,
                                      meta_max_calls=40, meta_cost_repeats=0, concurrency=2, env_file=None, model="stub")
            with mock.patch("rsi.__main__.AzureModel", client):
                report = await run_two_layer(args, store)
            self.assertEqual((report["status"], report["v2"]["selection_version"], budgets), ("pending", 1, [90, 40, 40]))
            self.assertEqual(report["v2"]["changes"][0]["status"], "adopted")
            # One round per phase left development cases unsolved, so the v1 release gate still refuses approval.
            self.assertTrue(report["release_blocked"])
            with self.assertRaisesRegex(ValueError, "dev/dev-p3"):
                await decide(store, store.path, report["id"], "approve")
            self.assertEqual((await decide(store, store.path, report["id"], "reject"))["status"], "rejected")

    def test_limits_and_independence_are_checked_before_a_run(self):
        for tasks, phases, rounds in (((), 4, 5), ((), 2, 6), ((), 0, 5), ((USER,), 2, 5),
                                      (({**BENCH, "project": "user-task"},), 2, 5),
                                      (({k: v for k, v in BENCH.items() if k != "pipeline"},), 2, 5),
                                      (({**BENCH, "joint_search": {}},), 2, 5)):
            with self.subTest(phases=phases, rounds=rounds), self.assertRaises(ValueError):
                validate_v2(USER, tasks, phases, rounds)
        validate_v2(USER, (BENCH, BENCH_BULKY), 3, 5)
        with self.assertRaisesRegex(ValueError, "independent"):
            validate_v2(USER, (BENCH, {**BENCH, "project": "duplicate"}), 2, 1)
        with self.assertRaisesRegex(ValueError, "independent"):
            validate_v2(USER, tuple({**task, "design": [{**task["design"][0], "source_id": "same-document"}]}
                                    for task in (BENCH, BENCH_BULKY)), 2, 1)


class SelectionCodeTest(unittest.IsolatedAsyncioTestCase):
    def arms(self):
        trials = {"score": graded("new a", 0.9, "edit", ["G1"], ["G1", "P1"]),
                  "ready": graded("new a", 0.8, "ready", ["G1"], ["G1", "P1"]),
                  "criteria": graded("new a", 0.8, "edit", ["G1"], ["G1"])}
        return {name: {"pipeline": {"steps": []}, "comparison": comparison(BASE, {**BASE, "a": trial})}
                for name, trial in trials.items()}

    async def test_the_starting_code_orders_candidates_as_v1_does(self):
        arms = self.arms()
        for names in (["score", "ready", "criteria"], ["ready", "criteria"]):
            expected = max(names, key=lambda k: selection_rank(k, arms[k]["comparison"]))
            self.assertEqual(await policy_choice(DEFAULT_POLICY, policy_rows(names, arms)), expected)

    async def test_only_an_offered_candidate_is_accepted(self):
        rows = policy_rows(["score", "ready"], self.arms())
        for source in ("def run(candidates):\n    return 'criteria'\n", "def run(candidates):\n    return candidates[0]\n",
                       "def run(candidates):\n    return candidates[9]['id']\n",
                       "def run(candidates):\n    return open('/etc/hosts').read()\n"):
            with self.subTest(source), self.assertRaises(CodeStepError):
                await policy_choice(source, rows)


SHEET = [{"id": "G1", "kind": "requirement", "question": "q1", "scoring_rule": "r1"},
         {"id": "P1", "kind": "preference", "question": "q2", "scoring_rule": "r2"},
         {"id": "P2", "kind": "preference", "question": "q3", "scoring_rule": "r3"}]
WEIGHTS = {"G1": 0.5, "P1": 0.3, "P2": 0.2}


def reply(statuses):
    rows = [{"id": key, "status": status, "observation": "seen",
             **({"cause": "evidence", "question": "What does the source say?"} if status == "cannot_assess" else {})}
            for key, status in statuses.items()]
    return {"score": 0.99, "readiness": "edit", "reason": "r", "assessments": rows}


class WeightedScoreTest(unittest.IsolatedAsyncioTestCase):
    async def test_equal_weighted_score_allows_confirmed_repair_but_not_disagreement(self):
        spec = {"metric": "semantic", "weights": {"G1": 0, "P1": 0.5, "P2": 0.5}}
        before, after = graded("bad", 1, "edit", ["G1"], ["G1"]), graded("fixed", 1, "ready")
        forward = {"A": "edit", "B": "ready", "winner": "B", "reason": "fixed"}
        reverse = {"A": "ready", "B": "edit", "winner": "A", "reason": "fixed"}
        for winner, expected in (("A", "stable"), ("B", "unstable"), ("tie", "unstable")):
            call = mock.AsyncMock(side_effect=[forward, {**reverse, "winner": winner}])
            check = await verify_pair(call, spec, {"input": "source"}, before, after)
            self.assertEqual(check["status"], expected)

    def test_regrading_an_identical_output_cannot_raise_the_weighted_score(self):
        before, after = graded("same", 0.5, "edit"), graded("same", 0.8, "edit")
        for arm in (before, after):
            arm["grade"]["applicable"] = list(WEIGHTS)
        self.assertFalse(comparison({"a": before}, {"a": after})["eligible"])

    def test_the_same_output_after_a_different_execution_is_a_changed_grading_input(self):
        before, after = graded("same", 0.5, "edit", ["G1"], ["G1"]), graded("same", 1, "ready")
        after["trace"] = [{"id": "lookup", "op": "llm", "output": "record 7"}]
        for arm in (before, after):
            arm["grade"]["applicable"] = list(WEIGHTS)
        result = comparison({"a": before}, {"a": after})
        self.assertNotIn("rubric_gaps", result["pairs"]["a"])
        self.assertEqual(result["improvements"], ["score", "readiness", "violations", "criteria"])

    async def test_an_equal_weight_trade_is_a_tie_in_both_directions(self):
        weights = {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4}

        def met(keys):
            return apply_weights({"score": 0.5, "readiness": "edit", "violations": [], "rubric_gaps": [], "evidence_gaps": [],
                                  "assessments": [{"id": k, "status": "met" if k in keys else "unmet"} for k in weights]},
                                 weights)
        # A stored score from before rounding meets a new one: still a tie.
        two, one = met("AB"), met("C")
        stored = {**two, "score": 0.1 + 0.2}
        for old, new in ((one, two), (two, one), (stored, one), (one, stored)):
            result = comparison({"a": {**graded("old", 0, "edit"), "grade": old}},
                                {"a": {**graded("new", 0, "edit"), "grade": new}})
            self.assertEqual((result["mean_gain"], result["pairs"]["a"]["delta"]), (0, 0))
            self.assertNotIn("score", result["improvements"])
            spec ={"metric": "semantic", "weights": weights}
            tie = {"winner": "tie", "A": "edit", "B": "edit", "reason": "same"}
            check = await verify_pair(mock.AsyncMock(return_value=tie), spec, {"input": "x"},
                                      {**graded("old", 0, "edit"), "grade": old}, {**graded("new", 0, "edit"), "grade": new})
            self.assertEqual(check["status"], "stable")

    def test_weights_must_cover_the_sheet_once_and_sum_to_one(self):
        rows = [{"id": key, "weight": value} for key, value in WEIGHTS.items()]
        self.assertEqual(check_weights(rows, SHEET), WEIGHTS)
        bad = {"missing": rows[:2], "duplicate": [*rows[:2], rows[0]], "unknown": [*rows[:2], {"id": "X", "weight": 0.2}],
               "sum": [*rows[:2], {"id": "P2", "weight": 0.3}], "negative": [*rows[:2], {"id": "P2", "weight": -0.2}],
               "nan": [*rows[:2], {"id": "P2", "weight": float("nan")}], "text": [*rows[:2], {"id": "P2", "weight": "0.2"}],
               "shape": WEIGHTS}
        for name, value in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                check_weights(value, SHEET)

    async def test_code_computes_the_score_from_the_verdicts(self):
        spec = {"metric": "semantic", "guide": "g", "scoring_sheet": SHEET, "weights": WEIGHTS}
        seen = []

        async def grade(statuses):
            async def call(role, payload):
                seen.append(payload)
                return reply(statuses)
            return await grade_output(call, spec, {"id": "c", "input": {}}, "out")

        full = await grade({"G1": "met", "P1": "unmet", "P2": "met"})
        self.assertAlmostEqual(full["score"], 0.7)
        self.assertNotIn("weights", seen[0]["spec"])
        # A criterion that does not apply leaves the denominator.
        partial = await grade({"G1": "met", "P1": "unmet", "P2": "not_applicable"})
        self.assertAlmostEqual(partial["score"], 0.5 / 0.8)
        self.assertEqual(partial["applicable"], ["G1", "P1"])
        # One that could not be judged is not counted as met: the score is withheld with its question.
        unknown = await grade({"G1": "met", "P1": "cannot_assess", "P2": "met"})
        self.assertEqual((unknown["score"], unknown["evidence_gaps"]), (None, ["What does the source say?"]))
        self.assertEqual(apply_weights(reply({"G1": "not_applicable", "P1": "not_applicable", "P2": "not_applicable"})
                                       | {"rubric_gaps": [], "evidence_gaps": []}, WEIGHTS)["score"], None)
        # Two outputs of one input graded over different criteria cannot be ranked, and an undetermined score never is.
        base = {"a": {**graded("old", 0, "edit"), "grade": full}}
        for other in (partial, unknown):
            result = comparison(base, {"a": {**graded("new", 0, "edit"), "grade": other}})
            self.assertEqual((result["mean_gain"], result["eligible"]), (None, False))

    async def test_a_run_freezes_explicit_weights_or_the_designers(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest["metric"] = "semantic"

        class Designer(RoleFixture):
            async def __call__(self, role, p):
                if role == "WEIGHTS":
                    self.calls.append((role, p))
                    return {"weights": [{"id": row["id"], "weight": self.weight, "reason": "guide"} for row in p["criteria"]]}
                return await super().__call__(role, p)

        async def specify(manifest, weight=1):
            call = Designer()
            call.weight = weight
            with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
                rec = store.begin("trim", manifest, {})
                rec = await run_v2(call, manifest, store, rec, phases=1, rounds=1)
            return rec["checkpoint"], [p for role, p in call.calls if role == "WEIGHTS"]

        cp, asked = await specify(manifest)
        self.assertEqual((cp["spec"]["weights"], len(asked), set(asked[0])), ({"G1": 1}, 1, {"guide", "examples", "criteria"}))
        self.assertEqual(cp["runs"]["leading"]["grade"]["applicable"], ["G1"])
        cp, asked = await specify({**manifest, "weights": {"G1": 1.0}})
        self.assertEqual((cp["spec"]["weights"], asked), ({"G1": 1.0}, []))
        for bad in ({**manifest, "weights": {"G1": 0.4}}, {**manifest, "weights": {"G1": 0.5, "G9": 0.5}}):
            with self.assertRaisesRegex(ValueError, "weights"):
                await specify(bad)
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            await specify(manifest, weight=0.5)

    async def test_a_proposed_criterion_cannot_change_the_frozen_sheet(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.update(metric="semantic", weights={"G1": 1},
                        pipeline={"steps": [{"id": "draft", "op": "llm", "sources": ["input"], "arg": "return the text"}]})
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin("trim", manifest, {})
            rec = await run_v2(RubricFixture(), manifest, store, rec, phases=2, rounds=1)
        cp = rec["checkpoint"]
        audit = cp["rounds"][0]["rubric_audit"]
        self.assertEqual((audit["status"], audit["version_after"], audit["proposed_version"]), ("unresolved", 1, 2))
        self.assertEqual((cp["spec"]["rubric_version"], "rubric_additions" in cp["spec"]), (1, False))
        # The hold ends the phases, keeps the first pipeline and blocks release without touching the final cases.
        self.assertEqual(([p["stop"] for p in cp["v2"]["phases"]], cp["pipeline"]), (["held"], manifest["pipeline"]))
        self.assertEqual((cp["release_blocked"], cp["final"]["status"], cp["final"]["comparison"]),
                         (True, "rubric_unresolved", None))


if __name__ == "__main__":
    unittest.main()
