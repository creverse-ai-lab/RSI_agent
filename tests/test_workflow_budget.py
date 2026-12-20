"""Keep the final holdout available when exploration runs out of requests."""
import json
import tempfile
import unittest
from pathlib import Path

from rsi.model import BudgetExceeded
from rsi.store import Store
from rsi.trial import final_evaluation_cost
from rsi.workflow import ITEM_REPAIR, build_graph, candidate_floor, evaluate, round_reserve

from .test_workflow import RoleFixture


class MeteredRoles(RoleFixture):
    def __init__(self, budget):
        super().__init__()
        self.remaining = budget

    async def __call__(self, role, payload):
        if not self.remaining:
            raise BudgetExceeded("Fixture request budget exhausted")
        self.remaining -= 1
        if role == "TASK":
            self.calls.append((role, payload))
            return {"output": next(iter(payload["sources"].values()))}
        return await super().__call__(role, payload)


class FinalBudgetTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        def cases(split, count):
            return [{"id": f"{split}-{i}", "input": f"{split}-{i}", "expected": f"{split}-{i}"}
                    for i in range(count)]

        pipeline = {"steps": [{"id": key, "op": "llm", "arg": "Copy the input",
                               "sources": [source]} for key, source in
                              (("first", "input"), ("second", "first"), ("third", "second"))]}
        self.manifest = {"project": "test", "guide": "Copy the input", "metric": "semantic",
                         "pipeline": pipeline, "dev": cases("dev", 4), "final": cases("final", 2),
                         "case_slots_per_round": 4}
        spec = {"guide": self.manifest["guide"], "metric": "semantic", "scoring_sheet": [],
                "requirements": [], "preferences": []}
        runs = await evaluate(MeteredRoles(16), spec, pipeline, self.manifest["dev"])
        self.assertTrue(all(row["grade"]["score"] == 1 for row in runs.values()))
        self.checkpoint = {"phase": "swarm", "spec": spec, "initial": pipeline, "pipeline": pipeline,
                           "runs": runs, "initial_dev": runs, "rounds": [], "cases": []}
        self.new_store()

    def new_store(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name, "run.sqlite"))
        self.addCleanup(self.store.close)

    async def run_from_checkpoint(self, call):
        run = self.store.begin("test", self.manifest, {})["id"]
        graph = build_graph(call, self.manifest, self.store, run, None, 3)
        await graph.ainvoke({"checkpoint": self.checkpoint})
        return self.store.get(run)["checkpoint"]

    async def test_resume_uses_eight_remaining_calls_on_two_final_cases(self):
        call = MeteredRoles(8)
        cp = await self.run_from_checkpoint(call)
        self.assertEqual(cp["rounds"], [])
        self.assertEqual(cp["stop_reason"], "insufficient_exploration_budget")
        self.assertEqual(cp["final"]["status"], "complete")
        self.assertEqual(set(cp["final"]["working"]), {"final-0", "final-1"})
        self.assertEqual([role for role, _ in call.calls].count("TASK"), 6)
        self.assertEqual([role for role, _ in call.calls].count("R9"), 2)
        self.assertEqual(call.remaining, 0)

    async def test_round_runs_when_exploration_and_holdout_both_fit(self):
        # A round needs room to adopt what it finds: an overview and a route per case (8), one case's item repair (7),
        # a candidate's development run (16) and pair checks (8), a grade spare (1), and a final evaluation of both
        # pipelines (2 x 10 = 20).
        call = MeteredRoles(60)
        cp = await self.run_from_checkpoint(call)
        self.assertEqual(len(cp["rounds"]), 1)
        self.assertEqual([role for role, _ in call.calls].count("R3"), 4)
        self.assertEqual([role for role, _ in call.calls].count("R6"), 4)
        self.assertEqual([role for role, _ in call.calls].count("R10"), 1)
        self.assertEqual(cp["final"]["status"], "complete")
        self.assertEqual(call.remaining, 60 - 17)
        call = MeteredRoles(59)
        self.new_store()
        cp = await self.run_from_checkpoint(call)
        self.assertEqual((cp["rounds"], cp["stop_reason"]), ([], "insufficient_exploration_budget"))

    async def test_interrupted_audit_leaves_final_evidence_and_reports_budget(self):
        self.checkpoint.update(phase="audit_rubric", candidates={}, cases=[
            {"case_id": case["id"], "route": "keep", "items": []} for case in self.manifest["dev"]])
        cp = await self.run_from_checkpoint(MeteredRoles(8))
        self.assertEqual(cp["rounds"][0]["rubric_audit"]["status"], "budget_exhausted")
        self.assertFalse(cp["rubric_blocked"])
        self.assertTrue(cp["release_blocked"])
        self.assertEqual(cp["final"]["status"], "budget_exhausted")
        self.assertEqual(set(cp["final"]["working"]), {"final-0", "final-1"})


class EachReserveTest(unittest.IsolatedAsyncioTestCase):
    """An `each` model step makes one request per element, and the final reserve must count them."""

    def manifest(self):
        def case(split, i, size):
            items = [f" {split}{i}-{n}" for n in range(size)]
            return {"id": f"{split}-{i}", "input": {"items": items}, "expected": [item.strip() for item in items]}
        pipeline = {"steps": [{"id": "items", "op": "select", "sources": ["input"], "arg": "items"},
                              {"id": "draft", "op": "llm", "sources": ["items"], "each": "items", "arg": "Trim"}]}
        return {"project": "test", "guide": "Trim every item", "metric": "semantic", "pipeline": pipeline,
                "dev": [case("dev", i, 3) for i in range(2)], "final": [case("final", i, 6) for i in range(2)]}

    def test_reserve_counts_the_list_the_code_before_the_step_selects(self):
        manifest = self.manifest()
        plan = manifest["pipeline"]
        spec = {"metric": "semantic"}
        self.assertEqual(final_evaluation_cost(manifest, spec, plan, plan), 2 * (6 + 1))
        coded = {"steps": [{"id": "items", "op": "code", "sources": ["input"],
                            "arg": "def run(value):\n    return value['items'] + value['items']"}, plan["steps"][1]]}
        self.assertEqual(final_evaluation_cost(manifest, spec, coded, coded), 2 * (12 + 1))
        # A list a model wrote is not run here: it counts as the largest fan-out earlier traces showed.
        modeled = {"steps": [{"id": "items", "op": "llm", "sources": ["input"], "arg": "List the items"},
                             plan["steps"][1]]}
        runs = [{"trace": [{"op": "llm", "each": "items", "calls": 4}]}]
        self.assertEqual(final_evaluation_cost(manifest, spec, modeled, modeled), 2 * (1 + 1 + 1))
        self.assertEqual(final_evaluation_cost(manifest, spec, modeled, modeled, runs), 2 * (1 + 4 + 1))
        self.assertEqual(final_evaluation_cost(manifest, spec, plan, modeled, runs), 2 * (7 + 6 + 2))

    async def test_exploration_leaves_every_request_of_the_final_fan_out(self):
        manifest = self.manifest()
        plan = manifest["pipeline"]
        spec = {"guide": manifest["guide"], "metric": "semantic", "scoring_sheet": [], "requirements": [],
                "preferences": []}
        runs = await evaluate(MeteredRoles(8), spec, plan, manifest["dev"])
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with Store(Path(directory.name, "run.sqlite")) as store:
            run = store.begin("test", manifest, {})["id"]
            call = MeteredRoles(18)
            await build_graph(call, manifest, store, run, None, 3).ainvoke({"checkpoint": {
                "phase": "swarm", "spec": spec, "initial": plan, "pipeline": plan, "runs": runs, "initial_dev": runs,
                "rounds": [], "cases": []}})
            cp = store.get(run)["checkpoint"]
        self.assertEqual(cp["final"]["status"], "complete")
        self.assertEqual(cp["stop_reason"], "insufficient_exploration_budget")
        self.assertEqual([role for role, _ in call.calls].count("TASK"), 12)


class ModelListReserveTest(unittest.IsolatedAsyncioTestCase):
    """A list a model writes is counted at the largest fan-out of every trace of the run, and a final evaluation that
    ran short because a final list was longer says so."""

    def setUp(self):
        def case(split, i, size):
            items = [f"{split}{i}-{n}" for n in range(size)]
            return {"id": f"{split}-{i}", "input": items, "expected": items}
        self.plan = {"steps": [{"id": "items", "op": "llm", "sources": ["input"], "arg": "List the items"},
                               {"id": "draft", "op": "llm", "sources": ["items"], "each": "items", "arg": "Trim"}]}
        self.manifest = {"project": "test", "guide": "g", "metric": "exact", "pipeline": self.plan,
                         "dev": [case("dev", i, 2) for i in range(2)], "final": [case("final", 0, 5)]}
        self.spec = {"guide": "g", "metric": "exact", "scoring_sheet": [], "requirements": [], "preferences": []}

    async def checkpoint(self):
        runs = await evaluate(MeteredRoles(99), self.spec, self.plan, self.manifest["dev"])
        return {"phase": "swarm", "spec": self.spec, "initial": self.plan, "pipeline": self.plan, "runs": runs,
                "initial_dev": runs, "rounds": [], "cases": []}

    async def test_candidates_probes_and_design_runs_of_the_run_count(self):
        cp = await self.checkpoint()
        plain = round_reserve(self.manifest, cp, 2)
        wide = {"x": {"trace": [{"id": "draft", "op": "llm", "each": "items", "calls": 6}]}}
        for extra in ({"rounds": [{"round": 1, "cases": [], "candidates": {"c": {"runs": wide}}}]},
                      {"rounds": [{"round": 1, "cases": [{"case_id": "dev-0", "probe": wide["x"]}], "candidates": {}}]},
                      {"design_runs": {"pipeline_id": "p", "runs": wide}}):
            with self.subTest(extra=list(extra)):
                # The initial and the compared pipeline each count four more requests on the final case.
                self.assertEqual(round_reserve(self.manifest, {**cp, **extra}, 2), plain + 8)

    async def test_a_final_list_longer_than_reserved_is_named_in_the_release_reasons(self):
        cp = await self.checkpoint()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "run.sqlite")) as store:
            run = store.begin("test", self.manifest, {})["id"]
            await build_graph(MeteredRoles(4), self.manifest, store, run, None, 2).ainvoke({"checkpoint": cp})
            final = store.get(run)["checkpoint"]["final"]
        self.assertEqual(final["status"], "budget_exhausted")
        self.assertIn("final/final-0: each 단계 draft의 목록이 최종 평가 예약보다 길었습니다(예약 2건, 필요 5건).",
                      final["release_reasons"])


class ControlReserveTest(unittest.IsolatedAsyncioTestCase):
    """Labelled controls decide the release after the final evaluation, so their grades are part of its reserve."""

    def setUp(self):
        self.manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        self.manifest.update(metric="semantic", pipeline={"steps": [
            {"id": "draft", "op": "llm", "sources": ["input"], "arg": "Keep."}]}, frozen_controls=[
            {"id": "control", "input": {"text": " independent "}, "expected": "independent",
             "outputs": {"good": "independent", "bad": " independent "},
             "labels": {"good": "acceptable", "bad": "unacceptable"}}])
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name, "run.sqlite"))
        self.addCleanup(self.store.close)

    async def run_with(self, budget):
        run = self.store.begin(f"test-{budget}", self.manifest, {})["id"]
        await build_graph(MeteredRoles(budget), self.manifest, self.store, run, None, 2).ainvoke({"checkpoint": {}})
        return self.store.get(run)["checkpoint"]

    def test_reserve_counts_a_reference_and_a_current_grade_per_control_output(self):
        plan = self.manifest["pipeline"]
        nominal = final_evaluation_cost({"final": self.manifest["final"]}, {"metric": "semantic"}, plan, plan)
        self.assertEqual(final_evaluation_cost(self.manifest, {"metric": "semantic"}, plan, plan), nominal + 4)
        self.assertEqual(final_evaluation_cost(self.manifest, {"metric": "exact"}, plan, plan),
                         final_evaluation_cost({"final": self.manifest["final"]}, {"metric": "exact"}, plan, plan))

    async def test_exploration_leaves_the_control_grades_and_a_shortage_says_budget(self):
        for budget in (37, 40, 44):
            with self.subTest(budget=budget):
                cp = await self.run_with(budget)
                self.assertEqual(cp["final"]["status"], "complete")
                self.assertFalse([r for r in cp["final"]["release_reasons"] if r.startswith("control/")])
        # A budget too small for even the baseline and the final evaluation reports the shortage as one.
        cp = await self.run_with(8)
        reasons = [r for r in cp["final"]["release_reasons"] if r.startswith("control/")]
        self.assertTrue(reasons and all("요청 예산" in r for r in reasons))


class RoundStartTest(unittest.IsolatedAsyncioTestCase):
    """A round that could not verify and adopt its candidate spends requests for nothing."""

    async def run_with(self, budget, pipeline=None, roles=MeteredRoles):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.pop("pipeline")
        manifest["metric"] = "semantic"
        if pipeline:
            manifest["pipeline"] = pipeline
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "run.sqlite")) as store:
            run = store.begin("test", manifest, {})["id"]
            call = roles(budget)
            await build_graph(call, manifest, store, run, None, 2).ainvoke({"checkpoint": {}})
            return store.get(run)["checkpoint"], call

    async def test_a_round_starts_only_when_one_repair_could_finish_and_be_adopted(self):
        # The item repair of one case (lens report, R4, R5, R6 plan, plan review, R7, R8) is counted before a round
        # starts, so the smallest budget that starts a round also adopts its candidate.
        cp, call = await self.run_with(26)
        self.assertEqual((cp["rounds"], cp["stop_reason"]), ([], "insufficient_exploration_budget"))
        self.assertNotIn("R3", [role for role, _ in call.calls])
        cp, _ = await self.run_with(27)
        self.assertNotEqual(cp["pipeline"], cp["initial"])
        self.assertEqual(cp["rounds"][0]["case_requests"], {"leading": 9, "already-clean": 2})

    async def test_a_cheaper_way_to_a_candidate_starts_the_round_and_a_shortage_says_budget(self):
        # Worked examples from the one design case would need only its run, so the round starts; the item repair the
        # cases chose cost more, and its candidate stays unverified: the run stops for budget instead of asking a
        # person about a lack of improvement.
        class Copying(MeteredRoles):
            async def __call__(self, role, payload):
                if role == "TASK" and self.remaining:
                    self.remaining -= 1
                    return {"output": payload["sources"]["input"]["text"]}
                return await super().__call__(role, payload)

        keep = {"steps": [{"id": "draft", "op": "llm", "sources": ["input"], "arg": "Keep."}]}
        cp, _ = await self.run_with(27, keep, Copying)
        [candidate] = cp["rounds"][0]["candidates"].values()
        self.assertEqual(candidate["comparison"]["withheld"], "Insufficient requests for candidate verification.")
        self.assertEqual((len(cp["rounds"]), cp["stop_reason"]), (1, "insufficient_exploration_budget"))
        self.assertNotIn("human_attention", cp)
        cp, _ = await self.run_with(26, keep, Copying)
        self.assertEqual(cp["rounds"], [])

    def test_the_floor_follows_the_cheapest_earlier_repair_and_the_options(self):
        dev = [{"id": "a", "input": "a"}, {"id": "b", "input": "b"}]
        plan = {"steps": [{"id": "first", "op": "llm", "sources": ["input"], "arg": "x"},
                          {"id": "second", "op": "llm", "sources": ["first"], "arg": "y"}]}
        trace = [{"id": "first", "op": "llm", "output": "1"}, {"id": "second", "op": "llm", "output": "2"}]
        runs = {key: {"output": "2", "trace": trace, "grade": {"score": 1}} for key in ("a", "b")}
        cp = {"spec": {"metric": "exact", "research_features": {}}, "initial": plan, "pipeline": plan, "runs": runs,
              "rounds": [], "candidates": {}}
        manifest = {"dev": dev, "final": [], "redesign": False}
        self.assertEqual(candidate_floor(manifest, cp, dev), ITEM_REPAIR)
        # textgrad asks for an upstream diagnosis when the last step reads another observed step.
        textgrad = {**cp, "spec": {**cp["spec"], "research_features": {"textgrad": True}}}
        self.assertEqual(candidate_floor(manifest, textgrad, dev), ITEM_REPAIR + 1)
        # What the cheapest case that produced a candidate needed in an earlier round raises the floor.
        rounds = [{"round": 1, "case_requests": {"a": 14, "b": 12},
                   "cases": [{"case_id": "a", "candidate": plan}, {"case_id": "b", "candidate": plan}]}]
        self.assertEqual(candidate_floor(manifest, {**cp, "rounds": rounds}, dev), 10)
        self.assertEqual(candidate_floor(manifest, {**cp, "rounds": [{**rounds[0], "case_requests": {"a": 5}}]}, dev),
                         ITEM_REPAIR)
        # A redesign needs the diagnosis up to R6's plan, the R7 design and a larger pipeline's run per case.
        self.assertEqual(candidate_floor({"dev": dev}, cp, dev), min(ITEM_REPAIR, 5 + 2))
        self.assertEqual(candidate_floor({**manifest, "joint_search": {"max_candidates": 1}}, cp, dev), 0)
        self.assertEqual(round_reserve(manifest, cp, 2) - round_reserve(manifest, cp, 2, carried=True), ITEM_REPAIR)
