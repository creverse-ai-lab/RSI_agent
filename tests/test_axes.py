"""Criteria carried across runs, the advisory review of the scoring sheet, and per-criterion measurement."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path

from rsi.__main__ import prepare_run
from rsi.axes import axis_regressions, axis_scores, frozen_criteria, pick_focus, review_axes
from rsi.reliability import semantic_spec
from rsi.report import build_report
from rsi.store import Store
from rsi.workflow import build_graph, exploration_queue, validate_manifest
from .test_workflow import RoleFixture

SPEC = {"guide": "양쪽 공백만 제거한다. 내부 공백은 보존한다.", "metric": "semantic", "rubric_version": 2,
        "scoring_sheet": [{"id": "G1", "kind": "requirement", "question": "바깥 공백이 있는가?", "scoring_rule": "없어야 한다", "scope": ""},
                          {"id": "G2", "kind": "requirement", "question": "품질이 좋은가?", "scoring_rule": None, "scope": ""},
                          {"id": "P1", "kind": "preference", "question": "짧다", "scoring_rule": "짧다", "scope": ""}]}


def graded(**statuses):
    return {"grade": {"score": 0, "assessments": [{"id": key, "status": value} for key, value in statuses.items()]}}


def reviewer(reply):
    async def call(role, payload):
        assert role == "AXIS_REVIEW" and set(payload) == {"sources", "criteria"}
        if isinstance(reply, Exception):
            raise reply
        return reply
    return call


def verdict(key, **weak):
    return {"id": key, "alignment": "ok", "boundary": "ok", "observable": "ok", "reason": "검토함", **weak}


class AxisReviewTest(unittest.IsolatedAsyncioTestCase):
    async def test_clear_sheet_needs_no_change(self):
        settled = {**SPEC, "scoring_sheet": [{**row, "scoring_rule": row["scoring_rule"] or "내부 공백 수가 입력과 같다"}
                                             for row in SPEC["scoring_sheet"]]}
        report = await review_axes(reviewer({"reviews": [verdict(k) for k in ("G1", "G2", "P1")], "suggestions": []}), settled)
        self.assertEqual((report["status"], report["rubric_version"], report["suggestions"]), ("clear", 2, []))

    async def test_weak_criterion_is_flagged_and_only_guide_text_is_grounded(self):
        reply = {"reviews": [verdict("G1"), verdict("G2", observable="weak", boundary="weak"), verdict("P1")],
                 "suggestions": [{"action": "refine", "ids": ["G2"], "reason": "평가어뿐", "proposal": "내부 공백 수가 입력과 같은가?",
                                  "source": "guide", "quote": "내부 공백은 보존한다."},
                                 {"action": "merge", "ids": ["G1", "P1"], "reason": "겹침", "proposal": "하나로", "source": "guide", "quote": "가이드에 없는 문장"},
                                 {"action": "refine", "ids": ["P1"], "reason": "선호 근거", "proposal": "한 문장인가?", "source": "design:d1", "quote": "짧아서 좋다"},
                                 {"action": "refine", "ids": ["P1"], "reason": "없는 출처", "proposal": "한 문장인가?", "source": "design:zz", "quote": "짧아서 좋다"},
                                 {"action": "split", "ids": ["G2"], "reason": "넓음", "proposal": "둘로"}]}
        design = [{"id": "d1", "input": "x", "expected": "y", "review": "짧아서 좋다"}]
        report = await review_axes(reviewer(reply), SPEC, design)
        self.assertEqual(report["status"], "flagged")
        self.assertEqual([s["grounded"] for s in report["suggestions"]], [True, False, True, False, False])

    async def test_empty_scoring_rule_is_a_weak_boundary_in_code(self):
        report = await review_axes(reviewer({"reviews": [verdict(k) for k in ("G1", "G2", "P1")], "suggestions": []}), SPEC)
        boundaries = {row["id"]: row["boundary"] for row in report["reviews"]}
        self.assertEqual(boundaries, {"G1": "ok", "G2": "weak", "P1": "ok"})
        self.assertEqual(report["status"], "flagged")

    async def test_malformed_reply_is_reported_whole(self):
        bad = [{"reviews": [verdict("G1")], "suggestions": []},
               {"reviews": [verdict(k) for k in ("G1", "G2", "P1")],
                "suggestions": [{"action": "merge", "ids": ["G1"], "reason": "r", "proposal": "p"}]},
               {"reviews": [verdict("G1", alignment="maybe"), verdict("G2"), verdict("P1")], "suggestions": []},
               RuntimeError("service down")]
        for reply in bad:
            report = await review_axes(reviewer(reply), SPEC)
            self.assertEqual((report["status"], report["reviews"], report["suggestions"]), ("error", [], []))
            self.assertTrue(report["reason"])


class AxisScoreTest(unittest.TestCase):
    def test_scores_focus_and_regressions(self):
        before = axis_scores(SPEC, {"a": graded(G1="unmet", G2="unmet", P1="unmet"), "b": graded(G1="met", G2="unmet", P1="unmet"),
                                    "c": {"error": "ungraded"}})
        rows = {row["id"]: row for row in before}
        self.assertEqual((rows["G1"]["pass_rate"], rows["G2"]["pass_rate"], rows["G2"]["unmet"]), (0.5, 0.0, 2))
        self.assertEqual(pick_focus(before, "auto"), "G2")
        self.assertEqual(pick_focus(before, "G1"), "G1")
        self.assertIsNone(pick_focus(before, None))
        with self.assertRaises(ValueError):
            pick_focus(before, "G9")
        after = axis_scores(SPEC, {"a": graded(G1="unmet", G2="met", P1="met"), "b": graded(G1="unmet", G2="met", P1="met")})
        self.assertEqual(axis_regressions(before, after), ["G1"])
        self.assertIsNone(pick_focus(axis_scores(SPEC, {"a": graded(G1="met", G2="not_applicable", P1="unmet")}), "auto"))
        self.assertEqual(axis_scores({"metric": "exact"}, {"a": graded(G1="met")}), [])

    def test_focus_orders_cases_that_waited_equally(self):
        dev = [{"id": "x"}, {"id": "y"}]
        cp = {"rounds": [], "runs": {"x": {"grade": {"score": 0, "readiness": "edit", "assessments": [{"id": "G1", "status": "met"}]}},
                                     "y": {"grade": {"score": 0, "readiness": "edit", "assessments": [{"id": "G1", "status": "unmet"}]}}}}
        self.assertEqual([c["id"] for c in exploration_queue(dev, cp, 1)], ["x"])
        self.assertEqual([c["id"] for c in exploration_queue(dev, cp, 1, "G1")], ["y"])

    def test_frozen_criteria_distinguish_boolean_and_numeric_labels(self):
        spec = {"guide": "g", "metric": "semantic", "requirements": [], "preferences": []}
        cases = [{"id": "d1", "input": "is available?", "expected": True}]
        changed = [{**cases[0], "expected": 1}]
        for split in ("design", "design_validation"):
            record = {"checkpoint": {"spec": spec}, "manifest": {split: cases}}
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, split):
                frozen_criteria(record, "g", "semantic", changed if split == "design" else [],
                                changed if split == "design_validation" else None)

    def test_frozen_criteria_require_the_same_guide_and_metric(self):
        source = {"guide": "g", "metric": "semantic", "requirements": [{"id": "G1"}], "preferences": [], "rubric_version": 3,
                  "rubric_additions": [{"id": "RC-1"}], "scoring_sheet": ["stale"]}
        record = {"checkpoint": {"spec": source}, "manifest": {"design": [{"id": "d1"}]}}
        frozen = frozen_criteria(record, "g", "semantic", [{"id": "d1"}])
        self.assertEqual((frozen["rubric_version"], frozen["rubric_additions"]), (3, [{"id": "RC-1"}]))
        self.assertNotIn("scoring_sheet", frozen)
        for guide, metric in (("other", "semantic"), ("g", "exact")):
            with self.assertRaises(ValueError):
                frozen_criteria(record, guide, metric, [{"id": "d1"}])
        with self.assertRaises(ValueError):
            frozen_criteria(record, "g", "semantic", [{"id": "d2"}])
        with self.assertRaises(ValueError):
            frozen_criteria({"checkpoint": {}, "manifest": {}}, "g", "semantic", [])

    def test_manifest_and_grader_view(self):
        self.assertNotIn("axis_review", semantic_spec({**SPEC, "axis_review": {}, "frozen_from": {}}))
        self.assertNotIn("frozen_from", semantic_spec({**SPEC, "axis_review": {}, "frozen_from": {}}))
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        for bad in ({"spec_from": ""}, {"focus_axis": 3}, {"axis_review": "yes"}):
            with self.assertRaises(ValueError):
                validate_manifest({**manifest, **bad})


class AxisFixture(RoleFixture):
    async def __call__(self, role, p):
        if role != "AXIS_REVIEW":
            return await super().__call__(role, p)
        self.calls.append((role, p))
        return {"reviews": [verdict(row["id"]) for row in p["criteria"]], "suggestions": []}


class AxisWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_second_run_reuses_reviewed_criteria_without_asking_again(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.pop("pipeline")
        manifest.update(metric="semantic", axis_review=True, focus_axis="auto")
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            first_call = AxisFixture()
            first = store.begin("test", manifest, {"rounds": 3})
            graph = build_graph(first_call, manifest, store, first["id"], None, 3)
            visited = [name async for update in graph.astream({"checkpoint": {}}, stream_mode="updates") for name in update]
            self.assertEqual(visited[:3], ["specify", "axis_review", "baseline"])
            record = store.get(first["id"])
            cp = record["checkpoint"]
            self.assertEqual(cp["spec"]["axis_review"]["status"], "clear")
            self.assertEqual(sum(role == "AXIS_REVIEW" for role, _ in first_call.calls), 1)
            self.assertTrue(all("axis_review" not in json.dumps(p) for role, p in first_call.calls if role.startswith("R9")))
            opening = cp["rounds"][0]
            self.assertEqual((opening["focus_axis"], opening["axis_regressions"]), ("G1", []))
            self.assertEqual(opening["axis_scores"][0]["pass_rate"], 1.0)
            axes = build_report(record)["axes"]
            self.assertEqual((axes["review"]["status"], axes["frozen_from"], axes["rounds"][0]["focus_axis"]), ("clear", None, "G1"))

            second_call = AxisFixture()
            again = {**manifest, "spec_from": first["id"]}
            second = store.begin("test-b", again, {"rounds": 3})
            graph = build_graph(second_call, again, store, second["id"], None, 3)
            visited = [name async for update in graph.astream({"checkpoint": {}}, stream_mode="updates") for name in update]
            # The carried-over review is not repeated, and regression checks are off.
            self.assertEqual(visited[:3], ["specify", "baseline", "swarm"])
            spec = store.get(second["id"])["checkpoint"]["spec"]
            self.assertFalse({"R1", "R2", "AXIS_REVIEW"} & {role for role, _ in second_call.calls})
            self.assertEqual(spec["scoring_sheet"], cp["spec"]["scoring_sheet"])
            self.assertEqual(spec["frozen_from"], {"run_id": first["id"], "rubric_version": cp["spec"]["rubric_version"]})

            # The named criterion is checked against the frozen sheet before any run version is created.
            path = Path(d, "manifest.json")
            path.write_text(json.dumps({**manifest, "project": "test"}))
            for weighted in (False, True):
                args = argparse.Namespace(manifest=path, rounds=1, max_calls=60, concurrency=1, env_file=None, model="stub",
                                          spec_from=first["id"], focus_axis="BOGUS")
                with self.subTest(weighted=weighted), self.assertRaisesRegex(ValueError, "BOGUS"):
                    prepare_run(args, store, weighted=weighted)
                args.focus_axis = "G1"
                self.assertEqual(prepare_run(args, store, weighted=weighted)[0]["focus_axis"], "G1")

            other = {**manifest, "guide": manifest["guide"] + " 추가 조건", "spec_from": first["id"]}
            third = store.begin("test-c", other, {"rounds": 3})
            with self.assertRaises(ValueError):
                await build_graph(AxisFixture(), other, store, third["id"], None, 3).ainvoke({"checkpoint": {}})


if __name__ == "__main__":
    unittest.main()
