"""Regression paths for rubric auditing in the persisted LangGraph run."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from rsi.__main__ import review
from rsi.store import Store
from .test_workflow import RoleFixture
from rsi.workflow import build_graph, digest, evaluate


class RubricFixture(RoleFixture):
    """The old rubric only sees outer spaces. A candidate also deletes internal spaces."""

    def __init__(self, audit="revise"):
        super().__init__()
        self.audit = audit

    async def __call__(self, role, p):
        if role not in ("R7", "R9", "R10", "TASK"):
            return await super().__call__(role, p)
        self.calls.append((role, deepcopy(p)))
        if role == "TASK":
            return {"output": p["sources"]["input"]["text"]}
        if role == "R7":
            return {"edits": [{"index": 1, "before": None,
                               "after": {"id": "finish", "op": "replace", "sources": ["draft"],
                                         "arg": json.dumps(["  ", ""])}}],
                    "check": "no outer whitespace", "reason": "remove two spaces"}
        if role == "R10":
            if p["mode"] == "plan_source_checks":
                return {"questions": [{"id": prop["id"], "question": "What spacing does the guide require?"}
                                      for prop in p["proposals"]]}
            if p["mode"] == "answer_source_check":
                return {"status": "grounded", "answer": "Preserve interior spaces.",
                        "citations": [{"source": "guide", "quote": "내부 공백과 대소문자는 보존한다."}]}
            if p["mode"] == "verify":
                return {"verdicts": [{"id": prop["id"], "status": "supported", "reason": "explicit in guide"}
                                     for prop in p["proposals"]]}
            if self.audit == "unresolved":
                return {"reason": "no source establishes a preference", "proposals": [],
                        "unresolved": [{"question": "Must the marker stay?", "case_ids": ["leading"]}]}
            criterion = {"criterion": "preserve internal whitespace", "check": "compare interior spaces",
                         "scope": "text outputs", "source": "guide", "quote": "내부 공백과 대소문자는 보존한다.",
                         "case_ids": ["already-clean"]}
            return {"reason": "unassessed loss of interior spaces", "proposals": [criterion], "unresolved": []}
        revised = bool(p["spec"].get("rubric_additions"))
        def meets_criterion(output):
            return output == p["expected"] if revised else output.strip() == output
        if p.get("mode") == "pair":
            return self.pair_verdict(p, meets_criterion)
        if revised and self.audit == "fail" and p["output"] == "AB":
            raise RuntimeError("scoring service unavailable")
        failed = [] if p["output"].strip() == p["output"] else ["G1"]
        if revised and p["output"].strip() != p["expected"].strip():
            failed.append(p["spec"]["rubric_additions"][0]["id"])
        grade = self.single_grade(p["spec"], failed)
        if self.audit == "unresolved":
            grade.update(score=None, readiness="unscorable", reason="missing criterion",
                         rubric_gaps=["Must the marker stay?"])
        return grade


class LateDiscovery(RubricFixture):
    async def __call__(self, role, p):
        if role == "R10" and not any(r == "R10" for r, _ in self.calls):
            self.calls.append((role, deepcopy(p)))
            return {"reason": "no gap identified", "proposals": [], "unresolved": []}
        return await super().__call__(role, p)


class RubricGraphTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.m = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        self.m["metric"] = "semantic"
        self.m["pipeline"] = {"steps": [{"id": "draft", "op": "llm", "sources": ["input"],
                                        "arg": "return the text"}]}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name, "run.sqlite"))
        self.addCleanup(self.store.close)

    async def graph_run(self, call, max_rounds=1):
        self.run_id = self.store.begin("test", self.m, {})["id"]
        graph = build_graph(call, self.m, self.store, self.run_id, None, max_rounds)
        await graph.ainvoke({"checkpoint": {}})
        return self.store.get(self.run_id)

    async def test_revised_rubric_regrades_frozen_outputs_before_selection(self):
        call = RubricFixture()
        cp = (await self.graph_run(call))["checkpoint"]
        first = cp["rounds"][0]
        self.assertEqual(first["rubric_audit"]["status"], "revised")
        self.assertEqual(cp["spec"]["rubric_version"], 2)
        self.assertEqual(cp["pipeline"], self.m["pipeline"])
        comparison = next(iter(first["candidates"].values()))["comparison"]
        self.assertFalse(comparison["eligible"])
        self.assertEqual(comparison["pairs"]["already-clean"]["delta"], -1)
        audits = [p for role, p in call.calls if role == "R10"]
        self.assertEqual([p["mode"] for p in audits], ["audit", "plan_source_checks", "answer_source_check", "verify"])
        self.assertEqual({c["id"] for c in audits[0]["development"]}, {"already-clean", "leading"})
        self.assertNotIn("Red  Room", json.dumps(audits))
        audit_at = next(i for i, (role, _) in enumerate(call.calls) if role == "R10")
        rescored = set()
        for role, p in call.calls[audit_at:]:
            if role == "TASK":
                self.assertEqual(p["sources"]["input"], self.m["final"][0]["input"])
            elif role == "R9" and p.get("mode") != "pair" and p["input"] != self.m["final"][0]["input"]:
                self.assertEqual(p["spec"]["rubric_version"], 2)
                rescored.add((p["input"]["text"], p["output"]))
        self.assertEqual(rescored, {("  Blue Door", "Blue Door"), ("  Blue Door", "  Blue Door"),
                                    ("A  B", "A  B"), ("A  B", "AB")})

    async def test_revision_reopens_previous_round_winner(self):
        call = LateDiscovery()
        cp = (await self.graph_run(call, max_rounds=2))["checkpoint"]
        before, after = cp["rounds"]
        self.assertEqual(before["rubric_version"], 1)
        self.assertNotEqual(before["baseline"], before["selected"])
        self.assertTrue(before["candidates"][before["selected"]]["comparison"]["eligible"])
        self.assertEqual(after["rubric_version"], 2)
        self.assertEqual(after["exploration_baseline"], before["selected"])
        # Both plans must be re-evaluated.  Comparing the old winner only to
        # itself would leave its previously unseen regression in production.
        self.assertEqual(after["selected"], before["baseline"])
        reevaluated = after["candidates"][before["selected"]]["comparison"]
        self.assertEqual(reevaluated["pairs"]["already-clean"]["delta"], -1)
        self.assertFalse(reevaluated["eligible"])
        self.assertEqual(cp["pipeline"], cp["initial"])

    async def test_candidate_without_output_does_not_block_other_rescoring(self):
        async def candidate_error(call, spec, pipeline, cases):
            runs = await evaluate(call, spec, pipeline, cases)
            if pipeline != self.m["pipeline"] and cases == self.m["dev"]:
                runs["already-clean"] = {"error": "TASK returned no output"}
            return runs

        self.m["few_shot"] = False  # Keep the failed repair as the round's only candidate.
        with patch("rsi.workflow.evaluate", candidate_error):
            cp = (await self.graph_run(RubricFixture()))["checkpoint"]
        self.assertEqual(cp["spec"]["rubric_version"], 2)
        rd, = cp["rounds"]
        self.assertEqual(rd["rubric_audit"]["status"], "revised")
        bad, = rd["candidates"].values()
        self.assertFalse(bad["comparison"]["eligible"])
        self.assertIn("TASK returned no output", bad["comparison"]["pairs"]["already-clean"]["error"])
        self.assertEqual(rd["rubric_audit"]["rescore_errors"], {})

    async def test_withheld_revised_selection_retains_rescored_incumbent(self):
        run_id = self.store.begin("test", self.m, {})["id"]
        graph = build_graph(LateDiscovery(), self.m, self.store, run_id, None, 2)
        async for update in graph.astream({"checkpoint": {}}, stream_mode="updates"):
            if "rescore" in update:
                break
        cp = self.store.get(run_id)["checkpoint"]
        self.assertEqual(cp["phase"], "verify_evaluator")
        incumbent = cp["pipeline"]
        self.assertNotEqual(incumbent, cp["initial"])
        expected_runs = cp["candidates"][digest(incumbent)]["runs"]
        cp.update(phase="select", evaluator_issues=["judge disagreed on repeated evaluation"])
        await graph.ainvoke({"checkpoint": cp})
        final = self.store.get(run_id)["checkpoint"]
        self.assertIsNone(final["rounds"][-1]["selected"])
        self.assertEqual(final["final"]["status"], "evaluator_unverified")
        self.assertEqual(final["pipeline"], incumbent)
        self.assertEqual(final["runs"], expected_runs)

    async def test_no_candidate_and_unscorable_output_require_human_evidence(self):
        self.m["dev"][0]["expected"] = self.m["dev"][0]["input"]["text"]
        call = RubricFixture("unresolved")
        record = await self.graph_run(call)
        cp = record["checkpoint"]
        self.assertEqual(cp["rounds"][0]["candidates"], {})
        self.assertEqual(cp["rounds"][0]["rubric_audit"]["status"], "unresolved")
        self.assertEqual(cp["final"]["status"], "rubric_unresolved")
        self.assertIsNone(review(record)["recommended"])
        self.assertNotIn("Red  Room", json.dumps(call.calls))
        self.assertIsNone(self.store.approved("test"))
        with self.assertRaises(ValueError):
            self.store.decide(self.run_id, "approve")

    async def test_exact_metric_uses_deterministic_grade(self):
        self.m["metric"] = "exact"
        call = RubricFixture()
        cp = (await self.graph_run(call))["checkpoint"]
        self.assertFalse(any(role in ("R9", "R9_reference", "R10") for role, _ in call.calls))
        self.assertEqual(cp["rounds"][0]["rubric_audit"]["status"], "exact")

    async def test_clarification_violation_reaches_candidate_comparison(self):
        class ClarifiedRubric(RubricFixture):
            async def __call__(self, role, payload):
                result = await super().__call__(role, payload)
                if role == "R1":
                    result["requirements"].append({"id": "G2", "question": "Are interior spaces preserved?",
                                                   "requirement": "Preserve spacing.", "scoring_rule": None})
                elif role == "R10" and payload["mode"] == "audit":
                    result["proposals"][0]["clarifies_id"] = "G2"
                elif role in ("R9", "R9_reference") and "output" in payload:
                    row = next(r for r in result["assessments"] if r["id"] == "G2")
                    additions = payload["spec"].get("rubric_additions", [])
                    if additions:
                        key = additions[0]["id"]
                        row.update(rule_id=key, status="unmet" if key in result["violations"] else "met")
                    else:
                        row["status"] = "not_applicable"
                return result

        cp = (await self.graph_run(ClarifiedRubric()))["checkpoint"]
        rd, = cp["rounds"]
        self.assertEqual(rd["rubric_audit"]["status"], "revised")
        candidate, = rd["candidates"].values()
        grade = candidate["runs"]["already-clean"]["grade"]
        self.assertEqual(grade["violations"], ["G2"])
        self.assertEqual(candidate["comparison"]["pairs"]["already-clean"]["new_violations"], ["G2"])
        self.assertFalse(candidate["comparison"]["eligible"])
        self.assertEqual(rd["selected"], rd["baseline"])

    async def test_rejected_rescore_is_replayable_after_resume(self):
        class ContradictoryGrade(RubricFixture):
            invalid = True

            async def __call__(self, role, payload):
                reply = await super().__call__(role, payload)
                if (self.invalid and role == "R9" and "output" in payload
                        and payload["output"] == "AB" and payload["spec"]["rubric_version"] == 2):
                    return {**reply, "score": 1}
                return reply

        call = ContradictoryGrade()
        with self.assertRaisesRegex(ValueError, "rescoring incomplete"):
            await self.graph_run(call)
        cp = self.store.get(self.run_id)["checkpoint"]
        rejection, = cp["grade_rejections"]
        self.assertEqual((rejection["phase"], rejection["case_id"], rejection["rubric_version"]),
                         ("rescore", "already-clean", 2))
        self.assertIn("full score", rejection["reason"])
        self.assertEqual(json.loads(rejection["response_json"])["score"], 1)
        self.assertTrue(rejection["expected_violations"])

        call.invalid = False
        graph = build_graph(call, self.m, self.store, self.run_id, None, 1)
        await graph.ainvoke({"checkpoint": cp})
        final = self.store.get(self.run_id)["checkpoint"]
        self.assertEqual(final["grade_rejections"], [rejection])
        self.assertEqual(final["rounds"][0]["rubric_audit"]["status"], "revised")

    async def test_rescore_failure_never_selects_provisional_winner(self):
        call = RubricFixture("fail")
        with self.assertRaisesRegex(ValueError, "rescoring incomplete"):
            await self.graph_run(call)
        record = self.store.get(self.run_id)
        cp = record["checkpoint"]
        self.assertTrue(any(role == "R9" and p["spec"].get("rubric_version") == 2
                            and p["output"] == "AB" for role, p in call.calls))
        self.assertIsNone(self.store.approved("test"))
        self.assertEqual(cp["pipeline"], self.m["pipeline"])
        self.assertNotEqual(cp.get("final", {}).get("status"), "complete")
        self.assertEqual(cp["phase"], "rescore")
        calls_before_retry = len(call.calls)
        call.audit = "revise"
        resumed = build_graph(call, self.m, self.store, self.run_id, None, 1)
        await resumed.ainvoke({"checkpoint": cp})
        resolved = self.store.get(self.run_id)["checkpoint"]
        self.assertEqual(resolved["final"]["status"], "complete")
        self.assertEqual(resolved["pipeline"], self.m["pipeline"])
        for role, p in call.calls[calls_before_retry:]:
            self.assertIn(role, ("R9", "R9_reference", "TASK", "CONTROL"))
            if role == "TASK":
                self.assertEqual(p["sources"]["input"], self.m["final"][0]["input"])
            if role == "R9_reference":
                self.assertNotEqual(p["input"], self.m["final"][0]["input"])
