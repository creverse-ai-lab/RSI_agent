"""Exercise composed repairs, localized holds and checkpointed selector experiments."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from rsi.__main__ import review
from rsi.composition import merge_repairs
from rsi.store import Store
from .test_workflow import RoleFixture
from rsi.workflow import build_graph, validate_manifest


def replace(step_id, source, old, new):
    return {"id": step_id, "op": "replace", "sources": [source], "arg": json.dumps([old, new])}


class ExtendedGraphTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.m = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name, "run.sqlite"))
        self.addCleanup(self.store.close)

    def prepare(self, call, rounds):
        validate_manifest(self.m)
        self.key = self.store.begin("test", self.m, {})["id"]
        return build_graph(call, self.m, self.store, self.key, None, rounds)

    def saved(self):
        return self.store.get(self.key)["checkpoint"]

    async def test_merge_two_confirmed_repairs_and_resume_at_locked_audit(self):
        first = replace("dash", "draft", "--", "--")
        second = replace("dots", "dash", "..", "..")
        self.m["pipeline"]["steps"].extend([first, second])
        self.m["dev"] = [{"id": "d", "input": {"text": "a--"}, "expected": "a-"},
                         {"id": "p", "input": {"text": "b.."}, "expected": "b."}]
        self.m["final"] = [{"id": "both", "input": {"text": "c--.."}, "expected": "c-."}]

        class Composer(RoleFixture):
            async def __call__(self, role, p):
                if role == "R3" and p.get("mode") == "details":
                    step = "dash" if "--" in p["case"]["input"]["text"] else "dots"
                    return {"items": [{"claim": "Repeated delimiter remains", "evidence": "Two consecutive marks",
                                       "alternative": "Intentional repetition", "need": "format", "step": step}]}
                if role == "R7" and p.get("mode") == "patch":
                    use_dash = "--" in p["input"]["text"]
                    idx, symbol = (1, "-") if use_dash else (2, ".")
                    before = p["pipeline"]["steps"][idx]
                    return {"edits": [{"index": idx, "before": before,
                                       "after": {**before, "arg": json.dumps([symbol * 2, symbol])}}],
                            "check": "single mark", "reason": "repair duplication"}
                if role == "R7_compose":
                    self.calls.append((role, p))
                    return {"action": "merge", "sources": list(p["sources"]), "reason": "fix both classes"}
                return await super().__call__(role, p)

        call = Composer()
        graph = self.prepare(call, 1)
        async for _ in graph.astream({"checkpoint": {}}):
            if self.saved()["phase"] == "pool_audit":
                break
        cp = self.saved()
        self.assertTrue(cp["locked_selectors"])
        self.assertNotIn("selector_audit", cp)
        self.assertEqual(cp["rounds"][0]["composition"]["status"], "compared")
        self.assertEqual(len(cp["rounds"][0]["composition"]["audits"]), 2)
        self.assertEqual(cp["final"]["working"]["both"]["output"], "c-.")
        count = len(call.calls)
        await graph.ainvoke({"checkpoint": cp})
        self.assertEqual(len(call.calls), count)
        self.assertFalse(self.saved()["release_blocked"])

    def test_merge_conflicting_repairs_is_withheld(self):
        base = {"steps": [replace("x", "input", "--", "--")]}
        sources = [{"parent": base, "candidate": {"steps": [replace("x", "input", "--", val)]}}
                   for val in ("-", " ")]
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            merge_repairs(base, sources)

    def test_composition_cannot_silently_disconnect_a_repair(self):
        base = {"steps": [replace("base", "input", ".", ".")]}
        sources = [{"parent": base, "candidate": {"steps": [*base["steps"], replace(key, "base", old, new)]}}
                   for key, old, new in [("dots", "..", "."), ("dash", "--", "-")]]
        with self.assertRaisesRegex(ValueError, "contribute"):
            merge_repairs(base, sources)

    async def test_scope_hold_keeps_other_cases_investigable_without_releasing(self):
        self.m["metric"] = "semantic"
        self.m["dev"][0]["scope"] = "a"
        self.m["dev"][1]["scope"] = "b"

        class Scoped(RoleFixture):
            async def __call__(self, role, p):
                if role == "R10" and any(c["scope"] == "a" for c in p["development"]):
                    return {"reason": "A-specific policy", "proposals": [], "unresolved": [
                        {"question": "What is allowed for A?", "case_ids": ["leading"],
                         "affected_scopes": ["a"], "scope_reason": "Only A has this rule."}]}
                return await super().__call__(role, p)

        await self.prepare(Scoped(), 2).ainvoke({"checkpoint": {}})
        cp = self.saved()
        self.assertEqual(cp["held_scopes"], ["a"])
        self.assertTrue(cp["release_blocked"])
        self.assertEqual([r["route"] for r in cp["rounds"][1]["cases"]], ["scope_hold", "keep"])
        self.assertIsNone(cp["rounds"][1]["selected"])
        self.assertIsNone(cp["final"]["comparison"])

    async def test_same_scope_hold_only_probes_frozen_output_and_remains_blocked(self):
        criteria = {"boundaries": "양쪽 공백만 제거", "inner": "내부 공백과 대소문자는 보존한다."}
        self.m.update(metric="semantic", diagnostic_criteria=criteria, frozen_diagnostic={
            "kind": "choice_context", "id": "boundary-test", "description": "Inspect a boundary discrepancy.",
            "text_field": "text", "options_field": "choices", "answer_field": "answer", "marker": "____",
            "radius": 1, "repair_step": "draft", "repair_hint": "compare boundaries", "depends_on": ["boundaries"]})
        for case in self.m["dev"]:
            case["scope"] = "text"
        question = "How should inner whitespace be handled?"

        class Held(RoleFixture):
            async def __call__(self, role, p):
                if role == "R10":
                    self.calls.append((role, p))
                    return {"reason": "Clarify inner rules", "proposals": [], "unresolved": [
                        {"question": question, "case_ids": ["already-clean"],
                         "affected_criteria": ["inner"], "criterion_sources": {"inner": criteria["inner"]},
                         "criterion_reason": "Boundary inspection does not inspect interior text."}]}
                reply = await super().__call__(role, p)
                if role == "R9" and "output" in p and p["input"] == {"text": "A  B"}:
                    reply.update(score=None, readiness="unscorable", rubric_gaps=[question])
                return reply

        call = Held()
        observation = {"case_id": "leading", "route": "diagnostic", "items": [], "reason": "Boundary inspected."}
        with patch("rsi.workflow.diagnose_frozen_hold", new=AsyncMock(return_value=observation)) as probe:
            await self.prepare(call, 3).ainvoke({"checkpoint": {}})
        cp = self.saved()
        first, second = cp["rounds"]
        self.assertIsNone(cp["runs"]["already-clean"]["grade"]["score"])
        self.assertTrue(cp["release_blocked"])
        self.assertEqual(cp["final"]["status"], "rubric_unresolved")
        self.assertIsNone(cp["final"]["comparison"])
        self.assertEqual(first["rubric_audit"]["unresolved"][0]["dependent_experiments"], [])
        self.assertEqual(second["rubric_audit"], first["rubric_audit"])
        self.assertIsNone(second["selected"])
        self.assertEqual(second["candidates"], {})
        summary = review(self.store.get(self.key))
        self.assertEqual(summary["rounds"][-1]["comparisons"], {})
        self.assertIsNone(summary["recommended"])
        self.assertEqual([case["route"] for case in second["cases"]], ["diagnostic", "scope_hold"])
        probe.assert_awaited_once()
        _, _, case, pipeline, frozen, saved_case = probe.await_args.args
        self.assertEqual(case["id"], "leading")
        self.assertEqual(pipeline, cp["initial"])
        self.assertEqual(frozen, cp["initial_dev"]["leading"])
        self.assertEqual(saved_case, first["cases"][0])
        with self.assertRaises(ValueError):
            self.store.decide(self.key, "approve")

    async def test_failed_independent_control_keeps_dev_winner_out_of_release(self):
        self.m["frozen_controls"] = [{"id": "control", "input": {"text": " independent "},
                                      "expected": "independent", "outputs": {"x": "wrong"},
                                      "checks": [{"kind": "MFT", "target": "x", "acceptable": True}]}]
        await self.prepare(RoleFixture(), 1).ainvoke({"checkpoint": {}})
        cp = self.saved()
        self.assertTrue(cp["release_blocked"])
        self.assertTrue(any("control/control" in r for r in cp["final"]["release_reasons"]))
        with self.assertRaises(ValueError):
            self.store.decide(self.key, "approve")
