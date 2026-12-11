import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from rsi.diagnostics import diagnostic_for, run_frozen_diagnostic
from rsi.reliability import build_scoring_sheet
from rsi.store import Store
from rsi.workflow import build_graph
from tests.test_workflow import RoleFixture


class AgenticDiagnosticsTest(unittest.IsolatedAsyncioTestCase):
    def test_multiple_rules_require_an_eligible_selection(self):
        item = {"step": "draft", "validity": {"status": "confirmed"}, "claim": "leaked hypothesis"}
        spec = {"guide": "Use agreed rules", "metric": "semantic", "scoring_sheet": [
            {"id": "G1", "kind": "requirement", "scoring_rule": "Honor the deadline."},
            {"id": "G2", "kind": "rubric", "scoring_rule": "Round to cents.", "exceptions": ["Whole units allowed for estimates."]},
            {"id": "G3", "kind": "requirement"}]}
        for selection in (None, "G3", "unknown"):
            self.assertIsNone(diagnostic_for(spec, item, selection))
        config = diagnostic_for(spec, item, "G2")
        self.assertEqual(config["depends_on"], ["G2"])
        criterion = config["judgment"]["criterion"]
        self.assertIn("Whole units allowed for estimates.", criterion)
        self.assertNotIn("deadline", criterion)
        self.assertNotIn("leaked hypothesis", criterion)
        self.assertIsNone(diagnostic_for({**spec, "metric": "exact"}, item, "G1"))
        project_probe = {"kind": "choice_context", "repair_step": "specialist"}
        mixed = {**spec, "frozen_diagnostic": project_probe}
        self.assertEqual(diagnostic_for(mixed, item, "G2"), config)
        self.assertEqual(diagnostic_for(mixed, {**item, "step": "specialist"}), project_probe)
        self.assertIsNone(diagnostic_for(mixed, {**item, "step": "specialist"}, "G2"))
        self.assertIsNone(diagnostic_for(mixed, {**item, "step": "specialist"}, "absent"))

    def test_declared_criteria_resolve_separately_with_no_specific_scoring_rules(self):
        spec = {"metric": "semantic", "guide": "Use SI units. Cite sources.",
                "requirements": [], "preferences": [],
                "diagnostic_criteria": {"units": "Use SI units.", "citations": "Cite sources."}}
        item = {"step": "compose", "validity": {"status": "confirmed"}}
        for sheet in ([], build_scoring_sheet(spec)):
            spec["scoring_sheet"] = sheet
            self.assertIsNone(diagnostic_for(spec, item))
            config = diagnostic_for(spec, item, "units")
            self.assertEqual(config["depends_on"], ["units"])
            self.assertNotIn("Cite sources", config["judgment"]["criterion"])

    def test_default_reference_uses_public_guide(self):
        spec = {"metric": "semantic", "guide": "Preserve title capitalization.",
                "requirements": [], "preferences": []}
        spec["scoring_sheet"] = build_scoring_sheet(spec)
        config = diagnostic_for(spec, {"step": "title", "validity": {"status": "confirmed"}}, "REFERENCE")
        self.assertIn(spec["guide"], config["judgment"]["criterion"])

    async def test_project_fields_limit_evidence_and_fail_closed_if_missing(self):
        config = {"kind": "evidence_review", "id": "quantity", "depends_on": ["units"],
                  "description": "The delivered count differs from the ordered count.",
                  "evidence_paths": [["input", "n"], ["output", "n"]]}
        call = AsyncMock(return_value={"status": "supported", "reason": "Counts differ.",
                                      "request_verification": False,
                                      "citations": [{"path": ["observations", "/input/n"], "value": 14},
                                                    {"path": ["observations", "/output/n"], "value": 41}]})
        result = await run_frozen_diagnostic(call, config, {"n": 41, "private": "note"},
                                             case_input={"n": 14, "customer": "name"}, run={"execution_error": "private"})
        self.assertEqual(result["status"], "supported")
        self.assertEqual(call.await_args.args[1]["evidence"], {"observations": {"/input/n": 14, "/output/n": 41}})
        result = await run_frozen_diagnostic(call, config, {}, case_input={"n": 14})
        self.assertTrue(result["incomplete"])
        self.assertEqual(result["status"], "inconclusive")
        call.assert_awaited_once()

    async def test_failed_gate_exposes_rejected_draft_with_no_final_output(self):
        reason = "student: Completed passage has 141 words"
        draft = {"paragraphs": ["original text"]}
        run = {"execution_error": reason, "trace": [{"id": "plan", "output": "private"},
               {"id": "draft", "output": draft}, {"id": "student", "error": reason}]}
        config = {"id": "words", "kind": "evidence_review", "depends_on": ["length"],
                  "repair_step": "draft", "description": "Check passage length."}
        call = AsyncMock(return_value={"status": "supported", "reason": reason, "request_verification": False,
                                      "citations": [{"path": ["execution_error"], "value": reason}]})
        result = await run_frozen_diagnostic(call, config, None, case_input="prompt", run=run)
        self.assertEqual(result["status"], "supported")
        self.assertEqual(call.await_args.args[1]["evidence"], {
            "input": "prompt", "output": None, "execution_error": reason,
            "observed_step": {"id": "draft", "output": draft}})
        self.assertNotEqual(result["frozen_evidence_sha256"], result["frozen_output_sha256"])

    async def test_normal_graph_diagnoses_and_repairs_without_project_configuration(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest["metric"] = "semantic"
        initial_step = {"id": "draft", "op": "expr", "arg": "@", "sources": ["input"]}
        manifest["pipeline"] = {"steps": [initial_step]}
        for split in ("design", "dev", "final"):
            for row in manifest[split]:
                row["input"] = row["input"]["text"]

        class Model(RoleFixture):
            async def __call__(self, role, payload):
                if role == "R6" and payload.get("checklist") and "available_diagnostic" in payload:
                    self.calls.append((role, payload))
                    return {"route": "diagnostic", "ids": [payload["checklist"][0]["id"]], "criterion_id": "G1",
                            "reason": "Inspect spacing before editing", "hypothesis": "Boundary whitespace remains",
                            "falsifier": "Both boundaries clean"}
                if role == "DIAGNOSTIC_JUDGE":
                    self.calls.append((role, payload))
                    out = payload["evidence"]["output"]
                    dirty = out != out.strip()
                    return {"status": "supported" if dirty else "not_supported", "reason": "Examined boundaries.",
                            "citations": [{"path": ["output"], "value": out}],
                            "request_verification": dirty and payload["mode"] == "assess"}
                if role == "R7" and payload.get("mode") == "patch":
                    self.calls.append((role, payload))
                    return {"reason": "Trim only boundaries.", "check": "Preserve internal spacing",
                            "edits": [{"index": 0, "before": initial_step,
                                       "after": {**initial_step, "op": "strip", "arg": ""}}]}
                return await super().__call__(role, payload)

        call = Model()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            run = store.begin("generic", manifest, {})
            await build_graph(call, manifest, store, run["id"], None, 2).ainvoke({"checkpoint": {}})
            record = store.get(run["id"])
            cp = record["checkpoint"]
            row = next(c for c in cp["rounds"][0]["cases"] if c["case_id"] == "leading")
            self.assertEqual(row["frozen_diagnostic"]["status"], "supported", row.get("reason"))
            self.assertEqual(len(row["frozen_diagnostic"]["judgments"]), 2)
            self.assertEqual(row["candidate_diagnostic"]["status"], "not_supported", row.get("reason"))
            self.assertEqual(row["frozen_diagnostic"]["criterion"], row["candidate_diagnostic"]["criterion"])
            self.assertEqual(cp["pipeline"]["steps"][0]["op"], "strip")
            self.assertEqual(record["status"], "pending")
            self.assertIsNone(store.approved("generic"))
            for role, payload in call.calls:
                if role == "DIAGNOSTIC_JUDGE":
                    self.assertEqual(set(payload), {"mode", "criterion", "evidence"})
                    self.assertEqual(set(payload["evidence"]), {"input", "output"})
