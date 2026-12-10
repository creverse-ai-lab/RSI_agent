"""Check research switches, evidence boundaries and the post-selection control path."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from rsi.__main__ import export_frozen_pool, read_fact_labels, review
from rsi.cases import atomic_claims, read_coverage, verification_case
from rsi.frozen_pool import generate_control_pairs
from rsi.store import Store
from .test_workflow import RoleFixture
from rsi.workflow import RESEARCH_FEATURES, build_graph, research_features, validate_manifest


class ControlFixture(RoleFixture):
    async def __call__(self, role, payload):
        if role == "CONTROL":
            self.calls.append((role, payload))
            return {"status": "pair", "modified_instruction": "Convert text to uppercase.",
                    "output": payload["original_output"].upper()}
        return await super().__call__(role, payload)


class ResearchGraphTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())

    def test_switches_and_errors(self):
        defaults = research_features({})
        # These two run only when named: one cannot change selection or release, the other found no defect
        # on the benchmark for its extra call per run.
        self.assertEqual({k for k, v in defaults.items() if not v}, {"synthetic_controls", "finesure"})
        self.assertTrue(research_features({"research_features": {"synthetic_controls": True}})["synthetic_controls"])
        self.assertFalse(research_features({"research_features": {"default": True}})["synthetic_controls"])
        self.assertFalse(any(research_features({"research_features": "baseline"}).values()))
        toggled = research_features({"research_features": {"default": False, "cove": True}})
        self.assertEqual({k for k, v in toggled.items() if v}, {"cove"})
        for option in ([], {"cve": True}, {"evalgen": "false"}):
            with self.assertRaises(ValueError):
                validate_manifest({**self.manifest, "research_features": option})
        with self.assertRaises(ValueError):
            validate_manifest({**self.manifest, "reference_input_path": "source"})

    async def test_blind_synthesis_and_export_after_selection(self):
        self.manifest["metric"] = "semantic"
        self.manifest["research_features"] = {"default": False, "synthetic_controls": True}
        model = ControlFixture()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "run.db")) as store:
            key = store.begin("control", self.manifest, {})["id"]
            graph = build_graph(model, self.manifest, store, key, None, 1)
            async for _ in graph.astream({"checkpoint": {}}):
                saved = store.get(key)["checkpoint"]
                if saved["phase"] == "score_controls":
                    break
            self.assertEqual(saved["synthetic_controls"]["status"], "generated")
            self.assertIn("locked_selectors", saved)
            await graph.ainvoke({"checkpoint": saved})
            record = store.get(key)
            controls = export_frozen_pool(record, synthetic=True)
            self.assertNotIn("labels", controls["pool"][0])
            self.assertNotIn("modified_instruction", controls)
            self.assertEqual(record["checkpoint"]["synthetic_controls"]["audit"]["paired"]["accuracy_delta"], None)
            self.assertEqual(record["checkpoint"]["locked_selectors"], saved["locked_selectors"])
            calls = [payload for role, payload in model.calls if role == "CONTROL"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(set(calls[0]), {"guide", "input", "original_output"})
            self.assertEqual(calls[0]["original_output"], record["checkpoint"]["runs"]["leading"]["output"])
            self.assertNotIn("Red  Room", json.dumps(calls))
            self.assertEqual(set(review(record)["research_features"]), set(RESEARCH_FEATURES))

    async def test_exact_labels_use_reference_and_budget_skip_is_free(self):
        call = AsyncMock(return_value={"status": "pair", "modified_instruction": "Strip whitespace",
                                      "output": "good"})
        case = {"id": "one", "input": " good ", "expected": "good"}
        runs = {"one": {"output": " good "}}
        call.remaining = 0
        self.assertEqual((await generate_control_pairs(call, {"metric": "exact"}, [case], runs))["status"], "skipped")
        call.assert_not_awaited()
        call.remaining = 1
        generated = await generate_control_pairs(call, {"metric": "exact", "guide": "Trim"}, [case], runs)
        row, = generated["pool"]
        self.assertEqual(row["labels"][generated["generated_id"]], "acceptable")

    def test_studio_review_mask_and_offline_labels(self):
        blind = verification_case({"input": "data", "expected": {"human_reviews": ["prior grade"]}})
        self.assertEqual(blind, {"input": "data"})
        record = {"id": "x", "checkpoint": {"spec": {"required_facts": [{"id": "F1"}]},
                  "rounds": [{"round": 1, "cases": [{"case_id": "a"}]}]}}
        with tempfile.TemporaryDirectory() as directory:
            labels = Path(directory, "labels.json")
            labels.write_text(json.dumps({"run_id": "x", "rounds": {"1": {"a": {"F1": "missing"}}}}))
            self.assertEqual(read_fact_labels(labels, record)["1"]["a"]["F1"], "missing")
            labels.write_text(json.dumps({"run_id": "x", "rounds": {"1": {"a": {"F9": "present"}}}}))
            with self.assertRaisesRegex(ValueError, "fact ID"):
                read_fact_labels(labels, record)

    def test_reference_paths_from_live_judge_are_rebased_only_onto_verified_evidence(self):
        claim = {"claim": "open at nine", "status": "supported",
                 "output_location": {"path": ["actual", "output"], "excerpt": "nine"},
                 "reference_locations": [{"path": ["reference_grounding", "reference"], "excerpt": "nine"}]}
        parsed = atomic_claims({"atomic_claims": [claim]}, "At nine.", "From nine.")
        self.assertEqual(parsed["atomic_claims"][0]["output_location"]["path"], [])
        self.assertEqual(parsed["atomic_claims"][0]["reference_locations"][0]["path"], [])
        with self.assertRaises(ValueError):
            atomic_claims({"atomic_claims": [claim]}, "Absent.", "From nine.")
        native = atomic_claims({"atomic_claims": [claim]}, {"actual": {"output": "nine"}}, "From nine.")
        self.assertEqual(native["atomic_claims"][0]["output_location"]["path"], ["actual", "output"])
        gaps = []
        coverage = read_coverage({"coverage": [{"fact_id": "C1", "status": "covered", "reason": "observed",
                                  "locations": [{"path": ["output"], "excerpt": "nine"}]}]},
                                 [{"id": "C1"}], "From nine.", gaps)
        self.assertEqual(gaps, [])
        self.assertEqual(coverage[0]["locations"], [{"path": [], "excerpt": "nine"}])
