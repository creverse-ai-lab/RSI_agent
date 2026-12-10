"""The pipeline-form lock: repairs stay inside existing steps, and the code enforces it on every path."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi.model import PRESERVE_PIPELINE_FORM, AzureModel
from rsi.pipeline import pipeline_structure
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from .test_sequential_repairs import PunctuationRoles
from .test_workflow import RoleFixture
from .test_prompt_form import ENV


BASE = {"steps": [{"id": "draft", "op": "llm", "arg": "copy", "sources": ["input"]},
                  {"id": "end", "op": "strip", "sources": ["draft"], "arg": ""}]}


class StructureTest(unittest.TestCase):
    def test_content_is_editable_and_design_is_not(self):
        same = pipeline_structure(BASE)
        content = {"steps": [{**BASE["steps"][0], "arg": "rewrite", "examples": [{"sources": {"input": "a"}, "output": "a"}],
                              "parameters": {"model": "m"}}, BASE["steps"][1]]}
        self.assertEqual(pipeline_structure(content), same)
        for changed in ({"steps": [*BASE["steps"], {"id": "more", "op": "strip", "sources": ["end"], "arg": ""}]},
                        {"steps": [{**BASE["steps"][0], "op": "code"}, BASE["steps"][1]]},
                        {"steps": [BASE["steps"][0], {**BASE["steps"][1], "sources": ["input"]}]},
                        {"steps": [BASE["steps"][0], {**BASE["steps"][1], "when": {"on": "draft", "test": "@", "else": "draft"}}]},
                        {"steps": BASE["steps"][:1]}):
            self.assertNotEqual(pipeline_structure(changed), same)

    def test_option_is_validated_and_reaches_only_the_planning_and_writing_roles(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        with self.assertRaises(ValueError):
            validate_manifest({**manifest, "pipeline_form": "locked"})
        validate_manifest({**manifest, "pipeline_form": "preserve"})
        with patch.dict(os.environ, ENV):
            free, kept = AzureModel(max_calls=1), AzureModel(max_calls=1, pipeline_form="preserve")
            with self.assertRaises(ValueError):
                AzureModel(max_calls=1, pipeline_form="locked")
        for role in free.prompts:
            self.assertEqual(PRESERVE_PIPELINE_FORM in kept.prompts[role], role in ("R6", "R7"))
            self.assertNotIn(PRESERVE_PIPELINE_FORM, free.prompts[role])


class LockedGraphTest(unittest.IsolatedAsyncioTestCase):
    async def run_graph(self, call, manifest, rounds=2):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            record = store.begin(manifest["project"], manifest, {})
            await build_graph(call, manifest, store, record["id"], None, rounds).ainvoke({"checkpoint": {}})
            return store.get(record["id"])["checkpoint"]

    async def test_a_repair_that_adds_a_step_is_refused_and_nothing_else_changes_the_design(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.update(metric="exact", pipeline_form="preserve")
        call = RoleFixture()  # its R7 repairs by adding a strip step
        cp = await self.run_graph(call, manifest)
        self.assertEqual(cp["pipeline"], cp["initial"])
        self.assertEqual(cp["spec"]["pipeline_form"], "preserve")
        steps = [s for rd in cp["rounds"] for c in rd["cases"] for s in c.get("repair_steps", [])]
        self.assertTrue(steps and all(s["outcome"] != "verified" for s in steps))
        rejections = [p["rejected_proposal"]["reason"] for role, p in call.calls if role == "R7" and p.get("rejected_proposal")]
        self.assertTrue(any("structure is locked" in reason for reason in rejections))
        self.assertTrue(all(rd["redesign"]["status"] == "skipped" for rd in cp["rounds"]))
        # Without the lock the same fixture adds the step.
        manifest["pipeline_form"] = "free"
        self.assertNotEqual((await self.run_graph(RoleFixture(), manifest))["pipeline"]["steps"][-1]["op"], "select")

    async def test_a_repair_inside_an_existing_step_still_goes_through(self):
        manifest = {"project": "punctuation", "guide": "Collapse repeated dots and dashes.", "metric": "exact",
                    "research_features": "baseline", "pipeline_form": "preserve",
                    "pipeline": {"steps": [{"id": "draft", "op": "llm", "arg": "copy", "sources": ["input"]}]},
                    "design": [{"id": "example", "input": "x--", "expected": "x-"}],
                    "dev": [{"id": "both", "input": "a--b..", "expected": "a-b."}],
                    "final": [{"id": "held-out", "input": "c..d--", "expected": "c.d-"}]}
        cp = await self.run_graph(PunctuationRoles(), manifest, rounds=1)
        self.assertEqual(cp["pipeline"]["steps"][0]["arg"], "both")
        self.assertEqual(pipeline_structure(cp["pipeline"]), pipeline_structure(cp["initial"]))
        self.assertEqual(cp["final"]["working"]["held-out"]["output"], "c.d-")

    async def test_a_restructure_request_is_recorded_as_refused(self):
        class Restructurer(RoleFixture):
            async def __call__(self, role, p):
                if role == "R6" and not p.get("mode"):
                    ids = [i["id"] for i in p["checklist"]]
                    return {"route": "restructure", "ids": ids, "reason": "split the step", "structure": "split",
                            "structure_change": "split draft into two steps", "hypothesis": "h", "falsifier": "f"}
                return await super().__call__(role, p)
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.update(metric="exact", pipeline_form="preserve")
        cp = await self.run_graph(Restructurer(), manifest, rounds=1)
        rows = [c for rd in cp["rounds"] for c in rd["cases"] if c["route"] == "restructure"]
        self.assertTrue(rows and all(c.get("structure_locked") and "restructure_request" not in c for c in rows))
        self.assertEqual(cp["pipeline"], cp["initial"])


if __name__ == "__main__":
    unittest.main()
