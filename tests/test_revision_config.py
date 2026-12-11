"""The run CLI preserves revision routing in the pipeline it approves."""
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from rsi.__main__ import main
from rsi.store import Store
from rsi.trial import case_cost, final_evaluation_cost
from rsi.workflow import baseline_pipeline, metrics

from .test_revision_feedback import GOOD, SOURCE, WRONG_TENSE, WriterAndSolver, pipeline, step
from .test_workflow_budget import MeteredRoles


class RevisionRoles(MeteredRoles):
    def __init__(self):
        super().__init__(13)
        self.task = WriterAndSolver(WRONG_TENSE)

    async def __call__(self, role, payload):
        if role == "TASK":
            self.remaining -= 1
            return await self.task(role, payload)
        return await super().__call__(role, payload)


class RevisionConfigTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.db = self.path / "runs.sqlite"
        self.manifest = self.path / "manifest.json"
        self.plan = pipeline()
        del self.plan["steps"][1]["revise_on_rejection"]
        self.item = {"question": GOOD["question"], "key": GOOD["answer"]}

    def command(self, *args):
        output = StringIO()
        error = StringIO()
        with patch.object(sys, "argv", ["rsi", "--db", str(self.db), *args]):
            with redirect_stdout(output), redirect_stderr(error):
                main()
        return json.loads(output.getvalue())

    def test_cli_applies_route_to_approved_baseline_and_keeps_it_in_export(self):
        with Store(self.db) as store:
            incumbent = store.begin("sample", {"guide": "last approved"}, {})
            store.pending(incumbent["id"], {"pipeline": self.plan})
            store.decide(incumbent["id"], "approve")
        self.manifest.write_text(json.dumps({
            "project": "sample", "guide": "Write a passage question", "metric": "exact",
            "research_features": "baseline",
            "dev": [{"id": "dev", "input": SOURCE, "expected": self.item}],
            "final": [{"id": "final", "input": {**SOURCE, "variant": True}, "expected": self.item}],
        }))
        model = RevisionRoles()
        flags = ("run", str(self.manifest), "--revise-on-rejection", "draft", "count", "check",
                 "--pipeline-form", "preserve")
        with patch("rsi.__main__.AzureModel", return_value=model) as azure:
            review = self.command(*flags)
            self.assertEqual(self.command(*flags)["id"], review["id"])
            azure.assert_called_once()
        run_id = review["id"]
        with Store(self.db, read_only=True) as store:
            record = store.get(run_id)
        self.assertEqual(record["manifest"]["revise_on_rejection"], ["draft", "count", "check"])
        self.assertEqual(record["approved_pipeline"], self.plan)
        self.assertEqual(record["checkpoint"]["initial"], pipeline())
        self.assertEqual(metrics(record["checkpoint"]["initial_dev"])["task_calls"], 5)
        self.assertEqual(sum("revision" in p for p in model.task.payloads), 2)
        self.command("decide", run_id, "approve")
        self.assertEqual(self.command("export", "sample"), pipeline())
        input_path = self.path / "input.json"
        input_path.write_text(json.dumps(SOURCE))
        with patch("rsi.__main__.AzureModel", return_value=WriterAndSolver(WRONG_TENSE)):
            self.assertEqual(self.command("invoke", "sample", str(input_path))["output"], self.item)

    def test_step_declared_route_needs_no_manifest_flag(self):
        plan = pipeline()
        self.assertEqual(baseline_pipeline({"pipeline": plan}, None), plan)

    def test_validation_uses_the_effective_baseline_and_preserves_input(self):
        with self.assertRaisesRegex(ValueError, "downstream scalar code step"):
            baseline_pipeline({"revise_on_rejection": ["draft", "plan"]}, self.plan)
        self.assertNotIn("revise_on_rejection", self.plan["steps"][1])

    def test_reserve_covers_only_the_prefix_of_the_failed_attempt(self):
        plan = pipeline()
        plan["steps"][1]["revise_on_rejection"].reverse()
        plan["steps"].append(step("polish", "llm", ["item"], "Polish the question"))
        spec = {"metric": "semantic"}
        self.assertEqual(case_cost(spec, plan), 7)
        self.assertEqual(final_evaluation_cost({"final": [None, None]}, spec, plan, plan), 14)
