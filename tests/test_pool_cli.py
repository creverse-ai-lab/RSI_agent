import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rsi.__main__ import check_pool, export_frozen_pool, main, pool_spec


class PoolCliTest(unittest.IsolatedAsyncioTestCase):
    def test_export_old_run_preserves_human_criterion_and_omits_final(self):
        original = {"metric": "semantic", "guide": "Only edit the marker", "requirements": [
            {"id": "G1", "requirement": "Keep the referent.", "check": "Inspect the marked span."}], "preferences": []}
        record = {"id":"archived", "manifest":{"dev":[{"id":"a","input":"draft"}],
                                              "final":[{"id":"never-export","input":"never-export"}]},
                  "checkpoint":{"spec":original, "rounds":[], "initial_dev":{"a":{"output":"frozen"}},
                                "final":{"never-export":{"output":"never-export"}}}}
        data = export_frozen_pool(record)
        self.assertNotIn("never-export", json.dumps(data))
        self.assertNotIn("scoring_sheet", original)
        row, = data["spec"]["scoring_sheet"]
        self.assertEqual((row["question"], row["scoring_rule"]),
                         ("Inspect the marked span.", "Keep the referent."))

    def test_database_commands_report_missing_and_invalid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "typo.sqlite"
            for args in (["review", "id"], ["decide", "id", "hold"], ["export", "project"],
                         ["invoke", "project", "input.json"], ["pool-export", "id"]):
                with self.subTest(args=args), patch("sys.argv", ["rsi", "--db", str(missing), *args]), \
                     redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as exit_status:
                    main()
                self.assertEqual(exit_status.exception.code, 1)
                self.assertIn("database not found", errors.getvalue())
            self.assertEqual(list(root.iterdir()), [])
            invalid = root / "invalid.sqlite"
            invalid.write_text("not a SQLite database")
            with patch("sys.argv", ["rsi", "--db", str(invalid), "review", "id"]), \
                 redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                main()
            self.assertIn("RSI:", errors.getvalue())

    def test_exact_cli_has_no_azure_or_database_side_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "pool.json")
            db = Path(directory, "unused.sqlite")
            path.write_text(json.dumps({"spec":{"metric":"exact"},"pool":[{"id":"a","input":"q","expected":"a",
                            "outputs":{"x":"bad","y":"a"},"labels":{"x":"unacceptable","y":"acceptable"}}]}))
            out = io.StringIO()
            with patch("rsi.__main__.AzureModel", side_effect=AssertionError("must not call Azure")), \
                 patch("sys.argv", ["rsi","--db",str(db),"pool-check",str(path)]), redirect_stdout(out):
                main()
            report = json.loads(out.getvalue())
            self.assertEqual(report["requests"], 0)
            self.assertEqual(report["audit"]["paired"]["both_independently_scored"], 1)
            self.assertFalse(db.exists())

    async def test_validate_before_azure_and_use_known_example_sheet(self):
        example = json.loads((Path(__file__).resolve().parents[1] / "examples/frozen-pool.json").read_text())
        self.assertEqual(pool_spec(example["spec"]), example["spec"])
        example["pool"][0]["labels"]["not-present"] = "acceptable"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory,"invalid.json")
            path.write_text(json.dumps(example))
            args = Namespace(file=path, case_id=None, env_file=None, max_calls=6)
            with patch("rsi.__main__.AzureModel", side_effect=AssertionError("validate first")), \
                 self.assertRaisesRegex(ValueError, "labels"):
                await check_pool(args)
