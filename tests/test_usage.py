import asyncio
import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from rsi.__main__ import run as run_project
from rsi.model import AzureModel, PROMPT_DIR, ROLES
from rsi.store import Store
from rsi.usage import price_rates, token_counts
from .test_workflow import RoleFixture


class UsageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "usage.db"
        self.rates = price_rates(("10", "1", "50"), "12.5")
        self.cfg = {"model": "gpt-6-astra", "usd_per_million_tokens": self.rates}

    def test_rounds_resume_and_contract_rates(self):
        with Store(self.path) as store:
            run_id = store.begin("project", {}, self.cfg)["id"]
            ticket = store.reserve_attempt(run_id, "R1", 8)
            store.record_usage(run_id, ticket, 100, 0, 0, 4)
            store.save(run_id, {"phase": "swarm", "rounds": []})
            pending = store.reserve_attempt(run_id, "R6", 8)
        with Store(self.path) as store:
            record = store.begin("project", {}, self.cfg)
            self.assertEqual(record["id"], run_id)
            store.record_usage(run_id, pending, 1100, 100, 500, 100)
            store.record_usage(run_id, pending, 1100, 100, 500, 100)
            store.save(run_id, {"phase": "held_diagnostics", "rounds": [{"round": 1}]})
            ticket = store.reserve_attempt(run_id, "PLAN_REVIEW", 8)
            store.record_usage(run_id, ticket, 100, 0, 0, 4)
            store.save(run_id, {"phase": "finalize", "rounds": [{"round": 1}, {"round": 2}]})
            store.reserve_attempt(run_id, "R9", 8)
            report = store.usage_report(store.get(run_id))
        self.assertAlmostEqual(report["setup"]["estimated_cost_usd"], .0012)
        self.assertAlmostEqual(report["rounds"][0]["usage"]["estimated_cost_usd"], .01635)
        self.assertEqual(report["rounds"][1]["usage"]["by_role"]["PLAN_REVIEW"]["attempts"], 1)
        self.assertEqual(report["final"]["attempts_without_usage"], 1)
        self.assertEqual(report["total"]["attempts"], 4)
        self.assertIsNone(report["total"]["estimated_cost_range_usd"])

    async def test_retry_and_rejected_json_billing(self):
        err = HTTPError("https://api.invalid", 429, "retry", {"Retry-After": "0"}, io.BytesIO(b'{}'))
        answer = {"model": "gpt-6-astra", "status": "completed", "output": [],
                  "usage": {"input_tokens": 1300, "output_tokens": 21,
                            "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 110}}}
        with Store(self.path) as store, patch.dict(os.environ, {
                "AZURE_OPENAI_ENDPOINT": "https://example.invalid", "AZURE_OPENAI_API_KEY": "test"}):
            run = store.begin("project", {}, self.cfg)
            model = AzureModel(model="gpt-6-astra", max_calls=2,
                               on_attempt=lambda role: store.reserve_attempt(run["id"], role, 2),
                               on_usage=lambda ticket, *values: store.record_usage(run["id"], ticket, *values))
            with patch("rsi.model._post", side_effect=[err, answer]), self.assertRaises(ValueError):
                await model("R6", {})
            self.assertEqual(model.stats["attempts_without_usage"], 1)
            total = store.usage_report(run)["total"]
            self.assertEqual(total["attempts"], 2)
            self.assertEqual(total["cached_input_tokens"], 100)
            self.assertEqual(total["cache_write_tokens"], 110)
            self.assertEqual(total["output_tokens"], 21)
            self.assertIsNone(total["estimated_cost_usd"])

    def test_partial_cache_breakdown_ranges_and_no_rate(self):
        with Store(self.path) as store:
            run = store.begin("project", {}, self.cfg)
            for counts in [(2000, 100, None, 100), (1500, 100, 300, 10)]:
                ticket = store.reserve_attempt(run["id"], "R6", 10)
                store.record_usage(run["id"], ticket, *counts)
            total = store.usage_report(run)["total"]
            self.assertIsNone(total["estimated_cost_usd"])
            # Only the 1900 unclassified input tokens in the first request could have been writes.
            self.assertAlmostEqual(total["estimated_cost_range_usd"]["max"] -
                                   total["estimated_cost_range_usd"]["min"], .00475)
            other = store.begin("different", {}, {})
            self.assertIsNone(store.usage_report(other)["total"]["estimated_cost_usd"])
        self.assertEqual(token_counts({"input_tokens": 800, "output_tokens": 2}, cache_minimum=1024), (800, 0, 0, 2))
        self.assertEqual(token_counts({"input_tokens": 2000, "output_tokens": 2}), (2000, None, None, 2))

    async def test_run_command_rounds_reconcile_with_all_requests(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.pop("pipeline")
        manifest["metric"] = "semantic"
        manifest_path = self.path.parent / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        fixture = RoleFixture()
        roles = {(PROMPT_DIR / f"{role}.md").read_text(): role for role in ROLES}

        def reply(endpoint, key, request, timeout):
            self.assertEqual(request["model"], "gpt-6-astra")
            payload = json.loads(request["input"].split("\n", 1)[1])
            content = asyncio.run(fixture(roles[request["instructions"]], payload))
            return {"model": "gpt-6-astra", "status": "completed",
                    "usage": {"input_tokens": 300, "output_tokens": 20},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(content)}]}]}

        args = Namespace(manifest=manifest_path, model="gpt-6-astra", usd_per_million=("10", "1", "50"),
                         cache_write_usd_per_million="12.5", rounds=2, max_calls=200, concurrency=1, env_file=None)
        with Store(self.path) as store, patch.dict(os.environ, {
                "AZURE_OPENAI_ENDPOINT": "https://example.invalid", "AZURE_OPENAI_API_KEY": "test"}), \
                patch("rsi.model._post", side_effect=reply):
            output = await run_project(args, store)
            usage = output["usage"]
            self.assertEqual(output["requests"], usage["total"]["attempts"])
            self.assertEqual(len(usage["rounds"]), 2)
            buckets = [usage["setup"], usage["final"], *(r["usage"] for r in usage["rounds"])]
            self.assertTrue(all(b["attempts"] > 0 for b in buckets))
            self.assertEqual(sum(b["attempts"] for b in buckets), output["requests"])
            self.assertAlmostEqual(usage["total"]["estimated_cost_usd"], output["requests"] * .004)
            self.assertIn("PLAN_REVIEW", usage["rounds"][0]["usage"]["by_role"])
            self.assertEqual((await run_project(args, store))["usage"], usage)

    def test_each_request_uses_its_own_context_tier(self):
        self.cfg["long_context_above_input_tokens"] = 1000
        self.rates["long_context"] = price_rates(("20", "2", "75"), "25")
        with Store(self.path) as store:
            run = store.begin("project", {}, self.cfg)
            for inputs in (1000, 1001):
                ticket = store.reserve_attempt(run["id"], "R6", 5)
                store.record_usage(run["id"], ticket, inputs, 0, 0, 1)
            self.assertAlmostEqual(store.usage_report(run)["total"]["estimated_cost_usd"], .030145)
            del run["config"]["usd_per_million_tokens"]["long_context"]
            self.assertIsNone(store.usage_report(run)["total"]["estimated_cost_usd"])

    def test_pre_metering_attempts_keep_their_unknown_cost(self):
        with Store(self.path) as store:
            run = store.begin("old", {}, self.cfg)
            store.db.execute("INSERT INTO attempts VALUES (?, 'R6', 5)", (run["id"],))
            store.save(run["id"], {"phase": "review", "rounds": [{"round": 1}]})
            store.db.execute("DROP TABLE request_usage")
        before = self.path.read_bytes()
        with Store(self.path, read_only=True) as store:
            report = store.usage_report(store.get(run["id"]))
            self.assertEqual(self.path.read_bytes(), before)
            self.assertEqual(report["unattributed"]["attempts_without_usage"], 5)
            self.assertIsNone(report["rounds"][0]["usage"])
            self.assertIsNone(report["total"]["estimated_cost_usd"])
