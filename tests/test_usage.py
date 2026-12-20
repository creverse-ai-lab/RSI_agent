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
from rsi.usage import cost_bounds, list_cost, meter, price_rates, token_counts, usage_scope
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
        # A 503 may have been billed, so a retry after one leaves the cost unknown.
        err = HTTPError("https://api.invalid", 503, "retry", {"Retry-After": "0"}, io.BytesIO(b'{}'))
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

    async def test_the_measured_requests_keep_their_cost_when_others_were_not_measured(self):
        with Store(self.path) as store:
            run = store.begin("project", {}, self.cfg)
            for role, counts in [*[("R6", (1000, 0, 0, 100))] * 128, ("R6", None), ("R8", None), ("R8", (1000, 0, 0, 100))]:
                ticket = store.reserve_attempt(run["id"], role, 200)
                if counts:  # A timeout or a 5xx without usage records nothing.
                    store.record_usage(run["id"], ticket, *counts)
            store.save(run["id"], {"phase": "finalize", "rounds": []})
            report = store.usage_report(store.get(run["id"]))
        each = (1000 * 10 + 100 * 50) / 1e6
        total, r8 = report["total"], report["total"]["by_role"]["R8"]
        self.assertEqual((total["attempts"], total["attempts_without_usage"]), (131, 2))
        self.assertIsNone(total["estimated_cost_usd"])
        self.assertAlmostEqual(total["measured_cost_usd"], 129 * each)
        self.assertAlmostEqual(total["measured_cost_range_usd"]["max"], 129 * each)
        self.assertEqual((r8["attempts_without_usage"], r8["estimated_cost_usd"]), (1, None))
        self.assertAlmostEqual(r8["measured_cost_usd"], each)
        self.assertAlmostEqual(report["setup"]["measured_cost_usd"], 129 * each)

    async def test_a_model_without_a_tariff_stays_unpriced_in_the_measured_cost(self):
        answer = {"model": "other-model", "status": "completed", "output": [{"type": "message", "content": [
                      {"type": "output_text", "text": "{}"}]}], "usage": {"input_tokens": 1000, "output_tokens": 10}}
        tariffs = {"gpt-6-astra": {"rates": self.rates}}
        with patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://example.invalid", "AZURE_OPENAI_API_KEY": "test"}):
            model = AzureModel(model="other-model", max_calls=3, model_tariffs=tariffs)
        with patch("rsi.model._post", side_effect=[answer, RuntimeError("lost")]):
            await model("R6", {})
            with self.assertRaises(RuntimeError):
                await model("R6", {})
        self.assertEqual(model.stats["attempts_without_usage"], 1)
        self.assertIsNone(model.stats["estimated_cost_range_usd"])
        self.assertIsNone(model.stats["measured_cost_range_usd"])
        with patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://example.invalid", "AZURE_OPENAI_API_KEY": "test"}):
            model = AzureModel(model="gpt-6-astra", max_calls=3, model_tariffs=tariffs)
        with patch("rsi.model._post", side_effect=[{**answer, "model": "gpt-6-astra"}, RuntimeError("lost")]):
            await model("R6", {})
            with self.assertRaises(RuntimeError):
                await model("R6", {})
        self.assertIsNone(model.stats["estimated_cost_range_usd"])
        self.assertAlmostEqual(model.stats["measured_cost_range_usd"]["min"], (1000 * 10 + 10 * 50) / 1e6)
        self.assertEqual(meter()["attempts_without_usage"], 1)
        self.assertIsNone(cost_bounds([meter(1000, 0, 0, 10)], None, measured=True))

    async def test_rate_limited_attempts_count_as_measured_without_tokens(self):
        def limited():
            return HTTPError("https://api.invalid", 429, "busy", {"Retry-After": "0"}, io.BytesIO(b'{}'))
        answer = {"model": "gpt-6-astra", "status": "completed", "output": [{"type": "message", "content": [
                      {"type": "output_text", "text": "{}"}]}],
                  "usage": {"input_tokens": 1300, "output_tokens": 21, "output_tokens_details": {"reasoning_tokens": 5},
                            "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 110}}}
        tariffs = {"gpt-6-astra": {"rates": self.rates}}
        with Store(self.path) as store, patch.dict(os.environ, {
                "AZURE_OPENAI_ENDPOINT": "https://example.invalid", "AZURE_OPENAI_API_KEY": "test"}):
            run = store.begin("project", {}, self.cfg)
            model = AzureModel(model="gpt-6-astra", max_calls=5, model_tariffs=tariffs,
                               on_attempt=lambda role: store.reserve_attempt(run["id"], role, 5),
                               on_metered_usage=lambda ticket, *values: store.record_usage(run["id"], ticket, *values))
            with patch("rsi.model._post", side_effect=[limited(), answer]):
                result = await model("R6", {})
            # Only the successful request is billed: 100 read, 110 written, 1090 uncached and 21 output tokens.
            cost = (100 * 1 + 110 * 12.5 + 1090 * 10 + 21 * 50) / 1e6
            self.assertEqual(result.usage["calls"], 2)
            self.assertEqual(model.stats["attempts_without_usage"], 0)
            self.assertAlmostEqual(model.stats["estimated_cost_range_usd"]["min"], cost)
            self.assertAlmostEqual(model.stats["estimated_cost_range_usd"]["max"], cost)
            with patch("rsi.model._post", side_effect=[limited(), limited(), limited()]), self.assertRaisesRegex(RuntimeError, "429"):
                await model("R6", {})
            stats = model.stats
            self.assertEqual((stats["attempts"], stats["attempts_without_usage"], stats["input_tokens"]), (5, 0, 1300))
            total = store.usage_report(run)["total"]
            self.assertEqual((total["attempts"], total["attempts_without_usage"]), (5, 0))
            self.assertEqual(total["attempts_without_reasoning_breakdown"], 0)
            self.assertAlmostEqual(total["estimated_cost_usd"], cost)

    def test_the_criteria_review_and_regression_checks_belong_to_setup(self):
        for phase in ("specify", "axis_review", "baseline", "learn_checks"):
            self.assertEqual(usage_scope({"phase": phase, "rounds": []}), "setup")
        self.assertEqual(usage_scope({"phase": "swarm", "rounds": []}), "round:1")

    def test_one_price_has_one_text_and_common_spellings_keep_theirs(self):
        for spellings, text in ((("10", "10.0", "1e1", 10, 10.0), "10"), (("0.10", "0.1", 0.1, "1E-1"), "0.1"),
                                (("2.5", "2.50", 2.5), "2.5"), (("0", "0.000", "-0"), "0"), (("12", "0.2"), None)):
            for value in spellings:
                self.assertEqual(price_rates([value, 1, 1])["uncached_input"], text or str(value))
        from rsi.parameters import read_profiles
        sheet = {"model_tariffs": {"m": {"rates": {"uncached_input": 1.0, "cached_input": "1", "output": 1e0}}}}
        self.assertEqual(read_profiles([sheet], "m")[1]["m"]["rates"], price_rates(["1", "1", "1"]))

    def test_list_cost_prices_every_input_token_as_uncached(self):
        row = meter(1000, 600, 300, 10, threshold=None)
        self.assertAlmostEqual(list_cost([row], self.rates), (1000 * 10 + 10 * 50) / 1e6)
        self.assertIsNone(list_cost([row, meter()], self.rates))
        self.assertIsNone(list_cost([row], None))
        self.assertIsNone(list_cost([], self.rates))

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
            role = roles[request["instructions"]]
            text = request["input"]
            if role != "TASK":  # This model bills cache writes, so only the instructions are cached.
                self.assertEqual(request["prompt_cache_options"], {"mode": "explicit"})
                text = "".join(block["text"] for block in request["input"][0]["content"])
            payload = json.loads(text.split("\n", 1)[1])
            content = asyncio.run(fixture(role, payload))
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
