import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from rsi.model import AzureModel
from rsi.pipeline import execute, validate_pipeline
from rsi.store import Store
from rsi.usage import price_rates


class StepRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://test.invalid",
                                          "AZURE_OPENAI_API_KEY": "unused"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.alt = {"model": "alt", "max_output_tokens": 1200, "reasoning_effort": "medium"}
        self.first = {"id": "first", "sources": ["input"], "op": "llm", "arg": "Copy the input"}
        self.second = {**self.first, "id": "second", "sources": ["first"], "parameters": self.alt}
        self.plan = {"steps": [self.first, self.second]}
        self.tariffs = {"base": {"rates": price_rates([10, 10, 10])},
                        "alt": {"rates": price_rates([1, 1, 1])}}

    def response(self, endpoint, key, request, timeout):
        return {"model": request["model"], "status": "completed",
                "usage": {"input_tokens": 100, "output_tokens": 1,
                          "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}},
                "output": [{"type": "message", "content": [{"type": "output_text",
                                                             "text": '{"output":"ok"}'}]}]}

    async def test_mixed_profiles_record_and_price_each_step_and_freeze_approval(self):
        with tempfile.TemporaryDirectory() as tmp, Store(Path(tmp) / "run.sqlite") as store:
            rec = store.begin("p", {"joint_search": {"profiles": [self.alt], "max_candidates": 1}},
                              {"model": "base", "model_tariffs": self.tariffs})
            rid = rec["id"]
            client = AzureModel(model="base", max_calls=2, model_tariffs=self.tariffs,
                                on_profile_attempt=lambda role, cfg: store.reserve_attempt(rid, role, 2, cfg),
                                on_metered_usage=lambda ticket, *counts: store.record_usage(rid, ticket, *counts))
            with patch("rsi.model._post", side_effect=self.response) as post:
                output = await execute(client, self.plan, "ok")
            self.assertEqual([r.args[2]["model"] for r in post.call_args_list], ["base", "alt"])
            self.assertEqual(post.call_args.args[2]["max_output_tokens"], 1200)
            self.assertEqual(post.call_args.args[2]["reasoning"]["effort"], "medium")
            self.assertNotIn("max_output_tokens", post.call_args.args[2]["input"])
            total = store.usage_report(rec)["total"]
            self.assertEqual(total["estimated_cost_range_usd"], output["usage"]["estimated_cost_range_usd"])
            self.assertAlmostEqual(total["estimated_cost_usd"], 1111 / 1e6)
            prices = {p["parameters"]["model"]: p for p in total["by_role"]["TASK"]["by_parameters"]}
            self.assertEqual(prices["alt"]["parameters"], self.alt)
            self.assertEqual(prices["alt"]["estimated_cost_usd"], 101 / 1e6)
            store.pending(rid, {"pipeline": self.plan})
            store.decide(rid, "approve")
            approved = store.approved("p")
            self.assertEqual(approved["steps"][0]["parameters"], client.default_parameters)
            self.assertEqual(approved["steps"][1]["parameters"], self.alt)
            self.assertNotIn("parameters", self.first)
            reused = store.begin("p", {"joint_search": {"profiles": [self.alt], "max_candidates": 1}},
                                 {"model": "changed"})
            self.assertEqual(reused["approved_pipeline"], approved)

    def test_read_only_legacy_and_writable_profile_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.sqlite"
            with Store(path) as store:
                cfg = {"model": "base", "model_tariffs": self.tariffs}
                rid = store.begin("p", {}, cfg)["id"]
                ticket = store.reserve_attempt(rid, "TASK", 2)
                store.record_usage(rid, ticket, 100, 0, 0, 1)
                store.db.execute("ALTER TABLE request_usage DROP COLUMN parameters")
            previous_bytes = path.read_bytes()
            with Store(path, read_only=True) as store:
                self.assertEqual(store.usage_report(store.get(rid))["total"]["estimated_cost_usd"], .00101)
            self.assertEqual(path.read_bytes(), previous_bytes)
            with Store(path) as store:
                self.assertEqual(store.begin("p", {}, cfg)["id"], rid)
                ticket = store.reserve_attempt(rid, "TASK", 2, self.alt)
                store.record_usage(rid, ticket, 100, 0, 0, 1)
                totals = store.usage_report(store.get(rid))["total"]
                self.assertAlmostEqual(totals["estimated_cost_usd"], .001111)
                self.assertEqual(len(totals["by_role"]["TASK"]["by_parameters"]), 2)

    async def test_cost_range_includes_all_retry_attempts_or_remains_unknown(self):
        for has_usage in [True, False]:
            with self.subTest(has_usage=has_usage):
                client = AzureModel(model="alt", max_calls=2, model_tariffs=self.tariffs)
                body = {"usage": self.response("", "", {"model": "alt"}, 1)["usage"]} if has_usage else {}
                retry = HTTPError("https://test.invalid", 429, "busy", {"Retry-After": "0"},
                                  io.BytesIO(json.dumps(body).encode()))
                with patch("rsi.model._post", side_effect=[retry, self.response("", "", {"model":"alt"}, 1)]):
                    result = await client.task_with_parameters({}, self.alt)
                self.assertEqual(result.usage["calls"], 2)
                bounds = result.usage["estimated_cost_range_usd"]
                if has_usage:
                    self.assertEqual(bounds, {"min": 202/1e6, "max": 202/1e6})
                    self.assertEqual(result.usage["input_tokens"], 200)
                else:
                    self.assertIsNone(bounds)

    async def test_frozen_prefix_rejects_changed_parameters_and_incomplete_profiles(self):
        for invalid in [{**self.first, "parameters": {"model": "alt"}},
                        {**self.first, "op": "select", "parameters": self.alt}]:
            with self.assertRaises(ValueError):
                validate_pipeline({"steps": [invalid]})
        client = AzureModel(model="base", max_calls=1)
        explicit = {**self.first, "parameters": self.alt}
        with patch("rsi.model._post", side_effect=self.response):
            saved = (await execute(client, {"steps": [explicit]}, "ok"))["trace"]
        changed = {**explicit, "parameters": {**self.alt, "reasoning_effort": "low"}}
        with self.assertRaisesRegex(ValueError, "Frozen trace"):
            await execute(client, {"steps": [changed, self.second]}, "ok", reuse_prefix=saved)
        tail = {"id":"trim","op":"strip","arg":"","sources":["first"]}
        reused = await execute(client, {"steps":[explicit, tail]}, "ok", reuse_prefix=saved)
        self.assertEqual(reused["usage"]["estimated_cost_range_usd"], {"min": 0, "max": 0})
