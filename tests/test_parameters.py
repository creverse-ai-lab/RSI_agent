import asyncio
import json
import os
import unittest
from unittest.mock import patch

from rsi.parameters import calibrate, read_profiles
from rsi.search_policy import effort_tiers

from rsi.model import AzureModel


class ParameterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        patcher = patch.dict(
            os.environ,
            {
                "AZURE_OPENAI_ENDPOINT": "https://test.invalid",
                "AZURE_OPENAI_API_KEY": "test",
            },
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tariff = {"rates": {"uncached_input": 1, "cached_input": 1, "output": 10}}
        self.cases = [
            {
                "payload": {"question": "identify"},
                "checks": [{"path": ["answer", 0], "equals": True}],
            }
        ]
        self.config = {
            "strategy": "exhaustive",
            "role": "R6",
            "cases": self.cases,
            "model_tariffs": {"ordinary": self.tariff, "compact": self.tariff},
            "candidates": [
                {"model": "ordinary", "reasoning_effort": "medium"},
                {
                    "model": "compact",
                    "reasoning_effort": "low",
                    "max_output_tokens": 900,
                },
            ],
        }

    def response(self, request, answer=True, outputs=100):
        return {
            "model": request["model"],
            "status": "completed",
            "usage": {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": outputs,
            },
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({"answer": [answer]}),
                        }
                    ],
                }
            ],
        }

    def test_effort_tiers_keep_declared_peers_in_order(self):
        levels = ["xhigh", "minimal", "low", "none", "medium", "low", "high"]
        profiles = [{"model": str(i), "reasoning_effort": e} for i, e in enumerate(levels)]
        tiers = effort_tiers(profiles, "progressive")
        self.assertEqual([[p["model"] for p in tier] for tier in tiers],
                         [["3"], ["1"], ["2", "5"], ["4"], ["6"], ["0"]])
        self.assertEqual(effort_tiers(profiles, "exhaustive"), [profiles])

    async def test_quality_and_price_filter_and_reuse_selected_settings(self):
        observed = []

        def post(_, __, request, ___):
            observed.append(request)
            self.assertNotIn("checks", json.loads(request["input"].split("\n", 1)[1]))
            return self.response(
                request, outputs=10 if request["model"] == "compact" else 100
            )

        with patch("rsi.model._post", side_effect=post):
            report = await calibrate(self.config, env_file=None, max_calls=2)
            selected, _ = read_profiles([report], "ordinary")
            self.assertEqual(selected["R6"]["model"], "compact")
            client = AzureModel(model="ordinary", role_parameters=selected, max_calls=2)
            await asyncio.gather(client("R6", {}), client("R8", {}))
        settings = {
            r["model"]: (r["reasoning"]["effort"], r["max_output_tokens"])
            for r in observed[2:]
        }
        self.assertEqual(settings, {"compact": ("low", 900), "ordinary": ("low", 6000)})
        self.assertEqual(report["trials"][1]["mean_usd_upper"], 0.00011)

    async def test_quality_floor_and_budget_cannot_silently_fallback(self):
        def post(_, __, request, ___):
            cheap = request["model"] == "compact"
            return self.response(
                request, answer=1 if cheap else True, outputs=1 if cheap else 100
            )

        with patch("rsi.model._post", side_effect=post):
            report = await calibrate(self.config, env_file=None, max_calls=2)
            self.assertEqual(report["role_parameters"]["R6"]["model"], "ordinary")
            report = await calibrate(
                {**self.config, "max_mean_usd": 0.0001}, env_file=None, max_calls=2
            )
        self.assertEqual(report["role_parameters"], {})
        with self.assertRaises(ValueError):
            read_profiles([report], "ordinary")

    async def test_missing_usage_and_malformed_answers_are_ineligible(self):
        def post(_, __, request, ___):
            res = self.response(request)
            if request["model"] == "ordinary":
                del res["usage"]
            else:
                res["output"] = []
            return res

        with patch("rsi.model._post", side_effect=post):
            result = await calibrate(self.config, env_file=None, max_calls=2)
        self.assertIsNone(result["trials"][0]["mean_usd_upper"])
        self.assertEqual(result["trials"][1]["correct"], 0)
        self.assertEqual(result["role_parameters"], {})

    async def test_a_rate_limited_sample_is_no_cheap_measurement(self):
        from io import BytesIO
        from urllib.error import HTTPError
        cfg = {**self.config, "min_accuracy": 0.5, "cases": [*self.cases, {**self.cases[0], "payload": {"question": "again"}}],
               "candidates": [{"model": "ordinary", "reasoning_effort": "low"}, {"model": "compact", "reasoning_effort": "low"}]}
        limited = []

        def post(_, __, request, ___):
            if request["model"] == "compact" and not limited:
                limited.append(request)
                raise HTTPError("https://test.invalid", 429, "x", {"Retry-After": "0"}, BytesIO(b"{}"))
            return self.response(request)

        with patch("rsi.model._post", side_effect=post):
            report = await calibrate(cfg, env_file=None, max_calls=4)
        ordinary, compact = report["trials"]
        self.assertEqual((compact["correct"], compact["mean_usd_upper"]), (1, ordinary["mean_usd_upper"]))
        self.assertIn("429", compact["outcomes"][0]["error"])
        self.assertEqual(report["role_parameters"]["R6"]["model"], "ordinary")

    async def test_validate_entire_experiment_before_dispatch(self):
        with patch("rsi.model._post") as post:
            for spec, limit in [
                (self.config, 1),
                ({**self.config, "candidates": [{"model": "missing"}]}, 2),
                (
                    {
                        **self.config,
                        "cases": [*self.cases, {"payload": {}, "checks": []}],
                    },
                    4,
                ),
            ]:
                with self.assertRaises(ValueError):
                    await calibrate(spec, env_file=None, max_calls=limit)
            post.assert_not_called()
        with self.assertRaises(ValueError):
            read_profiles(
                [{"role_parameters": {"R6": {"max_output_tokens": False}}}], "ordinary"
            )

    async def test_progressive_requires_repeated_perfect_quality_and_prices_peers(self):
        cfg = dict(self.config)
        del cfg["strategy"]
        cfg["cases"] = [*self.cases, {**self.cases[0], "payload": {"question": "repeat"}}]
        cfg["candidates"] = [
            {"model": model, "reasoning_effort": effort}
            for effort in ("high", "low") for model in ("ordinary", "compact")
        ]
        calls = []

        def post(_, __, request, ___):
            effort = request["reasoning"]["effort"]
            calls.append((request["model"], effort))
            return self.response(request, outputs=10 if request["model"] == "compact" else 90)

        with patch("rsi.model._post", side_effect=post):
            report = await calibrate(cfg, env_file=None, max_calls=8)
        self.assertCountEqual(calls, [("compact", "low"), ("ordinary", "low")] * 4)
        self.assertEqual(report["repeats"], 2)
        self.assertEqual(report["stop_reason"], "perfect_accuracy")
        self.assertEqual(report["role_parameters"]["R6"]["model"], "compact")
        self.assertEqual([p["reasoning_effort"] for p in report["untested"]], ["high", "high"])
        for trial in report["trials"]:
            self.assertEqual([(o["repeat"], o["case_index"]) for o in trial["outcomes"]],
                             [(1, 0), (1, 1), (2, 0), (2, 1)])

    async def test_one_error_escalates_and_insufficient_budget_skips_whole_tier(self):
        cfg = {**self.config, "strategy": "progressive", "min_accuracy": 0.5}
        calls = []

        def post(_, __, request, ___):
            calls.append(request["reasoning"]["effort"])
            if calls == ["low", "low"]:
                return {**self.response(request), "output": []}
            return self.response(request, outputs=10 if calls[-1] == "low" else 90)

        with patch("rsi.model._post", side_effect=post):
            report = await calibrate(cfg, env_file=None, max_calls=4)
            self.assertEqual(calls, ["low", "low", "medium", "medium"])
            self.assertEqual(report["role_parameters"]["R6"]["reasoning_effort"], "medium")
            self.assertEqual(report["stop_reason"], "perfect_accuracy")
            calls.clear()
            report = await calibrate(cfg, env_file=None, max_calls=3)
            self.assertEqual(calls, ["low", "low"])
            self.assertEqual(report["stop_reason"], "insufficient_budget")
            self.assertEqual([p["reasoning_effort"] for p in report["untested"]], ["medium"])

    async def test_perfect_over_cost_ceiling_escalates_and_invalid_policy_costs_nothing(self):
        cfg = {**self.config, "strategy": "progressive", "max_mean_usd": 0.001}
        def post(_, __, request, ___):
            return self.response(request, outputs=300 if request["model"] == "compact" else 1)
        with patch("rsi.model._post", side_effect=post) as send:
            for overrides in ({"repeats": 1}, {"repeats": True}, {"strategy": "unknown"}):
                with self.assertRaises(ValueError):
                    await calibrate({**cfg, **overrides}, env_file=None, max_calls=4)
            send.assert_not_called()
            report = await calibrate(cfg, env_file=None, max_calls=4)
        self.assertEqual(report["role_parameters"]["R6"]["model"], "ordinary")
        self.assertEqual([t["eligible"] for t in report["trials"]], [False, True])
