import tempfile
import unittest
from pathlib import Path

from rsi.store import Store
from rsi.usage import price_rates, reasoning_count


class RolePricingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "runs.db"
        self.r6 = {"model": "alternate", "reasoning_effort": "medium", "max_output_tokens": 1000}
        self.cfg = {
            "model": "base",
            "usd_per_million_tokens": price_rates([100, 100, 100]),
            "role_parameters": {"R6": self.r6},
            "model_tariffs": {
                "base": {"rates": price_rates([10, 10, 10]), "long_context_above_input_tokens": 500},
                "alternate": {
                    "rates": {**price_rates([1, 1, 1]), "long_context": price_rates([4, 4, 4])},
                    "long_context_above_input_tokens": 100,
                },
            },
        }

    def test_mixed_tariffs_include_role_specific_long_context_and_survive_reopening(self):
        with Store(self.path) as store:
            run_id = store.begin("project", {}, self.cfg)["id"]
            ticket = store.reserve_attempt(run_id, "R1", 8)
            store.record_usage(run_id, ticket, 101, 0, 0, 0)
            store.save(run_id, {"phase": "swarm", "rounds": []})
            for count in [100, 101, 101]:
                ticket = store.reserve_attempt(run_id, "R6", 8)
                store.record_usage(run_id, ticket, count, 0, 0, 1)
            store.pending(run_id, {"phase": "review", "pipeline": {"steps": []}, "rounds": [{"round": 1}]})
            store.decide(run_id, "approve")
        with Store(self.path, read_only=True) as store:
            report = store.usage_report(store.get(run_id))
            self.assertEqual(store.approved_version("project")["role_parameters"], {"R6": self.r6})
        self.assertAlmostEqual(report["setup"]["estimated_cost_usd"], 1010 / 1e6)
        round_usage = report["rounds"][0]["usage"]
        self.assertAlmostEqual(round_usage["estimated_cost_usd"], (101 + 2 * 408) / 1e6)
        self.assertEqual(round_usage["by_role"]["R6"]["parameters"], self.r6)
        self.assertAlmostEqual(report["total"]["estimated_cost_usd"], 1927 / 1e6)

    def test_unknown_model_tariff_only_invalidates_scopes_that_called_it(self):
        del self.cfg["model_tariffs"]["alternate"]
        with Store(self.path) as store:
            run = store.begin("project", {}, self.cfg)
            for role in ["R6", "R9"]:
                ticket = store.reserve_attempt(run["id"], role, 8)
                store.record_usage(run["id"], ticket, 100, 0, 0, 0)
            costs = store.usage_report(run)["total"]
        self.assertIsNone(costs["estimated_cost_range_usd"])
        self.assertIsNone(costs["by_role"]["R6"]["estimated_cost_usd"])
        self.assertEqual(costs["by_role"]["R9"]["estimated_cost_usd"], .001)

    def test_only_used_model_needs_pricing(self):
        del self.cfg["model_tariffs"]["base"], self.cfg["usd_per_million_tokens"]
        with Store(self.path) as store:
            run = store.begin("project", {}, self.cfg)
            ticket = store.reserve_attempt(run["id"], "R6", 8)
            store.record_usage(run["id"], ticket, 100, 0, 0, 1)
            self.assertEqual(store.usage_report(run)["total"]["estimated_cost_usd"], .000101)

    def test_optional_reasoning_telemetry_migration_and_read_only_legacy(self):
        with Store(self.path) as store:
            run_id = store.begin("project", {}, self.cfg)["id"]
            ticket = store.reserve_attempt(run_id, "R6", 8)
            store.record_usage(run_id, ticket, 20, 0, 0, 15)
            store.db.execute("ALTER TABLE request_usage DROP COLUMN reasoning_tokens")
        db_bytes = self.path.read_bytes()
        with Store(self.path, read_only=True) as store:
            total = store.usage_report(store.get(run_id))["total"]
            self.assertEqual(total["reasoning_tokens"], 0)
            self.assertEqual(total["attempts_without_reasoning_breakdown"], 1)
        self.assertEqual(self.path.read_bytes(), db_bytes)
        with Store(self.path) as store:
            run = store.begin("project", {}, self.cfg)
            self.assertEqual(run["id"], run_id)
            for reasoning in (8, 0):
                ticket = store.reserve_attempt(run_id, "R6", 8)
                store.record_usage(run_id, ticket, 20, 0, 0, 15, reasoning)
            usage = store.usage_report(run)["total"]["by_role"]["R6"]
        self.assertEqual(usage["output_tokens"], 45)
        self.assertEqual(usage["reasoning_tokens"], 8)
        self.assertEqual(usage["attempts_without_reasoning_breakdown"], 1)
        self.assertEqual(usage["estimated_cost_usd"], 105 / 1e6)

    def test_reasoning_detail_requires_valid_subset_of_output_tokens(self):
        for value, expected in ((0, 0), (4, 4), (5, None), (True, None), (-1, None)):
            with self.subTest(value=value):
                self.assertEqual(reasoning_count({"output_tokens": 4,
                                                  "output_tokens_details": {"reasoning_tokens": value}}), expected)
        self.assertIsNone(reasoning_count({"output_tokens": 0}))
