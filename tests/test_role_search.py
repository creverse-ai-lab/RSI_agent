import unittest

from rsi.model import BudgetExceeded
from rsi.role_search import minimum_trials, search_roles, trial_count, validate_role_search


class RoleSearchTest(unittest.IsolatedAsyncioTestCase):
    def config(self):
        return validate_role_search({
            "strategy": "exhaustive", "models": ["primary", "alternate"], "reasoning_efforts": ["low", "medium"], "roles": ["R6"],
            "role_cases": {"R6": [
                {"id": f"row-{n}", "payload": {"n": n}, "checks": [{"path": ["answer"], "equals": n}]}
                for n in (0, 1, 2)
            ]},
        })

    def test_configuration(self):
        expected = validate_role_search(["primary", "alternate"])
        self.assertEqual(expected["roles"], ["R3", "R7", "R8"])
        self.assertEqual(expected["reasoning_efforts"], ["low", "medium", "high"])
        self.assertGreater(trial_count(expected), 0)
        for raw in (
            [], ["one", "one"], {"models": ["one"], "roles": ["TASK"]},
            {"models": ["one"], "roles": ["R6"]}, {"models": ["one"], "max_output_tokens": False},
            {"models": ["one"], "reasoning_efforts": ["unknown"]},
            {"models": ["one"], "roles": ["R5"], "role_cases": {"R5": [
                {"payload": {}, "checks": [{"path": [-1], "equals": 0}]}
            ]}},
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate_role_search(raw)

    async def test_quality_first_and_tie_breaker_requires_priced_candidates(self):
        calls = []
        prices = {"primary": 0.50, "alternate": 0.09}
        config = self.config()
        async def dispatch(role, profile, payload):
            self.assertEqual(set(payload), {"n"})
            calls.append((role, profile["model"], profile["reasoning_effort"], payload["n"]))
            correct = profile["reasoning_effort"] == "medium" or payload["n"] == 0
            return {"answer": payload["n"] if correct else None}, prices[profile["model"]]

        incumbent = {"R6": {"model": "primary", "reasoning_effort": "medium", "max_output_tokens": 1500}}
        report = await search_roles(config, incumbent, dispatch, {}, lambda _: None)
        self.assertEqual((report["role_parameters"]["R6"]["model"], report["selection"]["R6"]["basis"]),
                         ("alternate", "measured_cost"))
        self.assertEqual(len(report["selection"]["R6"]["quality_ties"]), 2)
        self.assertEqual(len(calls), trial_count(config))
        self.assertEqual(len(set(calls)), len(calls))
        prices["alternate"] = None
        result = await search_roles(config, incumbent, dispatch, {}, lambda _: None)
        self.assertEqual(result["role_parameters"], incumbent)
        self.assertEqual(result["selection"]["R6"]["basis"], "incumbent")

    async def test_missing_deployment_across_roles_and_resumed_search(self):
        calls = []
        config = self.config()
        config["roles"].append("PLAN_REVIEW")
        config["role_cases"]["PLAN_REVIEW"] = config["role_cases"]["R6"]

        async def dispatch(role, profile, payload):
            calls.append((role, profile["model"]))
            if profile["model"] == "primary":
                raise RuntimeError("Azure HTTP 404 code=DeploymentNotFound")
            if len(calls) == 4:
                raise BudgetExceeded("exhausted")
            return {"answer": payload["n"]}, None

        journal = {}
        snapshots = []
        with self.assertRaises(BudgetExceeded):
            await search_roles(config, {}, dispatch, journal, snapshots.append)
        self.assertEqual(journal, snapshots[-1])
        self.assertLess(len(journal), trial_count(config))
        resumed = await search_roles(config, {}, dispatch, journal, snapshots.append)
        self.assertEqual(len(journal), trial_count(config))
        self.assertEqual(len([name for _, name in calls if name == "primary"]), 1)
        self.assertEqual(resumed["selection"]["R6"]["basis"], "declared_order")
        self.assertEqual(resumed["role_parameters"]["PLAN_REVIEW"]["model"], "alternate")
        statuses = [r["status"] for r in journal.values()]
        self.assertEqual(statuses.count("skipped_unavailable"), 11)
        self.assertEqual(statuses.count("deployment_unavailable"), 1)
        historical_calls = len(calls)
        self.assertEqual(await search_roles(config, {}, dispatch, journal, snapshots.append), resumed)
        self.assertEqual(len(calls), historical_calls)

    async def test_failed_or_all_wrong_candidates_do_not_win(self):
        config = self.config()
        async def dispatch(_role, profile, payload):
            if profile["model"] == "alternate" and payload["n"] == 2:
                raise RuntimeError("Azure HTTP 503")
            return {"answer": None if profile["model"] == "primary" else payload["n"]}, None
        report = await search_roles(config, {}, dispatch, {}, lambda _: None)
        self.assertEqual(report["role_parameters"], {})
        self.assertEqual(report["selection"]["R6"]["basis"], "no_qualified_profile")
        self.assertEqual([row["correct"] for row in report["trials"]["R6"]], [0, 0, 2, 2])
        self.assertEqual([row["complete"] for row in report["trials"]["R6"]], [True, True, False, False])
        self.assertEqual([row["graded"] for row in report["trials"]["R6"]], [3, 3, 2, 2])
        self.assertEqual([row["accuracy"] for row in report["trials"]["R6"]], [0, 0, None, None])

    async def test_progressive_stops_each_role_only_after_repeated_perfect_tier(self):
        config = self.config()
        config.update(strategy="progressive", repeats=2, reasoning_efforts=["high", "low", "medium"],
                      roles=["R6", "R5"], role_cases={r: config["role_cases"]["R6"] for r in ("R6", "R5")})
        counts = {}
        calls = []
        async def dispatch(role, p, payload):
            effort = p["reasoning_effort"]
            n = payload["n"]
            key = (role, effort, p["model"], n)
            counts[key] = counts.get(key, 0) + 1
            calls.append(key)
            # First pass is entirely correct. Both low models fail on the second R5 pass.
            if role == "R5" and effort == "low" and counts[key] == 2 and n == 0:
                if p["model"] == "primary":
                    raise RuntimeError("temporary service failure")
                return {"answer": -1}, .1
            return {"answer": n}, .01 if p["model"] == "alternate" else .02

        progress = {}
        report = await search_roles(config, {}, dispatch, progress, lambda _: None)
        self.assertEqual(len(calls), 36)
        self.assertEqual([r["parameters"]["reasoning_effort"] for r in report["trials"]["R6"]], ["low"] * 2)
        self.assertEqual(report["role_parameters"]["R5"]["reasoning_effort"], "medium")
        self.assertEqual(report["role_parameters"]["R6"]["model"], "alternate")
        self.assertEqual(report["selection"]["R6"]["stop_reason"], "confirmed_max_accuracy")
        self.assertEqual(len(report["selection"]["R6"]["skipped_profiles"]), 4)
        self.assertEqual(report["trials"]["R5"][0]["graded"], 5)
        self.assertFalse(any(call[1] == "high" for call in calls))
        self.assertEqual(await search_roles(config, {}, dispatch, progress, lambda _: None, max_new_trials=0), report)
        self.assertEqual(len(calls), 36)

    async def test_progressive_budget_stops_before_partial_tier(self):
        config = self.config()
        config.update(strategy="progressive", repeats=3)
        self.assertEqual(minimum_trials(config), 18)
        calls = []
        async def dispatch(role, p, payload):
            calls.append(p["reasoning_effort"])
            return {"answer": payload["n"] if payload["n"] else -1}, 0.02
        report = await search_roles(config, {}, dispatch, {}, lambda _: None, max_new_trials=35)
        self.assertEqual(calls, ["low"] * 18)
        self.assertEqual(report["selection"]["R6"]["stop_reason"], "insufficient_tier_budget")
        self.assertEqual(report["trials"]["R6"][0]["accuracy"], 2/3)
