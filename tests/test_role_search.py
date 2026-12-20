import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import ClassVar
from unittest import mock

from rsi.__main__ import main
from rsi.model import BudgetExceeded
from rsi.role_search import (_cases, _profiles, check_held_out_role_cases, minimum_trials, role_case_identities,
                             search_roles, validate_role_search)
from tests.test_v2 import BENCH, USER


def trial_count(config):
    """Upper bound on logical trials; a missing deployment can short-circuit dispatch."""
    return config["repeats"] * len(_profiles(config)) * sum(len(_cases(config, role)) for role in config["roles"])


def priced(value):
    """The prices of one probe, as AzureModel.measure_role_profile reports them."""
    return {"cost_usd_upper": value, "cost_usd_list": value}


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
            return {"answer": payload["n"] if correct else None}, priced(prices[profile["model"]])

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
            return {"answer": payload["n"]}, priced(None)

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
            return {"answer": None if profile["model"] == "primary" else payload["n"]}, priced(None)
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
                return {"answer": -1}, priced(.1)
            return {"answer": n}, priced(.01 if p["model"] == "alternate" else .02)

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
            return {"answer": payload["n"] if payload["n"] else -1}, priced(0.02)
        report = await search_roles(config, {}, dispatch, {}, lambda _: None, max_new_trials=35)
        self.assertEqual(calls, ["low"] * 18)
        self.assertEqual(report["selection"]["R6"]["stop_reason"], "insufficient_tier_budget")
        self.assertEqual(report["trials"]["R6"][0]["accuracy"], 2/3)

    async def test_a_saving_under_five_percent_of_list_price_does_not_decide(self):
        config = self.config()
        incumbent = {"R6": {"model": "primary", "reasoning_effort": "medium", "max_output_tokens": 1500}}
        def probes(prices, upper):
            async def dispatch(role, profile, payload):
                model = profile["model"]
                correct = profile["reasoning_effort"] == "medium" or payload["n"] == 0
                return ({"answer": payload["n"] if correct else None},
                        {"cost_usd_upper": upper[model], "cost_usd_list": prices[model]})
            return dispatch

        near = {"alternate": .097, "primary": .100}
        for prices, upper, start, expected in [
            # The measured price favours alternate by far, but it includes cache hits; the list prices are 3% apart.
            (near, {"primary": .5, "alternate": .01}, incumbent, ("primary", "incumbent")),
            # Without the incumbent among the near rows, the declared order decides.
            (near, {"primary": .5, "alternate": .01}, {}, ("primary", "declared_order")),
            ({"primary": .100, "alternate": .094}, {"primary": .01, "alternate": .5}, incumbent, ("alternate", "measured_cost")),
            ({"primary": .100, "alternate": None}, {"primary": .5, "alternate": .01}, incumbent, ("primary", "incumbent")),
        ]:
            with self.subTest(prices=prices, incumbent=bool(start)):
                report = await search_roles(config, start, probes(prices, upper), {}, lambda _: None)
                chosen = report["role_parameters"]["R6"]["model"], report["selection"]["R6"]["basis"]
                self.assertEqual(chosen, expected)

    async def test_resumed_observations_without_a_list_price_leave_it_unknown(self):
        config = self.config()
        async def dispatch(role, profile, payload):
            return {"answer": payload["n"]}, priced(.01 if profile["model"] == "alternate" else .5)
        journal = {}
        await search_roles(config, {}, dispatch, journal, lambda _: None)
        for row in journal.values():
            del row["cost_usd_list"]  # Stored by a run before the list price existed.
        report = await search_roles(config, {}, dispatch, journal, lambda _: None)
        self.assertTrue(all(row["mean_usd_list"] is None for row in report["trials"]["R6"]))
        self.assertTrue(all(row["mean_usd_upper"] is not None for row in report["trials"]["R6"]))
        self.assertEqual(report["selection"]["R6"]["basis"], "declared_order")

    def test_reuse_is_an_optional_boolean(self):
        base = {"models": ["one"]}
        self.assertTrue(validate_role_search(base)["reuse"])
        self.assertFalse(validate_role_search({**base, "reuse": False})["reuse"])
        self.assertEqual(trial_count(validate_role_search({**base, "reuse": False})), trial_count(validate_role_search(base)))
        for value in (1, "false", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "reuse"):
                validate_role_search({**base, "reuse": value})


def searching(*payloads):
    return {"models": ["one"], "roles": ["R7"],
            "role_cases": {"R7": [{"payload": p, "checks": [{"path": ["ok"], "equals": True}]} for p in payloads]}}


class HeldOutObjectTest(unittest.TestCase):
    """A held-out object or array input sent whole, under any key or as the payload, reaches the role candidates."""
    HELD: ClassVar[dict] = {"text": "Red  Room\t", "tags": [1, True]}

    def manifest(self, split, *payloads):
        held = [{"id": "held", "input": self.HELD, "expected": "Red Room"},
                {"id": "rows", "input": [{"n": 1}, {"n": 2}], "expected": 3}]
        return {"final": held if split == "final" else [], split: held, "rsi_model_search": searching({"probe": 1}, *payloads)}

    def test_a_whole_input_anywhere_in_a_payload_is_refused_for_every_held_out_split(self):
        for split in ("final", "design_validation", "frozen_controls"):
            for payload in (dict(self.HELD), {"case": self.HELD}, {"cases": [{"x": [self.HELD]}]},
                            {"input": self.HELD}, {"rows": [{"n": 1}, {"n": 2}]}):
                with self.subTest(split=split, payload=payload), self.assertRaisesRegex(ValueError, f"{split} case"):
                    check_held_out_role_cases(self.manifest(split, payload))

    def test_similar_values_parts_and_shared_probes_are_kept(self):
        check_held_out_role_cases(self.manifest("final",
            {"probe": 1},  # The same probe in another role case is not held-out data.
            {"note": self.HELD["text"], "tags": [1, True]},  # A string and a component of the input.
            {"text": self.HELD["text"]}, {**self.HELD, "extra": 1},  # Some keys, or more.
            {"case": {"text": "Red  Room\t", "tags": [1.0, True]}}, {"case": {"text": "Red  Room\t", "tags": [1, 1]}},
            {"rows": [{"n": 1}]}, {"rows": [{"n": 2}, {"n": 1}]}, {"n": 1}))

    def test_explicit_inputs_of_any_kind_are_still_refused(self):
        manifest = {"final": [{"id": "word", "input": "Red", "expected": "Red"}, {"id": "n", "input": 7, "expected": 7}]}
        for payload in ({"input": "Red"}, {"case": {"input": 7}}, {"case": {"source_id": "word"}}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "role_cases repeats"):
                check_held_out_role_cases({**manifest, "rsi_model_search": searching(payload)})
        check_held_out_role_cases({**manifest, "rsi_model_search": searching({"note": "Red"}, {"n": 7}, {"input": 7.0})})

    def test_the_explicit_identities_of_the_fingerprint_are_unchanged(self):
        search = searching({"probe": 1}, {"case": self.HELD}, {"input": "Red", "x": {"source_id": "s"}})
        self.assertEqual(role_case_identities(search), [("input", "Red"), ("source_id", "s")])


class HeldOutObjectCommandTest(unittest.TestCase):
    def test_run_v2_refuses_before_any_client_or_request(self):
        payloads = (dict(USER["final"][0]["input"]), {"case": USER["final"][0]["input"]})
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://example.invalid", "AZURE_OPENAI_API_KEY": "test"}), \
                mock.patch("rsi.model._post", side_effect=AssertionError("request")) as post, \
                mock.patch("rsi.__main__.AzureModel", side_effect=AssertionError("client")) as client:
            meta = Path(d, "meta.json")
            meta.write_text(json.dumps(BENCH))
            for payload in payloads:
                path = Path(d, "user.json")
                path.write_text(json.dumps({**USER, "rsi_model_search": searching(payload)}))
                error = io.StringIO()
                argv = ["rsi", "--db", str(Path(d, "runs.sqlite")), "run-v2", str(path), "--rounds", "1",
                        "--model", "stub", "--meta-task", str(meta), "--max-calls", "500"]
                with self.subTest(payload=payload), mock.patch("sys.argv", argv), redirect_stdout(io.StringIO()), \
                        redirect_stderr(error), self.assertRaises(SystemExit) as stop:
                    main()
                self.assertEqual(stop.exception.code, 1)
                self.assertIn("role_cases repeats the input of final case 'final-x9'", error.getvalue())
            self.assertEqual((post.call_count, client.call_count), (0, 0))
