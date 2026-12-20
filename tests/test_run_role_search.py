import asyncio
import json
import os
import tempfile
import unittest
from argparse import Namespace
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from rsi.__main__ import run
from rsi.model import PROMPT_DIR, ROLES, AzureModel
from rsi.optimization_layers import reusable_search, search_fingerprint
from rsi.role_search import validate_role_search
from rsi.store import Store
from .test_workflow import RoleFixture


class RunRoleSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.db = root / "runs.sqlite"
        self.args = Namespace(manifest=root / "case.json", rounds=1, max_calls=64,
                              model="ordinary", concurrency=1, env_file=None)
        self.manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        self.manifest.update(
            research_features="baseline",
            pipeline={"steps": [{"id": "draft", "op": "llm", "sources": ["input"], "arg": "Trim outside."}]},
            rsi_model_search={"strategy": "exhaustive", "roles": ["R1"], "models": ["one", "two"], "reasoning_efforts": ["low", "medium"],
                              "role_cases": {"R1": [{"payload": {"probe": 1},
                                                     "checks": [{"path": ["ok"], "equals": True}]}]}})
        self.roles = {(PROMPT_DIR / f"{role}.md").read_text(): role for role in ROLES}
        self.calls = []
        self.winner = ("two", "medium")
        self.fixture = RoleFixture()
        self.enterContext(patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://example.invalid",
                                                  "AZURE_OPENAI_API_KEY": "test"}))
        self.enterContext(patch("rsi.model._post", side_effect=self.reply))

    def reply(self, endpoint, key, request, timeout):
        role = self.roles[request["instructions"]]
        model, effort = request["model"], request["reasoning"]["effort"]
        payload = json.loads(request["input"].split("\n", 1)[1])
        self.calls.append((role, model, effort, payload))
        if "probe" in payload:
            self.assertEqual(payload, {"probe": 1})
            content = {"ok": (model, effort) == self.winner}
        elif role == "TASK":
            content = {"output": payload["sources"]["input"]["text"].strip()}
        else:
            content = asyncio.run(self.fixture(role, payload))
        return {"model": model, "status": "completed", "usage": {"input_tokens": 48, "output_tokens": 6},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(content)}]}]}

    async def execute(self, store):
        self.args.manifest.write_text(json.dumps(self.manifest))
        return await run(self.args, store)

    async def test_resume_probes_and_apply_winner_only_to_its_role(self):
        with Store(self.db) as store:
            real_save = store.save

            def interrupt(run_id, checkpoint):
                real_save(run_id, checkpoint)
                if checkpoint.get("role_search_observations"):
                    raise RuntimeError("simulated worker restart")

            with patch.object(store, "save", side_effect=interrupt), self.assertRaisesRegex(RuntimeError, "restart"):
                await self.execute(store)
        with Store(self.db) as store:
            result = await self.execute(store)
            self.assertEqual(result["status"], "pending")
            self.assertEqual(result["usage"]["rsi_model_search"]["attempts"], 4)
            self.assertEqual(result["requests"], len(self.calls))
            self.assertEqual(result["requests"], result["usage"]["total"]["attempts"])
            probes = [(m, e) for role, m, e, payload in self.calls if "probe" in payload]
            self.assertCountEqual(probes, [(m, e) for m in ("one", "two") for e in ("low", "medium")])
            actual = [(role, model, effort) for role, model, effort, payload in self.calls if "probe" not in payload]
            self.assertIn(("R1", *self.winner), actual)
            self.assertTrue(any(role == "TASK" for role, _, _ in actual))
            self.assertTrue(all(model == "ordinary" for role, model, _ in actual if role != "R1"))
            self.assertEqual(result["role_parameters"], result["rsi_model_search"]["role_parameters"])
            self.assertEqual((await self.execute(store))["requests"], len(self.calls))
            store.decide(result["id"], "approve")
            self.assertEqual(store.approved_version(self.manifest["project"])["role_parameters"], result["role_parameters"])

    async def test_no_qualified_candidate_stops_before_graph(self):
        self.winner = None
        with Store(self.db) as store:
            result = await self.execute(store)
            self.assertEqual(result["status"], "search_failed")
            self.assertEqual(result["rsi_model_search"]["selection"]["R1"]["basis"], "no_qualified_profile")
            self.assertEqual(len(self.calls), 4)
            self.assertTrue(all("probe" in payload for *_, payload in self.calls))
            self.assertEqual((await self.execute(store))["requests"], 4)
            with self.assertRaises(ValueError):
                store.decide(result["id"], "approve")

    async def test_the_same_command_searches_again_after_a_failed_search(self):
        self.winner = None
        with Store(self.db) as store:
            failed = await self.execute(store)
            self.winner = ("two", "medium")
            self.calls.clear()
            again = await self.execute(store)
            self.assertEqual((failed["version"], again["version"], again["status"]), (1, 2, "pending"))
            self.assertEqual(self.probes(), 4)
            self.assertEqual(store.get(failed["id"])["status"], "search_failed")
            # Any other status is returned as it is: a pending run is not searched or run again.
            self.calls.clear()
            self.assertEqual((await self.execute(store))["id"], again["id"])
            self.assertEqual(self.calls, [])

    async def test_invalid_or_underfunded_search_makes_no_requests(self):
        with Store(self.db) as store:
            self.args.max_calls = 5
            with self.assertRaisesRegex(ValueError, "at least 6"):
                await self.execute(store)
            self.manifest["rsi_model_search"]["roles"] = ["TASK"]
            with self.assertRaisesRegex(ValueError, "RSI optimizer roles"):
                await self.execute(store)
            self.assertEqual(store.db.execute("SELECT count(*) FROM runs").fetchone()[0], 0)
        self.assertEqual(self.calls, [])

    async def test_default_run_confirms_low_twice_across_restart_then_runs_target(self):
        cfg = self.manifest["rsi_model_search"]
        cfg.pop("strategy")
        cfg["reasoning_efforts"] = ["high", "medium", "low"]
        self.winner = ("two", "low")
        with Store(self.db) as store:
            save = store.save
            def interrupt(run_id, cp):
                save(run_id, cp)
                if len(cp.get("role_search_observations", {})) == 3:
                    raise RuntimeError("interrupt second pass")
            with patch.object(store, "save", side_effect=interrupt), self.assertRaisesRegex(RuntimeError, "second pass"):
                await self.execute(store)
        with Store(self.db) as store:
            result = await self.execute(store)
        probes = [(m, e) for _, m, e, payload in self.calls if "probe" in payload]
        self.assertCountEqual(probes, [("one", "low"), ("two", "low")] * 2)
        self.assertEqual(result["rsi_model_search"]["selection"]["R1"]["stop_reason"], "confirmed_max_accuracy")
        self.assertEqual(result["usage"]["rsi_model_search"]["attempts"], 4)
        self.assertEqual(result["status"], "pending")
        self.assertTrue(any(role == "TASK" for role, *_ in self.calls))

    def probes(self):
        return sum("probe" in payload for *_, payload in self.calls)

    def kept(self, store):
        return [dict(row) for row in store.db.execute("SELECT fingerprint, run_id FROM role_searches")]

    async def test_a_finished_search_is_reused_by_later_runs_with_the_same_inputs(self):
        with Store(self.db) as store:
            first = await self.execute(store)
            self.assertEqual((first["status"], self.probes()), ("pending", 4))
            [row] = self.kept(store)
            self.assertEqual(row["run_id"], first["id"])
            searched = store.get(first["id"])["checkpoint"]

            self.manifest["project"] = "another-project"
            self.calls.clear()
            second = await self.execute(store)
            reused = store.get(second["id"])["checkpoint"]
            self.assertEqual((second["status"], self.probes()), ("pending", 0))
            self.assertNotIn("rsi_model_search", second["usage"])
            self.assertEqual(reused["effective_role_parameters"], searched["effective_role_parameters"])
            self.assertEqual(reused["rsi_model_search"]["reused_from"]["run_id"], first["id"])
            self.assertEqual({k: v for k, v in reused["rsi_model_search"].items() if k != "reused_from"},
                             searched["rsi_model_search"])
            self.assertIn(("R1", *self.winner), [(role, m, e) for role, m, e, _ in self.calls])

            # Turning reuse off searches again and replaces the stored result.
            self.manifest.update(project="third-project", rsi_model_search={**self.manifest["rsi_model_search"], "reuse": False})
            self.calls.clear()
            third = await self.execute(store)
            self.assertEqual(self.probes(), 4)
            self.assertNotIn("reused_from", store.get(third["id"])["checkpoint"]["rsi_model_search"])
            self.assertEqual(self.kept(store), [{**row, "run_id": third["id"]}])

            # Another candidate order is another search.
            self.manifest.update(project="fourth-project", rsi_model_search={
                **self.manifest["rsi_model_search"], "reuse": True, "models": ["two", "one"]})
            self.calls.clear()
            await self.execute(store)
            self.assertEqual((self.probes(), len(self.kept(store))), (4, 2))

    async def test_a_failed_search_is_not_kept(self):
        self.winner = None
        with Store(self.db) as store:
            self.assertEqual((await self.execute(store))["status"], "search_failed")
            self.assertEqual(self.kept(store), [])
            self.manifest["project"] = "another-project"
            self.calls.clear()
            self.assertEqual((await self.execute(store))["status"], "search_failed")
            self.assertEqual(self.probes(), 4)

    async def test_a_search_that_lost_a_request_or_ran_short_is_neither_kept_nor_reused(self):
        reply = self.reply

        def missing(endpoint, key, request, timeout):
            if request["model"] == "one" and "probe" in json.loads(request["input"].split("\n", 1)[1]):
                body = json.dumps({"error": {"code": "DeploymentNotFound", "message": "gone"}}).encode()
                raise HTTPError("https://example.invalid", 404, "x", {}, BytesIO(body))
            return reply(endpoint, key, request, timeout)
        with Store(self.db) as store:
            with patch("rsi.model._post", side_effect=missing):
                first = await self.execute(store)
            statuses = {o["status"] for rows in store.get(first["id"])["checkpoint"]["rsi_model_search"]["trials"].values()
                        for row in rows for o in row["outcomes"]}
            self.assertEqual((first["status"], self.kept(store)), ("pending", []))
            self.assertIn("deployment_unavailable", statuses)
            self.manifest["project"] = "healthy"
            self.calls.clear()
            second = await self.execute(store)
            self.assertEqual(self.probes(), 4)
            [row] = self.kept(store)
            self.assertEqual(row["run_id"], second["id"])
            # A row kept before this rule may hold a failed request: it is read with the same test.
            kept = json.loads(store.db.execute("SELECT report FROM role_searches").fetchone()[0])
            kept["trials"]["R1"][0]["outcomes"][0]["status"] = "call_error"
            store.db.execute("UPDATE role_searches SET report = ?", (json.dumps(kept),))
            store.db.commit()
            self.manifest["project"] = "after-old-row"
            self.calls.clear()
            third = await self.execute(store)
            self.assertEqual(self.probes(), 4)
            self.assertNotIn("reused_from", store.get(third["id"])["checkpoint"]["rsi_model_search"])
            # A search that stopped a tier for budget is not kept either.
            self.manifest.update(project="short", rsi_model_search={**self.manifest["rsi_model_search"],
                                                                    "strategy": "progressive", "repeats": 5})
            self.args.max_calls = 21
            self.calls.clear()
            short = await self.execute(store)
            stops = {row["stop_reason"] for row in store.get(short["id"])["checkpoint"]["rsi_model_search"]["selection"].values()}
            self.assertEqual(stops, {"insufficient_tier_budget"})
            self.assertEqual([row["run_id"] for row in self.kept(store)], [third["id"]])

    def test_an_invalid_optimas_trial_makes_a_search_unusable(self):
        local = {"selection": {"R1": {"stop_reason": "profiles_exhausted"}},
                 "trials": {"R1": [{"outcomes": [{"status": "correct"}, {"status": "wrong"}]}]}}
        aligned = {**local, "selection": {"R1": {"basis": "keep_incumbent"}}, "local_role_search": local,
                   "global_validation": {"runs": [{"result": {"valid": True}}, {"result": {"valid": True}}]}}
        self.assertTrue(reusable_search(local) and reusable_search(aligned))
        aligned["global_validation"]["runs"][1]["result"]["valid"] = False
        self.assertFalse(reusable_search(aligned))

    def test_fingerprint_follows_everything_the_search_sends_and_prices(self):
        config = validate_role_search(self.manifest["rsi_model_search"])
        profile = {"model": "ordinary", "reasoning_effort": "low", "max_output_tokens": 6000}
        tariff = {"ordinary": {"rates": {"uncached_input": "2", "cached_input": "0.5", "output": "8"}}}

        def fingerprint(config=config, incumbent=profile, manifest=None, **options):
            options = {"model": "ordinary", "model_tariffs": tariff, **options}
            return search_fingerprint(AzureModel(**options), manifest or self.manifest, config, {"R1": incumbent})

        same = fingerprint()
        self.assertEqual(fingerprint(config={**config, "reuse": False}), same)
        with patch.dict(os.environ, {"AZURE_OPENAI_API_KEY": "another key"}):
            self.assertEqual(fingerprint(), same)
        note = {"version": 1, "notes": {"R3": [{"id": "n1", "text": "Prefer the shortest diagnosis."}]}}
        optimas = {**self.manifest, "optimization_layers": {"optimas": {"calls_per_trial": 8}}}
        for name, changed in [
            ("candidates", fingerprint(config={**config, "models": ["one", "three"]})),
            ("role prompt", fingerprint(strategy=note)),
            ("prompt form", fingerprint(prompt_form="preserve")),
            ("tariff", fingerprint(model_tariffs={"ordinary": {"rates": {**tariff["ordinary"]["rates"], "output": "9"}}})),
            ("incumbent", fingerprint(incumbent={**profile, "max_output_tokens": 1500})),
            ("role parameters", fingerprint(role_parameters={"R3": {"reasoning_effort": "high"}})),
            ("optimas", fingerprint(manifest=optimas)),
        ]:
            with self.subTest(name):
                self.assertNotEqual(changed, same)
        with patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://other.invalid"}):
            self.assertNotEqual(fingerprint(), same)
