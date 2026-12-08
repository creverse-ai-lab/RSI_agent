import asyncio
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from rsi.__main__ import run
from rsi.model import PROMPT_DIR, ROLES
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
