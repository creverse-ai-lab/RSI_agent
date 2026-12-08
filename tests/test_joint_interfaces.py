import asyncio
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rsi.__main__ import main
from rsi.parameters import read_profiles
from rsi.pipeline import execute
from rsi.profile_guard import guard_task_profiles
from rsi.store import Store


CHEAP = {"model": "compact", "reasoning_effort": "low", "max_output_tokens": 800}


def llm(name, source, **extra):
    return {
        "id": name,
        "op": "llm",
        "sources": [source],
        "arg": "Return the input text",
        **extra,
    }


class JointInterfacesTest(unittest.TestCase):
    def test_project_guard_stops_unlisted_model_before_dispatch(self):
        class Client:
            async def task_with_parameters(self, payload, settings):
                self.seen.append(settings)
                return {"output": "ok"}

        client = Client()
        client.seen = []
        approved = {"steps": [llm("first", "input", parameters=CHEAP)]}
        guard = guard_task_profiles(client, {}, approved)
        asyncio.run(execute(guard, approved, "input"))
        other = {**CHEAP, "max_output_tokens": 9999}
        with self.assertRaisesRegex(ValueError, "allowed profiles"):
            asyncio.run(
                execute(
                    guard, {"steps": [llm("first", "input", parameters=other)]}, "input"
                )
            )
        self.assertEqual(client.seen, [CHEAP])

    def test_tariffs_only_config_does_not_change_role_defaults(self):
        tariff = {"rates": {"uncached_input": 1, "cached_input": 1, "output": 2}}
        roles, rates = read_profiles(
            [{"model_tariffs": {"compact": tariff}}], "default"
        )
        self.assertEqual(roles, {})
        self.assertEqual(rates["compact"]["rates"]["output"], "2")
        with self.assertRaises(ValueError):
            read_profiles(
                [{"role_parameters": {}, "model_tariffs": {"compact": tariff}}],
                "default",
            )

    def test_export_and_invoke_use_approved_step_settings(self):
        observed = []

        def post(_endpoint, _key, request, _timeout):
            observed.append(
                (
                    request["model"],
                    request["reasoning"]["effort"],
                    request["max_output_tokens"],
                )
            )
            return {
                "model": request["model"],
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": '{"output":"ok"}'}],
                    }
                ],
            }

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            db = base / "example.db"
            src = base / "input.json"
            src.write_text('"hello"')
            plan = {
                "steps": [llm("read", "input"), llm("check", "read", parameters=CHEAP)]
            }
            cfg = {
                "model": "default",
                "role_parameters": {
                    "TASK": {
                        "model": "primary",
                        "reasoning_effort": "high",
                        "max_output_tokens": 2000,
                    }
                },
            }
            with Store(db) as store:
                run = store.begin(
                    "example",
                    {"joint_search": {"profiles": [CHEAP], "max_candidates": 1}},
                    cfg,
                )
                store.pending(run["id"], {"phase": "review", "pipeline": plan})
                store.decide(run["id"], "approve")

            def cli(*args):
                out = io.StringIO()
                with (
                    redirect_stdout(out),
                    patch("sys.argv", ["rsi", "--db", str(db), *args]),
                ):
                    main()
                return json.loads(out.getvalue())

            exported = cli("export", "example")
            self.assertEqual(
                [s["parameters"]["model"] for s in exported["steps"]],
                ["primary", "compact"],
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "AZURE_OPENAI_ENDPOINT": "https://test.invalid",
                        "AZURE_OPENAI_API_KEY": "sample",
                    },
                ),
                patch("rsi.model._post", side_effect=post),
            ):
                self.assertEqual(cli("invoke", "example", str(src))["output"], "ok")
                cli("invoke", "example", str(src), "--model", "alternate")
            self.assertEqual(
                observed,
                [
                    ("primary", "high", 2000),
                    ("compact", "low", 800),
                    ("alternate", "high", 2000),
                    ("alternate", "low", 800),
                ],
            )
