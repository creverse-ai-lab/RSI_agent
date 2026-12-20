import asyncio
import io
import json
import os
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from rsi.model import AzureModel, BudgetExceeded, RoleResult
from rsi.workflow import comparison, evaluate
from rsi.pipeline import PipelineExecutionError, execute, validate_pipeline


def step(name, op, sources, arg=""):
    return {"id": name, "op": op, "sources": sources, "arg": arg}


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_task_output_is_scored_and_metered_even_with_null_reference(self):
        async def model(role, payload):
            reply = {} if payload["sources"]["input"] == "bad" else {"output": None}
            return RoleResult(reply, {"input_tokens": 7, "output_tokens": 2}, 1)

        cases = [{"id": key, "input": key, "expected": None} for key in ("bad", "ok")]
        plan = {"steps": [step("answer", "llm", ["input"], "return null")]}
        runs = await evaluate(model, {"metric": "exact"}, plan, cases)
        bad = runs["bad"]
        self.assertEqual(bad["grade"]["violations"], ["execution_failed"])
        self.assertIn("must contain output", bad["trace"][-1]["error"])
        self.assertEqual(bad["usage"]["input_tokens"], 7)
        metrics = comparison(runs, runs)["candidate_metrics"]
        self.assertEqual((metrics["mean_score"], metrics["graded"], metrics["task_attempts"]), (0.5, 2, 2))

    async def test_tool_failure_preserves_partial_trace_and_model_errors_propagate(self):
        pipeline = {"steps": [step("clean", "strip", ["input"]),
                              step("missing", "select", ["clean"], "key")]}
        with self.assertRaises(PipelineExecutionError) as failure:
            await execute(None, pipeline, " test ")
        error = failure.exception
        self.assertEqual(error.step_id, "missing")
        self.assertEqual([entry["id"] for entry in error.trace], ["clean", "missing"])
        self.assertEqual(error.trace[0]["output"], "test")
        self.assertEqual(error.trace[1]["inputs"], {"clean": "test"})
        self.assertIn("error", error.trace[1])

        async def unavailable(role, payload):
            raise RuntimeError("service unavailable")

        with self.assertRaisesRegex(RuntimeError, "service unavailable"):
            await execute(unavailable, {"steps": [step("ask", "llm", ["input"], "test")]}, "input")

    async def test_tool_and_llm_dataflow_and_accounting(self):
        async def call(role, payload):
            self.assertEqual(role, "TASK")
            self.assertEqual(payload, {"instruction": "uppercase", "sources": {"joined": "a/b"}})
            return RoleResult({"output": "A/B"}, {"input_tokens": 3, "output_tokens": 2}, 2)

        pipeline = {"steps": [step("first", "select", ["input"], "a"),
                              step("clean", "strip", ["first"]),
                              step("second", "select", ["input"], "b"),
                              step("joined", "join", ["clean", "second"], "/"),
                              step("upper", "llm", ["joined"], "uppercase"),
                              step("final", "replace", ["upper"], '["/", " "]')]}
        result = await execute(call, pipeline, {"a": " a ", "b": "b"})
        self.assertEqual(result["output"], "A B")
        self.assertEqual(result["usage"], {"input_tokens": 3, "output_tokens": 2, "calls": 2})
        self.assertEqual(result["trace"][-1]["inputs"], {"upper": "A/B"})

    async def test_invalid_generated_graphs_are_rejected(self):
        for invalid in [step("bad", "shell", ["input"]), step("bad", "llm", ["late"], "foo"),
                        step("input", "strip", ["input"]), step("bad", "replace", ["input"], "{}"),
                        step("bad", "join", [None]), step("bad", "join", ["input", "input"])]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_pipeline({"steps": [invalid]})

    async def test_generated_json_transform_composes_without_model_calls(self):
        pipeline = {"steps": [
            step("chosen", "expr", ["input"], "rows[?active].{label: name}"),
            step("first", "expr", ["chosen"], "[0].label"),
        ]}
        value = {"rows": [{"name": "ignore", "active": False}, {"name": "keep", "active": True}]}
        result = await execute(None, pipeline, value)
        self.assertEqual(result["output"], "keep")
        self.assertEqual(result["usage"]["calls"], 0)
        for expression in ["rows[", "x" * 4097]:
            with self.assertRaises(ValueError):
                validate_pipeline({"steps": [step("bad", "expr", ["input"], expression)]})
        with self.assertRaises(ValueError):
            await execute(None, {"steps": [step("bad", "expr", ["input"], "&rows")]}, value)

    async def test_only_logical_task_steps_count_as_a_selection_gain(self):
        async def scored(steps, attempts):
            async def model(role, payload):
                return RoleResult({"output": "ok"}, {}, attempts)
            result = await execute(model, {"steps": steps}, "ok")
            result["grade"] = {"score": 1, "violations": []}
            return {"d": result}

        one = [step("s1", "llm", ["input"], "echo")]
        two = [*one, step("s2", "llm", ["s1"], "echo")]
        base = await scored(one, 2)
        equal = comparison(base, await scored(one, 1))
        self.assertEqual(equal["baseline_metrics"]["task_attempts"], 2)
        self.assertEqual(equal["baseline_metrics"]["task_calls"], 1)
        self.assertFalse(equal["eligible"])
        cheaper = comparison(await scored(two, 1), await scored(one, 3))
        self.assertTrue(cheaper["eligible"])
        self.assertEqual(cheaper["task_calls"], 1)

    async def test_odd_retry_headers_and_raw_read_errors_are_retried(self):
        import ssl
        reply = {"model": "gpt-6.1-sol", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2},
                 "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"x": 3})}]}]}
        delays = []

        async def sleep(delay):
            delays.append(delay)
        # A failure while reading the answer is not wrapped in URLError by urllib.
        for failure in (HTTPError("https://x", 429, "busy", {"Retry-After": "\u00b2"}, None),
                        ssl.SSLEOFError(8, "EOF occurred in violation of protocol"), OSError(65, "No route to host")):
            with self.subTest(failure=type(failure).__name__), patch.dict(os.environ, {
                    "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com", "AZURE_OPENAI_API_KEY": "unused"}), \
                    patch("rsi.model._post", side_effect=[failure, reply]), patch("rsi.model.asyncio.sleep", sleep):
                model = AzureModel(max_calls=2)
                self.assertEqual(await model("R1", {}), {"x": 3})
                self.assertEqual(model.stats["attempts"], 2)
        self.assertEqual(delays, [2, 2, 2])
        with patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
                                     "AZURE_OPENAI_API_KEY": "unused"}), patch("rsi.model._post", side_effect=[reply]):
            with self.assertRaises(BudgetExceeded):
                await AzureModel(max_calls=0)("R1", {})

    async def test_budget_applies_to_retries_and_parallel_tasks(self):
        calls = []
        post_threads = []
        request_counts = []

        def transport(endpoint, key, request, timeout):
            self.assertTrue(request["input"].startswith("Return one JSON object.\n"))
            post_threads.append(threading.get_ident())
            request_counts.append(request["model"])
            if len(request_counts) == 1:
                raise HTTPError(endpoint, 429, "busy", {"Retry-After": "0"}, None)
            return {"model": "gpt-6.1-sol", "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text",
                                                               "text": json.dumps({"x": 3})}]}],
                    "usage": {"input_tokens": 3, "output_tokens": 2}}

        with patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
                                     "AZURE_OPENAI_API_KEY": "unused"}), patch("rsi.model._post", transport):
            model = AzureModel(max_calls=2, concurrency=1,
                               on_attempt=lambda role: calls.append((role, threading.get_ident())))
            result = await model("R1", {})
            self.assertEqual(result, {"x": 3})
            self.assertEqual(result.usage["calls"], 2)
            self.assertEqual(model.stats["input_tokens"], 3)
            blocked = await asyncio.gather(model("R1", {}), model("R1", {}), return_exceptions=True)
        self.assertTrue(all(isinstance(x, BudgetExceeded) for x in blocked))
        self.assertEqual(calls, [("R1", threading.get_ident())] * 2)
        self.assertEqual(request_counts, ["gpt-6.1-sol"] * 2)
        self.assertTrue(all(i != threading.get_ident() for i in post_threads))

    async def test_http_diagnostic_preserves_error_type_and_redacts_credentials(self):
        def error(endpoint, key, request, timeout):
            body = {"error": {"code": "invalid_format", "param": "text.format",
                              "message": f"Rejected JSON format from {endpoint} with api-key: {key}"}}
            raise HTTPError(endpoint, 400, "Bad Request", {},
                            io.BytesIO(json.dumps(body).encode()))

        with patch.dict(os.environ, {"AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
                                     "AZURE_OPENAI_API_KEY": "dummy-credential"}), patch("rsi.model._post", error):
            with self.assertRaisesRegex(RuntimeError, "400 code=invalid_format param=text.format") as failure:
                await AzureModel(max_calls=1)("R2", {})
        self.assertNotIn("dummy-credential", str(failure.exception))
        self.assertNotIn("openai.azure.com", str(failure.exception))
