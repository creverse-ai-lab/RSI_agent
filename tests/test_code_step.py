"""The code op and the when/each/samples scheduling fields, without model credentials."""
import asyncio
import unittest
from unittest.mock import patch

from rsi import sandbox
from rsi.composition import merge_repairs
from rsi.pipeline import PipelineExecutionError, dependencies, execute, llm_calls, validate_pipeline
from rsi.sandbox import CodeStepError, check_source, run_calls, verify_new_code
from rsi.workflow import metrics

COLLAPSE = '''import re

def run(text):
    return re.sub(r"([.-])\\1+", r"\\1", text)
'''
VOTE = '''from collections import Counter

def run(answers):
    return Counter(answers).most_common(1)[0][0]
'''


def run_calls_sync(source, calls):
    return asyncio.run(run_calls(source, calls))


def step(name, op, sources, arg="", **options):
    return {"id": name, "op": op, "sources": sources, "arg": arg, **options}


class Recorder:
    def __init__(self, reply):
        self.reply = reply
        self.payloads = []

    async def __call__(self, role, payload):
        self.payloads.append(payload)
        return {"output": self.reply(payload)}


class SandboxTests(unittest.TestCase):
    def test_pure_function_runs_each_call_and_reports_its_own_errors(self):
        rows = run_calls_sync(COLLAPSE, [["a--b.."], [3]])
        self.assertEqual(rows[0], {"ok": "a-b."})
        self.assertIn("TypeError", rows[1]["error"])

    def test_source_outside_the_subset_is_rejected_before_running(self):
        rejected = {
            "import os\ndef run(x):\n    return os.getcwd()": "may import only",
            "def run(x):\n    import subprocess\n    return x": "may import only",
            "def run(x):\n    return x.__class__": "private or dunder",
            "def run(x):\n    return (lambda: 0).__globals__": "private or dunder",
            "y = __import__('os')\ndef run(x):\n    return x": "dunder names",
            "class A:\n    pass\ndef run(x):\n    return x": "top level",
            "print('x')\ndef run(x):\n    return x": "top level",
            "def run(x):\n    with x:\n        return 1": "unsupported construct",
            "def run(x):\n    yield x": "unsupported construct",
            "def helper(x):\n    return x": "exactly one top-level function named run",
            "def run(*values):\n    return values": "plain positional parameter",
            "def run(x, y=1):\n    return x": "plain positional parameter",
            "def run(x:\n": "not valid Python",
            "": "Python source",
        }
        for source, reason in rejected.items():
            with self.subTest(source=source), self.assertRaisesRegex(CodeStepError, reason):
                check_source(source)
        with self.assertRaisesRegex(CodeStepError, "2 sources"):
            check_source("def run(x):\n    return x", 2)

    def test_names_outside_the_allowed_builtins_fail_only_at_the_call(self):
        for name in ("open('/etc/hosts')", "eval('1')", "getattr(x, 'real')", "type(x)", "globals()"):
            with self.subTest(name=name):
                row = run_calls_sync(f"def run(x):\n    return {name}", [[1]])[0]
                self.assertIn("NameError", row["error"])

    def test_common_exception_names_are_available_to_guards(self):
        source = ("def run(x):\n    try:\n        return int(x) * 2\n"
                  "    except (ValueError, TypeError, OverflowError, AttributeError):\n        return x")
        self.assertEqual(run_calls_sync(source, [["4"], ["x"], [None]]), [{"ok": 8}, {"ok": "x"}, {"ok": None}])

    def test_runaway_code_is_stopped(self):
        with patch.object(sandbox, "TIMEOUT_SECONDS", 1), self.assertRaises(CodeStepError):
            run_calls_sync("def run(x):\n    while True:\n        x += 1", [[0]])

    def test_non_json_results_are_errors(self):
        row = run_calls_sync("def run(x):\n    return {1, 2}", [[0]])[0]
        self.assertIn("TypeError", row["error"])


class CodeStepTests(unittest.IsolatedAsyncioTestCase):
    async def test_code_step_reads_its_sources_in_order(self):
        source = "def run(record, prefix):\n    return prefix + record['name'].upper()"
        plan = {"steps": [step("prefix", "select", ["input"], "prefix"),
                          step("label", "code", ["input", "prefix"], source)]}
        result = await execute(None, plan, {"name": "kim", "prefix": "id:"})
        self.assertEqual(result["output"], "id:KIM")
        self.assertEqual(result["usage"]["calls"], 0)
        self.assertEqual(result["trace"][-1]["inputs"], {"input": {"name": "kim", "prefix": "id:"}, "prefix": "id:"})

    async def test_code_failure_keeps_the_partial_trace(self):
        plan = {"steps": [step("clean", "strip", ["input"]),
                          step("count", "code", ["clean"], "def run(text):\n    return 1 // len(text)")]}
        with self.assertRaises(PipelineExecutionError) as failure:
            await execute(None, plan, "   ")
        self.assertEqual(failure.exception.step_id, "count")
        self.assertEqual([row["id"] for row in failure.exception.trace], ["clean", "count"])
        self.assertIn("ZeroDivisionError", failure.exception.trace[-1]["error"])

    async def test_embedded_tests_gate_new_code(self):
        tested = step("fix", "code", ["input"], COLLAPSE,
                      tests=[{"args": ["a--b"], "expected": "a-b"}, {"args": ["a-b"], "expected": "a-b"}])
        await verify_new_code(None, {"steps": [tested]})
        with self.assertRaisesRegex(CodeStepError, "needs tests: fix"):
            await verify_new_code(None, {"steps": [step("fix", "code", ["input"], COLLAPSE)]})
        wrong = {**tested, "tests": [{"args": ["a--b"], "expected": "ab"}]}
        with self.assertRaisesRegex(CodeStepError, r"code tests failed \(1\).*\"actual\": \"a-b\""):
            await verify_new_code(None, {"steps": [wrong]})
        # A step the parent already had is not re-tested, and a project's own code may omit tests.
        await verify_new_code({"steps": [wrong]}, {"steps": [wrong, step("end", "strip", ["fix"])]})
        await verify_new_code(None, {"steps": [step("fix", "code", ["input"], COLLAPSE)]}, require_tests=False)

    def test_step_options_are_validated(self):
        base = step("draft", "llm", ["input"], "answer")
        invalid = [
            step("fix", "strip", ["input"], tests=[{"args": ["a"], "expected": "a"}]),
            step("fix", "code", ["input"], COLLAPSE, tests=[]),
            step("fix", "code", ["input"], COLLAPSE, tests=[{"args": ["a", "b"], "expected": "a"}]),
            step("fix", "code", ["input"], COLLAPSE, tests=[{"args": ["a"]}]),
            step("fix", "strip", ["input"], samples=2),
            step("fix", "llm", ["input"], "x", samples=6),
            step("fix", "llm", ["input"], "x", samples=2, each="input"),
            step("fix", "llm", ["input"], "x", each="draft"),
            step("fix", "llm", ["input"], "x", when={"on": "later", "test": "@", "else": "input"}),
            step("fix", "llm", ["input"], "x", when={"on": "input", "test": "@", "else": "fix"}),
            step("fix", "llm", ["input"], "x", when={"on": "input", "test": "[", "else": "input"}),
            step("fix", "llm", ["input"], "x", when={"on": "input", "test": "@"}),
            step("fix", "code", ["input"], "def run(a, b):\n    return a"),
            {**step("fix", "strip", ["input"]), "retries": 2},
        ]
        for extra in invalid:
            with self.subTest(step=extra), self.assertRaises(ValueError):
                validate_pipeline({"steps": [base, extra]})
        guarded = step("fix", "llm", ["draft"], "x", when={"on": "input", "test": "flag", "else": "draft"})
        self.assertEqual(dependencies(guarded), ["draft", "input", "draft"])
        self.assertEqual([llm_calls(base), llm_calls({**base, "samples": 3}), llm_calls(step("s", "strip", ["input"]))],
                         [1, 3, 0])


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_when_skips_the_call_and_passes_the_else_value_through(self):
        model = Recorder(lambda payload: "repaired")
        plan = {"steps": [step("draft", "select", ["input"], "text"),
                          step("fix", "llm", ["draft"], "repair",
                               when={"on": "input", "test": "flagged", "else": "draft"}),
                          step("end", "strip", ["fix"])]}
        kept = await execute(model, plan, {"text": " ok ", "flagged": False})
        self.assertEqual((kept["output"], model.payloads, kept["usage"]["calls"]), ("ok", [], 0))
        skipped = kept["trace"][1]
        self.assertEqual((skipped["skipped"], skipped["calls"], skipped["output"]), (True, 0, " ok "))
        ran = await execute(model, plan, {"text": " bad ", "flagged": True})
        self.assertEqual((ran["output"], len(model.payloads)), ("repaired", 1))
        self.assertNotIn("skipped", ran["trace"][1])
        for empty in (None, "", [], {}):
            with self.subTest(empty=empty):
                self.assertTrue((await execute(model, plan, {"text": "x", "flagged": empty}))["trace"][1]["skipped"])
        self.assertEqual(metrics({"a": {**kept, "grade": {"score": 1}}, "b": {**ran, "grade": {"score": 1}}})["task_calls"], 1)

    async def test_each_applies_the_op_per_element_in_order(self):
        model = Recorder(lambda payload: f"{payload['sources']['style']}:{payload['sources']['items']}")
        plan = {"steps": [step("items", "select", ["input"], "items"), step("style", "select", ["input"], "style"),
                          step("label", "llm", ["items", "style"], "label one item", each="items"),
                          step("shout", "code", ["label"], "def run(text):\n    return text.upper()", each="label")]}
        result = await execute(model, plan, {"items": ["a", "b", "c"], "style": "s"})
        self.assertEqual(result["output"], ["S:A", "S:B", "S:C"])
        self.assertEqual([p["sources"] for p in model.payloads],
                         [{"items": item, "style": "s"} for item in "abc"])
        self.assertEqual((result["trace"][2]["calls"], result["usage"]["calls"]), (3, 3))
        self.assertEqual(metrics({"a": {**result, "grade": {"score": 1}}})["task_calls"], 3)
        self.assertEqual((await execute(model, plan, {"items": [], "style": "s"}))["output"], [])
        for bad in ("abc", list(range(25))):
            with self.subTest(bad=bad), self.assertRaisesRegex(PipelineExecutionError, "each needs a list"):
                await execute(model, plan, {"items": bad, "style": "s"})

    async def test_samples_repeat_a_call_for_a_later_step_to_aggregate(self):
        answers = iter(["B", "A", "B"])
        model = Recorder(lambda payload: next(answers))
        plan = {"steps": [step("guess", "llm", ["input"], "answer", samples=3),
                          step("vote", "code", ["guess"], VOTE)]}
        result = await execute(model, plan, "question")
        self.assertEqual(result["output"], "B")
        self.assertEqual([p["sample"] for p in model.payloads], [1, 2, 3])
        self.assertEqual((result["trace"][0]["output"], result["trace"][0]["calls"]), (["B", "A", "B"], 3))

    async def test_a_frozen_prefix_must_match_the_scheduling_fields(self):
        model = Recorder(lambda payload: "x")
        first = step("draft", "llm", ["input"], "answer")
        plan = {"steps": [first, step("end", "strip", ["draft"])]}
        prefix = (await execute(model, plan, " a "))["trace"][:1]
        changed = {"steps": [{**first, "samples": 2}, step("end", "code", ["draft"], "def run(v):\n    return v")]}
        with self.assertRaisesRegex(ValueError, "Frozen trace does not match"):
            await execute(model, changed, " a ", reuse_prefix=prefix)

    def test_a_condition_source_keeps_a_composed_repair_reachable(self):
        check = step("check", "expr", ["input"], "flagged")
        current = {"steps": [check, step("draft", "select", ["input"], "text"),
                             step("fix", "strip", ["draft"], when={"on": "check", "test": "@", "else": "draft"})]}
        repaired = {"steps": [{**check, "arg": "flagged || urgent"}, *current["steps"][1:]]}
        merged = merge_repairs(current, [{"parent": current, "candidate": repaired}])
        self.assertEqual(merged["steps"][0]["arg"], "flagged || urgent")


if __name__ == "__main__":
    unittest.main()
