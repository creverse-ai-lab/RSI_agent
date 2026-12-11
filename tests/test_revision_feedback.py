import unittest
from copy import deepcopy
from unittest.mock import patch

from rsi.model import BudgetExceeded
from rsi.pipeline import PipelineExecutionError, execute, validate_pipeline
from rsi.report import arm_metrics
from rsi.sandbox import run_calls
from rsi.workflow import evaluate


SOURCE = {"passage": "The crew completed the survey after sunset."}
PLAN = {"answer": "completed", "note": "private plan"}
GOOD = {"question": "When was the survey completed?", "answer": "after sunset"}
TOO_SHORT = {**GOOD, "question": "When?"}
WRONG_TENSE = {**GOOD, "question": "When will the crew complete the survey?"}
COUNT = '''def run(draft):
    if len(draft["question"].split()) < 5:
        raise ValueError("Question needs at least five words")
    return draft
'''
STUDENT_VIEW = '''def run(source, draft):
    return {"passage": source["passage"], "question": draft["question"]}
'''
CHECK = '''def run(draft, solution):
    if solution != draft["answer"]:
        raise ValueError("Question tense conflicts with the passage")
    return draft
'''
ITEM = '''def run(draft):
    return {"question": draft["question"], "key": draft["answer"]}
'''


def step(step_id, op, sources, arg, **options):
    return {"id": step_id, "op": op, "sources": sources, "arg": arg, **options}


def pipeline():
    return {"steps": [
        step("plan", "llm", ["input"], "Plan the question"),
        step("draft", "llm", ["input", "plan"], "Write the draft",
             revise_on_rejection=["count", "check"]),
        step("count", "code", ["draft"], COUNT),
        step("student", "code", ["input", "count"], STUDENT_VIEW),
        step("solve", "llm", ["student"], "Solve the question independently"),
        step("check", "code", ["count", "solve"], CHECK),
        step("item", "code", ["check"], ITEM),
    ]}


class Reply(dict):
    usage = {"calls": 1, "input_tokens": 7, "output_tokens": 2,
             "estimated_cost_range_usd": {"min": 0.01, "max": 0.02}}


class WriterAndSolver:
    def __init__(self, original, revised=GOOD):
        self.original = original
        self.revised = revised
        self.payloads = []

    async def __call__(self, role, payload):
        self.payloads.append(deepcopy(payload))
        if payload["instruction"] == "Plan the question":
            return Reply(output=PLAN)
        if payload["instruction"] == "Write the draft":
            return Reply(output=self.revised if "revision" in payload else self.original)
        student = payload["sources"]["student"]
        return Reply(output="unknown" if "will" in student["question"] else "after sunset")


class RevisionFeedbackTests(unittest.IsolatedAsyncioTestCase):
    def assert_revision(self, model, result, original, check, reason):
        writers = [p for p in model.payloads if p["instruction"] == "Write the draft"]
        self.assertEqual(len(writers), 2)
        first, revised = writers
        self.assertNotIn("revision", first)
        self.assertEqual(revised["sources"], first["sources"])
        self.assertEqual(first["sources"], {"input": SOURCE, "plan": PLAN})
        feedback = revised["revision"]
        self.assertEqual(feedback["previous_output"], original)
        self.assertEqual(feedback["check"], check)
        self.assertIn(reason, feedback["reason"])
        draft = next(row for row in result["trace"] if row["id"] == "draft")
        self.assertEqual({key: draft["revision"][key] for key in feedback}, feedback)
        self.assertEqual(draft["output"], GOOD)
        self.assertEqual(result["output"], {"question": GOOD["question"], "key": GOOD["answer"]})

    async def test_passing_checks_need_no_revision(self):
        model = WriterAndSolver(GOOD)
        result = await execute(model, pipeline(), SOURCE)
        self.assertEqual(result["usage"]["calls"], 3)
        self.assertEqual(len(model.payloads), 3)
        self.assertTrue(all("revision" not in p for p in model.payloads))
        self.assertEqual(result["output"], {"question": GOOD["question"], "key": GOOD["answer"]})

    async def test_word_count_rewrites_the_original_draft_before_solving(self):
        model = WriterAndSolver(TOO_SHORT)
        with patch("rsi.pipeline.run_calls", wraps=run_calls) as checks:
            result = await execute(model, pipeline(), SOURCE)
        self.assert_revision(model, result, TOO_SHORT, "count", "needs at least five words")
        count_inputs = [call.args[1] for call in checks.await_args_list if call.args[0] == COUNT]
        self.assertEqual(count_inputs, [[[TOO_SHORT]], [[GOOD]]])
        self.assertEqual(result["usage"]["calls"], 4)

    async def test_tense_rejection_reruns_the_blind_solver_with_only_the_student_view(self):
        model = WriterAndSolver(WRONG_TENSE)
        with patch("rsi.pipeline.run_calls", wraps=run_calls) as checks:
            result = await execute(model, pipeline(), SOURCE)
        self.assert_revision(model, result, WRONG_TENSE, "check", "tense conflicts")
        solver_calls = [p for p in model.payloads if p["instruction"] == "Solve the question independently"]
        self.assertEqual(solver_calls, [
            {"instruction": "Solve the question independently",
             "sources": {"student": {"passage": SOURCE["passage"], "question": draft["question"]}}}
            for draft in (WRONG_TENSE, GOOD)
        ])
        check_inputs = [call.args[1] for call in checks.await_args_list if call.args[0] == CHECK]
        self.assertEqual(check_inputs, [[[WRONG_TENSE, "unknown"]], [[GOOD, "after sunset"]]])
        self.assertEqual(result["usage"]["calls"], 5)
        self.assertEqual(result["usage"]["input_tokens"], 35)
        self.assertEqual(result["usage"]["output_tokens"], 10)
        cost = result["usage"]["estimated_cost_range_usd"]
        self.assertAlmostEqual(cost["min"], 0.05)
        self.assertAlmostEqual(cost["max"], 0.10)

    async def test_second_rejection_at_a_different_check_fails_closed(self):
        model = WriterAndSolver(TOO_SHORT, revised=WRONG_TENSE)
        with self.assertRaises(PipelineExecutionError) as failure:
            await execute(model, pipeline(), SOURCE)
        self.assertEqual(failure.exception.step_id, "check")
        self.assertIn("tense conflicts", str(failure.exception))
        self.assertEqual(failure.exception.usage["calls"], 4)
        self.assertEqual(len(model.payloads), 4)
        self.assertNotIn("item", [row["id"] for row in failure.exception.trace])

    async def test_unlisted_check_failure_does_not_trigger_a_revision(self):
        attempt = pipeline()
        attempt["steps"][1]["revise_on_rejection"] = ["check"]
        model = WriterAndSolver(TOO_SHORT)
        with self.assertRaises(PipelineExecutionError) as failure:
            await execute(model, attempt, SOURCE)
        self.assertEqual(failure.exception.step_id, "count")
        self.assertEqual(failure.exception.usage["calls"], 2)
        self.assertEqual(len(model.payloads), 2)

    async def test_budget_stop_preserves_the_rejection_and_completed_calls_without_grading(self):
        model = WriterAndSolver(WRONG_TENSE)

        async def limited(role, payload):
            if "revision" in payload:
                raise BudgetExceeded("No requests left")
            return await model(role, payload)

        runs = await evaluate(limited, {}, pipeline(), [{"id": "case", "input": SOURCE}])
        row = runs["case"]
        self.assertEqual(row["error"], "No requests left")
        self.assertNotIn("grade", row)
        self.assertEqual(row["trace"][-1]["revision"]["check"], "check")
        self.assertEqual(row["usage"]["calls"], 3)
        self.assertEqual(arm_metrics(runs)["task_calls"], 3)

    async def test_revisions_can_reuse_a_frozen_plan_but_cannot_rewrite_a_frozen_draft(self):
        original = await execute(WriterAndSolver(GOOD), pipeline(), SOURCE)
        model = WriterAndSolver(TOO_SHORT)
        result = await execute(model, pipeline(), SOURCE, reuse_prefix=original["trace"][:1])
        self.assert_revision(model, result, TOO_SHORT, "count", "needs at least five words")
        self.assertTrue(result["trace"][0]["reused"])
        self.assertEqual(result["usage"]["calls"], 3)
        prefix = deepcopy(original["trace"][:2])
        prefix[-1]["output"] = TOO_SHORT
        model = WriterAndSolver(TOO_SHORT)
        with self.assertRaises(PipelineExecutionError) as failure:
            await execute(model, pipeline(), SOURCE, reuse_prefix=prefix)
        self.assertEqual(failure.exception.step_id, "count")
        self.assertEqual(model.payloads, [])

    def test_invalid_revision_configuration(self):
        for options in (
            {"revise_on_rejection": []},
            {"revise_on_rejection": "count"},
            {"revise_on_rejection": ["count", "count"]},
            {"revise_on_rejection": ["unknown"]},
            {"revise_on_rejection": ["plan"]},
            {"revise_on_rejection": ["solve"]},
            {"samples": 2},
            {"each": "input"},
        ):
            with self.subTest(options=options):
                invalid = pipeline()
                invalid["steps"][1].update(options)
                with self.assertRaises(ValueError):
                    validate_pipeline(invalid)

        invalid = pipeline()
        invalid["steps"][2]["sources"] = ["input"]
        with self.assertRaises(ValueError):
            validate_pipeline(invalid)

        invalid = pipeline()
        invalid["steps"][0]["revise_on_rejection"] = ["count"]
        with self.assertRaises(ValueError):
            validate_pipeline(invalid)
