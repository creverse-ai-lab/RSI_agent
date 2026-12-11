import unittest
from unittest.mock import AsyncMock, patch

from rsi.reliability import check_grade, readiness, repeat_status, verify_pair


def run(output, score, label):
    return {"output": output, "grade": {"score": score, "readiness": label, "reason": "checked", "violations": []}}


class ReliabilityTest(unittest.IsolatedAsyncioTestCase):
    spec = {"metric": "semantic", "rubric_version": 2}
    case = {"id": "dev", "input": {"request": "summarize"}, "expected": "reference", "review": "internal evidence"}

    async def verify(self, call):
        return await verify_pair(call, self.spec, self.case, run("poor", 0.2, "edit"), run("better", 0.7, "edit"))

    async def test_two_editable_outputs_can_have_reproducible_preference(self):
        call = AsyncMock(side_effect=lambda role, p: {
            "winner": "A" if p["A"] == "better" else "B", "A": "edit", "B": "edit", "reason": "more complete"})
        result = await self.verify(call)
        self.assertEqual(result["status"], "stable")
        self.assertEqual(result["orders"]["reverse"]["winner"], "after")
        self.assertFalse(result["readiness_flips"])
        payloads = [args.args[1] for args in call.await_args_list]
        self.assertEqual([(p["A"], p["B"]) for p in payloads], [("poor", "better"), ("better", "poor")])
        self.assertTrue(all(set(p) == {"mode", "input", "spec", "expected", "A", "B"} for p in payloads))

    async def test_winner_flip_and_absolute_flip_are_independent(self):
        prefer_first = {"winner": "A", "A": "edit", "B": "edit", "reason": "preference"}
        result = await self.verify(AsyncMock(return_value=prefer_first))
        self.assertEqual(result["status"], "unstable")
        self.assertTrue(result["winner_flipped"])
        self.assertEqual(result["readiness_flips"], [])
        call = AsyncMock(side_effect=[{**prefer_first, "winner": "B", "B": "ready"}, prefer_first])
        result = await self.verify(call)
        self.assertFalse(result["winner_flipped"])
        self.assertEqual(result["readiness_flips"], ["after"])
        self.assertFalse(result["score_conflict"])

    async def test_agreement_across_orders_can_still_contradict_original_grades(self):
        call = AsyncMock(side_effect=lambda role, p: {"winner": "A" if p["A"] == "poor" else "B",
                                                     "A": "ready", "B": "ready", "reason": "evidence"})
        result = await self.verify(call)
        self.assertEqual(result["status"], "unstable")
        self.assertFalse(result["winner_flipped"])
        self.assertEqual(result["readiness_conflicts"], ["before", "after"])
        self.assertTrue(result["score_conflict"])

    async def test_failed_order_is_incomplete_evidence(self):
        for failure in [RuntimeError("budget exhausted"), {"winner": "candidate"}]:
            with self.subTest(failure=failure):
                call = AsyncMock(side_effect=[{"winner": "B", "A": "edit", "B": "edit", "reason": "checked"}, failure])
                result = await self.verify(call)
                self.assertEqual(result["status"], "error")
                self.assertIn("error", result["orders"]["reverse"])
                self.assertEqual(result["orders"]["forward"]["winner"], "after")

    async def test_supported_tie_requires_equal_scores_and_both_orders(self):
        tie = {"winner": "tie", "A": "edit", "B": "edit", "reason": "Same material omission."}
        result = await verify_pair(AsyncMock(return_value=tie), self.spec, self.case,
                                   run("first", 0.7, "edit"), run("second", 0.7, "edit"))
        self.assertEqual(result["status"], "stable")
        self.assertEqual((await self.verify(AsyncMock(return_value=tie)))["status"], "unstable")

    async def test_one_undecidable_order_holds_even_at_equal_scores(self):
        tie = {"winner": "tie", "A": "edit", "B": "edit", "reason": "Same material omission."}
        for gap in ({**tie, "winner": "indeterminate"}, {**tie, "A": "unscorable"}):
            with self.subTest(gap=gap):
                call = AsyncMock(side_effect=[tie, {**gap, "reason": "Which deadline applies?"}])
                result = await verify_pair(call, self.spec, self.case,
                                           run("first", 0.7, "edit"), run("second", 0.7, "edit"))
                self.assertEqual(result["status"], "inconclusive")
                self.assertIn("reverse: Which deadline applies?", result["reason"])
                self.assertEqual(result["orders"]["forward"]["winner"], "tie")

    async def test_single_grade_gap_carries_the_question_without_pair_calls(self):
        call = AsyncMock()
        known = run("first", 0.7, "edit")
        unknown = run("second", None, "unscorable")
        unknown["grade"]["evidence_gaps"] = ["Which version is current?"]
        result = await verify_pair(call, self.spec, self.case, known, unknown)
        self.assertEqual(result, {"status": "inconclusive", "reason": "Which version is current?"})
        missing = await verify_pair(call, self.spec, self.case, known, {"output": "second"})
        self.assertEqual(missing["status"], "error")
        call.assert_not_awaited()

    async def test_deterministic_and_identical_outputs_avoid_pair_calls(self):
        call = AsyncMock()
        before = run("same", 0.7, "edit")
        after = run("same", 0.7, "ready")
        result = await verify_pair(call, self.spec, self.case, before, after)
        self.assertEqual(result["status"], "unstable")
        self.assertEqual((await verify_pair(call, self.spec, self.case, before, before))["status"], "stable")
        self.assertEqual((await verify_pair(call, {"metric": "exact"}, self.case, before, after))["status"], "stable")
        failed = {**before, "execution_error": "invalid pipeline output"}
        self.assertEqual((await verify_pair(call, self.spec, self.case, failed, after))["status"], "stable")
        call.assert_not_awaited()

    async def test_pair_keeps_execution_aligned_when_deliverables_are_identical(self):
        before = {**run("same", 0.7, "edit"), "trace": []}
        solve = {"id": "solve", "op": "llm", "sources": ["input", "public"], "output": {"matrix": []}}
        after = {**run("same", 1, "ready"), "trace": [
            {"id": "solve", "op": "llm", "inputs": {"input": "private", "public": "question"},
             "output": solve["output"], "arg": "internal instruction"}]}

        def judge(role, payload):
            labels = {arm: "ready" if payload["execution"][arm] else "edit" for arm in ("A", "B")}
            return {**labels, "winner": next(arm for arm in labels if labels[arm] == "ready"),
                    "reason": "The review ran."}

        call = AsyncMock(side_effect=judge)
        result = await verify_pair(call, self.spec, self.case, before, after)
        self.assertEqual(result["status"], "stable")
        self.assertEqual([args.args[1]["execution"] for args in call.await_args_list],
                         [{"A": [], "B": [solve]}, {"A": [solve], "B": []}])

    async def test_evaluation_and_rescore_pass_only_observed_execution_evidence(self):
        from rsi.workflow import evaluate, rescore_outputs

        solve = {"id": "solve", "op": "llm", "output": [[True]], "source_order": ["public"],
                 "arg": "internal prompt", "grade": {"score": 0}}
        item = {"id": "item", "op": "code", "output": "same", "source_order": ["public", "solve"],
                "arg": "internal implementation"}
        skipped = {"id": "optional", "op": "llm", "output": "fallback", "calls": 0, "skipped": True}
        empty = {"id": "fanout", "op": "code", "output": [], "each": "empty"}
        def fields(row):
            return {**{k: row[k] for k in ("id", "op", "output")}, "sources": row["source_order"]}
        result = {"output": "same", "trace": [skipped, solve, empty, item]}
        call = AsyncMock(return_value=run("same", 1, "ready")["grade"])
        with patch("rsi.workflow.execute", new=AsyncMock(return_value=result)):
            evaluated = await evaluate(call, self.spec, {}, [self.case])
        self.assertEqual(call.await_args.args[1]["execution"], [fields(solve), fields(item)])

        call.reset_mock()
        arms = {"original": {"pipeline": {}, "runs": evaluated},
                "duplicate": {"pipeline": {}, "runs": evaluated},
                "changed": {"pipeline": {}, "runs": {self.case["id"]: {**result, "trace": [item]}}}}
        rescored = await rescore_outputs(call, self.spec, [self.case], arms)
        self.assertEqual([args.args[1]["execution"] for args in call.await_args_list],
                         [[fields(solve), fields(item)], [fields(item)]])
        self.assertEqual(rescored["original"]["runs"], rescored["duplicate"]["runs"])

    async def test_saved_conditional_steps_retain_execution_disposition(self):
        from rsi.pipeline import execute
        from rsi.reliability import grading_evidence

        gate = {"id": "solve", "op": "llm", "sources": ["input"], "arg": "Check the input",
                "when": {"on": "input", "test": "enabled", "else": "input"}}
        tail = {"id": "item", "op": "select", "sources": ["solve"], "arg": "value"}
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                source = {"enabled": enabled, "value": "fallback"}
                call = AsyncMock(return_value={"output": {"value": "reviewed"}})
                saved = await execute(call, {"steps": [gate]}, source)
                result = await execute(call, {"steps": [gate, tail]}, source, reuse_prefix=saved["trace"])
                evidence = grading_evidence(result)
                self.assertEqual([row["id"] for row in evidence], ["solve", "item"] if enabled else ["item"])
                if enabled:
                    self.assertTrue(evidence[0]["reused"])

    def test_validate_grade_and_handle_old_checkpoints(self):
        old = {"score": 1, "reason": "complete", "violations": []}
        self.assertEqual(readiness(check_grade(old)), "ready")
        self.assertEqual(readiness({**old, "score": 0.7}), "edit")
        self.assertEqual(readiness({**old, "score": 0, "violations": ["execution_failed"]}), "invalid")
        for wrong in [{"readiness": "Ready"}, {"readiness": "unscorable"}, {"violations": [{}]}]:
            with self.assertRaises(ValueError):
                check_grade({**old, **wrong})
        first = {**old, "score": 0.5, "readiness": "edit", "violations": ["G1", "G2"]}
        self.assertEqual(repeat_status(first, {**first, "reason": "rephrased", "violations": ["G2", "G1"]}), "stable")
        self.assertEqual(repeat_status(first, {**first, "readiness": "invalid"}), "unstable")


class StabilityLevelTest(unittest.IsolatedAsyncioTestCase):
    """Found by the feature scenarios: label differences that change no decision blocked correct repairs."""

    async def test_edit_versus_invalid_on_the_discarded_output_is_not_instability(self):
        from rsi.reliability import verify_pair
        spec = {"metric": "semantic", "guide": "Return the catalog name."}
        before = {"output": "Aquaflo Pro", "grade": {"score": 0, "readiness": "invalid", "violations": ["G1"], "reason": "r"}}
        after = {"output": "AquaFlow Pro 2", "grade": {"score": 1, "readiness": "ready", "violations": [], "reason": "r"}}

        def judge(label_for_old):
            async def call(role, payload):
                old_is_a = payload["A"] == "Aquaflo Pro"
                return {"winner": "B" if old_is_a else "A", "reason": "the catalog name wins",
                        "A": label_for_old if old_is_a else "ready", "B": "ready" if old_is_a else label_for_old}
            return call
        result = await verify_pair(judge("edit"), spec, {"input": {}}, before, after)
        self.assertEqual(result["status"], "stable")
        # Calling the discarded output ready would change the decision, so that still counts.
        result = await verify_pair(judge("ready"), spec, {"input": {}}, before, after)
        self.assertEqual(result["status"], "unstable")

    def test_compact_json_excerpt_is_found_in_a_structured_value(self):
        from rsi.cases import evidence_at
        row = {"id": "pick", "output": {"family": "Kim"}}
        self.assertEqual(evidence_at(row, {"path": ["output"], "excerpt": '{"family":"Kim"}'})["excerpt"], '{"family":"Kim"}')
        self.assertEqual(evidence_at(row, {"path": ["output"], "excerpt": '"family": "Kim"'})["path"], ["output"])
        with self.assertRaises(ValueError):
            evidence_at(row, {"path": ["output"], "excerpt": '{"family":"Lee"}'})
