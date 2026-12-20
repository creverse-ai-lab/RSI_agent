"""A response that never arrived complete is no rejected repair and cannot decide a module change."""
import json
import os
import unittest
from copy import deepcopy
from unittest import mock

from rsi import model
from rsi.model import AzureModel
from rsi.reliability import grade_output
from rsi.v2 import _inherited, _interrupted
from tests.test_v2_modules import JOINT, LATEST, ORDER_BENCH, ORDER_USER, USER, Marks, Orders, project, propose, run

ENV = {"AZURE_OPENAI_ENDPOINT": "https://example.invalid", "AZURE_OPENAI_API_KEY": "test"}


def reply(**body):
    return {"model": "test", "status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}], **body}


class TransportTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_response_without_usable_content_did_not_complete(self):
        text = lambda raw: [{"type": "message", "content": [{"type": "output_text", "text": raw}]}]
        bodies = {"incomplete": reply(status="incomplete"), "other model": reply(model="other"),
                  "refusal": reply(output=[{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]),
                  "empty": reply(output=[]), "broken JSON": reply(output=text("{")),
                  "not an object": reply(output=text("[]")), "no body": None, "no output": reply(output=None),
                  "no model": reply(model=None), "no text": reply(output=[{"type": "message", "content": [
                      {"type": "output_text"}]}]),
                  "body is not JSON": json.JSONDecodeError("Expecting value", "<html>", 0)}
        for name, body in bodies.items():
            effect = {"side_effect": body} if isinstance(body, Exception) else {"return_value": body}
            with self.subTest(name), mock.patch.dict(os.environ, ENV), mock.patch("rsi.model._post", **effect), \
                    self.assertRaises(model.IncompleteResponse) as failure:
                await AzureModel(model="test", max_calls=1)("R7", {})
            # Read as a failed request where one is told from a rejected reply, and still asked again by R9.
            self.assertIsInstance(failure.exception, RuntimeError)
            self.assertIsInstance(failure.exception, ValueError)
        with mock.patch.dict(os.environ, ENV), mock.patch("rsi.model._post", return_value=reply()):
            self.assertEqual(await AzureModel(model="test", max_calls=1)("R7", {}), {})

    async def test_an_unusable_grade_reply_is_still_asked_for_once_more(self):
        sent = []

        async def call(role, p):
            sent.append(p)
            if len(sent) == 1:
                model._content({"model": "test", "status": "incomplete"}, "test")
            return {"score": 1, "readiness": "ready", "reason": "matches", "violations": []}
        grade = await grade_output(call, {"metric": "judge", "guide": "g"}, {"input": "a"}, "a")
        self.assertEqual((grade["score"], ["response_format_error" in p for p in sent]), (1, [False, True]))


class IncompleteArmTest(unittest.IsolatedAsyncioTestCase):
    async def benchmark(self, fail):
        made = []

        class Even(Orders):
            """On the META task i1 collapses the doubled dash and i2 declines, so the order of the plans cannot matter."""

            async def __call__(self, role, p):
                if role == "R7" and p.get("mode") == "patch":
                    key = p["authorized_item"]["id"]
                    # The second benchmark client is the current arm.
                    if fail and key == "i1" and made[1:] and self is made[1] and not getattr(self, "failed", False):
                        self.failed = True
                        model._content({"model": "test", "status": "incomplete"}, "test")
                    if key == "i2":
                        return {"edits": [], "check": "marks", "reason": "nothing to change"}
                    before = p["pipeline"]["steps"][1]
                    return {"edits": [{"index": 1, "before": before, "after": {**before, "arg": json.dumps(["--", "-"])}}],
                            "check": "marks", "reason": "collapse the dash"}
                return await super().__call__(role, p)

        def arm():
            made.append(Even())
            return made[-1]

        record, _, _ = await run(Orders, propose("planning", LATEST), ORDER_USER, [ORDER_BENCH], arm=arm)
        [change] = record["checkpoint"]["v2"]["changes"]
        return change, made

    async def test_equal_arms_tie(self):
        change, _ = await self.benchmark(fail=False)
        self.assertNotEqual(change["status"], "adopted")
        self.assertEqual(change["benchmark"][0]["status"], "tie")

    async def test_an_incomplete_proposal_in_one_arm_adopts_nothing(self):
        change, made = await self.benchmark(fail=True)
        self.assertTrue(made[1].failed)
        self.assertNotEqual(change["status"], "adopted")
        self.assertNotIn(change["benchmark"][0]["status"], ("improved", "tie"))
        self.assertIn("interrupted", change["benchmark"][0]["decisions"])


class RedesignArmTest(unittest.IsolatedAsyncioTestCase):
    """A redesign or a candidate measurement that one arm lost after the arms parted is no verdict on that arm's code."""

    async def benchmark(self, revise, fail):
        made = []

        class Rescue(Orders):
            async def __call__(self, role, p):
                current = made[1:] and self is made[1]
                if role == "R7" and p.get("mode") == "redesign":
                    if fail == "redesign" and current:
                        model._content({"model": "stub", "status": "incomplete"}, "stub")
                    if revise:
                        plan = {"steps": [{"id": "revised", "op": "llm", "arg": "normalize doubled dashes",
                                           "sources": ["input"]}]}
                    else:
                        plan = deepcopy(p["pipeline"])
                        plan["steps"][1]["arg"] = json.dumps(["--", "-"])
                    return {"pipeline": plan, "changes": ["x"], "check": "x", "reason": "x"}
                if role == "TASK" and p.get("instruction") == "normalize doubled dashes":
                    if fail == "task" and current:
                        raise RuntimeError("service unavailable")
                    return {"output": p["sources"]["input"]["text"].replace("--", "-")}
                return await super().__call__(role, p)

        def arm():
            made.append(Rescue())
            return made[-1]

        record, _, _ = await run(Orders, propose("planning", LATEST), ORDER_USER, [{**ORDER_BENCH, "redesign": True}],
                                 arm=arm)
        [change] = record["checkpoint"]["v2"]["changes"]
        return change

    async def test_equal_redesigns_tie(self):
        for revise in (False, True):
            with self.subTest(revise=revise):
                change = await self.benchmark(revise, None)
                self.assertEqual(change["benchmark"][0]["status"], "tie")
                self.assertNotEqual(change["status"], "adopted")

    async def test_a_redesign_or_candidate_lost_in_one_arm_adopts_nothing(self):
        for revise, fail in ((False, "redesign"), (True, "redesign"), (True, "task")):
            with self.subTest(revise=revise, fail=fail):
                change = await self.benchmark(revise, fail)
                self.assertNotEqual(change["status"], "adopted")
                self.assertNotIn(change["benchmark"][0]["status"], ("improved", "tie"))
                self.assertIn("interrupted", change["benchmark"][0]["decisions"])


    def test_a_loss_both_arms_received_before_they_parted_is_not_their_own(self):
        lost = {"comparison": {"pairs": {"dev-0": {"error": "service unavailable"}}}}
        graded = {"comparison": {"pairs": {"dev-0": {"delta": 0}}}}
        # Selection parts after the redesign and the candidates, so both arms start with them.
        start = {"rounds": [], "cases": [], "redesign": {"incomplete": True}, "few_shot": {"incomplete": True},
                 "candidates": {"shared": lost, "fine": graded}}
        rounds = [{"round": 1, "cases": [], "redesign": {"incomplete": True}, "few_shot": {"incomplete": True},
                   "candidates": {"shared": lost, "fine": graded, "own": lost}}]
        self.assertEqual(_interrupted(rounds, _inherited(start, None)), ["r1:candidate/own"])
        self.assertEqual(_interrupted(rounds, _inherited({"rounds": []}, None)),
                         ["r1:candidate/own", "r1:candidate/shared", "r1:few_shot", "r1:redesign"])
        # A case named like a redesign is still a case.
        self.assertEqual(_interrupted(rounds, {(1, "redesign")}),
                         ["r1:candidate/own", "r1:candidate/shared", "r1:few_shot", "r1:redesign"])
        # Design runs lost before the arms parted stay cached, and a later round on that pipeline reports them again.
        start["design_runs"] = {"pipeline_id": "p", "runs": {"design-0": {"error": "service unavailable"}}}
        later = [{"round": 2, "cases": [], "few_shot": {"incomplete": True}, "exploration_baseline": base}
                 for base in ("p", "q")]
        self.assertEqual(_interrupted(later, _inherited(start, None)), ["r2:few_shot"])
        start["design_runs"]["runs"] = {"design-0": {"output": "x", "grade": {"score": 0}}}
        self.assertEqual(_interrupted(later, _inherited(start, None)), ["r2:few_shot", "r2:few_shot"])


class PairCheckArmTest(unittest.IsolatedAsyncioTestCase):
    """A blind pair check that one arm lost after the arms parted withholds that candidate, and is no verdict."""

    async def benchmark(self, lose):
        made = []

        class Lossy(Marks):
            async def __call__(self, role, p):
                # The second benchmark client is the current arm.
                if (lose and made[1:] and self is made[1] and role == "R9" and p.get("mode") == "pair"
                        and "e-" in (p["A"], p["B"])):
                    raise RuntimeError("connection reset")
                return await super().__call__(role, p)

        def arm():
            made.append(Lossy())
            return made[-1]
        bench = {**project("bench-sem", ["e--", "f.."], ["g--"]), "metric": "semantic", "weights": {"G1": 1}}
        record, _, _ = await run(Marks, propose("composition", JOINT), USER, [bench], arm=arm)
        [change] = record["checkpoint"]["v2"]["changes"]
        return change

    async def test_equal_arms_tie(self):
        change = await self.benchmark(False)
        self.assertEqual((change["status"], change["benchmark"][0]["status"]), ("rejected", "tie"))

    async def test_a_pair_check_lost_in_one_arm_adopts_nothing(self):
        change = await self.benchmark(True)
        self.assertNotEqual(change["status"], "adopted")
        self.assertNotIn(change["benchmark"][0]["status"], ("improved", "tie"))
        self.assertIn("interrupted", change["benchmark"][0]["decisions"])

    def test_a_pair_check_lost_before_the_arms_parted_is_inherited(self):
        lost = {"dev-0": {"status": "error", "reason": "Could not complete both blind judgments."}}
        stable = {"dev-0": {"status": "stable", "reason": "agree"}}
        start = {"rounds": [], "cases": [], "candidates": {}, "evaluator_checks": {"shared": lost, "fine": stable}}
        rounds = [{"round": 1, "cases": [], "candidates": {},
                   "evaluator_checks": {"shared": lost, "fine": stable, "own": lost}}]
        self.assertEqual(_interrupted(rounds, _inherited(start, None)), ["r1:candidate/own"])
        self.assertEqual(_interrupted(rounds, _inherited({"rounds": []}, None)),
                         ["r1:candidate/own", "r1:candidate/shared"])


class FewShotArmTest(unittest.IsolatedAsyncioTestCase):
    """A design run that one arm lost after the arms parted is no verdict on that arm's code, whichever arm lost it."""

    async def benchmark(self, fail=None, arm_index=1, always=False):
        made = []

        class Rescue(Orders):
            """The first step copies its input, and collapses the doubled dash only once it is shown an example."""

            async def __call__(self, role, p):
                if role == "TASK" and p.get("instruction") == "copy text":
                    raw = p["sources"]["input"]["text"]
                    # The second benchmark client is the current arm, the first the proposed one.
                    if raw == "clean" and made[arm_index:] and self is made[arm_index]:
                        if fail == "request":
                            raise RuntimeError("network unavailable")
                        if fail == "incomplete":
                            model._content({"status": "incomplete", "model": "stub"}, "stub")
                        if fail == "wrong":
                            return {"output": "x"}
                    return {"output": raw.replace("--", "-") if p.get("examples") else raw}
                return await super().__call__(role, p)

        def arm():
            made.append(Rescue())
            return made[-1]

        bench = deepcopy(ORDER_BENCH)
        bench["pipeline"]["steps"][0].update(op="llm", arg="copy text")
        bench.update(design=[{"id": "sample", "input": {"text": "clean"}, "expected": "clean"}], redesign=False,
                     few_shot={"always": True} if always else True)
        record, _, _ = await run(Orders, propose("planning", LATEST), ORDER_USER, [bench], arm=arm)
        [change] = record["checkpoint"]["v2"]["changes"]
        return change

    async def test_equal_examples_tie(self):
        for always in (False, True):
            with self.subTest(always=always):
                change = await self.benchmark(always=always)
                self.assertEqual((change["status"], change["outcome"], change["benchmark"][0]["status"]),
                                 ("rejected", "no_gain", "tie"))

    async def test_a_design_run_lost_in_either_arm_adopts_nothing(self):
        # The proposed code leaves a selectable repair, so its arm tries examples only when told to always try them.
        for arm_index, name, always in ((1, "current", False), (0, "proposed", True)):
            for fail in ("request", "incomplete"):
                with self.subTest(arm=name, fail=fail):
                    change = await self.benchmark(fail, arm_index, always)
                    [row] = change["benchmark"]
                    self.assertNotEqual(change["status"], "adopted")
                    self.assertNotIn(row["status"], ("improved", "tie"))
                    self.assertEqual(row["decisions"]["interrupted"][name], ["r1:few_shot"])
                    shown = json.dumps(change)
                    self.assertFalse(any(text in shown for text in ("clean", "sample", "network")))

    async def test_a_wrong_design_output_is_graded_and_no_loss(self):
        change = await self.benchmark("wrong")
        self.assertEqual((change["status"], change["outcome"], change["benchmark"][0]["status"]),
                         ("adopted", "quality_improved", "improved"))
        self.assertNotIn("interrupted", change["benchmark"][0]["decisions"])

if __name__ == "__main__":
    unittest.main()
