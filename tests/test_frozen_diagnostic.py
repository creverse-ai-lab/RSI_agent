import copy
import json
import unittest
from unittest.mock import AsyncMock

from rsi.choice_context import _window
from rsi.choice_context import check_intervention as marker_move
from rsi.diagnostics import run_frozen_diagnostic, validate_diagnostic


PROJECT = {
    "guide": "Require dispersed clues. Confirm that the key is supported.",
    "diagnostic_criteria": {"difficulty": "Require dispersed clues.", "key": "Confirm that the key is supported."},
    "pipeline": {"steps": [{"id": "edit"}]},
    "frozen_diagnostic": {
        "id": "local-context", "kind": "choice_context", "description": "Check local clue sufficiency.",
        "depends_on": ["difficulty"], "text_field": "passage", "answer_field": "key",
        "options_field": "choices", "marker": "____", "radius": 1, "repair_step": "edit",
        "repair_hint": "Test moving the marker."
    }
}
CONFIG = PROJECT["frozen_diagnostic"]
ITEM = {
    "passage": "Distant hidden context.   A nearby clue. The marker is ____. This clue settles it. More detail later.",
    "choices": ["sustain it", "end it", "delay it"], "key": 2,
    "explanation": "Private rationale.", "reference": "Private answer.",
}
LOCAL = "A nearby clue. The marker is ____. This clue settles it."


def grounded(role, payload):
    assert role == "TASK"
    options = payload["sources"]["choices"]
    return {"output": {"choice": options.index("end it") + 1, "rival": options.index("sustain it") + 1,
                       "quote": "This clue settles it.", "rival_excerpt": "sustain",
                       "reason": "The clue establishes termination; sustaining would require continuation."}}


class DiagnosticTests(unittest.IsolatedAsyncioTestCase):
    def test_legacy_manifest_and_valid_project(self):
        validate_diagnostic({})
        validate_diagnostic(PROJECT)
        for field, value in [("depends_on", ["missing"]), ("depends_on", []), ("kind", "import_project_code"),
                             ("text_field", "key"), ("radius", True), ("marker", " "),
                             ("require_marker_move", 1), ("allow_punctuation_spacing", "yes")]:
            invalid = {**PROJECT, "frozen_diagnostic": {**CONFIG, field: value}}
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_diagnostic(invalid)
        with self.assertRaises(ValueError):
            validate_diagnostic({**PROJECT, "diagnostic_criteria": {"difficulty": "Not in guide"}})

    def test_marker_move_restores_the_same_source_and_rejects_cosmetic_edits(self):
        config = {**CONFIG, "require_marker_move": True}
        before = {"passage": "Here ____ first. Then jump.", "choices": ["stop", "walk"], "key": 2}
        after = {"passage": "Here  walk\nfirst. Then ____.", "choices": ["jump", "walk"], "key": 1}
        self.assertTrue(marker_move(config, before, after)["passed"])
        self.assertTrue(marker_move(CONFIG, before, None)["passed"])
        for change in [dict(before), {**before, "passage": "Here\n  ____ first. Then jump."},
                       {**before, "choices": ["walk first", "stop"], "key": 1, "passage": "Here ____. Then jump."},
                       {**after, "passage": "Here walkfirst. Then ____."},
                       {**after, "passage": "Here ____ first. Then ____."}, {**after, "key": True},
                       {**after, "key": 0}, {**after, "choices": ["jump", "jump"]}, {}]:
            with self.subTest(change=change):
                self.assertFalse(marker_move(config, before, change)["passed"])

        spaced = {**after, "passage": "Here walk first . Then ____."}
        self.assertFalse(marker_move(config, before, spaced)["passed"])
        relaxed = {**config, "allow_punctuation_spacing": True}
        self.assertTrue(marker_move(relaxed, before, spaced)["passed"])
        for altered in ("Here walkfirst . Then ____.", "Here walk first ! Then ____."):
            self.assertFalse(marker_move(relaxed, before, {**after, "passage": altered})["passed"])

    def test_first_person_pronoun_ends_a_sentence(self):
        text = "The decisive exception is stated here. So am I. The marker is ____. A decoy follows. Tail."
        self.assertEqual(_window(text, "____", 1), "So am I. The marker is ____. A decoy follows.")

    async def test_support_uses_blind_fixed_views_and_permutation(self):
        old = copy.deepcopy(ITEM)
        call = AsyncMock(side_effect=grounded)
        report = await run_frozen_diagnostic(call, CONFIG, ITEM)
        self.assertEqual(report["status"], "supported")
        self.assertEqual(report["views"]["local"], LOCAL)
        self.assertEqual(ITEM, old)
        self.assertEqual(len(report["trials"]), 4)
        for trial, args in zip(report["trials"], call.await_args_list, strict=True):
            role, payload = args.args
            self.assertEqual(role, "TASK")
            self.assertEqual(set(payload["sources"]), {"passage", "choices", "marker"})
            self.assertNotIn("Private", json.dumps(payload))
            self.assertEqual(trial["choice"], ITEM["key"])
            self.assertEqual(trial["rival"], 1)
            self.assertEqual(payload["sources"]["choices"], [ITEM["choices"][i-1] for i in trial["choice_order"]])
        self.assertNotEqual(report["trials"][0]["choice_order"], report["trials"][1]["choice_order"])

    async def test_single_correct_local_guess_does_not_support_repair(self):
        def biased(role, payload):
            reply = grounded(role, payload)
            if payload["sources"]["passage"] == LOCAL and payload["sources"]["choices"] != ITEM["choices"]:
                reply["output"].update(choice=None, rival=None, reason="Insufficient.")
            return reply
        report = await run_frozen_diagnostic(AsyncMock(side_effect=biased), CONFIG, ITEM)
        self.assertEqual(report["status"], "inconclusive")

    async def test_judges_need_passage_quotes_for_their_direction(self):
        local = {"path": ["views", "local"], "quote": "A nearby clue."}
        remote = {"path": ["views", "full"], "quote": "Distant hidden context."}
        vote = {"path": ["trials", 0, "reason"], "quote": "The clue establishes termination"}
        for direction, citations, expected in [
                ("supported", [vote], "inconclusive"), ("supported", [local], "supported"),
                ("not_supported", [local], "inconclusive"),
                ("not_supported", [local, {**local, "path": ["views", "full"]}], "inconclusive"),
                ("not_supported", [local, remote], "not_supported")]:
            def solve(role, payload):
                if role == "DIAGNOSTIC_JUDGE":
                    ev = payload["evidence"]
                    self.assertEqual(set(ev), {"views", "choices", "trials"})
                    self.assertNotIn("Private", json.dumps(ev))
                    self.assertTrue(all("matched" not in trial and "key" not in trial for trial in ev["trials"]))
                    return {"status": direction, "reason": "The citations address the contrast.",
                            "citations": citations, "request_verification": False}
                reply = grounded(role, payload)
                if direction == "not_supported":
                    src = payload["sources"]
                    if src["passage"] == LOCAL:
                        reply["output"] = {"choice": None, "rival": None, "reason": "The exception is missing.",
                                           "alternatives": [src["choices"].index(ITEM["choices"][i]) + 1 for i in (0, 1)],
                                           "quote": local["quote"]}
                    else:
                        reply["output"]["quote"] = remote["quote"]
                return reply
            with self.subTest(direction=direction, citations=citations):
                config = {**CONFIG, "judgment": {"criterion": CONFIG["description"]}}
                report = await run_frozen_diagnostic(AsyncMock(side_effect=solve), config, ITEM)
                self.assertEqual(report["status"], expected)

    async def test_grounding_and_order_checks(self):
        for kind in ("hallucinated", "blank", "competitor", "letter", "short", "ambiguous",
                     "partial_rival", "shared_rival", "switched_rival", "different_cue", "wrong_full", "error"):
            def discrepant(role, payload):
                result = grounded(role, payload)
                src = payload["sources"]
                if src["choices"] != ITEM["choices"] and src["passage"] == LOCAL:
                    if kind == "hallucinated":
                        result["output"]["quote"] = "This was not in the source"
                    if kind == "blank":
                        result["output"]["quote"] = "____"
                    if kind == "competitor":
                        result["output"]["rival_excerpt"] = "invented"
                    if kind in ("letter", "short", "ambiguous"):
                        result["output"]["quote"] = {"letter": "A", "short": "The", "ambiguous": "clue"}[kind]
                    if kind == "partial_rival":
                        result["output"]["rival_excerpt"] = "ain"
                    if kind == "shared_rival":
                        result["output"]["rival_excerpt"] = "it"
                    if kind == "switched_rival":
                        result["output"].update(rival=src["choices"].index("delay it") + 1, rival_excerpt="delay")
                    if kind == "different_cue":
                        result["output"]["quote"] = "A nearby clue."
                    if kind == "error":
                        raise RuntimeError("service error")
                if kind == "wrong_full" and src["passage"] != LOCAL:
                    result["output"].update(choice=None, rival=None)
                return result
            with self.subTest(kind=kind):
                report = await run_frozen_diagnostic(AsyncMock(side_effect=discrepant), CONFIG, ITEM)
                self.assertEqual(report["status"], "inconclusive")
                self.assertEqual(len(report["trials"]), 4)

    async def test_short_contrastive_cue_can_be_anchored_in_context(self):
        item = {**ITEM, "passage": ITEM["passage"].replace("This clue settles it.", "They did not continue."),
                "choices": ["not closed", "closed", "unknown"]}
        def solve(role, payload):
            choices = payload["sources"]["choices"]
            return {"output": {"choice": choices.index("closed") + 1, "rival": choices.index("not closed") + 1,
                               "quote": "did not continue", "rival_excerpt": "not",
                               "reason": "Discontinuation supports closure and rules out staying open."}}
        result = await run_frozen_diagnostic(AsyncMock(side_effect=solve), CONFIG, item)
        self.assertEqual(result["status"], "supported")

    async def test_negative_finding_requires_corroborated_contrast_and_extra_evidence(self):
        for variant in ("bare", "full_uses_local", "wrong_unrelated", "abstain", "wrong_same_contrast"):
            def selective(role, payload):
                reply = grounded(role, payload)
                src = payload["sources"]
                options = src["choices"]
                if src["passage"] == LOCAL:
                    if variant.startswith("wrong"):
                        rival = "delay it" if variant == "wrong_unrelated" else "end it"
                        reply["output"].update(choice=options.index("sustain it")+1, rival=options.index(rival)+1,
                                               rival_excerpt=rival)
                    else:
                        reply["output"] = {"choice": None, "rival": None, "reason": "The exception is missing."}
                        if variant != "bare":
                            reply["output"].update(quote="A nearby clue.", alternatives=[
                                options.index("sustain it")+1, options.index("end it")+1])
                elif variant != "full_uses_local":
                    reply["output"]["quote"] = "Distant hidden context."
                return reply
            with self.subTest(variant=variant):
                result = await run_frozen_diagnostic(AsyncMock(side_effect=selective), CONFIG, ITEM)
                expected = "not_supported" if variant in ("abstain", "wrong_same_contrast") else "inconclusive"
                self.assertEqual(result["status"], expected)

    async def test_invalid_item_budget_and_identical_views_do_not_call_solver(self):
        async def unused(*args):
            self.fail("A blind trial should not have started")
        for patch in [{"passage": "Only ____ here."}, {"passage": "_____ plus ____ twice."},
                      {"choices": ["dupe", "dupe"]}, {"key": True}]:
            with self.subTest(patch=patch):
                report = await run_frozen_diagnostic(unused, CONFIG, {**ITEM, **patch})
                self.assertEqual(report["status"], "inconclusive")
        unused.remaining = 3
        report = await run_frozen_diagnostic(unused, CONFIG, ITEM)
        self.assertEqual(report["status"], "inconclusive")
        self.assertTrue(report["incomplete"])
