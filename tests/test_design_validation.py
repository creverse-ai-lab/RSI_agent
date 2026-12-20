"""Held-out design validation: a pattern two design pairs happen to share is not made required on their word alone."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from rsi.axes import frozen_criteria
from rsi.contrast import NOT_VALIDATED, induce
from rsi.exposure import confirmation_exposure
from rsi.model import BudgetExceeded
from rsi.optimization_layers import _identities
from rsi.store import Store
from rsi.v2 import fingerprint, overlaps, run_v2
from rsi.workflow import build_graph, validate_manifest
from .test_contrast import ContrastFixture
from .test_workflow import RoleFixture

# Both accepted design outputs happen to start with "Dear"; only naming the order is why they were accepted.
DESIGN = [
    {"id": "d1", "input": "q1", "expected": "Dear team, order A-1 refund.", "rejected": [{"output": "Hi, a refund."}]},
    {"id": "d2", "input": "q2", "expected": "Dear team, order B-2 moved.", "rejected": [{"output": "Hello, it moved."}]},
]
VALIDATION = [
    {"id": "v1", "input": "hidden-q1", "expected": "Hi, order C-3 cancelled.", "rejected": [{"output": "Dear all, cancelled."}]},
    {"id": "v2", "input": "hidden-q2", "expected": "Order D-4 resent.", "rejected": [{"output": "Something was resent."}]},
    {"id": "v3", "input": "hidden-q3", "source_id": "v2", "expected": "Order E-5 held.", "rejected": [{"output": "Held."}]},
]
HIDDEN = ("hidden-q", "C-3", "D-4", "E-5", "v1", "v2", "v3")


def pattern(key, toward, quote):
    return ([{"id": f"{key}{n}", "case_id": case["id"], "property": toward, "accepted_quote": quote}
             for n, case in enumerate(DESIGN)],
            {"id": key, "preference": toward, "difference_ids": [f"{key}0", f"{key}1"],
             "toward": toward, "away_from": "does not", "uncertainty": ""})


ORDER, DEAR = pattern("P_order", "names the order", "order"), pattern("P_dear", "opens with Dear", "Dear")
REPLY = {"differences": [*ORDER[0], *DEAR[0]], "preferences": [ORDER[1], DEAR[1]]}


def rule(key, text):
    return "met" if (("rder " in text) if key == "P_order" else text.startswith('"Dear')) else "unmet"


class Calls:
    """R2 answers REPLY; R9 judges each output alone. Records every payload to check what was seen."""
    def __init__(self, verdict=rule, fail=None, remaining=None):
        self.verdict, self.fail, self.payloads = verdict, fail, []
        if remaining is not None:
            self.remaining = remaining

    async def __call__(self, role, payload):
        self.payloads.append((role, payload))
        if role == "R2":
            return json.loads(json.dumps(REPLY))
        assert role == "R9" and set(payload) == {"spec", "input", "expected", "output"} and payload["expected"] is None
        text = json.dumps(payload["output"])
        if self.fail and self.fail in text:
            raise RuntimeError("judge unavailable")
        statuses = {row["id"]: self.verdict(row["id"], text) for row in payload["spec"]["preferences"]}
        bad, gaps = "unmet" in statuses.values(), ["q"] if "cannot_assess" in statuses.values() else []
        return {"score": None if gaps else 0.5 if bad else 1, "readiness": "unscorable" if gaps else "edit" if bad else "ready",
                "reason": "r", "rubric_gaps": [], "evidence_gaps": gaps,
                "assessments": [{"id": k, "observation": "o", "status": v,
                                 **({"cause": "evidence", "question": "q"} if v == "cannot_assess" else {})}
                                for k, v in statuses.items()]}

    def r9(self, hidden):
        return [p for role, p in self.payloads if role == "R9" and str(p["input"]).startswith("hidden") == hidden]


class InduceValidationTest(unittest.IsolatedAsyncioTestCase):
    async def test_the_true_rule_stays_required_and_the_coincidence_becomes_a_preference(self):
        calls = Calls()
        rows, record = await induce(calls, DESIGN, VALIDATION)
        by_id = {row["id"]: row for row in rows}
        # The design pairs alone confirm both patterns; the held-out cases confirm only one.
        self.assertTrue(all(row["required"] for row in record["verification"]["patterns"]))
        self.assertEqual(record["required"], ["P_order"])
        self.assertNotIn("required", by_id["P_dear"])
        self.assertIn(NOT_VALIDATED, by_id["P_dear"]["uncertainty"])
        checked = {row["id"]: row for row in record["validation"]["patterns"]}
        self.assertEqual(checked["P_dear"], {"id": "P_dear", "required": False, "accepted_unmet": 3, "accepted_unjudged": 0,
                                             "rejected_unjudged": 0, "separated_sources": 0, "reason": "an accepted validation output does not meet it"})
        # v2 and v3 are one original item, so the order pattern separates two sources, not three.
        self.assertEqual((checked["P_order"]["required"], checked["P_order"]["separated_sources"]), (True, 2))
        self.assertEqual({k: record["validation"][k] for k in ("status", "cases", "outputs", "judged", "unjudged",
                                                                 "sources_with_rejected")},
                         {"status": "validated", "cases": 3, "outputs": 6, "judged": 6, "unjudged": 0, "sources_with_rejected": 2})
        # One blind grade per held-out output covering both patterns, never one per criterion.
        hidden = calls.r9(True)
        self.assertEqual(len(hidden), 6)
        self.assertTrue(all({row["id"] for row in p["spec"]["preferences"]} == {"P_order", "P_dear"} for p in hidden))
        self.assertTrue(all(set(row) == {"id", "preference", "scope", "toward", "away_from", "required"}
                            for p in hidden for row in p["spec"]["preferences"]))
        # Only those grades see held-out text; nothing about it reaches R2, the spec or the record.
        others = json.dumps([p for role, p in calls.payloads if role != "R9"] + calls.r9(False))
        public = json.dumps([rows, {k: v for k, v in record.items()}])
        for text in HIDDEN[:4]:
            self.assertNotIn(text, others)
            self.assertNotIn(text, public)
        self.assertNotIn('"v1"', public)

    async def test_without_validation_the_calls_and_record_are_as_before(self):
        calls = Calls()
        _, record = await induce(calls, DESIGN)
        self.assertEqual((record["required"], "validation" in record, len(calls.r9(False))), (["P_order", "P_dear"], False, 4))

    async def test_nothing_is_spent_when_no_pattern_passes_the_design_pairs(self):
        calls = Calls(verdict=lambda key, text: "unmet")
        _, record = await induce(calls, DESIGN, VALIDATION)
        self.assertEqual((record["validation"]["status"], calls.r9(True)), ("not_run", []))

    async def test_failed_design_patterns_never_reach_the_independent_judge(self):
        calls = Calls(verdict=lambda key, text: "unmet" if key == "P_dear" else rule(key, text))
        _, record = await induce(calls, DESIGN, VALIDATION)
        self.assertEqual(record["required"], ["P_order"])
        self.assertEqual(len(calls.r9(True)), 6)
        for request in calls.r9(True):
            self.assertEqual([row["id"] for row in request["spec"]["preferences"]], ["P_order"])

    async def test_only_real_references_and_measured_counts_support_a_pattern(self):
        class Noisy(Calls):
            async def __call__(self, role, payload):
                reply = await super().__call__(role, payload)
                if role == "R2":
                    order, dear = reply["preferences"]
                    order.update(id=" P_order ", support_ids=[{"id": "bogus"}, "not-a-case"])
                    order["difference_ids"].append(["invalid"])
                    dear.update(required=True, contrast_pairs=99, strength_cases=99, verified_pairs=99)
                    reply["differences"][-1]["case_id"] = ["d2"]
                return reply

        (order, dear), report = await induce(Noisy(), DESIGN, VALIDATION)
        self.assertEqual(report["required"], ["P_order"])
        self.assertEqual(order["support_ids"], ["d1", "d2"])
        self.assertEqual(dear["contrast_pairs"], 1)
        self.assertFalse({"required", "strength_cases", "verified_pairs"} & dear.keys())

    async def test_weak_or_incomplete_evidence_leaves_every_pattern_a_preference(self):
        cases = {
            # One held-out output cannot be graded: the whole pass is incomplete.
            "unjudged": (Calls(fail="Order D-4"), "1 validation output(s) could not be judged"),
            # Too few requests left to grade every held-out output: nothing is spent on it.
            "budget": (Calls(remaining=5), "too few requests left to judge every validation output"),
            # The grader abstains on an accepted held-out output.
            "abstained": (Calls(verdict=lambda key, text: "cannot_assess" if "C-3" in text else rule(key, text)), None),
        }
        for name, (calls, reason) in cases.items():
            with self.subTest(name):
                rows, record = await induce(calls, DESIGN, VALIDATION)
                self.assertEqual(record["required"], [])
                self.assertFalse(any(row.get("required") for row in rows))
                if reason:
                    self.assertEqual((record["validation"]["status"], record["validation"]["reason"]), ("incomplete", reason))
                    self.assertEqual(record["validation"]["judged"] + record["validation"]["unjudged"], 6)
                else:
                    order = record["validation"]["patterns"][0]
                    self.assertEqual(order["reason"], "an accepted validation output could not be judged")
                if name == "budget":
                    self.assertEqual(calls.r9(True), [])
        # One separating held-out source is not enough.
        single = [VALIDATION[0], *({**case, "rejected": [{"output": case["expected"] + " Again."}]} for case in VALIDATION[1:])]
        _, record = await induce(Calls(), DESIGN, single)
        order = record["validation"]["patterns"][0]
        self.assertEqual((order["required"], order["separated_sources"]), (False, 1))


    async def test_an_undecided_rejected_output_keeps_only_that_pattern_a_preference(self):
        # Three sources: v1, v2/v3 and v4. Without v1 the order pattern still separates two of them.
        validation = [*VALIDATION, {"id": "v4", "input": "hidden-q4", "expected": "Order F-6 sent.",
                                    "rejected": [{"output": "Sent."}]}]
        for status, required in (("cannot_assess", []), ("not_applicable", ["P_order"])):
            with self.subTest(status):
                verdict = lambda key, text: status if key == "P_order" and "Dear all" in text else rule(key, text)
                _, record = await induce(Calls(verdict), DESIGN, validation)
                order = record["validation"]["patterns"][0]
                self.assertEqual(record["required"], required)
                self.assertEqual((order["rejected_unjudged"], order["separated_sources"]),
                                 (int(status == "cannot_assess"), 2))
                if not required:
                    self.assertEqual(order["reason"], "a rejected validation output could not be judged")

    async def test_copies_of_one_item_under_other_ids_are_one_source(self):
        copy = {**DESIGN[0], "id": "d2"}  # the same input and the same accepted/rejected pair
        same_input = {**DESIGN[1], "input": "q1"}
        # d1 and d2 never share a field, but each shares one with d0.
        chain = [{**DESIGN[0], "source_id": "s"}, {**DESIGN[1], "input": "q0"}, {"id": "d0", "input": "q0", "source_id": "s",
                                                                                 "expected": "Dear team, order Z-9."}]
        for name, design in (("copy", [DESIGN[0], copy]), ("same input", [DESIGN[0], same_input]), ("chain", chain)):
            with self.subTest(name):
                rows, record = await induce(Calls(), design)
                self.assertEqual(({row["contrast_pairs"] for row in rows}, record["required"]), ({1}, []))
        # A held-out copy under another ID does not confirm a pattern a second time either.
        _, record = await induce(Calls(), DESIGN, [VALIDATION[1], {**VALIDATION[1], "id": "v9"}])
        order = record["validation"]["patterns"][0]
        self.assertEqual((record["required"], order["separated_sources"]), ([], 1))

    async def test_a_structured_source_id_names_one_original_item(self):
        for ids, pairs in ((["a", 1], {"k": "v"}), 2), ((["a", 1], ["a", 1]), 1):
            with self.subTest(ids):
                design = [{**case, "source_id": key} for case, key in zip(DESIGN, ids)]
                rows, record = await induce(Calls(), design)
                self.assertEqual({row["contrast_pairs"] for row in rows}, {pairs})
                self.assertEqual(record["required"], ["P_order", "P_dear"] if pairs == 2 else [])


def manifest(**changes):
    base = {"project": "p", "guide": "g", "metric": "semantic", "design": DESIGN,
            "dev": [{"id": "dev1", "input": "x", "expected": "y"}], "final": [{"id": "fin1", "input": "z", "expected": "w"}],
            "design_validation": VALIDATION}
    return {**base, **changes}


class ManifestTest(unittest.TestCase):
    def test_validation_cases_must_be_labelled_independent_and_from_two_sources(self):
        validate_manifest(manifest())
        bad = {
            "exact metric": manifest(metric="exact"),
            "empty": manifest(design_validation=[]),
            "not a list": manifest(design_validation={"v1": VALIDATION[0]}),
            "invalid design list": manifest(design=None),
            "one source": manifest(design_validation=[VALIDATION[1], VALIDATION[2]]),
            "no expected": manifest(design_validation=[{"id": "v0", "input": "h"}, *VALIDATION]),
            "rejected equals accepted": manifest(design_validation=[
                {"id": "v0", "input": "h", "expected": "a", "rejected": [{"output": "a"}]}, *VALIDATION]),
            "duplicate ID": manifest(design_validation=[{**VALIDATION[0], "id": "dev1"}, *VALIDATION[1:]]),
            "duplicate inside": manifest(design_validation=[*VALIDATION, VALIDATION[0]]),
            "shared input": manifest(design_validation=[{**VALIDATION[0], "input": "q1"}, *VALIDATION[1:]]),
            "shared source": manifest(design_validation=[{**VALIDATION[0], "source_id": "fin1"}, *VALIDATION[1:]]),
            "frozen control": manifest(frozen_controls=[{"id": "c1", "input": "hidden-q1", "expected": "x"}]),
            # The same input under another ID is the same original item, not a second source.
            "repeated validation input": manifest(design_validation=[
                {**VALIDATION[0], "id": "v0", "rejected": [{"output": "Other."}]}, *VALIDATION]),
            "repeated design input": manifest(design=[*DESIGN, {**DESIGN[0], "id": "d3"}]),
        }
        for name, data in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_manifest(data)

    def test_a_repeated_design_input_is_left_alone_without_validation(self):
        data = manifest(design=[*DESIGN, {**DESIGN[0], "id": "d3"}])
        del data["design_validation"]
        validate_manifest(data)

    def test_role_validation_meta_tasks_and_exposure_count_the_validation_cases(self):
        target, plain = manifest(), manifest()
        del plain["design_validation"]
        task = {"project": "other", "design": [], "dev": [{"id": "t", "input": "hidden-q2", "expected": "y"}]}
        self.assertTrue(overlaps(fingerprint(target), fingerprint(task)))
        self.assertFalse(overlaps(fingerprint(plain), fingerprint(task)))
        self.assertTrue(set(_identities(target)) & set(_identities(task)))
        # Old manifests keep their exposure fingerprint; held-out cases change it.
        old = confirmation_exposure([{"manifest": plain}], [], {}, "i")["fingerprint"]
        self.assertNotEqual(old, confirmation_exposure([{"manifest": target}], [], {}, "i")["fingerprint"])
        legacy = __import__("rsi.exposure", fromlist=["_digest"])
        self.assertEqual(old, legacy._digest([("p", [(split, legacy.input_set(plain.get(split, [])))
                                                     for split in ("design", "dev", "final")])]))

    def test_spec_from_needs_the_same_validation_cases(self):
        spec = {"guide": "g", "metric": "semantic", "requirements": [], "preferences": []}
        with_validation = {"checkpoint": {"spec": spec}, "manifest": {"design": DESIGN, "design_validation": VALIDATION}}
        without = {"checkpoint": {"spec": spec}, "manifest": {"design": DESIGN}}
        frozen_criteria(with_validation, "g", "semantic", DESIGN, VALIDATION)
        frozen_criteria(without, "g", "semantic", DESIGN)
        for record, validation in ((with_validation, None), (without, VALIDATION), (with_validation, VALIDATION[:2])):
            with self.assertRaisesRegex(ValueError, "design_validation"):
                frozen_criteria(record, "g", "semantic", DESIGN, validation)


class WorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_held_out_cases_reach_no_stage_and_their_digest_is_kept(self):
        data = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        validation = [{"id": f"hv{n}", "input": {"text": f" Hidden{n} "}, "expected": f"Hidden{n}",
                       "rejected": [{"output": f"hidden{n}"}]} for n in range(2)]
        data.update(metric="semantic", design_validation=validation,
                    design=[{"id": "golden", "input": {"text": "  Home  "}, "expected": "Home", "rejected": [{"output": "home"}]}])
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            call = ContrastFixture()
            run = store.begin("test", data, {"rounds": 2})
            async for _ in build_graph(call, data, store, run["id"], None, 2).astream({"checkpoint": {}}, stream_mode="updates"):
                pass
            cp = store.get(run["id"])["checkpoint"]
        # One design pair qualifies nothing, so no request was spent on the held-out cases and none saw them.
        self.assertNotIn("Hidden", json.dumps([p for _, p in call.calls], ensure_ascii=False))
        self.assertNotIn("Hidden", json.dumps({k: v for k, v in cp.items()}, ensure_ascii=False))
        self.assertEqual(cp["contrast"]["validation"]["status"], "not_run")
        self.assertEqual(len(cp["contrast"]["validation"]["fingerprint"]), 64)


class Run(Calls):
    """A metered client for the whole v2 run: the held-out and design grades as in Calls, the rest from RoleFixture."""
    def __init__(self, max_calls, *, slow_r1=False, bad_reply=None, **options):
        super().__init__(**options)
        self.max_calls, self.slow_r1, self.bad_reply, self.roles = max_calls, slow_r1, bad_reply, RoleFixture()
        self.r1_answered = None  # requests charged when R1 returned

    @property
    def remaining(self):
        return self.max_calls - len(self.payloads)

    async def __call__(self, role, payload):
        # "charged": R1 counts when it is sent, as in the Azure client; otherwise when it returns.
        charged = role == "R1" and self.slow_r1 == "charged"
        if role == "R1" and self.slow_r1 and not charged:
            await asyncio.sleep(0.05)  # still in flight when the held-out pass is decided
        if self.remaining <= 0:
            raise BudgetExceeded("Fixture request budget exhausted")
        if role == "R9" and self.bad_reply and self.bad_reply in json.dumps(payload["output"]):
            self.payloads.append((role, payload))
            return {}  # an invalid grade: grade_output asks once more
        if role == "R2" or (role == "R9" and payload["expected"] is None):
            return await super().__call__(role, payload)
        self.payloads.append((role, payload))
        if charged:
            await asyncio.sleep(0.05)
        if role == "WEIGHTS":
            return {"weights": [{"id": row["id"], "weight": 1 / len(payload["criteria"])} for row in payload["criteria"]]}
        reply = await self.roles(role, payload)
        if role == "R1":
            self.r1_answered = len(self.payloads)
        return reply

class BadWeights(Run):
    """Run, whose first `bad` WEIGHTS replies leave out a criterion."""
    def __init__(self, max_calls, bad):
        super().__init__(max_calls)
        self.bad, self.sent = bad, []

    async def __call__(self, role, payload):
        reply = await super().__call__(role, payload)
        if role == "WEIGHTS":
            self.sent.append(payload.get("response_format_error"))
            return {"weights": reply["weights"][1:]} if len(self.sent) <= self.bad else reply
        return reply


class Designed(Run):
    """Run, with no pipeline given: R7 designs `steps` model steps in a chain and TASK copies the input text."""
    def __init__(self, max_calls, steps=1, **options):
        super().__init__(max_calls, **options)
        self.steps = steps

    async def __call__(self, role, payload):
        if role not in ("R7", "TASK"):
            return await super().__call__(role, payload)
        if self.remaining <= 0:
            raise BudgetExceeded("Fixture request budget exhausted")
        self.payloads.append((role, payload))
        if role == "R7":
            assert payload["mode"] == "initial"
            return {"pipeline": {"steps": [{"id": f"s{n}", "op": "llm", "arg": "copy",
                                            "sources": ["input" if n == 0 else f"s{n - 1}"]} for n in range(self.steps)]}}
        source = next(iter(payload["sources"].values()))
        return {"output": source["text"] if isinstance(source, dict) else source}


def run_manifest(**changes):
    return manifest(research_features="baseline",
                    pipeline={"steps": [{"id": "draft", "op": "select", "sources": ["input"], "arg": "text"}]},
                    dev=[{"id": "dev1", "input": {"text": "x"}, "expected": "x"}],
                    final=[{"id": "fin1", "input": {"text": "z"}, "expected": "z"}], **changes)


class BudgetTest(unittest.IsolatedAsyncioTestCase):
    """R1, R2 and four design grades take 6 requests, the held-out pass 6; WEIGHTS, the dev and the final grade 3."""

    async def run_v2(self, call, data):
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            record = await run_v2(call, data, store, store.begin("p", data, {"rounds": 1}), phases=1, rounds=1)
        cp = record["checkpoint"]
        self.assertEqual(cp["final"]["status"], "complete")
        self.assertFalse([row for row in cp["final"].get("release_reasons", []) if "final/" in row])
        # Held-out text reaches only the held-out grades: no other request and no checkpoint field.
        others = json.dumps([p for role, p in call.payloads if role != "R9" or not str(p["input"]).startswith("hidden")])
        for text in HIDDEN[:4]:
            self.assertNotIn(text, others)
            self.assertNotIn(text, json.dumps(cp, ensure_ascii=False))
        return cp

    async def test_the_optional_pass_never_takes_a_required_request(self):
        for budget in (12, 13, 14, 15, 16):
            with self.subTest(budget):
                call = Run(budget)
                cp = await self.run_v2(call, run_manifest())
                validation = cp["contrast"]["validation"]
                if budget < 15:
                    self.assertEqual((validation["status"], validation["reason"], validation["judged"], call.r9(True)),
                                     ("incomplete", "too few requests left to judge every validation output", 0, []))
                    self.assertEqual(cp["contrast"]["required"], [])
                    self.assertFalse(any(row.get("required") for row in cp["spec"]["preferences"]))
                else:
                    self.assertEqual((validation["status"], len(call.r9(True)), cp["contrast"]["required"]),
                                     ("validated", 6, ["P_order"]))

    async def test_explicit_weights_free_a_request_and_the_judging_waits_for_r1(self):
        weights = {"G1": 0.5, "P_order": 0.25, "P_dear": 0.25}
        # R1 is charged when it is sent ("charged", as the Azure client does) or when it returns. Either way the
        # judging starts after R1 returned and counts it once, so the outcome does not depend on arrival order.
        for name, call, data, validated in (("explicit weights", Run(14), run_manifest(weights=weights), True),
                                            ("R1 in flight", Run(14, slow_r1=True), run_manifest(), False),
                                            ("R1 in flight, enough", Run(15, slow_r1=True), run_manifest(), True),
                                            ("R1 charged first", Run(14, slow_r1="charged"), run_manifest(), False),
                                            ("R1 charged first, enough", Run(15, slow_r1="charged"), run_manifest(), True)):
            with self.subTest(name):
                cp = await self.run_v2(call, data)
                self.assertEqual(len(call.r9(True)), 6 if validated else 0)
                self.assertEqual(cp["contrast"]["required"], ["P_order"] if validated else [])
                self.assertEqual("WEIGHTS" in [role for role, _ in call.payloads], "weights" not in data)
                first_grade = next(n for n, (role, _) in enumerate(call.payloads) if role == "R9")
                self.assertGreaterEqual(first_grade, call.r1_answered)

    async def test_a_retried_grade_and_the_design_pairs_stay_within_the_reserve(self):
        # The first reply for one held-out output is invalid. Its retry takes the last free request before the last
        # output is graded, which is then refused: six requests in all, two outputs unjudged, the reserve untouched.
        call = Run(15, bad_reply="Order D-4")
        validation = (await self.run_v2(call, run_manifest()))["contrast"]["validation"]
        self.assertEqual((validation["status"], validation["judged"], validation["unjudged"], len(call.r9(True))),
                         ("incomplete", 4, 2, 6))
        self.assertEqual(validation["reason"], "2 validation output(s) could not be judged")
        # Too little even for the design pairs: they are not judged, and the held-out pass says why it did not run.
        call = Run(7)
        contrast = (await self.run_v2(call, run_manifest()))["contrast"]
        self.assertEqual((contrast["verification"]["judged"], contrast["verification"]["reason"]),
                         (0, "too few requests left to judge every design output"))
        self.assertEqual((contrast["validation"]["status"], contrast["validation"]["reason"]),
                         ("not_run", "too few requests left to judge every design output"))
        self.assertEqual([role for role, _ in call.payloads], ["R1", "R2", "WEIGHTS", "R9", "R9"])

    async def test_without_validation_the_requests_are_as_before(self):
        data = run_manifest()
        del data["design_validation"]
        call = Run(9)
        cp = await self.run_v2(call, data)
        self.assertEqual([role for role, _ in call.payloads], ["R1", "R2", *["R9"] * 4, "WEIGHTS", "R9", "R9"])
        self.assertEqual((cp["contrast"]["required"], "reason" in cp["contrast"]["verification"]), (["P_order", "P_dear"], False))

    async def test_without_validation_the_design_pairs_never_take_a_required_request(self):
        data = run_manifest()
        del data["design_validation"]
        # R1, R2, WEIGHTS and the dev and final grades are the five requests the run needs.
        for budget in (5, 6, 7, 8):
            with self.subTest(budget):
                call = Run(budget)
                contrast = (await self.run_v2(call, data))["contrast"]
                # The design pairs would be judged before WEIGHTS; a request left over may still go to a round.
                self.assertEqual([role for role, _ in call.payloads[:4]], ["R1", "R2", "WEIGHTS", "R9"])
                self.assertEqual((contrast["required"], contrast["verification"]["reason"]),
                                 ([], "too few requests left to judge every design output"))

    async def test_a_designed_pipeline_is_judged_for_only_after_r7_with_its_real_cost(self):
        # Required: R1, R2, R7, WEIGHTS, then a TASK per model step and a grade for the dev and the final case.
        for steps in (1, 2):
            need = 4 + 2 * (steps + 1)
            for budget in range(need, need + 13):
                with self.subTest(steps=steps, budget=budget):
                    data = run_manifest()
                    del data["pipeline"]
                    call = Designed(budget, steps)
                    cp = await self.run_v2(call, data)
                    roles = [role for role, _ in call.payloads]
                    design = [n for n, (role, p) in enumerate(call.payloads) if role == "R9" and p["expected"] is None]
                    self.assertEqual((roles[:3], roles.count("R7"), roles.count("WEIGHTS")), (["R1", "R2", "R7"], 1, 1))
                    # The pairs go first only when every design output fits beside the required requests.
                    self.assertEqual(bool(design), budget >= need + 4)
                    self.assertTrue(all(roles.index("R7") < n < roles.index("WEIGHTS") for n in design))
                    validated = budget >= need + 10
                    self.assertEqual((len(call.r9(True)), cp["contrast"]["required"]),
                                     (6, ["P_order"]) if validated else (0, []))
                    # The sheet and its frozen weights carry what the pairs confirmed.
                    kinds = {row["id"]: row["kind"] for row in cp["spec"]["scoring_sheet"]}
                    self.assertEqual(kinds["P_order"], "requirement" if validated else "preference")
                    self.assertEqual(set(cp["spec"]["weights"]), set(kinds))

    async def test_without_a_pattern_to_judge_r7_sees_the_weighed_sheet_and_v1_keeps_its_order(self):
        # One design pair qualifies nothing: v2 weighs before R7, which designs from the final sheet and weights.
        data = run_manifest(design=DESIGN[:1])
        del data["pipeline"], data["design_validation"]
        call = Designed(20)
        await self.run_v2(call, data)
        self.assertEqual([role for role, _ in call.payloads][:4], ["R1", "R2", "WEIGHTS", "R7"])
        r7 = next(p for role, p in call.payloads if role == "R7")
        self.assertEqual(set(r7["spec"]["weights"]), {row["id"] for row in r7["spec"]["scoring_sheet"]})
        # v1 judges the design pairs before R7, as before.
        data = run_manifest()
        del data["pipeline"], data["design_validation"]
        call = Designed(60)
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            run = store.begin("p", data, {"rounds": 1})
            async for _ in build_graph(call, data, store, run["id"], None, 1).astream({"checkpoint": {}}, stream_mode="updates"):
                pass
        self.assertEqual([role for role, _ in call.payloads][:7], ["R1", "R2", *["R9"] * 4, "R7"])

    async def test_one_invalid_weights_reply_is_asked_for_again_and_a_second_stays_an_error(self):
        data = run_manifest()
        del data["design_validation"]
        error = "weights must name every scoring sheet ID exactly once"
        # 5 requests are required (R1, R2, WEIGHTS, the dev and final grades); at 5 no request is left to ask again.
        for bad, budget, sent in ((1, 20, [None, error]), (2, 20, [None, error]), (1, 5, [None])):
            with self.subTest(bad=bad, budget=budget):
                call = BadWeights(budget, bad)
                if len(sent) == bad:
                    with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
                        with self.assertRaisesRegex(ValueError, error):
                            await run_v2(call, data, store, store.begin("p", data, {"rounds": 1}), phases=1, rounds=1)
                else:
                    cp = await self.run_v2(call, data)
                    self.assertEqual(set(cp["spec"]["weights"]), {row["id"] for row in cp["spec"]["scoring_sheet"]})
                self.assertEqual(call.sent, sent)

    async def test_an_exact_metric_without_a_sheet_keeps_the_directions_and_judges_nothing(self):
        data = run_manifest(metric="exact")
        del data["design_validation"]
        call = Run(20)
        cp = await self.run_v2(call, data)
        self.assertEqual([p for role, p in call.payloads if role == "R9" and p["expected"] is None], [])
        self.assertNotIn("WEIGHTS", [role for role, _ in call.payloads])
        self.assertEqual((cp["contrast"]["required"], cp["contrast"]["verification"]), ([], {}))
        self.assertEqual({row["id"]: row["contrast_pairs"] for row in cp["spec"]["preferences"]}, {"P_order": 2, "P_dear": 2})
        self.assertTrue(all(row["toward"] and row["away_from"] for row in cp["spec"]["preferences"]))


if __name__ == "__main__":
    unittest.main()
