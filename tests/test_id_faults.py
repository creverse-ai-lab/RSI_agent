"""A role reply with a wrong, missing or extra ID: what the run loses, and what it recovers by itself."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.cases import atomic_claims, operational_prerequisites, read_audit, verdict
from rsi.judgment import _read_judgment
from rsi.store import Store
from rsi.workflow import build_graph
from .test_workflow import RoleFixture


def extra_plan_key(role, payload, reply):
    if role == "R6" and payload.get("mode") == "plan_confirmed_items":
        reply["repair_plans"]["i99"] = next(iter(reply["repair_plans"].values()))


def renamed_plan_keys(role, payload, reply):
    if role == "R6" and payload.get("mode") == "plan_confirmed_items":
        reply["repair_plans"] = {key + "x": plan for key, plan in reply["repair_plans"].items()}


def unknown_assessment(role, payload, reply):
    if role == "R9" and reply.get("assessments"):
        reply["assessments"][0]["id"] += "x"


def missing_assessment(role, payload, reply):
    if role == "R9" and reply.get("assessments"):
        reply["assessments"] = reply["assessments"][1:]


def bad_pair_verdict(role, payload, reply):
    if role == "R9" and payload.get("mode") == "pair":
        reply["winner"] = "after"


class Faulty(RoleFixture):
    """Changes the first `times` replies the fault applies to."""
    def __init__(self, fault, times):
        super().__init__()
        self.fault, self.left = fault, times

    async def __call__(self, role, payload):
        reply = deepcopy(await super().__call__(role, payload))
        before = json.dumps(reply, sort_keys=True)
        if self.left:
            self.fault(role, payload, reply)
            self.left -= json.dumps(reply, sort_keys=True) != before
        return reply


async def run(fault, times):
    manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
    manifest["metric"] = "semantic"
    with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
        call = Faulty(fault, times)
        record = store.begin("test", manifest, {"rounds": 2})
        graph = build_graph(call, manifest, store, record["id"], None, 2)
        error = None
        try:
            async for _ in graph.astream({"checkpoint": {}}, stream_mode="updates"):
                pass
        except ValueError as raised:
            error = str(raised)
        return call, store.get(record["id"])["checkpoint"], error


class IdFaultTest(unittest.IsolatedAsyncioTestCase):
    async def test_an_unrequested_plan_key_does_not_cost_the_requested_plans(self):
        _, cp, error = await run(extra_plan_key, 99)
        self.assertIsNone(error)
        self.assertEqual((cp["phase"], cp["pipeline"] != cp["initial"]), ("review", True))
        self.assertEqual({key: row["grade"]["score"] for key, row in cp["runs"].items()}, {"leading": 1, "already-clean": 1})

    async def test_plans_under_other_keys_are_asked_for_again_and_then_reported(self):
        call, cp, error = await run(renamed_plan_keys, 1)
        self.assertIsNone(error)
        retries = [p["previous_plan_errors"] for role, p in call.calls if role == "R6" and "previous_plan_errors" in p]
        self.assertEqual(len(retries), 1)
        self.assertTrue(all("no plan under" in reason and "unrequested keys" in reason for reason in retries[0].values()))
        self.assertNotEqual(cp["pipeline"], cp["initial"])
        call, cp, error = await run(renamed_plan_keys, 99)
        self.assertEqual((error, cp["phase"], cp["pipeline"]), (None, "review", cp["initial"]))

    async def test_one_grade_with_a_wrong_id_is_asked_for_again(self):
        for fault, reason in ((unknown_assessment, "Unknown or duplicate assessment ID: G1x"),
                              (missing_assessment, "Missing scoring sheet assessment")):
            call, cp, error = await run(fault, 1)
            self.assertIsNone(error)
            again = [p for role, p in call.calls if role == "R9" and "response_format_error" in p]
            self.assertEqual([p["response_format_error"] for p in again], [reason])
            self.assertEqual((cp["phase"], cp["pipeline"] != cp["initial"]), ("review", True))

    async def test_one_malformed_pair_verdict_does_not_withhold_the_repair(self):
        call, cp, error = await run(bad_pair_verdict, 1)
        self.assertIsNone(error)
        again = [p for role, p in call.calls if role == "R9" and p.get("mode") == "pair" and "response_format_error" in p]
        self.assertEqual(len(again), 1)
        self.assertEqual((cp["phase"], cp["pipeline"] != cp["initial"]), ("review", True))
        # A judge that keeps returning it is still reported, and the repair stays withheld.
        call, cp, error = await run(bad_pair_verdict, 99)
        self.assertEqual((error, cp["phase"], cp["pipeline"]), (None, "review", cp["initial"]))
        self.assertTrue(any("Could not complete both blind judgments" in reason for reason in cp["evaluator_issues"]))


        call, cp, error = await run(unknown_assessment, 99)
        self.assertIn("baseline incomplete", error)
        self.assertIn("Unknown or duplicate assessment ID", error)
        # Two cases, each graded once and asked again once; nothing ran past the baseline.
        self.assertEqual([role for role, _ in call.calls].count("R9"), 4)
        self.assertEqual(cp.get("phase"), "baseline")


def padded_case_ids(role, payload, reply):
    if role in ("PLAN_REVIEW", "R8"):
        for row in reply["items"]:
            row["id"], row["status"] = f" {row['id']} ", f" {row['status']}\n"
    if role == "R6" and "mode" not in payload and reply.get("ids"):
        reply["ids"] = [f" {key} " for key in reply["ids"]]


def ids_repeated_after_trimming(fault):
    def repeat(role, payload, reply):
        if fault == role == "R6" and "mode" not in payload and reply.get("ids"):
            reply["ids"] = [*reply["ids"], f" {reply['ids'][0]} "]
        if fault == role != "R6":
            reply["items"].append({**reply["items"][0], "id": f" {reply['items'][0]['id']} "})
    return repeat


class PaddedCaseIdTest(unittest.IsolatedAsyncioTestCase):
    async def test_padded_review_route_and_audit_ids_repair_like_clean_ones(self):
        _, cp, error = await run(padded_case_ids, 99)
        self.assertIsNone(error)
        self.assertEqual((cp["phase"], cp["pipeline"] != cp["initial"]), ("review", True))

    async def test_ids_that_repeat_after_trimming_stay_an_error(self):
        for role in ("PLAN_REVIEW", "R6", "R8"):
            _, cp, error = await run(ids_repeated_after_trimming(role), 99)
            self.assertEqual((error, cp["pipeline"]), (None, cp["initial"]), role)


class PaddedStatusTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_padded_r4_or_r5_status_counts_like_a_clean_one(self):
        async def reply(role, payload):
            return {"status": payload["status"], "reason": "observed in the trace", "prerequisites": []}
        r4, r5 = {"confirmed", "rejected", "unknown"}, {"possible", "impossible", "unknown"}
        for role, allowed, status, stored in (("R4", r4, " confirmed ", "confirmed"), ("R5", r5, "possible\n", "possible"),
                                              ("R4", r4, "confirm ed", "unknown")):
            row = await verdict(reply, role, {"status": status}, allowed)
            self.assertEqual((row["status"], "incomplete" in row), (stored, status == "confirm ed"))

    async def test_a_padded_status_agrees_with_the_evidence_read_from_the_same_reply(self):
        async def reply(role, payload):
            return payload
        needs = {"subgoal": "read the field", "runtime_fact": "the field is present", "fact_status": " available\n",
                 "operation": "none", "operation_status": "not_needed "}
        row = await verdict(reply, "R5", {"status": " possible\n", "reason": "seen", "prerequisites": needs},
                            {"possible", "impossible", "unknown"}, operational_prerequisites)
        self.assertEqual((row["status"], "incomplete" in row, row["prerequisites"]["fact_status"]), ("possible", False, "available"))
        claims = [{"claim": "the date is given", "status": " insufficient ", "output_location": {"path": [], "excerpt": "out"},
                   "reference_locations": []}]
        row = await verdict(reply, "R4", {"status": "confirmed ", "reason": "seen", "atomic_claims": claims},
                            {"confirmed", "rejected", "unknown"}, lambda data: atomic_claims(data, "out", "ref"))
        self.assertEqual((row["status"], row.get("reason")), ("confirmed", "seen"), row)

    def test_a_padded_diagnostic_judgment_counts_like_a_clean_one(self):
        reply = {"status": " inconclusive\n", "reason": "the trace does not show it", "citations": [], "request_verification": False}
        self.assertEqual(_read_judgment(reply, {})[0]["status"], "inconclusive")
        with self.assertRaisesRegex(ValueError, "Unexpected diagnostic judgment"):
            _read_judgment({**reply, "status": "in conclusive"}, {})

    def test_a_padded_r8_status_counts_like_a_clean_one(self):
        reply = {"items": [{"id": "I1", "status": " reflected\n", "reason": "the output changed as planned"}], "side_effects": []}
        self.assertEqual(read_audit(reply, [{"id": "I1"}])[0]["I1"]["status"], "reflected")
        reply["items"][0]["status"] = "re flected"
        with self.assertRaisesRegex(ValueError, "Invalid R8 item ID or status"):
            read_audit(reply, [{"id": "I1"}])


def padded_assessment_fields(role, payload, reply):
    if role == "R9" and reply.get("assessments"):
        for row in reply["assessments"]:
            row.update(id=f" {row['id']} ", status=f" {row['status']} ")


def padded_preference_abstention(role, payload, reply):
    if role == "R9" and reply.get("assessments"):
        for row in reply["assessments"]:
            if row["id"] == "P1":
                row.update(status=" cannot_assess ", cause=" evidence ", question="Is the answer short?")


class WithPreference(Faulty):
    async def __call__(self, role, payload):
        if role == "R2":
            self.calls.append((role, deepcopy(payload)))
            return {"preferences": [{"id": "P1", "preference": "Keep the answer short."}]}
        return await super().__call__(role, payload)


class PaddedAssessmentTest(unittest.IsolatedAsyncioTestCase):
    """R9 rows are checked after trimming; weighting and approval must read the same trimmed values."""

    async def weighted_run(self, fault):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.update(metric="semantic", weights={"G1": 0.5, "P1": 0.5})
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            record = store.begin("test", manifest, {"rounds": 2})
            graph = build_graph(WithPreference(fault, 99), manifest, store, record["id"], None, 2, weighted=True)
            async for _ in graph.astream({"checkpoint": {}}, stream_mode="updates"):
                pass
            return store.get(record["id"])["checkpoint"]

    async def test_padded_ids_and_statuses_score_like_clean_ones(self):
        cp = await self.weighted_run(padded_assessment_fields)
        self.assertEqual((cp["phase"], cp["pipeline"] != cp["initial"]), ("review", True))
        for row in cp["runs"].values():
            self.assertEqual((row["grade"]["score"], row["grade"]["readiness"]), (1, "ready"))
            self.assertEqual({(a["id"], a["status"]) for a in row["grade"]["assessments"]}, {("G1", "met"), ("P1", "met")})

    async def test_a_padded_preference_abstention_withholds_the_weighted_score(self):
        cp = await self.weighted_run(padded_preference_abstention)
        self.assertEqual(cp["pipeline"], cp["initial"])
        for row in cp["runs"].values():
            self.assertEqual((row["grade"]["score"], row["grade"]["readiness"]), (None, "unscorable"))
            self.assertEqual(row["grade"]["evidence_gaps"], ["Is the answer short?"])


if __name__ == "__main__":
    unittest.main()
