"""Rejected design outputs: what separates them from the accepted ones, and the direction that gives a revision."""
import json
import tempfile
import unittest
from pathlib import Path

from rsi.casefile import CaseFileError, parse_rows
from rsi.contrast import NOT_SEPARATING, SINGLE_CASE, SINGLE_PAIR, check_rejected, directions, induce
from rsi.reliability import build_scoring_sheet, grade_output
from rsi.report import build_report
from rsi.rubric import human_sources
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from .test_workflow import RoleFixture

DESIGN = [
    {"id": "d1", "input": "q1", "expected": "Order A-1 refund requested.",
     "rejected": [{"output": "The customer is unhappy.", "review": "no order number"}]},
    {"id": "d2", "input": "q2", "expected": {"summary": "Order B-2 address change requested."},
     "rejected": [{"output": {"summary": "A delivery question."}}, {"output": {"summary": "Order B-2."}}]},
    {"id": "d3", "input": "q3", "expected": "Plain golden."},
]


def difference(key, case, **fields):
    return {"id": key, "case_id": case, "property": "order number", **fields}


def preference(key, cited, **fields):
    return {"id": key, "preference": "The summary names the order.", "support_ids": [], "counterexample_ids": [],
            "scope": "", "evidence": "", "uncertainty": "", "difference_ids": cited,
            "toward": "names the order number", "away_from": "refers to the order only in general terms",
            "how": "copies the identifier from the input", **fields}


def order_named(key, text, scoped):
    return "not_applicable" if not scoped else "met" if "Order " in text else "unmet"


class Judge:
    """The grader asked about one labelled output: `verdict(pattern ID, output text, in scope)` gives each status."""
    def __init__(self, verdict, fail_on=None):
        self.verdict, self.fail_on, self.seen, self.candidates = verdict, fail_on, [], set()

    def __call__(self, payload):
        # Blind: no label, no accepted answer beside it, and none of the analyst's evidence about the cases.
        assert set(payload) == {"spec", "input", "expected", "output"} and payload["expected"] is None
        rows = payload["spec"]["preferences"]
        assert all(set(row) == {"id", "preference", "scope", "toward", "away_from", "required"} for row in rows)
        text = json.dumps(payload["output"], sort_keys=True)
        self.seen.append(text)
        self.candidates |= {row["id"] for row in rows}
        if self.fail_on and self.fail_on in text:
            return {}
        statuses = {row["id"]: self.verdict(row["id"], text, payload["input"] != "q3") for row in rows}
        bad = "unmet" in statuses.values()
        return {"score": 0.5 if bad else 1, "readiness": "edit" if bad else "ready", "reason": "r",
                "rubric_gaps": [], "evidence_gaps": [],
                "assessments": [{"id": key, "observation": "o", "status": status} for key, status in statuses.items()]}


def analyst(reply, design=DESIGN, judge=None):
    async def call(role, payload):
        if role == "R9" and judge is not None:
            return judge({key: value for key, value in payload.items() if key != "response_format_error"})
        assert role == "R2" and payload == {"examples": design}
        return reply
    return call


class InduceTest(unittest.IsolatedAsyncioTestCase):
    async def test_direction_needs_a_difference_whose_quotations_are_in_the_outputs(self):
        reply = {"differences": [
            difference("D1", "d1", accepted_quote="A-1", rejected_quote=""),
            difference("D2", "d2", rejected_index=1, accepted_quote="address change", rejected_quote='"summary":"Order B-2."'),
            difference("D3", "d1", accepted_quote="B-9"),                 # not in the accepted output
            difference("D4", "d3", accepted_quote="Plain"),               # a case without a rejected output
            difference("D5", "d2", rejected_index=2, accepted_quote="B-2"),
            difference("D6", "d1", accepted_quote="", rejected_quote=" "),
            difference("D1", "d2", accepted_quote="B-2"),                 # an ID that is already taken
            {"case_id": "d1", "property": "p", "accepted_quote": "A-1"}],
            "strengths": [],
            "preferences": [preference("P1", ["D1", "D2", "D3", "D1"], support_ids=["d3"]),
                            preference("P2", ["D1"], uncertainty="Scope is unclear."),
                            preference("P3", ["D3"]),
                            preference("P4", ["D2"], toward=""),
                            {"id": "P5", "preference": "Golden only."}]}
        rows, report = await induce(analyst(reply, judge=Judge(order_named)), DESIGN)
        by_id = {row["id"]: row for row in rows}
        self.assertEqual([row["id"] for row in report["differences"]], ["D1", "D2"])
        self.assertEqual([row["id"] for row in report["ungrounded"]], ["D3", "D4", "D5", "D6", "D1", None])
        self.assertEqual([row["reason"] for row in report["ungrounded"][-2:]], ["duplicate ID", "no ID"])
        self.assertEqual((report["status"], report["pairs"], report["unsupported_directions"]), ("induced", 3, ["P3", "P4"]))
        self.assertEqual((by_id["P1"]["difference_ids"], by_id["P1"]["contrast_pairs"], by_id["P1"]["support_ids"]),
                         (["D1", "D2"], 2, ["d3", "d1", "d2"]))
        self.assertEqual(by_id["P1"]["uncertainty"], "")
        self.assertEqual(by_id["P2"]["uncertainty"], "Scope is unclear. " + SINGLE_PAIR)
        for key in ("P3", "P4", "P5"):
            self.assertFalse({"toward", "away_from", "how", "difference_ids"} & by_id[key].keys())
        self.assertEqual([row["id"] for row in directions({"preferences": rows})], ["P1", "P2"])
        self.assertEqual(directions({"preferences": rows}, ("toward", "how"))[0],
                         {"toward": "names the order number", "how": "copies the identifier from the input"})

    async def test_quotations_in_the_key_order_shown_and_padded_ids_are_kept(self):
        design = [{"id": "d1", "input": "q1", "expected": {"status": "refund", "order": "A-1"},
                   "rejected": [{"output": {"status": "refund", "order": ""}}]}, *DESIGN[1:]]
        reply = {"differences": [
            difference("D1", "d1", accepted_quote='"status": "refund", "order": "A-1"', rejected_quote=""),
            difference(" D2 ", " d2 ", accepted_quote="B-2", rejected_quote="", rejected_index=0),
            difference("D3", "d1", accepted_quote='"status":"refund","order":"A-1"', rejected_quote=""),
            # The prompt asks for "" and for a number; null and an integral string or float say the same.
            difference("D4", "d1", accepted_quote="A-1", rejected_quote=None),
            difference("D5", "d1", accepted_quote="A-1", rejected_index="0"),
            difference("D6", "d1", accepted_quote="A-1", rejected_index=0.0),
            difference("D7", "d1", accepted_quote="A-1", rejected_index=True),
            difference("D8", "d1", accepted_quote="A-1", rejected_index=0.5),
            difference("D9", "d1", accepted_quote="A-1", rejected_index="0.5"),
            difference("D10", "d1", accepted_quote=None, rejected_quote=None)],
            "strengths": [{"id": "S1", "case_id": "d1", "property": "order", "quote": None}],
            "preferences": [preference("P1", ["D1", "D2", "D3"])]}
        rows, report = await induce(analyst(reply, design=design), design, judge=False)
        self.assertEqual([row["id"] for row in report["differences"]], ["D1", "D2", "D3", "D4", "D5", "D6"])
        self.assertEqual({row["rejected_index"] for row in report["differences"]}, {0})
        self.assertEqual([(row["id"], row["reason"]) for row in report["ungrounded"]], [
            *((key, "rejected_index names no rejected output of that case") for key in ("D7", "D8", "D9")),
            ("D10", "no quotation from either output"), ("S1", "no quotation from the accepted output")])
        self.assertEqual(rows[0]["difference_ids"], ["D1", "D2", "D3"])
        self.assertEqual(report["differences"][1]["case_id"], "d2")

    async def test_a_candidate_is_required_only_when_the_labelled_outputs_confirm_it(self):
        differences = [difference("D1", "d1", accepted_quote="A-1"), difference("D2", "d2", accepted_quote="B-2"),
                       difference("D3", "d2", rejected_index=1, accepted_quote="address change"),
                       difference("D4", "d1", accepted_quote="Z-9")]          # not in the accepted output
        unstated = {key: value for key, value in preference("P4", ["D1", "D2"]).items() if key != "counterexample_ids"}
        reply = {"differences": differences, "strengths": [
            {"id": "S1", "case_id": "d1", "property": "ending", "quote": "requested.", "observation": "o"},
            {"id": "S2", "case_id": "d3", "property": "ending", "quote": "Plain", "observation": "o"}],
            "preferences": [preference("P1", ["D1", "D2"], uncertainty="The reviews name it once."),
                            preference("P2", ["D2", "D3"]),                       # two rejected outputs of one case
                            preference("P3", ["D1", "D2"], counterexample_ids=["d3"]),   # the analyst's own doubt
                            unstated,
                            preference("P5", ["D1", "D4"], required=True),        # one verified pair; its own claim
                            {**preference("P6", [], strength_ids=["S1", "S2"]), "difference_ids": []},
                            preference("P7", ["D1", "D2"])]}
        # What the blind judge finds: P4 fails on the accepted output of d3, and P7 passes the rejected output of d1.
        judge = Judge(lambda key, text, scoped: "unmet" if (key == "P4" and "Plain" in text) else
                      "met" if (key == "P7" and "unhappy" in text) else order_named(key, text, scoped))
        rows, report = await induce(analyst(reply, judge=judge), DESIGN)
        by_id = {row["id"]: row for row in rows}
        self.assertEqual((report["required"], [row["id"] for row in rows if row.get("required")]), (["P1"], ["P1"]))
        self.assertEqual({row["id"]: row.get("contrast_pairs") for row in rows},
                         {"P1": 2, "P2": 1, "P3": 2, "P4": 2, "P5": 1, "P6": None, "P7": 2})
        # Every accepted and every rejected output was judged once, on the candidates only and without its label.
        self.assertEqual(sorted(judge.seen), sorted(json.dumps(output, sort_keys=True) for case in DESIGN
                                                    for output in (case["expected"], *(r["output"] for r in case.get("rejected", [])))))
        self.assertEqual(judge.candidates, {"P1", "P4", "P7"})
        checked = {row["id"]: row for row in report["verification"]["patterns"]}
        self.assertEqual((checked["P1"]["required"], checked["P1"]["separated_cases"], by_id["P1"]["verified_pairs"]), (True, ["d1", "d2"], 2))
        self.assertEqual((checked["P4"]["reason"], checked["P4"]["accepted_unmet"], by_id["P4"]["counterexample_ids"]),
                         ("an accepted output does not meet it", ["d3"], ["d3"]))
        self.assertEqual((checked["P7"]["separated_cases"], "fewer than 2" in checked["P7"]["reason"]), (["d2"], True))
        # The same original item twice is one pair, so there is no candidate and the judge is not asked.
        twins = [{**case, "source_id": "s"} for case in DESIGN]
        silent = Judge(order_named)
        again, record = await induce(analyst(reply, twins, judge=silent), twins)
        self.assertEqual((any(row.get("required") for row in again), silent.seen, record["verification"]), (False, [], {}))
        # An accepted output the judge could not grade leaves the pattern a preference.
        broken = Judge(order_named, fail_on="Plain")
        rows, report = await induce(analyst(reply, judge=broken), DESIGN)
        self.assertFalse(any(row.get("required") for row in rows))
        self.assertEqual(([row["case_id"] for row in report["verification"]["unjudged"]],
                          {row["reason"] for row in report["verification"]["patterns"]}),
                         (["d3"], {"an accepted output could not be judged"}))
        spec = {"requirements": [], "preferences": by_id.values()}
        sheet = {item["id"]: item for item in build_scoring_sheet(spec)}
        self.assertEqual({key: item["kind"] for key, item in sheet.items()},
                         {"P1": "requirement", **{key: "preference" for key in ("P2", "P3", "P4", "P5", "P6", "P7")}})
        self.assertEqual((sheet["P1"]["origin"], "origin" in sheet["P2"]), ("design_contrast", False))
        self.assertTrue(directions(spec)[0]["required"])

    async def test_missing_a_required_pattern_is_a_violation_and_missing_a_preference_is_not(self):
        reply = {"differences": [difference("D1", "d1", accepted_quote="A-1"), difference("D2", "d2", accepted_quote="B-2")],
                 "preferences": [preference("P1", ["D1", "D2"]), preference("P2", ["D1"])]}
        rows, _ = await induce(analyst(reply, judge=Judge(order_named)), DESIGN)
        spec = {"requirements": [], "preferences": rows, "metric": "semantic"}
        spec["scoring_sheet"] = build_scoring_sheet(spec)

        def grader(unmet, readiness, score):
            async def call(role, payload):
                return {"score": score, "readiness": readiness, "reason": "r", "rubric_gaps": [], "evidence_gaps": [],
                        "assessments": [{"id": key, "observation": "o", "status": "unmet" if key == unmet else "met"}
                                        for key in ("P1", "P2")]}
            return call
        case = {"id": "c", "input": "q"}
        self.assertEqual((await grade_output(grader("P1", "edit", 0.5), spec, case, "out"))["violations"], ["P1"])
        self.assertEqual((await grade_output(grader("P2", "ready", 1), spec, case, "out"))["violations"], [])
        with self.assertRaisesRegex(ValueError, "A required violation cannot be ready"):
            await grade_output(grader("P1", "ready", 0.5), spec, case, "out")

    async def test_strengths_of_accepted_outputs_give_a_behaviour_to_keep(self):
        strength = lambda key, case, quote: {"id": key, "case_id": case, "property": "sentence ending", "quote": quote, "observation": "o"}
        kept = lambda key, cited, **fields: {**preference(key, [], strength_ids=cited, **fields), "difference_ids": []}
        design = [*DESIGN, {"id": "d4", "input": "q4", "expected": "Order C-3 cancel requested.",
                            "rejected": [{"output": "Cancel requested."}]}]
        reply = {"differences": [difference("D1", "d1", accepted_quote="A-1")],
                 "strengths": [strength("S1", "d1", "requested."), strength("S2", "d3", "Plain"),
                               strength("S3", "d4", "requested."),       # the rejected output of d4 ends the same way
                               strength("S4", "d1", "not there"), strength("S5", "zz", "x"), strength("S1", "d3", "golden")],
                 "preferences": [kept("P1", ["S1", "S2", "S4"]),
                                 kept("P2", ["S3"], uncertainty="Why it was accepted is not stated."),
                                 {**preference("P3", ["D1"]), "strength_ids": ["S1"]},
                                 kept("P4", ["S4"]),
                                 kept("P5", ["S2"], toward="")]}
        rows, report = await induce(analyst(reply, design), design)
        by_id = {row["id"]: row for row in rows}
        self.assertEqual([(row["id"], row["also_in_rejected"]) for row in report["strengths"]],
                         [("S1", False), ("S2", False), ("S3", True)])
        self.assertEqual({row["id"]: row["reason"] for row in report["ungrounded"]},
                         {"S4": "quote is not in the accepted output", "S5": "case_id names no design case", "S1": "duplicate ID"})
        self.assertEqual((by_id["P1"]["strength_ids"], by_id["P1"]["strength_cases"], by_id["P1"]["support_ids"]), (["S1", "S2"], 2, ["d1", "d3"]))
        self.assertTrue("toward" in by_id["P1"] and "how" in by_id["P1"] and "away_from" not in by_id["P1"])
        self.assertEqual(by_id["P1"]["uncertainty"], "")
        self.assertEqual(by_id["P2"]["uncertainty"], f"Why it was accepted is not stated. {NOT_SEPARATING} {SINGLE_CASE}")
        self.assertEqual((by_id["P3"]["difference_ids"], by_id["P3"]["strength_ids"], by_id["P3"]["away_from"], by_id["P3"]["uncertainty"]),
                         (["D1"], ["S1"], "refers to the order only in general terms", SINGLE_PAIR))
        self.assertEqual(report["unsupported_directions"], ["P4", "P5"])
        self.assertFalse({"toward", "how", "strength_ids"} & (by_id["P4"].keys() | by_id["P5"].keys()))
        shown = directions({"preferences": rows}, ("id", "toward", "away_from"))
        self.assertEqual([row["id"] for row in shown], ["P1", "P2", "P3"])
        self.assertEqual(["away_from" in row for row in shown], [False, False, True])

    async def test_records_of_one_original_item_are_one_pair_and_bad_replies_stop_the_run(self):
        design = [{**case, "source_id": "s"} for case in DESIGN[:2]]
        reply = {"differences": [difference("D1", "d1", accepted_quote="A-1"), difference("D2", "d2", accepted_quote="B-2")],
                 "strengths": [], "preferences": [preference("P1", ["D1", "D2"])]}
        rows, _ = await induce(analyst(reply, design), design)
        self.assertEqual((rows[0]["contrast_pairs"], rows[0]["uncertainty"]), (1, SINGLE_PAIR))
        # A reply in the earlier shape, with preferences only, is still a complete answer.
        rows, report = await induce(analyst({"preferences": [{"id": "P1", "preference": "p"}]}, design), design)
        self.assertEqual((rows, report["differences"], report["strengths"]), ([{"id": "P1", "preference": "p"}], [], []))
        for bad in ({"differences": []}, {"differences": {}, "preferences": []}, {"strengths": {}, "preferences": []}, {"preferences": {}}, [],
                    {"differences": [], "strengths": [], "preferences": ["P1"]}):
            with self.assertRaises(ValueError):
                await induce(analyst(bad, design), design)


class InputTest(unittest.TestCase):
    def test_rejected_outputs_are_design_only_and_differ_from_the_answer(self):
        case = {"id": "d", "input": "x", "expected": "y"}
        check_rejected(case, "design")
        check_rejected({**case, "rejected": [{"output": "z", "review": "wrong"}]}, "design")
        for split, rows in (("dev", [{"output": "z"}]), ("design", []), ("design", [{"output": "y"}]), ("design", [{"review": "r"}]),
                            ("design", [{"output": "z", "review": " "}]), ("design", [{"output": "z", "note": "n"}]),
                            ("design", [{"output": str(n)} for n in range(6)]), ("design", {"output": "z"})):
            with self.assertRaises(ValueError):
                check_rejected({**case, "rejected": rows}, split)
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/contrast.json").read_text())
        validate_manifest(manifest)
        manifest["dev"][0]["rejected"] = [{"output": "z"}]
        with self.assertRaises(ValueError):
            validate_manifest(manifest)
        # R10 and AXIS_REVIEW read sources as approved material, so a rejected output must not be quotable there.
        self.assertNotIn("rejected", human_sources("g", DESIGN[:1])["design:d1"])

    def test_case_file_columns(self):
        head = ["구역", "사례ID", "입력", "기대값", "반려출력", "반려사유"]
        cases = parse_rows([head, ["설계", "g", "x", "y", '{"a": 1}', "틀림"], ["설계", "h", "x2", "y2", "z", ""], ["개발", "v", "x3", "", "", ""]])
        self.assertEqual(cases["design"][0]["rejected"], [{"output": {"a": 1}, "review": "틀림"}])
        self.assertEqual(cases["design"][1]["rejected"], [{"output": "z"}])
        self.assertNotIn("rejected", cases["dev"][0])
        for row in (["개발", "v", "x3", "", "z", ""], ["설계", "g", "x", "y", "", "사유만"]):
            with self.assertRaises(CaseFileError):
                parse_rows([head, row])


class ContrastFixture(RoleFixture):
    async def __call__(self, role, p):
        if role != "R2":
            return await super().__call__(role, p)
        self.calls.append((role, p))
        case = p["examples"][0]
        if not case.get("rejected"):
            return {"strengths": [{"id": "S1", "case_id": case["id"], "property": "letter case", "quote": case["expected"]}],
                    "preferences": [{"id": "P1", "preference": "The output keeps the letter case of the input.", "strength_ids": ["S1"],
                                     "toward": "keeps each letter as written", "away_from": "lowers capital letters",
                                     "how": "changes only the whitespace at both ends"}]}
        return {"differences": [{"id": "D1", "case_id": case["id"], "rejected_index": 0, "property": "letter case",
                                 "accepted_quote": case["expected"], "rejected_quote": case["rejected"][0]["output"]}],
                "strengths": [],
                "preferences": [{"id": "P1", "preference": "The output keeps the letter case of the input.", "difference_ids": ["D1"],
                                 "toward": "keeps each letter as written", "away_from": "lowers capital letters",
                                 "how": "changes only the whitespace at both ends"}]}


class ContrastWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_rejected_design_output_gives_planning_a_direction(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.update(metric="semantic", design=[{"id": "golden", "input": {"text": "  Home  "}, "expected": "Home",
                                                     "rejected": [{"output": "home", "review": "대소문자를 바꿨음"}]}])
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            call = ContrastFixture()
            run = store.begin("test", manifest, {"rounds": 2})
            graph = build_graph(call, manifest, store, run["id"], None, 2)
            async for _ in graph.astream({"checkpoint": {}}, stream_mode="updates"):
                pass
            record = store.get(run["id"])
            cp = record["checkpoint"]
            roles = [role for role, _ in call.calls]
            self.assertEqual(roles.count("R2"), 1)
            self.assertEqual(cp["contrast"]["differences"][0]["property"], "letter case")
            preference = cp["spec"]["preferences"][0]
            self.assertEqual((preference["contrast_pairs"], preference["uncertainty"]), (1, SINGLE_PAIR))
            self.assertIn("P1", [row["id"] for row in cp["spec"]["scoring_sheet"]])
            plans = [p for role, p in call.calls if role == "R6" and p.get("mode") == "plan_confirmed_items"]
            self.assertTrue(plans)
            self.assertTrue(all(p["directions"] == [{"preference": "The output keeps the letter case of the input.",
                                                     "toward": "keeps each letter as written", "away_from": "lowers capital letters",
                                                     "how": "changes only the whitespace at both ends"}] for p in plans))
            self.assertEqual(build_report(record)["contrast"]["directions"][0]["id"], "P1")

    async def graph_run(self, call, **changes):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest.update(metric="semantic", **changes)
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            run = store.begin("test", manifest, {"rounds": 2})
            graph = build_graph(call, manifest, store, run["id"], None, 2)
            async for _ in graph.astream({"checkpoint": {}}, stream_mode="updates"):
                pass
            return store.get(run["id"])

    async def test_goldens_alone_give_a_behaviour_to_keep_without_any_setting(self):
        call = ContrastFixture()
        record = await self.graph_run(call)
        cp = record["checkpoint"]
        self.assertEqual((cp["contrast"]["pairs"], [row["id"] for row in cp["contrast"]["strengths"]]), (0, ["S1"]))
        preference = cp["spec"]["preferences"][0]
        # No rejected output shows the other behaviour, so there is nothing to move away from.
        self.assertEqual((preference["strength_cases"], "away_from" in preference, "contrast_pairs" in preference), (1, False, False))
        plans = [p for role, p in call.calls if role == "R6" and p.get("mode") == "plan_confirmed_items"]
        self.assertTrue(plans and all(p["directions"] == [{"preference": "The output keeps the letter case of the input.",
                                                            "toward": "keeps each letter as written",
                                                            "how": "changes only the whitespace at both ends"}] for p in plans))

    async def test_an_analyst_that_lists_no_atom_leaves_the_run_as_it_was(self):
        call = RoleFixture()
        record = await self.graph_run(call)
        cp = record["checkpoint"]
        self.assertEqual((cp["contrast"]["differences"], cp["contrast"]["strengths"], cp["spec"]["preferences"]), ([], [], []))
        self.assertFalse(any("directions" in p for role, p in call.calls if role == "R6"))
        without_design = await self.graph_run(RoleFixture(), design=[])
        self.assertNotIn("contrast", without_design["checkpoint"])
        self.assertNotIn("contrast", build_report(without_design))


if __name__ == "__main__":
    unittest.main()
