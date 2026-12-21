"""Lessons written by one run and read by a later run of another project in the same database."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.__main__ import review
from rsi.memory import (_clip, _fold, _strings, case_key, held_texts, lessons_from_round, mechanism, memory_config,
                        recall_checked, remember, repair_template, reused_proposal, select_lessons)
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from .test_redesign import DRAFT, Redesigner, code_step, proposal
from .test_sequential_repairs import PunctuationRoles
from .test_workflow import RoleFixture


def manifest(project, **options):
    return {"project": project, "guide": "Collapse repeated dots and dashes.", "metric": "exact",
            "research_features": "baseline", "pipeline": {"steps": [DRAFT]},
            "design": [{"id": f"{project}-example", "input": f"{project} x--", "expected": f"{project} x-"}],
            "dev": [{"id": f"{project}-both", "input": f"{project} a--b..", "expected": f"{project} a-b."},
                    {"id": f"{project}-clean", "input": f"{project} c-d.", "expected": f"{project} c-d."}],
            "final": [{"id": f"{project}-held", "input": f"{project} e..f--", "expected": f"{project} e.f-"}],
            "case_slots_per_round": 2, "few_shot": False, "memory": {"scope": "all"}, **options}


class MemoryGraphTest(unittest.IsolatedAsyncioTestCase):
    async def run_in(self, store, model, data, rounds=1):
        validate_manifest(data)
        run = store.begin(data["project"], data, {"test_invocation": len(store.recall("new", 200))})
        await build_graph(model, data, store, run["id"], None, rounds).ainvoke({"checkpoint": {}})
        return run["id"], store.get(run["id"])["checkpoint"]

    async def test_lessons_cross_projects_and_reach_router_patcher_and_designer(self):
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            first = PunctuationRoles()
            first_id, _ = await self.run_in(store, first, manifest("alpha"))
            self.assertFalse(any("experience" in p for _, p in first.calls))
            self.assertEqual(store.recall("another-run", 50)[0]["project"], "alpha")
            self.assertEqual(store.recall(first_id, 50), [])  # a run never reads its own lessons

            designer = Redesigner([proposal(code_step())])
            await self.run_in(store, designer, manifest("beta"))
            routing = next(p for role, p in designer.calls if role == "R6" and "mode" not in p)
            lessons = routing["experience"]
            self.assertEqual({row["project"] for row in lessons}, {"alpha"})
            self.assertEqual({row["kind"] for row in lessons}, {"item_repair"})
            self.assertEqual({(row["need"], tuple(row["mechanism"]), row["local_outcome"], row["cross_case"])
                              for row in lessons}, {("format", ("edit llm instruction",), "verified", "selected")})
            redesign, = [p for role, p in designer.calls if role == "R7" and p.get("mode") == "redesign"]
            self.assertNotIn("experience", redesign)  # alpha recorded no redesign or example trial

            third = PunctuationRoles()
            await self.run_in(store, third, manifest("gamma"))
            patch = next(p for role, p in third.calls if role == "R7" and p.get("mode") == "patch")
            self.assertEqual({row["project"] for row in patch["experience"]}, {"alpha"})
            gamma_router = next(p for role, p in third.calls if role == "R6" and "mode" not in p)
            kinds = {(row["project"], row["kind"]) for row in gamma_router["experience"]}
            self.assertEqual(kinds, {("alpha", "item_repair"), ("beta", "redesign")})
            beta = next(row for row in gamma_router["experience"] if row["project"] == "beta")
            self.assertEqual((beta["mechanism"], beta["cross_case"]), (["from llm", "to llm > code + tests"], "selected"))
            stored = json.dumps(store.recall("x", 50), ensure_ascii=False)
            for private in ("a--b..", "a-b.", "c-d.", "e..f--", '"expected"', "x--"):
                self.assertNotIn(private, stored)

    async def test_memory_is_off_by_default_and_scoped_to_the_project_when_on(self):
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            await self.run_in(store, PunctuationRoles(), manifest("alpha"))
            for setting in (None, False):
                with self.subTest(setting=setting):
                    data = manifest(f"beta-{setting}")
                    data.pop("memory") if setting is None else data.update(memory=setting)
                    silent = PunctuationRoles()
                    await self.run_in(store, silent, data)
                    self.assertFalse(any("experience" in p for _, p in silent.calls))
            self.assertEqual({row["project"] for row in store.recall("x", 50)}, {"alpha"})
            # The default scope reads this project's earlier runs and nothing from another project.
            own = PunctuationRoles()
            await self.run_in(store, own, manifest("gamma", memory=True))
            self.assertFalse(any("experience" in p for _, p in own.calls))
            again = PunctuationRoles()
            await self.run_in(store, again, {**manifest("gamma", memory=True), "guide": "Collapse repeated dashes and dots."})
            seen = [row["project"] for _, p in again.calls for row in p.get("experience", [])]
            self.assertTrue(seen)
            self.assertEqual(set(seen), {"gamma"})
        self.assertIsNone(memory_config({}))
        self.assertEqual(memory_config({"memory": True}), {"limit": 6, "scope": "project"})
        for bad in ("on", {"limit": 0}, {"limit": 21}, {"size": 3}, {"scope": "team"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                memory_config({"memory": bad})

    async def test_verified_repairs_are_recalled_and_rechecked_with_r7_fallback(self):
        class FieldRoles(RoleFixture):
            def __init__(self, reject_reuse=False, step="draft", arg="right"):
                super().__init__()
                self.reject_reuse = reject_reuse
                self.step = step
                self.arg = arg

            async def __call__(self, role, payload):
                if role == "R7" and payload["mode"] == "patch":
                    self.calls.append((role, deepcopy(payload)))
                    before, = payload["pipeline"]["steps"]
                    return {"edits": [{"index": 0, "before": before, "after": {**before, "arg": self.arg}}],
                            "check": "returns the desired field", "reason": "select the intended field"}
                if role == "R8" and self.reject_reuse and not self.patches():
                    self.calls.append((role, deepcopy(payload)))
                    return {"items": [{"id": i["id"], "status": "regressed", "reason": "fresh review rejected"}
                                      for i in payload["checklist"]], "side_effects": []}
                reply = await super().__call__(role, payload)
                if role == "R3":
                    for item in reply.get("items", []):
                        item["step"] = self.step
                return reply

            def patches(self):
                return [p for role, p in self.calls if role == "R7" and p.get("mode") == "patch"]

        for op, before_arg, after_arg, dev in (
            ("select", "wrong", "right",
             [{"id": "different", "input": {"wrong": "c", "right": "d"}, "expected": "d"},
              {"id": "same", "input": {"wrong": "e", "right": "e"}, "expected": "e"}]),
            ("expr", "{id: id, data: caption}", "{id: id, data: label}",
             [{"id": "different", "input": {"id": 1, "caption": "c", "label": "d"},
               "expected": {"id": 1, "data": "d"}},
              {"id": "same", "input": {"id": 2, "caption": "e", "label": "e"},
               "expected": {"id": 2, "data": "e"}}]),
        ):
            with self.subTest(op=op), tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
                data = manifest(
                    "fields", memory={"reuse_repairs": True}, guide="Return the right field.",
                    pipeline={"steps": [{"id": "draft", "op": op, "sources": ["input"], "arg": before_arg}]},
                    design=[{**dev[0], "id": "example", "input": {**dev[0]["input"], "example": True}}], dev=dev,
                    final=[{**dev[0], "id": "held", "input": {**dev[0]["input"], "held": True}}])
                first = FieldRoles(arg=after_arg)
                _, baseline = await self.run_in(store, first, data)
                self.assertEqual(len(first.patches()), 1)
                self.assertEqual(baseline["pipeline"]["steps"][-1]["arg"], after_arg)
                self.assertEqual(len([row for row in store.recall("new", 50) if "repair_template" in row]), 1)

                reuse = FieldRoles()
                _, reused = await self.run_in(store, reuse, data)
                self.assertEqual(reuse.patches(), [])
                self.assertTrue(any(role == "R8" for role, _ in reuse.calls))
                self.assertEqual(reused["pipeline"], baseline["pipeline"])
                self.assertEqual(reused["rounds"][0]["cases"][0]["repair_steps"][0]["memory_reuse"]["outcome"],
                                 "verified")

                fallback = FieldRoles(reject_reuse=True, arg=after_arg)
                _, rejected = await self.run_in(store, fallback, data)
                self.assertEqual(len(fallback.patches()), 1)
                self.assertEqual(rejected["pipeline"], baseline["pipeline"])
                attempts = rejected["rounds"][0]["cases"][0]["repair_steps"]
                self.assertEqual(attempts[0]["memory_reuse"]["stage"], "audit")
                self.assertEqual(attempts[0]["outcome"], "verified")

                for changed in ({"memory": True}, {"project": "other"}):
                    model = FieldRoles(arg=after_arg)
                    await self.run_in(store, model, {**data, **changed})
                    self.assertEqual(len(model.patches()), 1)

                other = FieldRoles(step="renamed", arg=after_arg)
                renamed = {**data["pipeline"]["steps"][0], "id": "renamed"}
                await self.run_in(store, other, {**data, "project": "cross-project", "pipeline": {"steps": [renamed]},
                                                 "memory": {"scope": "all", "reuse_repairs": True}})
                self.assertEqual(other.patches(), [])


    async def test_a_lesson_quoting_a_case_now_held_out_is_withheld(self):
        class Quoting(PunctuationRoles):
            async def __call__(self, role, payload):
                reply = await super().__call__(role, payload)
                if role == "R3" and payload.get("mode") == "details":
                    for item in reply["items"]:
                        item["claim"] = "For input 'ALPHA  a--b..' the output keeps the doubled mark; it should read 'alpha a-b.'"
                return reply
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            first = manifest("alpha", memory=True)
            await self.run_in(store, Quoting(), first)
            self.assertIn("a--b..", json.dumps(store.recall("x", 50)))
            # The next version holds the quoted case out: its lesson must not reach any role of that run.
            second = deepcopy(first)
            moved = second["dev"].pop(0)
            second["final"] = [moved]
            second["dev"].append({"id": "alpha-new", "input": "alpha g--h..", "expected": "alpha g-h."})
            reader = PunctuationRoles()
            run_id, cp = await self.run_in(store, reader, second)
            for role, payload in reader.calls:
                if role != "TASK":
                    self.assertNotIn("a--b..", json.dumps(payload, ensure_ascii=False))
            withheld = len([row for row in store.recall(run_id, 50) if "a--b.." in json.dumps(row)])
            self.assertGreater(withheld, 0)
            self.assertEqual(cp["rounds"][0]["memory_withheld"], withheld)
            self.assertEqual(review(store.get(run_id))["rounds"][0]["memory_withheld"], withheld)
            self.assertNotIn("memory_withheld", cp)

    async def test_the_redesign_recall_counts_what_it_withheld(self):
        lesson = {"project": "alpha", "metric": "exact", "round": 1, "kind": "redesign", "need": None,
                  "problem": "the designer saw alpha e..f-- once", "mechanism": [], "action": None, "rationale": None,
                  "predicted": None, "local_outcome": "eliminated_on_unsolved_cases",
                  "cross_case": "eliminated_on_unsolved_cases"}

        class Writing(PunctuationRoles):
            async def __call__(self, role, payload):
                if role == "R8":
                    # Another run stores a lesson quoting this run's held-out input after the cases recalled theirs.
                    store.remember(other, 1, "alpha", [lesson])
                return await super().__call__(role, payload)
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            other = store.begin("alpha", manifest("alpha"), {"other": True})["id"]
            _, cp = await self.run_in(store, Writing(), manifest("alpha", memory=True))
            self.assertEqual(cp["rounds"][0]["memory_withheld"], 1)

    def test_held_out_values_are_matched_in_lesson_text(self):
        class Lessons:
            def __init__(self, rows):
                self.rows = rows

            def recall(self, run_id, limit, project=None):
                return self.rows
        data = {"project": "p", "memory": True, "dev": [{"id": "d", "input": "visible dev input"}],
                "final": [{"id": "f", "input": {"text": "Held Text", "n": 7}, "expected": "no"}],
                "design_validation": [{"id": "v", "input": "check", "expected": "validated",
                                       "rejected": [{"output": "bad output"}]}]}
        rows = [{"problem": "mentions visible dev input"}, {"problem": "saw held   text"}, {"action": 'set {"text": "Held Text", "n": 7}'},
                {"rationale": "answer was no"}, {"predicted": "Validated"}, {"local_reason": "like bad output"},
                {"mechanism": ["edit llm instruction"]}]
        kept, withheld = recall_checked(Lessons(rows), "r", data)
        # A value shorter than four characters ("no") identifies no case and is not matched.
        self.assertEqual(kept, [rows[0], rows[3], rows[6]])
        self.assertEqual(withheld, 4)
        self.assertEqual(recall_checked(Lessons(rows), "r", {**data, "memory": False}), ([], 0))


    def test_a_lesson_sharing_a_long_piece_of_a_held_out_string_is_withheld(self):
        class Lessons:
            def __init__(self, rows):
                self.rows = rows

            def recall(self, run_id, limit, project=None):
                return self.rows
        message = "Please move the delivery of order G-7040 (standing desk, oak) to the office at 21 Teheran-ro. " * 4
        data = {"project": "p", "memory": True, "dev": [{"id": "d", "input": "x"}],
                "final": [{"id": "f", "input": {"message": message, "priority": "standard shipping"}}]}
        rows = [{"problem": _clip("The output for " + message)},
                {"problem": "R6 kept 'DELIVERY of order G-7040  (standing' unchanged"},
                {"problem": "saw 'f order G-7040 (sta' only"},
                {"action": 'set {"message": "Other text", "priority": "express"}'},
                {"rationale": "the standard shipping rule held"}]
        kept, withheld = recall_checked(Lessons(rows), "r", data)
        # Twenty shared characters after folding case and spaces quote the case, also when the 300-character clip cut
        # the quote; nineteen do not, a string shorter than twenty is matched whole as before, and the JSON keys and
        # punctuation every case of the task shares are no quotation.
        self.assertEqual((kept, withheld), ([rows[2], rows[3]], 3))

    def test_ordinary_lessons_about_the_other_cases_of_an_example_pass(self):
        class Lessons:
            def __init__(self, rows):
                self.rows = rows

            def recall(self, run_id, limit, project=None):
                return self.rows
        templates = ("The output for {} keeps text the guide says to remove.",
                     'R8 confirmed the step now returns "{}" without the trailing marker.')
        root = Path(__file__).resolve().parents[1] / "examples"
        for name in ("trim.json", "v2-voucher.json", "contrast-validation.json", "joint-search.json"):
            data = {**json.loads((root / name).read_text()), "memory": True}
            visible = [text for case in [*data["dev"], *data.get("design", [])]
                       for value in (case["input"], case.get("expected")) if value is not None
                       for text in ([value] if isinstance(value, str)
                                    else [*_strings(value), json.dumps(value, ensure_ascii=False)])]
            rows = [{"problem": template.format(text)} for text in visible for template in templates]
            whole, _ = held_texts(data)
            matched_whole = sum(any(text in _fold(row["problem"]) for text in whole) for row in rows)
            with self.subTest(example=name):
                # A lesson quoting a development or design case shares no twenty characters with a held-out string:
                # only the short held-out values matched whole, as before, withhold any of them.
                kept, withheld = recall_checked(Lessons(rows), "r", data)
                self.assertEqual(withheld, matched_whole)
                self.assertLess(withheld, len(rows))

    def test_a_lesson_from_a_run_that_saw_a_case_held_out_here_is_withheld_however_worded(self):
        class Lessons:
            def __init__(self):
                self.rows = []

            def remember(self, run_id, round_number, project, lessons):
                self.rows.extend(deepcopy(lessons))

            def recall(self, run_id, limit, project=None):
                return deepcopy(self.rows)
        trial = {"outcome": "eliminated_on_unsolved_cases", "pipeline": {"steps": [DRAFT]}, "changes": ["split the step"],
                 "reason": "the second mark of a doubled pair survived", "check": "one mark remains", "pipeline_id": "p"}
        rd = {"round": 1, "cases": [], "candidates": {}, "redesign": {"trigger": "no_repair", "trials": [trial]}}
        writer = {"project": "p", "memory": True, "design": [{"id": "e", "input": "shown example", "expected": "x"}],
                  "dev": [{"id": "d", "input": {"text": "Order  G-7 arrived late"}, "expected": "y"}],
                  "final": [{"id": "f", "input": "writer final", "expected": "z"}]}
        store = Lessons()
        remember(store, "w", writer, rd, "exact", {"steps": [DRAFT]})
        lesson, = store.rows
        seen = ("shown example", {"text": "Order  G-7 arrived late"})
        self.assertEqual(lesson["sources"], sorted(case_key(value, exact=exact) for value in seen for exact in (True, False)))
        self.assertEqual(case_key(seen[1]), case_key({"text": "order g-7 ARRIVED late"}))
        self.assertFalse({case_key("writer final"), case_key("writer final", exact=True)} & set(lesson["sources"]))
        # The same manifest read again withholds nothing, and no returned lesson carries its sources.
        kept, withheld = recall_checked(store, "r", writer)
        self.assertEqual((len(kept), withheld), (1, 0))
        self.assertNotIn("sources", kept[0])
        for held in ({"text": "Order  G-7 arrived late"}, {"text": "order g-7\tARRIVED late "}):
            with self.subTest(held=held):
                # The lesson paraphrases the case; its text quotes nothing, yet the writing run saw that input.
                reader = {"project": "p", "memory": True, "dev": [{"id": "n", "input": "new dev"}],
                          "final": [{"id": "f", "input": held, "expected": "y"}]}
                self.assertEqual(recall_checked(store, "r", reader), ([], 1))
        # A manifest whose own cases differ by spacing or letter case only (a trimming task) keeps its own lessons, and
        # still loses those of a run that saw its held-out input as written.
        trim = {"project": "p", "memory": True, "dev": [{"id": "d", "input": "Hello"}],
                "final": [{"id": "f", "input": " hello", "expected": "hello"}]}
        mine, theirs = Lessons(), Lessons()
        remember(mine, "w", trim, rd, "exact", {"steps": [DRAFT]})
        remember(theirs, "w", {**trim, "dev": [{"id": "d", "input": " hello"}], "final": []}, rd, "exact", {"steps": [DRAFT]})
        self.assertEqual([recall_checked(rows, "r", trim)[1] for rows in (mine, theirs)], [0, 1])
        # A lesson written before sources were kept is judged by its text alone, as before.
        old = {key: value for key, value in lesson.items() if key != "sources"}
        store.rows = [old, {**old, "rationale": "saw order g-7 arrived late"}]
        reader = {"project": "p", "memory": True, "dev": [{"id": "n", "input": "new dev"}],
                  "final": [{"id": "f", "input": {"text": "Order G-7 arrived late"}, "expected": "y"}]}
        self.assertEqual(recall_checked(store, "r", reader), ([old], 1))
        # A held-out value that happens to occur in a hex key is not a quotation.
        piece = lesson["sources"][0][:4]
        reader["final"] = [{"id": "f", "input": piece, "expected": "y"}]
        store.rows = [lesson]
        kept, withheld = recall_checked(store, "r", reader)
        self.assertEqual((kept, withheld), ([old], 0))


class LessonTest(unittest.TestCase):
    def test_templates_require_one_safe_authorized_match(self):
        before = {"id": "current", "op": "expr", "arg": "old", "sources": ["input"]}
        item = {"id": "i", "step": "current", "need": "select_input"}
        contract = {"component_roles": {"current": "select output"}, "expected_behavior": "select intended value"}
        case = {"scope": "fields"}
        plan = {"steps": [before]}

        def template(arg, **changes):
            return repair_template([{"index": 0, "before": before, "after": {**before, "arg": arg, **changes}}],
                                   item, case["scope"], contract)

        def lesson(arg):
            return {"kind": "item_repair", "need": "select_input", "local_outcome": "verified",
                    "cross_case": "selected", "repair_template": template(arg)}

        for arg in ("'embedded text'", "length(@)", ""):
            self.assertIsNone(template(arg))
        self.assertIsNone(template("new", each="input"))
        self.assertIsNone(template("new", sources=["other"]))
        self.assertIsNone(reused_proposal([lesson("new"), lesson("alternative")], plan, item, case, contract))
        self.assertIsNone(reused_proposal([lesson("new")], plan, item, {"scope": "other"}, contract))
        self.assertIsNone(reused_proposal([lesson("new")], plan, item, case, {"component_roles": {}}))
        self.assertIsNone(reused_proposal([lesson("new")], plan, {**item, "need": "format"}, case, contract))
        result = reused_proposal([lesson("new"), lesson("new")], plan, item, case, contract)
        self.assertEqual(result["edits"], [{"index": 0, "before": before, "after": {**before, "arg": "new"}}])

    def test_mechanism_names_operations_without_project_text(self):
        llm = {"id": "a", "op": "llm", "arg": "secret instruction", "sources": ["input"]}
        edits = [{"index": 0, "before": llm, "after": {**llm, "arg": "other"}},
                 {"index": 1, "before": None, "after": {"id": "b", "op": "code", "arg": "def run(x):\n    return x",
                                                         "sources": ["a"], "when": {"on": "a", "test": "@", "else": "a"}}},
                 {"index": 0, "before": llm, "after": {"id": "a", "op": "expr", "arg": "@", "sources": ["input"]}},
                 {"index": 0, "before": llm, "after": {**llm, "sources": ["other"]}},
                 {"index": 0, "before": llm, "after": None}]
        self.assertEqual(mechanism(edits), ["edit llm instruction", "append code + when", "replace llm with expr",
                                            "edit llm instruction and rewire its sources", "remove llm"])

    def test_round_lessons_record_prediction_and_both_outcomes(self):
        step = {"id": "draft", "op": "llm", "arg": "a", "sources": ["input"]}
        item = {"id": "i1", "need": "format", "claim": "Too   long " + "x" * 400,
                "repair_plan": {"action": "Tighten the instruction", "expected_behavior": "Shorter"},
                "proposal": {"edits": [{"index": 0, "before": step, "after": {**step, "arg": "b"}}],
                             "reason": "The limit was missing", "check": "Output has at most 20 words"}}
        rd = {"round": 1, "selected": "base", "candidates": {"cand": {"comparison": {
                  "eligible": False, "pairs": {"other": {"delta": -1, "new_violations": []}}}}},
              "cases": [{"case_id": "c", "items": [item, {**deepcopy(item), "id": "i2"}],
                         "repair_origin": {"candidate_id": "cand"},
                         "repair_steps": [{"id": "i1", "outcome": "verified", "reason": "reflected"},
                                          {"id": "i2", "outcome": "rejected", "reason": "R8 found a regression"},
                                          {"id": "i3", "outcome": "unattempted"}]}]}
        held, failed = lessons_from_round(rd, "p", "semantic", {"steps": [step]})
        self.assertEqual((held["local_outcome"], held["cross_case"]), ("verified", "regressed_another_case"))
        self.assertEqual((failed["local_outcome"], failed["cross_case"]), ("rejected", "not_compared"))
        self.assertEqual((held["predicted"], held["rationale"]), ("Output has at most 20 words", "The limit was missing"))
        self.assertLessEqual(len(held["problem"]), 300)
        self.assertTrue(held["problem"].startswith("Too long x"))

    def test_selection_prefers_the_same_need_and_measured_results_without_repeats(self):
        def lesson(need, cross, kind="item_repair", how="edit llm instruction"):
            return {"kind": kind, "need": need, "mechanism": [how], "local_outcome": "verified", "cross_case": cross}
        pool = [lesson("missing_fact", "selected"), lesson("format", "not_compared"), lesson("format", "selected"),
                lesson("format", "selected"), lesson(None, "selected", "redesign", "to code")]
        picked = select_lessons(pool, {"format"}, 3)
        self.assertEqual([(row["need"], row["cross_case"]) for row in picked],
                         [("format", "selected"), ("format", "not_compared"), ("missing_fact", "selected")])
        self.assertEqual([row["kind"] for row in select_lessons(pool, (), 5, kinds=("redesign",))], ["redesign"])


if __name__ == "__main__":
    unittest.main()
