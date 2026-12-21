"""The run report and the local dashboard server, without a model."""
import asyncio
import base64
import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from rsi.casefile import template_csv, template_xlsx
from rsi.dashboard import read_options, run_report, serve, version_index
from rsi.report import build_report, pipeline_diff, targets
from rsi.store import Store
from rsi.workflow import build_graph
from .test_workflow import RoleFixture


def trim_manifest():
    return json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())


async def finished_run(store, manifest, rounds=2):
    record = store.begin(manifest["project"], manifest, {"rounds": rounds, "max_calls": 80, "model": "m"})
    await build_graph(RoleFixture(), manifest, store, record["id"], None, rounds).ainvoke({"checkpoint": {}})
    return record["id"]


class ReportTest(unittest.IsolatedAsyncioTestCase):
    async def test_report_compares_first_and_last_pipeline_and_explains_each_target(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory, "runs.sqlite")
            with Store(db) as store:
                run_id = await finished_run(store, trim_manifest())
            report = run_report(db, run_id)
        self.assertEqual((report["run"]["project"], report["run"]["status"], report["release"]["can_decide"]),
                         ("trim-example", "pending", True))
        self.assertIsNotNone(report["run"]["duration_seconds"])
        rows = {(row["split"], row["key"]): row for row in report["comparison"]}
        self.assertEqual((rows["final", "mean_score"]["initial"], rows["final", "mean_score"]["final"],
                          rows["final", "mean_score"]["delta"], rows["final", "mean_score"]["better"]), (0, 1, 1, "up"))
        self.assertEqual((rows["dev", "ready"]["initial"], rows["dev", "ready"]["final"]), (1, 2))
        self.assertEqual({row["key"] for row in report["comparison"]},
                         {"mean_score", "ready", "errors", "task_calls", "input_tokens", "output_tokens", "mean_ms"})
        cases = {(row["split"], row["id"]): row for row in report["cases"]}
        self.assertEqual((cases["dev", "leading"]["change"], cases["dev", "already-clean"]["change"],
                          cases["final", "held-out"]["change"]), ("improved", "same", "improved"))
        self.assertEqual([row["id"] for row in report["examples"]], ["held-out", "leading"])  # held-out cases first
        example = report["examples"][0]
        self.assertEqual((example["initial_output"], example["final_output"], example["expected"]),
                         ("Red  Room\t", "Red  Room", "Red  Room"))
        self.assertTrue(report["pipeline"]["changed"])
        self.assertEqual([(row["id"], row["change"]) for row in report["pipeline"]["steps"]],
                         [("draft", "same"), ("finish", "added")])
        applied = [row for row in report["targets"] if row["reflected"]]
        self.assertEqual(len(applied), 1)
        self.assertEqual((applied[0]["round"], applied[0]["case_id"], applied[0]["modified"]), (1, "leading", "verified"))
        self.assertIn("선택된 파이프라인", applied[0]["reason"])
        # Every exact development case matched after round 1, so no second round re-diagnosed them.
        (first,) = report["flow"]["rounds"]
        self.assertEqual((first["outcome"], first["candidates"][0]["source"], first["candidates"][0]["verdict"]),
                         ("후보 채택", "항목별 수정", "selected"))
        self.assertEqual((report["flow"]["initial_steps"], report["flow"]["final_steps"]), (["select"], ["select", "strip"]))
        self.assertEqual(report["versions"][0]["version"], 1)
        self.assertEqual(report["cost"]["requests"], 0)  # the stand-in model records no requests

    def test_pipeline_diff_marks_added_removed_and_changed_steps(self):
        step = lambda name, op="strip", arg="": {"id": name, "op": op, "sources": ["input"], "arg": arg}  # noqa: E731
        before = {"steps": [step("a"), step("b", "select", "x"), step("c")]}
        after = {"steps": [step("a"), step("c", "code", "def run(v):\n    return v"), step("d")]}
        self.assertEqual([(row["id"], row["change"]) for row in pipeline_diff(before, after)],
                         [("a", "same"), ("b", "removed"), ("c", "changed"), ("d", "added")])

    def test_a_verified_repair_in_an_unselected_candidate_is_not_reflected(self):
        item = {"id": "i1", "claim": "c", "step": "s", "need": "format", "validity": {"status": "confirmed"},
                "feasibility": {"status": "possible"}, "repair_attempted": True, "reason": "applied"}
        other = {**item, "id": "i2", "repair_attempted": False, "reason": "Duplicate plan; representative is i1"}
        rd = {"round": 1, "selected": "base", "cases": [{
                  "case_id": "c1", "items": [item, other], "repair_origin": {"candidate_id": "cand"},
                  "repair_steps": [{"id": "i1", "outcome": "verified", "reason": "ok"}]}],
              "candidates": {"cand": {"pipeline": {"steps": []}, "comparison": {
                  "eligible": False, "pairs": {"c2": {"delta": -1, "new_violations": []}}}}}}
        first, second = targets({"rounds": [rd]})
        self.assertEqual((first["modified"], first["reflected"]), ("verified", False))
        self.assertIn("다른 사례에서 회귀: c2", first["reason"])
        self.assertEqual((second["modified"], second["reflected"]), ("not_attempted", False))
        self.assertEqual(second["reason"], "다른 수정 대상과 같은 수정이라 대표 항목만 진행했습니다. 대표 항목: i1")
        rd["selected"] = "cand"
        self.assertTrue(targets({"rounds": [rd]})[0]["reflected"])

    def test_a_finding_fixed_by_a_selected_redesign_counts_as_reflected(self):
        item = {"id": "i1", "claim": "c", "step": "s", "need": "format", "validity": {"status": "confirmed"},
                "feasibility": {"status": "possible"}, "repair_attempted": False,
                "reason": "Repair withheld during authorization: missing path"}
        dismissed = {**item, "id": "i2", "validity": {"status": "rejected"}}
        arm = {"pipeline": {"steps": []}, "comparison": {"eligible": True, "pairs": {
            "c1": {"delta": 1, "new_violations": [], "readiness_after": "ready"}}}}
        rd = {"round": 1, "selected": "new", "cases": [{"case_id": "c1", "items": [item, dismissed]}],
              "candidates": {"new": arm}, "redesign": {"trials": [{"pipeline_id": "new"}]}}
        first, second = targets({"rounds": [rd]})
        self.assertEqual((first["reflected"], first["modified"], first["modified_label"]),
                         (True, "other_stage", "전체 재설계로 해결"))
        self.assertIn("missing path", first["reason"])
        self.assertFalse(second["reflected"])  # a finding the validity check rejected was never a target
        rd["selected"] = "base"
        self.assertFalse(targets({"rounds": [rd]})[0]["reflected"])

    def test_a_later_phase_finds_its_composed_repairs_by_the_round_number_of_its_phase(self):
        item = {"id": "i1", "claim": "c", "validity": {"status": "confirmed"}, "repair_attempted": True}
        rd = {"round": 1, "selected": "merged", "composition": {"pipeline_id": "merged", "sources": ["1/c1"]},
              "cases": [{"case_id": "c1", "items": [item], "repair_origin": {"candidate_id": "own"},
                         "repair_steps": [{"id": "i1", "outcome": "verified"}]}],
              "candidates": {"merged": {"pipeline": {"steps": []}, "comparison": {"eligible": True}}}}
        checkpoint = {"v2": {"phases": [{"phase": 1, "round_log": [{**rd, "selected": None}]}], "changes": []}, "rounds": [rd]}
        rows = targets(checkpoint)
        self.assertEqual([(row["round"], row["phase"], row["phase_round"], row["reflected"]) for row in rows],
                         [(1, 1, 1, False), (2, 2, 1, True)])

    def test_a_run_that_has_not_started_evaluating_still_reports(self):
        record = {"id": "r", "project": "p", "version": 1, "status": "running", "checkpoint": {},
                  "manifest": {"project": "p", "dev": [], "final": []}, "config": {}}
        report = build_report(record)
        self.assertEqual((report["comparison"], report["cases"], report["pipeline"], report["targets"]), ([], [], None, []))
        self.assertFalse(report["release"]["can_decide"])


class StoreTimeTest(unittest.TestCase):
    def test_runs_record_their_wall_clock_bounds_and_old_databases_are_migrated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "runs.sqlite")
            with Store(path) as store:
                record = store.begin("p", {"project": "p"}, {})
                self.assertRegex(record["started_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
                self.assertIsNone(record["finished_at"])
                store.pending(record["id"], {"pipeline": {"steps": []}})
                self.assertIsNotNone(store.get(record["id"])["finished_at"])
                self.assertEqual([(row["project"], row["status"]) for row in store.runs()], [("p", "pending")])
                self.assertEqual((store.projects(), store.runs("none")), (["p"], []))
            raw = sqlite3.connect(path)
            raw.executescript("ALTER TABLE runs DROP COLUMN started_at; ALTER TABLE runs DROP COLUMN finished_at;")
            raw.close()
            with Store(path, read_only=True) as store:  # a read-only open cannot migrate and must still list runs
                self.assertEqual(store.runs()[0]["project"], "p")
            with Store(path) as store:
                self.assertIn("started_at", store.runs()[0])


def fake_command(db, manifest_path, options, env_file):
    script = "import sys; sys.stderr.write('run abc123 · version 1 · status running\\n'); print('{}')"
    project = json.loads(Path(manifest_path).read_text())["project"]
    if project in ("again", "reworded"):  # rsi.__main__.announce
        explanation = ("the same manifest and options returned this existing run; nothing was run" if project == "again"
                       else "an earlier run had these inputs")
        script = f"import sys; sys.stderr.write('run abc123 · version 1 · status pending\\n{explanation}\\n'); print('{{}}')"
    if project == "resumed":
        script = ("import sys; sys.stderr.write('run abc123 · version 2 · status running\\n"
                  "returned this existing run\\n'); print('{}')")
    if project == "fails":
        script = "import sys; sys.stderr.write('ValueError: no credentials\\n'); sys.exit(2)"
    return [sys.executable, "-c", script]


async def fake_reader(role, payload):
    if "nothing" in payload["files"][0]["text"]:
        return {"pipeline": None, "reason": "No model call."}
    return {"pipeline": {"steps": [{"id": "answer", "op": "llm", "sources": ["input"], "arg": "Answer {q}"}]},
            "reason": "Answers a question.", "notes": ["one call"], "input_fields": [], "unsupported": []}


class ServerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = Path(self.directory.name, "runs.sqlite")
        with Store(self.db) as store:
            self.run_id = await finished_run(store, trim_manifest())
        self.server, self.token = serve(self.db, port=0, command=fake_command, importer=lambda: fake_reader)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    async def asyncTearDown(self):
        await asyncio.to_thread(self.server.shutdown)  # shutdown() waits for the serving thread
        self.server.server_close()
        self.directory.cleanup()

    def call(self, path, body=None, *, token=None, host=None):
        request = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode())
        if token:
            request.add_header("X-RSI-Token", token)
        if host:
            request.add_header("Host", host)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.read().decode(), response.headers
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode(), error.headers

    def test_pages_and_read_endpoints(self):
        status, page, headers = self.call("/")
        self.assertEqual(status, 200)
        self.assertIn(f'<meta name="rsi-token" content="{self.token}">', page)
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertNotIn("style=", page)  # the policy forbids inline styles
        self.assertEqual(self.call(f"/run/{self.run_id}")[0], 200)
        self.assertEqual(self.call("/static/dashboard.js")[0], 200)
        examples = json.loads(self.call("/api/examples")[1])
        self.assertIn("trim.json", examples["examples"])
        self.assertNotIn("joint-search-tariffs.json", examples["examples"])  # only project manifests are offered
        self.assertNotIn("meta-flight.json", examples["examples"])  # a run-v2 benchmark task, not a project to optimize
        self.assertIn("v2-voucher.json", examples["examples"])  # a plain project that `run` takes as it is
        for field in ('id="project"', 'id="guide"', 'id="metric"', 'id="steps"', 'id="cases"', 'id="no-pipeline"'):
            self.assertIn(field, page)
        self.assertNotIn('id="manifest"', page)  # the single JSON box was replaced by separate inputs
        self.assertEqual((examples["defaults"]["rounds"], examples["defaults"]["patience"]), (3, 2))
        self.assertEqual(json.loads(self.call("/api/examples/trim.json")[1])["project"], "trim-example")
        index = json.loads(self.call("/api/runs")[1])
        runs = index["runs"]
        self.assertEqual((index["projects"], index["project"]), (["trim-example"], "trim-example"))
        self.assertEqual((runs[0]["id"], runs[0]["scores"]), (self.run_id, {"split": "final", "initial": 0, "final": 1}))
        self.assertEqual(json.loads(self.call(f"/api/run/{self.run_id}/manifest")[1])["project"], "trim-example")
        report = json.loads(self.call(f"/api/run/{self.run_id}")[1])
        self.assertEqual(report["run"]["id"], self.run_id)
        self.assertEqual(version_index(self.db)["runs"][0]["version"], 1)

    async def test_the_list_is_one_projects_versions(self):
        with Store(self.db) as store:
            other = {**trim_manifest(), "project": "other"}
            for case in other["design"] + other["dev"] + other["final"]:
                case["id"] = "o-" + case["id"]
            await finished_run(store, other)
            newer = {**trim_manifest(), "guide": trim_manifest()["guide"] + " "}
            second = await finished_run(store, newer)
        cache = {}
        latest = version_index(self.db, cache=cache)
        self.assertEqual((latest["projects"], latest["project"]), (["trim-example", "other"], "trim-example"))
        self.assertEqual([(row["version"], row["status"]) for row in latest["runs"]], [(2, "pending"), (1, "superseded")])
        self.assertEqual(latest["runs"][0]["id"], second)
        self.assertEqual(set(cache), {second, self.run_id})  # finished summaries are computed once
        cache[second] = {"phase": "cached", "scores": None, "blocked": False}
        self.assertEqual(version_index(self.db, cache=cache)["runs"][0]["phase"], "cached")
        chosen = json.loads(self.call("/api/runs?project=other")[1])
        self.assertEqual((chosen["project"], [row["version"] for row in chosen["runs"]]), ("other", [1]))
        self.assertEqual(json.loads(self.call("/api/runs?project=missing")[1])["project"], "trim-example")
        report = run_report(self.db, second)
        self.assertEqual([(row["version"], row["project"]) for row in report["versions"]],
                         [(1, "trim-example"), (2, "trim-example")])
        with Store(self.db, read_only=True) as store:
            self.assertEqual(store.progress(second), {"status": "pending", "phase": "review", "rounds": 1, "requests": 0})

    def test_requests_from_elsewhere_and_paths_outside_the_app_are_refused(self):
        self.assertEqual(self.call("/api/runs", host="evil.example")[0], 403)
        for path in ("/static/..%2f..%2fstore.py", "/static/../store.py", "/api/examples/..%2f..%2f.env",
                     "/api/run/unknown", "/api/job/unknown", "/nothing"):
            with self.subTest(path=path):
                self.assertEqual(self.call(path)[0], 404)
        manifest = trim_manifest()
        self.assertEqual(self.call("/api/run", {"manifest": manifest})[0], 403)
        self.assertEqual(self.call("/api/run", {"manifest": manifest}, token="wrong")[0], 403)
        self.assertEqual(self.call(f"/api/run/{self.run_id}/decide", {"decision": "approve"})[0], 403)

    def test_a_started_run_is_validated_launched_and_tracked(self):
        bad = self.call("/api/run", {"manifest": {"project": "x"}}, token=self.token)
        self.assertEqual(bad[0], 400)
        for options in ({"rounds": 11}, {"patience": 0}, {"max_calls": 0}, {"model": "--help"}, {"prompt_form": "strict"}):
            with self.subTest(options=options):
                self.assertEqual(self.call("/api/run", {"manifest": trim_manifest(), "options": options}, token=self.token)[0], 400)
        status, body, _ = self.call("/api/run", {"manifest": trim_manifest(), "options": {"rounds": 1, "max_calls": 30}},
                                    token=self.token)
        self.assertEqual(status, 200)
        job = self.wait(json.loads(body)["job_id"])
        self.assertEqual((job["state"], job["run_id"], job["project"], job["options"]["rounds"]),
                         ("done", "abc123", "trim-example", 1))
        self.assertFalse(job["existing"])
        job = self.wait(json.loads(self.call("/api/run", {"manifest": {**trim_manifest(), "project": "again"}}, token=self.token)[1])["job_id"])
        self.assertEqual((job["state"], job["run_id"], job["existing"]), ("done", "abc123", True))
        # The flag is the status field: a reworded explanation keeps it, and a running run's own text cannot set it.
        for project, existing in (("reworded", True), ("resumed", False)):
            job = self.wait(json.loads(self.call("/api/run", {"manifest": {**trim_manifest(), "project": project}},
                                                 token=self.token)[1])["job_id"])
            self.assertEqual((job["run_id"], job["existing"]), ("abc123", existing), project)
        failing = {**trim_manifest(), "project": "fails"}
        job = self.wait(json.loads(self.call("/api/run", {"manifest": failing}, token=self.token)[1])["job_id"])
        self.assertEqual((job["state"], job["returncode"]), ("failed", 2))
        self.assertIn("no credentials", job["error"])
        saved = list(Path(self.directory.name, "dashboard-jobs").glob("*/manifest.json"))
        self.assertEqual(len(saved), 5)

    def wait(self, job_id):
        for _ in range(100):
            job = json.loads(self.call(f"/api/job/{job_id}")[1])
            if job["state"] != "running":
                return job
            time.sleep(0.05)
        self.fail("job did not finish")

    def test_the_reviewer_decides_from_the_dashboard(self):
        status, body, _ = self.call(f"/api/run/{self.run_id}/decide", {"decision": "later"}, token=self.token)
        self.assertEqual(status, 400)
        self.assertIn("approve, hold or reject", body)
        self.assertEqual(json.loads(self.call(f"/api/run/{self.run_id}/decide", {"decision": "hold"}, token=self.token)[1]),
                         {"status": "held"})
        self.assertEqual(json.loads(self.call(f"/api/run/{self.run_id}/decide", {"decision": "approve"}, token=self.token)[1]),
                         {"status": "approved"})
        report = json.loads(self.call(f"/api/run/{self.run_id}")[1])
        self.assertEqual((report["run"]["status"], report["release"]["can_decide"],
                          [row["decision"] for row in report["release"]["decisions"]]), ("approved", False, ["hold", "approve"]))

    def test_a_body_or_options_that_are_not_an_object_are_refused_with_a_reason(self):
        for path in ("/api/run", "/api/cases/parse", "/api/pipeline/import", f"/api/run/{self.run_id}/decide"):
            for body in ([], "text", 1):
                with self.subTest(path=path, body=body):
                    status, text, _ = self.call(path, body, token=self.token)
                    self.assertEqual((status, json.loads(text)["error"]), (400, "요청 본문은 JSON 객체여야 합니다."))
        for options, error in (([1], "options는 JSON 객체여야 합니다."), (None, "options는 JSON 객체여야 합니다."),
                               ({"bogus": 1, "phases": 2, "meta_task": "x"}, "대시보드 실행에 없는 옵션입니다: bogus, meta_task, phases")):
            with self.subTest(options=options):
                status, text, _ = self.call("/api/run", {"manifest": trim_manifest(), "options": options}, token=self.token)
                self.assertEqual((status, json.loads(text)["error"]), (400, error))
        self.assertFalse(Path(self.directory.name, "dashboard-jobs").exists())

    def test_case_templates_download_and_an_upload_is_parsed(self):
        for name, build in (("rsi-cases.csv", template_csv), ("rsi-cases.xlsx", template_xlsx)):
            with self.subTest(name=name):
                request = urllib.request.Request(f"{self.base}/api/cases/template/{name}")
                with urllib.request.urlopen(request, timeout=10) as response:
                    body = response.read()
                    self.assertEqual(response.headers["Content-Disposition"], f'attachment; filename="{name}"')
                if name.endswith(".csv"):
                    self.assertEqual(body, build())
                upload = {"name": name, "data": base64.b64encode(body).decode()}
                self.assertEqual(self.call("/api/cases/parse", upload)[0], 403)  # needs the page token
                status, parsed, _ = self.call("/api/cases/parse", upload, token=self.token)
                self.assertEqual(status, 200)
                self.assertEqual([len(json.loads(parsed)[split]) for split in ("design", "dev", "final")], [1, 2, 1])
        self.assertEqual(self.call("/api/cases/template/other.txt")[0], 404)
        bad = {"name": "x.csv", "data": base64.b64encode("id,input\na,b\n".encode()).decode()}
        status, body, _ = self.call("/api/cases/parse", bad, token=self.token)
        self.assertEqual(status, 400)
        self.assertIn("구역 열이 없습니다", body)
        self.assertEqual(self.call("/api/cases/parse", {"name": "x.csv", "data": "@@"}, token=self.token)[0], 400)

    def test_a_pipeline_is_read_from_uploaded_source(self):
        files = {"files": [{"name": "graph.py", "text": "llm.invoke('Answer {q}')"}]}
        self.assertEqual(self.call("/api/pipeline/import", files)[0], 403)
        status, body, _ = self.call("/api/pipeline/import", files, token=self.token)
        result = json.loads(body)
        self.assertEqual((status, result["pipeline"]["steps"][0]["id"], result["notes"]), (200, "answer", ["one call"]))
        empty = {"files": [{"name": "a.py", "text": "nothing here"}]}
        self.assertIsNone(json.loads(self.call("/api/pipeline/import", empty, token=self.token)[1])["pipeline"])
        self.assertEqual(self.call("/api/pipeline/import", {"files": []}, token=self.token)[0], 400)

    def test_run_options_have_safe_defaults(self):
        self.assertEqual(read_options({}), {"rounds": 3, "max_calls": 100, "model": "gpt-6.1-sol", "prompt_form": "free",
                                            "pipeline_form": "free", "patience": 2})
        with self.assertRaises(ValueError):
            read_options({"pipeline_form": "locked"})


if __name__ == "__main__":
    unittest.main()
