"""A local two-page dashboard: start a run from a project input, then read its result.

    python -m rsi.dashboard --db .rsi/runs.sqlite --env-file ../.env

Page 1 (/) takes a project manifest and run options and starts `python -m rsi run` as a child process.
Page 2 (/run/<id>) compares the first pipeline with the last one and lists what was changed and why.

The server uses only the standard library, binds to 127.0.0.1 and reads the same SQLite files as the CLI.
It sends nothing anywhere except the model requests the run itself makes.
"""
import argparse
import asyncio
import base64
import binascii
import json
import secrets
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import parse_qs, urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .casefile import parse_case_file, template_csv, template_xlsx
from .importer import import_pipeline
from .model import MODEL, PIPELINE_FORMS, PROMPT_FORMS
from .report import arm_metrics, build_report
from .session import decide
from .store import Store
from .workflow import DEFAULT_PATIENCE, MAX_ROUNDS, validate_manifest

WEB = Path(__file__).parent / "web"
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8"}
MAX_BODY = 8_000_000
TEMPLATES = {"rsi-cases.csv": (template_csv, "text/csv; charset=utf-8"),
             "rsi-cases.xlsx": (template_xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}


def cli_command(db, manifest_path, options, env_file):
    command = [sys.executable, "-m", "rsi", "--db", str(db), "run", str(manifest_path),
               "--rounds", str(options["rounds"]), "--max-calls", str(options["max_calls"]),
               "--model", options["model"], "--prompt-form", options["prompt_form"],
               "--pipeline-form", options["pipeline_form"],
               "--patience", str(options["patience"])]
    return command + (["--env-file", str(env_file)] if env_file else [])


def read_options(data):
    """Validate the run options a browser may set. The environment file is fixed when the server starts."""
    if not isinstance(data, dict):
        raise ValueError("options는 JSON 객체여야 합니다.")
    unknown = sorted(set(data) - {"rounds", "max_calls", "model", "prompt_form", "pipeline_form", "patience"})
    if unknown:
        raise ValueError("대시보드 실행에 없는 옵션입니다: " + ", ".join(map(str, unknown)))
    options = {"rounds": data.get("rounds", 3), "max_calls": data.get("max_calls", 100),
               "model": data.get("model") or MODEL, "prompt_form": data.get("prompt_form", "free"),
               "pipeline_form": data.get("pipeline_form", "free"),
               "patience": data.get("patience", DEFAULT_PATIENCE)}
    if type(options["rounds"]) is not int or not 1 <= options["rounds"] <= MAX_ROUNDS:
        raise ValueError(f"회차 수는 1~{MAX_ROUNDS}이어야 합니다.")
    if type(options["patience"]) is not int or not 1 <= options["patience"] <= MAX_ROUNDS:
        raise ValueError(f"개선 없이 허용할 회차 수는 1~{MAX_ROUNDS}이어야 합니다.")
    if type(options["max_calls"]) is not int or not 1 <= options["max_calls"] <= 2000:
        raise ValueError("요청 한도는 1~2000이어야 합니다.")
    if not isinstance(options["model"], str) or not options["model"].strip() or len(options["model"]) > 100 \
            or options["model"].startswith("-"):
        raise ValueError("모델 배포 이름이 올바르지 않습니다.")
    if options["prompt_form"] not in PROMPT_FORMS:
        raise ValueError("프롬프트 형태는 free 또는 preserve입니다.")
    if options["pipeline_form"] not in PIPELINE_FORMS:
        raise ValueError("파이프라인 구조는 free 또는 preserve입니다.")
    return options


class Jobs:
    """Runs started from the dashboard. Each is one child process with its own folder of logs."""

    def __init__(self, db, env_file=None, command=cli_command):
        self.db, self.env_file, self.command = Path(db), env_file, command
        self.directory = self.db.parent / "dashboard-jobs"
        self.jobs, self.lock = {}, threading.Lock()

    def start(self, manifest, options):
        validate_manifest(manifest)
        options = read_options(options)
        job_id = uuid.uuid4().hex[:12]
        folder = self.directory / job_id
        folder.mkdir(parents=True)
        path = folder / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        with (folder / "out.json").open("w") as out, (folder / "err.log").open("w") as err:
            process = subprocess.Popen(self.command(self.db, path, options, self.env_file), cwd=ROOT,
                                       stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        with self.lock:
            self.jobs[job_id] = {"id": job_id, "process": process, "folder": folder, "project": manifest["project"],
                                 "options": options, "started": time.time(), "finished": None}
        return job_id

    def status(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        code = job["process"].poll()
        if code is not None and job["finished"] is None:
            job["finished"] = time.time()
        log = (job["folder"] / "err.log").read_text(errors="replace")
        line = next((line for line in log.splitlines() if line.startswith("run ") and "version" in line), None)
        run_id = line.split()[1] if line else None
        fields = line.split(" · ") if line else []
        status = fields[2].removeprefix("status ") if len(fields) > 2 and fields[2].startswith("status ") else None
        state = {"id": job_id, "project": job["project"], "options": job["options"], "run_id": run_id,
                 # rsi.__main__.announce: any status but running means the CLI returned the existing run with the same
                 # manifest and options instead of running.
                 "existing": status is not None and status != "running",
                 "state": "running" if code is None else "done" if code == 0 else "failed", "returncode": code,
                 "elapsed_seconds": round((job["finished"] or time.time()) - job["started"], 1),
                 "error": log.strip().splitlines()[-1][:600] if code not in (None, 0) and log.strip() else None}
        if run_id and self.db.is_file():
            try:
                with Store(self.db, read_only=True) as store:
                    state.update(store.progress(run_id))
            except Exception:  # noqa: BLE001 - the run may be between writes; the next poll reads it again.
                pass
        return state


def example_names():
    """Example files that are project manifests (others in the folder are tariffs or labels).

    Benchmark tasks of run-v2 (`meta_modules`) are left out: `run` ignores that key and would optimize the benchmark.
    """
    names = []
    for path in sorted(EXAMPLES.glob("*.json")):
        try:
            manifest = json.loads(path.read_text())
            validate_manifest(manifest)
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        if "meta_modules" not in manifest:
            names.append(path.name)
    return names


def _scores(checkpoint):
    """First and last mean score: on the held-out cases once they ran, on the development cases before."""
    final = checkpoint.get("final") or {}
    before, after, split = final.get("baseline"), final.get("working"), "final"
    if not before or not after:
        before, after, split = checkpoint.get("initial_dev"), checkpoint.get("runs"), "dev"
    if not before or not after:
        return None
    return {"split": split, "initial": arm_metrics(before)["mean_score"], "final": arm_metrics(after)["mean_score"]}


def version_index(db, project=None, cache=None):
    """One project's versions, newest first. Without a name, the project that ran most recently.

    A finished run no longer changes, so its summary is computed once and kept in `cache`.
    """
    if not Path(db).is_file():
        return {"projects": [], "project": None, "runs": []}
    cache = {} if cache is None else cache
    with Store(db, read_only=True) as store:
        projects = store.projects()
        if project not in projects:
            project = projects[0] if projects else None
        rows = []
        for row in store.runs(project) if project else []:
            summary = cache.get(row["id"]) if row["status"] != "running" else None
            if summary is None:
                checkpoint = store.get(row["id"])["checkpoint"]
                summary = {"phase": checkpoint.get("phase"), "scores": _scores(checkpoint),
                           "blocked": bool(checkpoint.get("rubric_blocked") or checkpoint.get("release_blocked"))}
                if row["status"] != "running":
                    cache[row["id"]] = summary
            rows.append({**row, **summary})
    return {"projects": projects, "project": project, "runs": rows}


def run_report(db, run_id):
    with Store(db, read_only=True) as store:
        record = store.get(run_id)
        return build_report(record, usage=store.usage_report(record), requests_by_role=store.requests_by_role(run_id),
                            versions=store.runs(record["project"])[::-1], decisions=store.decisions(run_id))


def make_handler(db, jobs, token, importer):
    db = Path(db)
    summaries = {}

    class Handler(BaseHTTPRequestHandler):
        server_version = "rsi-dashboard"

        def log_message(self, *_):
            pass

        def reply(self, status, body, content_type="application/json; charset=utf-8", download=None):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            # Refuse requests that reach this port under another name (DNS rebinding).
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost", "[::1]")

        def page(self, name):
            html = (WEB / name).read_text(encoding="utf-8").replace("{{token}}", token)
            self.reply(200, html.encode(), TYPES[".html"])

        def do_GET(self):  # noqa: N802 - name fixed by http.server
            if not self.local():
                return self.reply(403, {"error": "local requests only"})
            url = urlsplit(self.path)
            path = url.path
            try:
                if path == "/":
                    return self.page("index.html")
                if path.startswith("/run/") and path.count("/") == 2:
                    return self.page("run.html")
                if path.startswith("/static/"):
                    file = WEB / Path(path).name
                    if file.suffix in (".css", ".js") and file.is_file():
                        return self.reply(200, file.read_bytes(), TYPES[file.suffix])
                    return self.reply(404, {"error": "not found"})
                if path.startswith("/api/cases/template/"):
                    name = path.rsplit("/", 1)[1]
                    if name in TEMPLATES:
                        build, content_type = TEMPLATES[name]
                        return self.reply(200, build(), content_type, download=name)
                    return self.reply(404, {"error": "not found"})
                if path == "/api/examples":
                    return self.reply(200, {"examples": example_names(),
                                            "defaults": read_options({})})
                if path.startswith("/api/examples/"):
                    file = EXAMPLES / Path(path).name
                    if file.suffix == ".json" and file.is_file():
                        return self.reply(200, json.loads(file.read_text()))
                    return self.reply(404, {"error": "not found"})
                if path == "/api/runs":
                    project = parse_qs(url.query).get("project", [None])[0]
                    return self.reply(200, version_index(db, project, summaries))
                if path.startswith("/api/run/") and path.endswith("/manifest"):
                    with Store(db, read_only=True) as store:
                        return self.reply(200, store.get(path.split("/")[3])["manifest"])
                if path.startswith("/api/run/"):
                    return self.reply(200, run_report(db, path.rsplit("/", 1)[1]))
                if path.startswith("/api/job/"):
                    return self.reply(200, jobs.status(path.rsplit("/", 1)[1]))
            except KeyError:
                return self.reply(404, {"error": "not found"})
            except (ValueError, OSError) as error:
                return self.reply(404, {"error": str(error)})
            self.reply(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if not self.local() or not secrets.compare_digest(self.headers.get("X-RSI-Token", ""), token):
                return self.reply(403, {"error": "missing or wrong token"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("요청 본문이 비었거나 너무 큽니다.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("요청 본문은 JSON 객체여야 합니다.")
                path = self.path.split("?", 1)[0]
                if path == "/api/run":
                    if not isinstance(data.get("manifest"), dict):
                        raise ValueError("manifest는 JSON 객체여야 합니다.")
                    return self.reply(200, {"job_id": jobs.start(data["manifest"], data.get("options", {}))})
                if path == "/api/pipeline/import":
                    return self.reply(200, asyncio.run(import_pipeline(importer(), data.get("files"))))
                if path == "/api/cases/parse":
                    if not isinstance(data.get("name"), str) or not isinstance(data.get("data"), str):
                        raise ValueError("파일 이름과 내용이 필요합니다.")
                    try:
                        content = base64.b64decode(data["data"], validate=True)
                    except binascii.Error:
                        raise ValueError("파일 내용을 읽을 수 없습니다.") from None
                    return self.reply(200, parse_case_file(data["name"], content))
                if path.startswith("/api/run/") and path.endswith("/decide"):
                    run_id = path.split("/")[3]
                    with Store(db) as store:
                        record = asyncio.run(decide(store, db, run_id, data.get("decision")))
                    return self.reply(200, {"status": record["status"]})
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
                return self.reply(400, {"error": str(error)})
            self.reply(404, {"error": "not found"})

    return Handler


def serve(db, *, env_file=None, port=8765, command=cli_command, importer=None):
    """Return (server, token). The caller runs server.serve_forever()."""
    token = secrets.token_urlsafe(24)
    jobs = Jobs(db, env_file, command)
    if importer is None:
        def importer():
            from .__main__ import import_model
            return import_model(env_file)
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(db, jobs, token, importer)), token


def main():
    parser = argparse.ArgumentParser(description="Local RSI run dashboard")
    parser.add_argument("--db", type=Path, default=Path(".rsi/runs.sqlite"))
    parser.add_argument("--env-file", type=Path, help="file with the Azure endpoint and key for started runs")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    db = args.db.expanduser().resolve()
    db.parent.mkdir(parents=True, exist_ok=True)
    env_file = args.env_file.expanduser().resolve() if args.env_file else None
    server, _ = serve(db, env_file=env_file, port=args.port)
    print(f"RSI dashboard: http://127.0.0.1:{server.server_address[1]}/  (db {db})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
