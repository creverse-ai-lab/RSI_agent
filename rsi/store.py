"""Versioned RSI runs and human decisions, stored in a local SQLite database."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from .exposure import input_set, reuse_advisory
from .history import iter_rounds, round_offset
from .model import MODEL, call_parameters
from .usage import meta_requests, usage_scope, usage_totals


def _encode(data: dict) -> str:
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(encoded: str) -> str:
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class Store:
    """One owner per executing run. Keep this object open until execution pauses."""

    def __init__(self, path, *, read_only=False):
        self.path = Path(path).expanduser().resolve()
        self._lock_dir = self.path.parent / (self.path.name + ".locks")
        self._locks = {}
        self._usage_scopes = {}
        if read_only:
            self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, isolation_level=None, timeout=20)
            self.db.row_factory = sqlite3.Row
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_dir.mkdir(exist_ok=True)
        self.db = sqlite3.connect(str(self.path), isolation_level=None, timeout=20)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS projects (
                name TEXT PRIMARY KEY,
                current_run TEXT,
                approved_run TEXT
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                project TEXT NOT NULL REFERENCES projects(name),
                version INTEGER NOT NULL,
                manifest_hash TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                manifest TEXT NOT NULL,
                config TEXT NOT NULL,
                baseline TEXT,
                status TEXT NOT NULL,
                checkpoint TEXT NOT NULL DEFAULT '{}',
                UNIQUE(project, version)
            );
            CREATE TABLE IF NOT EXISTS decisions (
                run_id TEXT NOT NULL REFERENCES runs(id),
                decision TEXT NOT NULL,
                decided_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS request_usage (
                run_id TEXT NOT NULL REFERENCES runs(id),
                attempt INTEGER NOT NULL,
                scope TEXT NOT NULL,
                role TEXT NOT NULL,
                input_tokens INTEGER,
                cached_input_tokens INTEGER,
                cache_write_tokens INTEGER,
                output_tokens INTEGER,
                reasoning_tokens INTEGER,
                parameters TEXT,
                PRIMARY KEY(run_id, attempt)
            );
            CREATE TABLE IF NOT EXISTS attempts (
                run_id TEXT NOT NULL REFERENCES runs(id),
                role TEXT NOT NULL,
                count INTEGER NOT NULL,
                PRIMARY KEY(run_id, role)
            );
            CREATE TABLE IF NOT EXISTS lessons (
                run_id TEXT NOT NULL REFERENCES runs(id),
                round INTEGER NOT NULL,
                position INTEGER NOT NULL,
                project TEXT NOT NULL,
                record TEXT NOT NULL,
                PRIMARY KEY(run_id, round, position)
            );
            CREATE TABLE IF NOT EXISTS role_searches (
                fingerprint TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                report TEXT NOT NULL
            );
        """)
        if not {"started_at", "finished_at"} <= self._run_columns():
            with self._write():
                # Wall-clock bounds of a run, for reports. Older rows keep NULL.
                for column in ("started_at", "finished_at"):
                    if column not in self._run_columns():
                        self.db.execute(f"ALTER TABLE runs ADD COLUMN {column} TEXT")
        if not {"reasoning_tokens", "parameters"} <= self._usage_columns():
            with self._write():
                # Another process can open and migrate the same database concurrently.
                if "reasoning_tokens" not in self._usage_columns():
                    self.db.execute("ALTER TABLE request_usage ADD COLUMN reasoning_tokens INTEGER")
                if "parameters" not in self._usage_columns():
                    self.db.execute("ALTER TABLE request_usage ADD COLUMN parameters TEXT")

    def _run_columns(self):
        return {row["name"] for row in self.db.execute("PRAGMA table_info(runs)")}

    def _usage_columns(self):
        return {row["name"] for row in self.db.execute("PRAGMA table_info(request_usage)")}

    @contextmanager
    def _write(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def _claim(self, run_id):
        if run_id in self._locks:
            return
        # Keep the lock inode stable for the lifetime of the database. The OS
        # releases flock on process exit, including crashes between checkpoints.
        handle = (self._lock_dir / run_id).open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise ValueError(f"Run {run_id} already has an active worker") from exc
        self._locks[run_id] = handle

    def _release(self, run_id):
        self._usage_scopes.pop(run_id, None)
        handle = self._locks.pop(run_id, None)
        if handle is not None:
            handle.close()

    def begin(self, project: str, manifest: dict, config: dict, *, validate_baseline=None) -> dict:
        if not isinstance(project, str) or not project.strip():
            raise ValueError("Project name is required")
        manifest_json, config_json = _encode(manifest), _encode(config)
        manifest_hash, config_hash = _digest(manifest_json), _digest(config_json)
        with self._write():
            self.db.execute("INSERT OR IGNORE INTO projects(name) VALUES (?)", (project,))
            current = self.db.execute("""
                SELECT r.* FROM projects p JOIN runs r ON r.id = p.current_run
                WHERE p.name = ?
            """, (project,)).fetchone()
            # A failed role search has nothing to resume or review, so the same command searches again.
            if (current and current["status"] != "search_failed"
                    and (manifest_hash, config_hash) == (current["manifest_hash"], current["config_hash"])):
                record = self.get(current["id"])
                if current["status"] == "running":
                    if validate_baseline is not None:
                        validate_baseline(record["approved_pipeline"])
                    self._claim(current["id"])
                return record

            baseline = self.approved(project)
            if validate_baseline is not None:
                validate_baseline(baseline)
            run_id = uuid.uuid4().hex
            version = current["version"] + 1 if current else 1
            if current and current["status"] in ("running", "pending", "held"):
                self.db.execute("UPDATE runs SET status = 'superseded' WHERE id = ?", (current["id"],))
            self.db.execute("""
                INSERT INTO runs(id, project, version, manifest_hash, config_hash,
                                 manifest, config, baseline, status, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
            """, (run_id, project, version, manifest_hash, config_hash, manifest_json,
                  config_json, None if baseline is None else _encode(baseline)))
            self.db.execute("UPDATE projects SET current_run = ? WHERE name = ?", (run_id, project))
            self._claim(run_id)
            return self.get(run_id)

    def get(self, run_id: str) -> dict:
        row = self.db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown run {run_id}")
        data = dict(row)
        baseline = data.pop("baseline")
        data["approved_pipeline"] = json.loads(baseline) if baseline is not None else None
        for key in ("manifest", "config", "checkpoint"):
            data[key] = json.loads(data[key])
        return data

    def final_exposure(self, run_id, cases):
        """Count saved final evaluations of the same inputs in this database, including pre-fingerprint runs.

        The fingerprint is built from the case inputs, so a renamed project still counts as the same exposure.
        """
        fingerprint = input_set(cases)
        rows = self.db.execute("""
            SELECT json_extract(checkpoint, '$.final.exposure.fingerprint') AS fingerprint,
                   CASE WHEN json_type(checkpoint, '$.final.exposure') IS NULL
                        THEN json_extract(manifest, '$.final') END AS legacy_cases
            FROM runs WHERE id<>? AND json_type(checkpoint, '$.final.working')='object'
        """, (run_id,))
        count = 1
        for row in rows:
            if row["fingerprint"] == fingerprint or (
                row["legacy_cases"] and input_set(json.loads(row["legacy_cases"])) == fingerprint
            ):
                count += 1
        return {"fingerprint": fingerprint, "evaluated_runs": count, **reuse_advisory(count)}

    def _checkpoint(self, run_id: str, checkpoint: dict, status: str):
        if run_id not in self._locks:
            raise ValueError(f"No execution lease for run {run_id}; call begin() to resume")
        with self._write():
            update = self.db.execute("""
                UPDATE runs SET checkpoint = ?, status = ?
                WHERE id = ? AND status = 'running'
                  AND id = (SELECT current_run FROM projects WHERE name = runs.project)
            """, (_encode(checkpoint), status, run_id))
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} is no longer the active run")

        self._usage_scopes[run_id] = usage_scope(checkpoint)

    def save(self, run_id: str, checkpoint: dict):
        self._checkpoint(run_id, checkpoint, "running")

    def attempts(self, run_id: str) -> int:
        return self.db.execute(
            "SELECT COALESCE(SUM(count), 0) FROM attempts WHERE run_id = ?", (run_id,)
        ).fetchone()[0]

    def requests_by_role(self, run_id: str) -> dict:
        return dict(self.db.execute("SELECT role, count FROM attempts WHERE run_id = ?", (run_id,)))

    def reserve_attempt(self, run_id: str, role: str, limit: int, parameters=None) -> int:
        """Reserve before dispatch. Failed calls consume budget, including after restart."""
        with self._reservation(run_id) as scope:
            total = self.attempts(run_id)
            if total >= limit:
                raise ValueError(f"Run {run_id} exhausted its {limit}-request budget")
            self.db.execute("""
                INSERT INTO attempts(run_id, role, count) VALUES (?, ?, 1)
                ON CONFLICT(run_id, role) DO UPDATE SET count = count + 1
            """, (run_id, role))
            return self._open_usage(run_id, total + 1, scope, role, parameters)

    def reserve_meta_attempt(self, run_id: str, role: str, parameters=None) -> int:
        """Log one benchmark request of a v2 policy comparison. Its client has its own budget, not the run's.

        The ticket is negative, so the run's own attempts keep their numbers however the two kinds interleave.
        """
        with self._reservation(run_id) as scope:
            ticket = self.db.execute("SELECT MIN(0, COALESCE(MIN(attempt), 0)) - 1 FROM request_usage WHERE run_id = ?",
                                     (run_id,)).fetchone()[0]
            name, _, phase = scope.partition(":")
            return self._open_usage(run_id, ticket, f"meta:{phase}" if name == "policy" else "meta", role, parameters)

    @contextmanager
    def _reservation(self, run_id):
        """A write that only the worker of the active run may make. Yields the scope of its next request."""
        if run_id not in self._locks:
            raise ValueError(f"No execution lease for run {run_id}")
        with self._write():
            current = self.db.execute("""
                SELECT 1 FROM runs r JOIN projects p ON p.current_run = r.id
                WHERE r.id = ? AND r.status = 'running'
            """, (run_id,)).fetchone()
            if current is None:
                raise ValueError(f"Run {run_id} is no longer the active run")
            if run_id not in self._usage_scopes:
                cp = json.loads(self.db.execute("SELECT checkpoint FROM runs WHERE id = ?", (run_id,)).fetchone()[0])
                self._usage_scopes[run_id] = usage_scope(cp)
            yield self._usage_scopes[run_id]

    def _open_usage(self, run_id, ticket, scope, role, parameters):
        self.db.execute("INSERT INTO request_usage(run_id, attempt, scope, role, parameters) VALUES (?, ?, ?, ?, ?)",
                        (run_id, ticket, scope, role, _encode(parameters) if parameters is not None else None))
        return ticket

    def record_usage(self, run_id, attempt, inputs, cached, writes, outputs, reasoning=None):
        # The reservation survives interruption or HTTP failure. An absent response keeps its tokens unknown.
        changed = self.db.execute(
            "UPDATE request_usage SET input_tokens=?, cached_input_tokens=?, cache_write_tokens=?, "
            "output_tokens=?, reasoning_tokens=? WHERE run_id=? AND attempt=?",
            (inputs, cached, writes, outputs, reasoning, run_id, attempt))
        if changed.rowcount != 1:
            raise ValueError("Usage refers to an unknown request reservation")

    def usage_report(self, record):
        """Usage of the run by stage. `total` is the run itself; `meta` is the benchmark requests of its v2 policy
        comparisons, and `all` is both. Each request is in one of the first two."""
        run_id, checkpoint = record["id"], record["checkpoint"]
        config = record["config"]
        parameters = config.get("role_parameters", {})
        tariffs = config.get("model_tariffs", {})
        default_tariff = tariffs.get(config.get("model"), {
            "rates": config.get("usd_per_million_tokens"),
            "long_context_above_input_tokens": config.get("long_context_above_input_tokens"),
        })
        rates = default_tariff.get("rates")
        threshold = default_tariff.get("long_context_above_input_tokens")
        columns = self._usage_columns()
        profile = "u.parameters" if "parameters" in columns else "NULL"
        reasoning = "u.reasoning_tokens" if "reasoning_tokens" in columns else "NULL"
        source = "request_usage" if columns else """(
            SELECT NULL AS run_id, NULL AS scope, NULL AS role, NULL AS input_tokens,
                   NULL AS cached_input_tokens, NULL AS cache_write_tokens, NULL AS output_tokens WHERE 0)"""
        groups = [dict(row) for row in self.db.execute(f"""
            WITH measured AS (
                SELECT scope, role, {profile} AS profile, u.input_tokens AS request_inputs, COUNT(*) AS attempts,
                   COALESCE(SUM(input_tokens), 0) AS input_tokens,
                   COALESCE(SUM(cached_input_tokens), 0) AS cached_input_tokens,
                   COALESCE(SUM(cache_write_tokens), 0) AS cache_write_tokens,
                   COALESCE(SUM(output_tokens), 0) AS output_tokens,
                   COALESCE(SUM({reasoning}), 0) AS reasoning_tokens,
                   SUM({reasoning} IS NULL) AS attempts_without_reasoning_breakdown,
                   SUM(input_tokens IS NULL OR output_tokens IS NULL) AS attempts_without_usage,
                   SUM(cached_input_tokens IS NULL) AS attempts_without_cache_breakdown,
                   SUM(cache_write_tokens IS NULL) AS attempts_without_cache_write_breakdown
                FROM {source} u WHERE run_id=?
                GROUP BY scope, role, profile, cached_input_tokens IS NULL, cache_write_tokens IS NULL, u.input_tokens
            ), legacy AS (
                SELECT a.role, a.count - COALESCE(SUM(m.attempts), 0) AS absent
                FROM attempts a LEFT JOIN measured m ON m.role=a.role AND m.scope NOT LIKE 'meta%'
                WHERE a.run_id=? GROUP BY a.role
            )
            SELECT * FROM measured UNION ALL
            SELECT 'unattributed', role, NULL, 0, absent, 0, 0, 0, 0, 0, absent, absent, absent, absent
            FROM legacy WHERE absent > 0
        """, (run_id, run_id))]
        meta, located = {}, ("phase", "phase_round") if "v2" in checkpoint else ()
        rounds = {row["round"]: {key: row[key] for key in located} for row in iter_rounds(checkpoint)}
        if "v2" in checkpoint:
            meta = self._meta_phases(checkpoint["v2"], groups)
            for row in groups:
                if row["role"] == "POLICY" and row["scope"] == "final":
                    row["scope"] = "policy"  # Before v2.5 it was logged as the stage where Layer 1 stopped.
                elif re.fullmatch(r"round:\d+", row["scope"]):
                    # Before v2.5 every phase logged its own round numbers, so later phases overlap the first one.
                    row["scope"] = "unattributed" if round_offset(checkpoint) else f"{row['scope']}:phase:1:{row['scope'][6:]}"
        for row in groups:
            kind, *where = row["scope"].split(":")
            if kind == "round":
                rounds.setdefault(int(where[0]), {"phase": int(where[2]), "phase_round": int(where[3])} if where[1:] else {})
                row["scope"] = f"round:{where[0]}"

        for row in groups:
            if row["profile"] is None and row["role"] in parameters:
                row["profile"] = _encode(parameters[row["role"]])
            effective = json.loads(row["profile"]) if row["profile"] is not None else {}
            model = effective.get("model", config.get("model"))
            tariff = default_tariff if model == config.get("model") else tariffs.get(model, {})
            limit = tariff.get("long_context_above_input_tokens")
            row["rates"] = tariff.get("rates")
            row["long_context"] = limit is not None and (row["request_inputs"] or 0) > limit

        def summarize_role(rows):
            totals = usage_totals(rows, rates)
            profiles = {row["profile"] for row in rows}
            if len(profiles) == 1:
                profile = profiles.pop()
                if profile is not None:
                    totals["parameters"] = json.loads(profile)
            else:
                totals["by_parameters"] = [
                    {"parameters": json.loads(profile) if profile is not None else None,
                     **usage_totals([r for r in rows if r["profile"] == profile], rates)}
                    for profile in sorted(profiles, key=lambda value: value or "")
                ]
            return totals

        def summarize(rows):
            return {**usage_totals(rows, rates), "by_role": {
                role: summarize_role([r for r in rows if r["role"] == role])
                for role in sorted({r["role"] for r in rows})}}

        benchmark = [r for r in groups if r["scope"].startswith("meta")]
        own = [r for r in groups if not r["scope"].startswith("meta")]
        scopes = {r["scope"] for r in own}

        def scoped(scope):
            rows = [r for r in own if r["scope"] == scope]
            return summarize(rows) if rows or "unattributed" not in scopes else None

        def combined(rows):
            """A summary that says whether every request in it was logged and measured."""
            totals, logged = summarize(rows), None not in meta.values()
            if not logged:
                totals.update(estimated_cost_usd=None, estimated_cost_range_usd=None)
            return {**totals, "complete": logged and not totals["attempts_without_usage"]}

        policy = sorted(s for s in scopes if s.startswith("policy"))
        extra = {"policy": [{"phase": int(s[7:]) if s[7:] else None, "usage": scoped(s)} for s in policy]} if policy else {}
        # A run that ended in its role search has no v2 state yet, only the v2 configuration.
        if "v2" in config or "v2" in checkpoint or benchmark:
            by_phase = {**meta, **{r["scope"]: r["attempts"] for r in benchmark}}
            extra["meta"] = {**combined(benchmark), "by_phase": [
                {"phase": int(s[5:]) if s[5:] else None,
                 "usage": summarize([r for r in benchmark if r["scope"] == s]) if count is not None else None}
                for s, count in sorted(by_phase.items())]}
            extra["all"] = combined(groups)
        return {"usd_per_million_tokens": rates, "long_context_above_input_tokens": threshold,
                **({"model_tariffs": tariffs} if tariffs else {}), "total": summarize(own), **extra,
                **{key: scoped(key) for key in ("rsi_model_search", "role_validation") if key in scopes},
                "setup": scoped("setup"), "rounds": [{"round": n, **rounds[n], "usage": scoped(f"round:{n}")} for n in sorted(rounds)],
                "final": scoped("final"), "unattributed": scoped("unattributed")}

    def _meta_phases(self, state, groups):
        """Benchmark requests by scope. A phase that ran them without logging or counting them is None.

        Requests that a change counted but that were never logged are added to `groups` as unmeasured.
        """
        phases = {}
        for change in [*state.get("changes", []), *([state["pending_change"]] if state.get("pending_change") else [])]:
            scope, count = f"meta:{change['phase']}", meta_requests(change)
            if count != 0:
                phases[scope] = None if None in (count, phases.get(scope, 0)) else phases.get(scope, 0) + count
        for scope, count in phases.items():
            logged = sum(row["attempts"] for row in groups if row["scope"] == scope)
            absent = (count or 0) - logged
            if absent > 0:
                groups.append({"scope": scope, "role": "unattributed", "profile": None, "request_inputs": 0,
                               **dict.fromkeys(("input_tokens", "cached_input_tokens", "cache_write_tokens",
                                                "output_tokens", "reasoning_tokens"), 0),
                               **dict.fromkeys(("attempts", "attempts_without_reasoning_breakdown", "attempts_without_usage",
                                                "attempts_without_cache_breakdown",
                                                "attempts_without_cache_write_breakdown"), absent)})
            # An interrupted comparison never stored its count, but every request it sent was logged first.
            phases[scope] = count if count is not None else logged or None
        return phases

    def remember(self, run_id: str, round_number: int, project: str, lessons: list):
        """Replace this round's lessons, so a resumed round is written once."""
        with self._write():
            self.db.execute("DELETE FROM lessons WHERE run_id = ? AND round = ?", (run_id, round_number))
            self.db.executemany("INSERT INTO lessons(run_id, round, position, project, record) VALUES (?, ?, ?, ?, ?)",
                                [(run_id, round_number, index, project, _encode(lesson))
                                 for index, lesson in enumerate(lessons)])

    def recall(self, run_id: str, limit: int, project: str | None = None) -> list:
        """Lessons recorded by other runs, newest first; only one project's when it is named."""
        try:
            rows = self.db.execute("""SELECT record FROM lessons WHERE run_id != ? AND (? IS NULL OR project = ?)
                                      ORDER BY rowid DESC LIMIT ?""", (run_id, project, project, limit)).fetchall()
        except sqlite3.OperationalError:  # A read-only database created before lessons existed.
            return []
        return [json.loads(row["record"]) for row in rows]

    def role_search(self, fingerprint: str) -> dict | None:
        """A finished role search with the same inputs, from any run in this database."""
        try:
            row = self.db.execute("SELECT run_id, created_at, report FROM role_searches WHERE fingerprint = ?",
                                  (fingerprint,)).fetchone()
        except sqlite3.OperationalError:  # A read-only database created before role searches were kept.
            return None
        return None if row is None else {"run_id": row["run_id"], "created_at": row["created_at"],
                                         "report": json.loads(row["report"])}

    def keep_role_search(self, fingerprint: str, run_id: str, report: dict):
        if run_id not in self._locks:
            raise ValueError(f"No execution lease for run {run_id}")
        with self._write():
            self.db.execute("""INSERT OR REPLACE INTO role_searches(fingerprint, run_id, created_at, report)
                               VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), ?)""",
                            (fingerprint, run_id, _encode(report)))

    def pending(self, run_id: str, checkpoint: dict):
        if not isinstance(checkpoint.get("pipeline"), dict):
            raise ValueError("Review requires a pipeline in the checkpoint")
        self._checkpoint(run_id, checkpoint, "pending")
        self._finished(run_id)
        self._release(run_id)

    def fail_role_search(self, run_id: str, checkpoint: dict):
        self._checkpoint(run_id, checkpoint, "search_failed")
        self._finished(run_id)
        self._release(run_id)

    def _finished(self, run_id: str):
        with self._write():
            self.db.execute("UPDATE runs SET finished_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?", (run_id,))

    def runs(self, project: str | None = None, limit: int = 200) -> list:
        """Runs without their checkpoints, newest first; one project's versions when it is named."""
        columns = "id, project, version, status" + (", started_at, finished_at" if "started_at" in self._run_columns() else "")
        return [dict(row) for row in self.db.execute(
            f"SELECT {columns} FROM runs WHERE (? IS NULL OR project = ?) ORDER BY rowid DESC LIMIT ?",
            (project, project, limit))]

    def projects(self) -> list:
        """Project names, the one with the newest run first."""
        return [row[0] for row in self.db.execute("SELECT project FROM runs GROUP BY project ORDER BY MAX(rowid) DESC")]

    def progress(self, run_id: str) -> dict:
        """Where a run stands, read without decoding its whole checkpoint."""
        row = self.db.execute("""SELECT status, json_extract(checkpoint, '$.phase') AS phase,
                                        COALESCE(json_array_length(checkpoint, '$.rounds'), 0) AS rounds
                                 FROM runs WHERE id = ?""", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown run {run_id}")
        return {**dict(row), "requests": self.attempts(run_id)}

    def decisions(self, run_id: str) -> list:
        return [dict(row) for row in self.db.execute(
            "SELECT decision, decided_at FROM decisions WHERE run_id = ? ORDER BY rowid", (run_id,))]

    def decide(self, run_id: str, decision: str) -> dict:
        statuses = {"approve": "approved", "hold": "held", "reject": "rejected"}
        if decision not in statuses:
            raise ValueError("Decision must be approve, hold or reject")
        status = statuses[decision]
        with self._write():
            record = self.get(run_id)
            current = self.db.execute("SELECT current_run FROM projects WHERE name = ?",
                                      (record["project"],)).fetchone()[0]
            if current != run_id:
                raise ValueError("A newer run supersedes this decision")
            if decision == "approve" and record["checkpoint"].get("rubric_blocked"):
                raise ValueError("채점 기준을 확정하지 못했습니다. 검토 기록을 확인하고 가이드·골든을 보완하거나 채점을 다시 실행하세요.")
            if decision == "approve" and record["checkpoint"].get("release_blocked"):
                reasons = record["checkpoint"].get("final", {}).get("release_reasons", [])
                raise ValueError("배포 승인 보류. " + (" / ".join(reasons) or "최종 평가 결과를 확인하세요."))
            if record["status"] == status:
                return record
            if record["status"] not in ("pending", "held"):
                raise ValueError(f"Cannot decide on a {record['status']} run")
            self.db.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))
            self.db.execute("INSERT INTO decisions(run_id, decision) VALUES (?, ?)", (run_id, decision))
            if decision == "approve":
                self.db.execute("UPDATE projects SET approved_run = ? WHERE name = ?",
                                (run_id, record["project"]))
            return self.get(run_id)

    def approved_version(self, project):
        row = self.db.execute("""
            SELECT r.checkpoint, r.config, r.manifest FROM projects p JOIN runs r ON r.id = p.approved_run
            WHERE p.name=?
        """, (project,)).fetchone()
        if row is None:
            return None
        config = json.loads(row["config"])
        checkpoint = json.loads(row["checkpoint"])
        pipeline = checkpoint["pipeline"]
        if "joint_search" in json.loads(row["manifest"]):
            task = call_parameters(config.get("role_parameters", {}).get("TASK", {}), config.get("model", MODEL))
            for step in pipeline["steps"]:
                if step["op"] == "llm" and "parameters" not in step:
                    step["parameters"] = task.copy()
        version = {"pipeline": pipeline, "model": config.get("model")}
        parameters = checkpoint.get("effective_role_parameters", config.get("role_parameters"))
        if parameters is not None:
            version["role_parameters"] = parameters
        return version

    def approved(self, project: str) -> dict | None:
        version = self.approved_version(project)
        return version["pipeline"] if version else None

    def close(self):
        for run_id in list(self._locks):
            self._release(run_id)
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
