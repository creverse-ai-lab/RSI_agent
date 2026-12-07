"""Versioned RSI runs and human decisions, stored in a local SQLite database."""

from __future__ import annotations

import fcntl
import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path


def _encode(data: dict) -> str:
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(encoded: str) -> str:
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class Store:
    """One owner per executing run. Keep this object open until execution pauses."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_dir = self.path.parent / (self.path.name + ".locks")
        self._lock_dir.mkdir(exist_ok=True)
        self._locks = {}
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
            CREATE TABLE IF NOT EXISTS attempts (
                run_id TEXT NOT NULL REFERENCES runs(id),
                role TEXT NOT NULL,
                count INTEGER NOT NULL,
                PRIMARY KEY(run_id, role)
            );
        """)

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
        handle = self._locks.pop(run_id, None)
        if handle is not None:
            handle.close()

    def begin(self, project: str, manifest: dict, config: dict) -> dict:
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
            if current and (manifest_hash, config_hash) == (current["manifest_hash"], current["config_hash"]):
                if current["status"] == "running":
                    self._claim(current["id"])
                return self.get(current["id"])

            run_id = uuid.uuid4().hex
            version = current["version"] + 1 if current else 1
            if current and current["status"] in ("running", "pending", "held"):
                self.db.execute("UPDATE runs SET status = 'superseded' WHERE id = ?", (current["id"],))
            baseline = self.approved(project)
            self.db.execute("""
                INSERT INTO runs(id, project, version, manifest_hash, config_hash,
                                 manifest, config, baseline, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running')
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

    def save(self, run_id: str, checkpoint: dict):
        self._checkpoint(run_id, checkpoint, "running")

    def attempts(self, run_id: str) -> int:
        return self.db.execute(
            "SELECT COALESCE(SUM(count), 0) FROM attempts WHERE run_id = ?", (run_id,)
        ).fetchone()[0]

    def requests_by_role(self, run_id: str) -> dict:
        return dict(self.db.execute("SELECT role, count FROM attempts WHERE run_id = ?", (run_id,)))

    def reserve_attempt(self, run_id: str, role: str, limit: int) -> int:
        """Reserve before dispatch. Failed calls consume budget, including after restart."""
        if run_id not in self._locks:
            raise ValueError(f"No execution lease for run {run_id}")
        with self._write():
            current = self.db.execute("""
                SELECT 1 FROM runs r JOIN projects p ON p.current_run = r.id
                WHERE r.id = ? AND r.status = 'running'
            """, (run_id,)).fetchone()
            if current is None:
                raise ValueError(f"Run {run_id} is no longer the active run")
            total = self.attempts(run_id)
            if total >= limit:
                raise ValueError(f"Run {run_id} exhausted its {limit}-request budget")
            self.db.execute("""
                INSERT INTO attempts(run_id, role, count) VALUES (?, ?, 1)
                ON CONFLICT(run_id, role) DO UPDATE SET count = count + 1
            """, (run_id, role))
            return total + 1

    def pending(self, run_id: str, checkpoint: dict):
        if not isinstance(checkpoint.get("pipeline"), dict):
            raise ValueError("Review requires a pipeline in the checkpoint")
        self._checkpoint(run_id, checkpoint, "pending")
        self._release(run_id)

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

    def approved(self, project: str) -> dict | None:
        row = self.db.execute("""
            SELECT r.checkpoint FROM projects p JOIN runs r ON r.id = p.approved_run
            WHERE p.name = ?
        """, (project,)).fetchone()
        return None if row is None else json.loads(row["checkpoint"])["pipeline"]

    def close(self):
        for run_id in list(self._locks):
            self._release(run_id)
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
