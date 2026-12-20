"""Count evaluations on identical input sets without storing their input values."""
import hashlib
import json
import sqlite3
from contextlib import closing


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def input_set(cases):
    """Changing case labels, IDs, or order does not create fresh inputs."""
    return _digest(sorted({_digest(case["input"]) for case in cases}))


def reuse_advisory(count):
    if count < 2:
        return {}
    return {"advisory": "This input set has been evaluated repeatedly. Use fresh cases for an independent confirmation."}


def confirmation_exposure(holdout, history, held, iteration_id, exposure_db=None):
    """Count completed candidate-confirmation iterations, including ones that failed confirmation."""
    names = sorted(row["manifest"]["project"] for row in holdout)
    fingerprint = _digest(sorted((row["manifest"]["project"],
                                  [(split, input_set(row["manifest"].get(split, [])))
                                   for split in ("design", "dev", "final", "design_validation")
                                   if split != "design_validation" or split in row["manifest"]]) for row in holdout))
    known = {iteration_id}
    legacy = set()
    for prior in history:
        record = prior.get("holdout_exposure") or {}
        if record.get("fingerprint") == fingerprint and prior.get("iteration_id"):
            known.add(prior["iteration_id"])
        elif not record and prior.get("holdout_result") and sorted(prior.get("holdout", [])) == names:
            # Old reports have no input fingerprints. Do not call these exact matches.
            legacy.add(prior.get("iteration_id") or _digest(prior))
    if exposure_db is not None:
        with closing(sqlite3.connect(exposure_db, timeout=30)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS confirmations "
                       "(fingerprint TEXT, iteration_id TEXT, PRIMARY KEY(fingerprint, iteration_id))")
            db.executemany("INSERT OR IGNORE INTO confirmations VALUES (?, ?)",
                           [(fingerprint, key) for key in known])
            count, = db.execute("SELECT count(*) FROM confirmations WHERE fingerprint=?", (fingerprint,)).fetchone()
    else:
        count = len(known)
    return {"fingerprint": fingerprint, "evaluated_iterations": count, **reuse_advisory(count),
            "legacy_name_matches_in_history": len(legacy), "rechecked_scenarios": len(
                (held.get("rechecked") or {}).get("failed_first", []))}
