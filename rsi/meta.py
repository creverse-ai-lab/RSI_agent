"""The outer loop: improve the optimizer itself from its own benchmark runs.

The inner loop repairs one task pipeline. This loop treats the optimizer as the thing under repair. Its
editable surface is deliberately small: strategy notes appended to the roles that diagnose, judge
feasibility, route and design (model.STRATEGY_ROLES). Graders and audits stay fixed, so a note cannot
improve a result by weakening the measurement.

One iteration:
  1. Run the benchmark with the current strategy (baseline) on the tuning and holdout partitions.
  2. A reviewer role reads digests of the tuning runs only and proposes notes.
  3. Each proposal is probed alone on the tuning partition against the baseline.
  4. The proposals that pass are composed and confirmed on the holdout partition.
  5. The confirmed strategy is written beside the report. A person adopts it with `adopt`.
"""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from collections import Counter
from pathlib import Path

from .exposure import confirmation_exposure
from .history import iter_rounds
from .model import (MAX_NOTE_CHARS, MAX_NOTES_PER_ROLE, MODEL, PROMPT_DIR, STRATEGY_FILE, STRATEGY_ROLES, AzureModel,
                    check_strategy, load_strategy)
from .reliability import is_ready
from .report import arm_metrics

TEXT_LIMIT = 200
EMPTY = {"version": 0, "notes": {}}

# Freeze the v1 catalog assignment. initial-sort was exposed to the reviewer
# in an early iteration, so it belongs to tuning even though the original
# alternating split also assigned it to holdout in another iteration.
CATALOG_TUNE = frozenset({
    "hold-policy", "hold-late-regression",
    "initial-mask", "initial-template", "initial-sort",
    "case-sensitive", "stable-copy", "typed-flag", "verbatim", "byte-like-id",
    "dedup-order", "revision", "newlines", "active-count", "trim", "wrong-wire", "inventory",
})
CATALOG_HOLDOUT = frozenset({
    "hold-registry",
    "nullable-keys", "array-index", "path", "literal-delimiter", "unicode-tokens",
    "aliases", "priority", "threshold", "allows-list", "schema-mismatch", "last-match", "zero-fallback",
    "semantic-trim-repair",
})


def _rank(name):
    return hashlib.sha256(name.encode()).hexdigest()


def split_scenarios(scenarios, *, history=()):
    """Assign each project once, independently of the size and order of the input."""
    known_tune = CATALOG_TUNE.union(*(report.get("tune", []) for report in history))
    known_holdout = CATALOG_HOLDOUT.union(*(report.get("holdout", []) for report in history))
    tune, holdout = [], []
    rows = sorted(scenarios, key=lambda row: (row["kind"], _rank(row["manifest"]["project"])))
    for row in rows:
        name = row["manifest"]["project"]
        if name in known_tune:
            tune.append(row)
        elif name in known_holdout or int(_rank(name)[0], 16) >= 8:
            holdout.append(row)
        else:
            tune.append(row)
    return tune, holdout


def _clip(text):
    text = " ".join(str(text).split())
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT - 1] + "…"


def _clip_long(text):
    return None if not isinstance(text, str) else " ".join(text.split())[:2000]


def _finding(item):
    """A finding's path through the checks, as categories only: its text can quote the case."""
    plan = item.get("repair_plan") or {}
    return {"validity": item.get("validity", {}).get("status"), "feasibility": item.get("feasibility", {}).get("status"),
            "plan_review": item.get("plan_review", {}).get("status"), "duplicate": bool(plan.get("duplicate_of")),
            "repair_attempted": bool(item.get("repair_attempted")), "status": item.get("status")}


def run_digest(row, checkpoint, usage=None):
    """What the optimizer did in one scenario, without the scenario's inputs, outputs or references.

    `usage` maps a scope ("setup", "round:1", "final") to requests per role.
    """
    usage = usage or {}
    rounds = []
    start = checkpoint.get("initial_dev", {})
    recorded = set()
    for rd in iter_rounds(checkpoint):
        recorded.add(f"round:{rd['round']}")
        repairs = []
        cases = [{"route": case["route"], "ready_at_start": is_ready(start.get(case["case_id"])),
                  "findings": [_finding(item) for item in case.get("items", [])]} for case in rd["cases"]]
        for case in rd["cases"]:
            for step in case.get("repair_steps", []):
                entry = {"outcome": step["outcome"], "stage": step.get("stage")}
                if "rejected_proposal" in step:
                    entry["proposal_rejected"] = _clip(step["rejected_proposal"]["reason"])
                if step["outcome"] != "verified" and step.get("reason"):
                    entry["reason"] = _clip(step["reason"])
                repairs.append(entry)
        candidates = rd.get("candidates", {})
        selected = candidates.get(rd.get("selected"))
        if selected is not None:
            start = selected.get("runs", start)
        rounds.append({
            "requests_by_role": usage.get(f"round:{rd['round']}", {}),
            "improved": rd.get("improved"),
            "routes": dict(Counter(case["route"] for case in rd["cases"])),
            "findings": sum(len(case.get("items", [])) for case in rd["cases"]),
            "cases": cases,
            "repairs": repairs,
            "incomplete": [_clip(case.get("reason", "")) for case in rd["cases"] if case.get("incomplete")],
            "redesign": {k: v for k, v in (rd.get("redesign") or {}).items() if k in ("status", "trigger", "outcome")},
            "examples": (rd.get("few_shot") or {}).get("status"),
            "candidates": len(candidates),
            "eligible": sum(bool(arm["comparison"].get("eligible")) for arm in candidates.values()),
            "selected_a_candidate": rd.get("selected") in candidates,
        })
    return {"scenario": row["project"], "kind": row["kind"], "passed": row["passed"], "requests": row["requests"],
            "requests_by_role": row.get("requests_by_role", {}),
            # A v2 run that stopped within a round has requests but no record of that round.
            "requests_outside_rounds": {scope: roles for scope, roles in usage.items() if not scope.startswith("round:")
                                        or "v2" in checkpoint and scope not in recorded},
            "rounds": rounds,
            "final_status": row.get("final_status"), "release_reasons": [_clip(r) for r in row.get("release_reasons", [])],
            **({"error": _clip(row["error"])} if "error" in row else {})}


def _mean(runs):
    mean = arm_metrics(runs or {})["mean_score"]
    return None if mean is None else round(mean, 4)


def project_digest(record, usage, requests_by_role):
    """The same digest for a real run on a user's pipeline, with how the run ended in place of a pass mark."""
    checkpoint = record["checkpoint"]
    final = checkpoint.get("final") or {}
    row = {"project": f"{record['project']} v{record['version']}", "kind": "project", "passed": None,
           "requests": sum(requests_by_role.values()), "requests_by_role": requests_by_role,
           "final_status": final.get("status"), "release_reasons": final.get("release_reasons", [])}
    digest = run_digest(row, checkpoint, usage)
    del digest["passed"]
    attention = checkpoint.get("human_attention") or {}
    digest["outcome"] = {
        "status": record["status"],
        "release_blocked": bool(checkpoint.get("rubric_blocked") or checkpoint.get("release_blocked")),
        "pipeline_changed": checkpoint.get("initial") != checkpoint.get("pipeline"),
        "dev_mean_score": {"first": _mean(checkpoint.get("initial_dev")), "last": _mean(checkpoint.get("runs"))},
        "final_mean_score": {"first": _mean(final.get("baseline")), "last": _mean(final.get("working"))},
        "stopped_for": attention.get("kind"),
    }
    return digest


def _v2_requests(report):
    """{scope: {role: requests}} of a v2 run itself, without the benchmark requests of its policy comparisons."""
    stages = {key: report.get(key) for key in ("rsi_model_search", "role_validation", "setup", "final", "unattributed")}
    stages.update((f"round:{row['round']}", row["usage"]) for row in report["rounds"])
    stages.update((f"policy:{row['phase']}" if row["phase"] else "policy", row["usage"]) for row in report.get("policy", []))
    return {scope: {role: row["attempts"] for role, row in stage["by_role"].items()}
            for scope, stage in stages.items() if stage and stage["by_role"]}


def read_project_runs(db, project=None, limit=10):
    """Digests of finished runs in a run database, newest first: one project's versions when it is named."""
    from .store import Store
    digests = []
    with Store(db, read_only=True) as store:
        for row in store.runs(project, limit=200):
            if len(digests) >= limit:
                break
            if row["status"] == "running":
                continue
            record, usage = store.get(row["id"]), {}
            if "v2" in record["checkpoint"]:
                usage = _v2_requests(store.usage_report(record))
            else:
                for scope, role, count in store.db.execute(
                        "SELECT scope, role, COUNT(*) FROM request_usage WHERE run_id = ? GROUP BY scope, role ORDER BY scope, role",
                        (row["id"],)):
                    usage.setdefault(scope, {})[role] = count
            digests.append(project_digest(record, usage, store.requests_by_role(row["id"])))
    return digests


VERDICTS = ("worked", "failed", "wasted")


def read_findings(reply):
    """Where the optimizer did well or badly, as the reviewer reported it. Malformed rows are dropped."""
    rows = reply.get("findings") if isinstance(reply, dict) else None
    findings = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and row.get("verdict") in VERDICTS and isinstance(row.get("what"), str) and row["what"].strip():
            findings.append({"verdict": row["verdict"], "stage": str(row.get("stage", "")).strip(),
                             "what": row["what"].strip(), "evidence": str(row.get("evidence", "")).strip(),
                             "effect": str(row.get("effect", "")).strip()})
    return findings


def read_run(directory, project):
    """Return (checkpoint, {scope: {role: requests}}) of a scenario's saved run."""
    path = (Path(directory) / f"{project}.sqlite").resolve()
    database = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        checkpoint = json.loads(database.execute("SELECT checkpoint FROM runs").fetchone()[0])
        usage = {}
        try:
            for scope, role, count in database.execute(
                    "SELECT scope, role, COUNT(*) FROM request_usage GROUP BY scope, role ORDER BY scope, role"):
                usage.setdefault(scope, {})[role] = count
        except sqlite3.OperationalError:  # a run recorded without per-request usage
            pass
        return checkpoint, usage
    finally:
        database.close()


def read_proposals(reply, strategy, limit):
    """Keep the well-formed proposals. A malformed one is dropped with its reason, not repaired."""
    rows = reply.get("proposals") if isinstance(reply, dict) else None
    if not isinstance(rows, list):
        raise ValueError("The reviewer must return a proposals list")
    known = {note["id"]: role for role, notes in strategy["notes"].items() for note in notes}
    texts = {note["text"].strip().lower() for notes in strategy["notes"].values() for note in notes}
    accepted, rejected = [], []
    for row in rows:
        try:
            if not isinstance(row, dict) or row.get("action") not in ("add", "retire"):
                raise ValueError("action must be add or retire")
            if row["action"] == "retire":
                if row.get("id") not in known:
                    raise ValueError("retire needs the id of a note in force")
                accepted.append({"action": "retire", "id": row["id"], "pattern": _clip(row.get("pattern", ""))})
                continue
            role, text = row.get("role"), row.get("text")
            if role not in STRATEGY_ROLES:
                raise ValueError(f"notes go to one of: {', '.join(STRATEGY_ROLES)}")
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_NOTE_CHARS or "\n" in text or not text.isascii():
                raise ValueError(f"a note is one English line of at most {MAX_NOTE_CHARS} characters")
            if text.strip().lower() in texts:
                raise ValueError("the note repeats one already in force or proposed")
            texts.add(text.strip().lower())
            accepted.append({"action": "add", "role": role, "text": text.strip(),
                             **{key: row[key] for key in ("pattern", "runs", "expected_effect", "risk") if key in row}})
        except ValueError as error:
            rejected.append({"proposal": row, "reason": str(error)})
    return accepted[:limit], rejected


def apply_proposals(strategy, proposals):
    """A new strategy version with the proposals applied. Raises if a role would exceed its note limit."""
    notes = {role: list(rows) for role, rows in strategy["notes"].items()}
    version = strategy["version"] + 1
    for proposal in proposals:
        if proposal["action"] == "retire":
            notes = {role: [row for row in rows if row["id"] != proposal["id"]] for role, rows in notes.items()}
        else:
            rows = notes.setdefault(proposal["role"], [])
            rows.append({"id": f"v{version}-{proposal['role']}-{len(rows) + 1}", "text": proposal["text"],
                         **{key: proposal[key] for key in ("pattern", "expected_effect", "risk") if key in proposal}})
            if len(rows) > MAX_NOTES_PER_ROLE:
                raise ValueError(f"{proposal['role']} already has {MAX_NOTES_PER_ROLE} notes; retire one first")
    return check_strategy({"version": version, "parent": strategy["version"],
                           "notes": {role: rows for role, rows in notes.items() if rows}})


def combine_baselines(runs):
    """One baseline from repeated measurements of the same scenarios.

    Requests are averaged. A scenario counts as passing only if it passed every time, and a scenario whose
    outcome changed between repeats is unstable: its pass or fail says nothing about a strategy note.
    """
    by_run = [{row["project"]: row for row in run} for run in runs]
    names = [row["project"] for row in runs[0]]
    if any(set(rows) != set(names) for rows in by_run):
        raise ValueError("Repeated baselines cover different scenarios")
    combined, unstable = [], []
    for name in names:
        rows = [rows[name] for rows in by_run]
        if len({row["passed"] for row in rows}) > 1:
            unstable.append(name)
        mean = {key: sum(row.get(key, 0) for row in rows) / len(rows) for key in ("requests", "input_tokens", "output_tokens")}
        combined.append({**rows[0], **mean, "passed": all(row["passed"] for row in rows)})
    return combined, sorted(unstable)


def request_spread(runs, names):
    """How far the total requests of the same scenarios moved between repeats, as a fraction of their mean."""
    totals = [sum(row["requests"] for row in run if row["project"] in names) for run in runs]
    mean = sum(totals) / len(totals)
    return round((max(totals) - min(totals)) / mean, 4) if mean else 0.0


def compare(base, trial, *, min_saving, unstable=()):
    """Paired verdict on the same scenarios. Requests must fall by min_saving unless outcomes improve.

    Scenarios in `unstable` changed outcome between repeated baselines, so they count neither as a gain nor
    as a regression.
    """
    before = {row["project"]: row for row in base}
    after = {row["project"]: row for row in trial}
    if before.keys() != after.keys():
        raise ValueError("The two runs cover different scenarios")
    steady = [key for key in before if key not in set(unstable)]
    regressions = sorted(key for key in steady if before[key]["passed"] and not after[key]["passed"])
    gains = sorted(key for key in steady if not before[key]["passed"] and after[key]["passed"])
    used = {name: sum(row["requests"] for row in rows.values()) for name, rows in (("before", before), ("after", after))}
    saving = 1 - used["after"] / used["before"] if used["before"] else 0.0
    tokens = {name: sum(row.get("input_tokens", 0) + row.get("output_tokens", 0) for row in rows.values())
              for name, rows in (("before", before), ("after", after))}
    accepted = not regressions and (bool(gains) or saving >= min_saving)
    return {"accepted": accepted, "regressions": regressions, "gains": gains, "requests": used,
            "request_saving": round(saving, 4), "tokens": tokens,
            "passed": {"before": sum(r["passed"] for r in before.values()), "after": sum(r["passed"] for r in after.values())}}


def _proposal_key(proposal):
    if proposal["action"] == "retire":
        return "retire", proposal["id"]
    return "add", proposal["role"], proposal["text"].strip().lower()


def _candidate_includes(report, probe):
    proposal = probe["proposal"]
    if "candidate_proposals" in report:
        return any(_proposal_key(row) == _proposal_key(proposal) for row in report["candidate_proposals"])
    if not probe.get("accepted"):
        return False
    # Older reports saved the candidate strategy, without an explicit list of
    # proposals. The note's role and text (or the retired ID) identify its effect.
    candidate = report.get("candidate")
    if candidate is not None:
        notes = candidate["notes"]
        if proposal["action"] == "retire":
            return all(row["id"] != proposal["id"] for rows in notes.values() for row in rows)
        return any(row["text"] == proposal["text"] for row in notes.get(proposal["role"], []))
    return None if report.get("status") == "confirmed" else False


def tried_proposals(reports):
    """Prior measurements, candidate selections, and recorded adoption decisions."""
    rows = []
    for report in reports:
        for probe in report.get("probes", []):
            proposal = probe["proposal"]
            included = _candidate_includes(report, probe)
            confirmed = report.get("status") == "confirmed"
            measured = probe.get("request_saving") is not None
            kept = included if confirmed else False
            adopted = report.get("adopted") if kept else kept
            rows.append({key: proposal[key] for key in ("action", "role", "text", "id") if key in proposal}
                        | {"probe_accepted": probe["accepted"] if measured else None,
                           "included_in_candidate": included,
                           "kept": kept, "adopted": adopted,
                           "regressions": len(probe.get("regressions", [])),
                           "request_saving": probe.get("request_saving")})
    return rows


async def improve(scenarios, output, *, run_suite, reflect, config, env_file=None, max_proposals=2,
                  min_saving=0.05, strategy=None, baseline_from=None, baseline_repeats=2, history=(), project_runs=(),
                  exposure_db=None, log=print):
    """Run one iteration. `run_suite` and `reflect` are injected so the loop can be tested without a model.

    The baseline is measured `baseline_repeats` times, or read from the `baseline_from` directories, which must
    have been measured under the same strategy and optimizer version. A note must save more requests than the
    baseline repeats differ from each other, and scenarios that changed outcome between repeats are not judged.
    `project_runs` are digests of real runs: the reviewer reads them as evidence, the benchmark still decides.
    """
    strategy = load_strategy() if strategy is None else check_strategy(strategy)
    history = tuple(history)
    tune, holdout = split_scenarios(scenarios, history=history)
    if not tune or not holdout:
        raise ValueError("Meta improvement requires both tuning and holdout scenarios in the selected catalog")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = lambda rows: [row["manifest"]["project"] for row in rows]  # noqa: E731
    report = {"status": "running", "iteration_id": uuid.uuid4().hex, "strategy_before": strategy,
              "min_saving": min_saving, "adopted": False,
              "tune": names(tune), "holdout": names(holdout)}

    def save():
        (output / "meta-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return report

    async def measure(label, rows, notes):
        result = await run_suite(rows, {**config, "strategy": notes}, output / label, env_file)
        log(f"{label}: {result['passed']}/{len(rows)} passed, {result['requests']} requests")
        return result["scenarios"]

    async def verdict(label, rows, base, notes, saving):
        trial = await measure(label, rows, notes)
        result = compare(base, trial, min_saving=saving, unstable=unstable)
        if result["regressions"]:
            # A grader can disagree with itself between runs. Count a failure only if it repeats.
            again = await measure(label + "-recheck", [row for row in rows if row["manifest"]["project"]
                                                       in result["regressions"]], notes)
            repeated = sorted(row["project"] for row in again if not row["passed"])
            result["rechecked"] = {"failed_first": result["regressions"], "failed_again": repeated}
            if not repeated:
                merged = [{**row, "passed": True} if row["project"] in result["regressions"] else row for row in trial]
                result = {**compare(base, merged, min_saving=saving, unstable=unstable), "rechecked": result["rechecked"]}
        return result

    if baseline_from is None:
        if type(baseline_repeats) is not int or baseline_repeats < 1:
            raise ValueError("baseline_repeats must be a positive integer")
        labels = ["baseline", *(f"baseline-{n}" for n in range(2, baseline_repeats + 1))]
        baseline_dirs = [output / label for label in labels]
        runs = [await measure(label, [*tune, *holdout], strategy) for label in labels]
    else:
        baseline_dirs = [Path(path) for path in ([baseline_from] if isinstance(baseline_from, (str, Path)) else baseline_from)]
        runs = []
        for directory in baseline_dirs:
            saved = json.loads((directory / "results.json").read_text())
            if saved["config"].get("strategy") != strategy:
                raise ValueError("The reused baseline was measured under a different strategy")
            # Different optimizer code spends requests differently, so its baseline is not comparable.
            if saved["config"].get("optimizer_version") != config.get("optimizer_version"):
                raise ValueError("The reused baseline was measured with a different optimizer version")
            runs.append(saved["scenarios"])
        report["baseline_reused_from"] = [str(directory) for directory in baseline_dirs]
    baseline_dir = baseline_dirs[0]
    baseline, unstable = combine_baselines(runs)
    tune_names, holdout_names = set(report["tune"]), set(report["holdout"])
    required = max(min_saving, request_spread(runs, tune_names))
    report["noise"] = {"repeats": len(runs), "unstable": unstable, "required_saving": required,
                       "tune_spread": request_spread(runs, tune_names),
                       "holdout_spread": request_spread(runs, holdout_names),
                       "repeat_totals": [{"passed": sum(r["passed"] for r in run), "requests": sum(r["requests"] for r in run)}
                                         for run in runs]}
    by_name = {row["project"]: row for row in baseline}
    if set(by_name) != set(report["tune"]) | set(report["holdout"]):
        raise ValueError("The baseline does not cover the same scenarios")
    base_tune = [by_name[name] for name in report["tune"]]
    base_holdout = [by_name[name] for name in report["holdout"]]
    report["baseline"] = {"passed": sum(r["passed"] for r in baseline), "requests": sum(r["requests"] for r in baseline),
                          "tune_requests": sum(r["requests"] for r in base_tune),
                          "holdout_requests": sum(r["requests"] for r in base_holdout)}
    digests = [run_digest(row, *read_run(baseline_dir, row["project"])) for row in base_tune]
    tried = tried_proposals(history)
    reply = await reflect(strategy, digests, max_proposals, tried, list(project_runs))
    report.update(findings=read_findings(reply), project_runs=[row["scenario"] for row in project_runs])
    proposals, malformed = read_proposals(reply, strategy, max_proposals)
    repeated = {_proposal_key(row) for row in tried if row["probe_accepted"] is False}
    malformed.extend({"proposal": p, "reason": "an earlier iteration already measured and rejected this note"}
                     for p in proposals if _proposal_key(p) in repeated)
    proposals = [p for p in proposals if _proposal_key(p) not in repeated]
    report["tried_before"] = tried
    report.update(proposals=proposals, malformed_proposals=malformed, reviewer_reason=_clip_long(reply.get("reason")))
    if not proposals:
        report["status"] = "no_proposals"
        return save()

    async def probe(index, proposal):
        try:
            candidate = apply_proposals(strategy, [proposal])
        except ValueError as error:
            return {"proposal": proposal, "accepted": False, "error": str(error)}
        return {"proposal": proposal, **await verdict(f"probe-{index + 1}", tune, base_tune, candidate, required)}

    probes = report["probes"] = list(await asyncio.gather(*(probe(i, p) for i, p in enumerate(proposals))))
    passed = [row for row in probes if row["accepted"]]
    if not passed:
        report["status"] = "no_probe_passed"
        return save()
    passed.sort(key=lambda row: -row["request_saving"])
    chosen = [row["proposal"] for row in passed]
    if len(chosen) > 1:
        # Notes that each help alone can interfere. Keep the composition only if it also holds together.
        try:
            together = await verdict("composed-tune", tune, base_tune, apply_proposals(strategy, chosen), required)
        except ValueError as error:
            together = {"accepted": False, "error": str(error)}
        report["composed_tune"] = together
        if not together["accepted"]:
            chosen = chosen[:1]
    candidate = apply_proposals(strategy, chosen)
    report.update(candidate=candidate, candidate_proposals=chosen)
    report["holdout_result"] = held = await verdict("holdout", holdout, base_holdout, candidate, 0.0)
    report["holdout_exposure"] = confirmation_exposure(holdout, history, held, report["iteration_id"], exposure_db)
    if not held["accepted"]:
        report["status"] = "holdout_failed"
        return save()
    report["status"] = "confirmed"
    (output / "strategy.candidate.json").write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n")
    return save()


def _replace_json(path, data):
    descriptor, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            if path.exists():
                temporary.chmod(path.stat().st_mode & 0o777)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _confirmed_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "confirmed":
        raise ValueError(f"No confirmed strategy in {path.parent}: status is {report.get('status')}")
    return report


def adopt(output, target=None):
    """Install a confirmed strategy and record the human decision."""
    output = Path(output).resolve()
    report_path = output / "meta-report.json"
    _confirmed_report(report_path)
    target = (STRATEGY_FILE if target is None else Path(target)).resolve()
    lock_path = target.with_name(f".{target.name}.adopt.lock")
    # The lock inode stays in place. Its contents identify the report that
    # initiated the most recent installation, even if that process exited.
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = _confirmed_report(report_path)
        candidate = check_strategy(json.loads((output / "strategy.candidate.json").read_text(encoding="utf-8")))
        if "candidate" in report and report["candidate"] != candidate:
            raise ValueError("The candidate file differs from the confirmed strategy in the report")
        current = load_strategy(target)
        intent = _rank(json.dumps([str(report_path), report.get("iteration_id"), candidate], sort_keys=True))
        lock.seek(0)
        recovering = not report.get("adopted") and current == candidate and lock.read() == intent
        if not recovering:
            if candidate.get("parent") != current["version"]:
                raise ValueError(f"The candidate was derived from version {candidate.get('parent')}, "
                                 f"but version {current['version']} is installed")
            lock.seek(0)
            lock.truncate()
            lock.write(intent)
            lock.flush()
            os.fsync(lock.fileno())
            _replace_json(target, candidate)
        report["adopted"] = True
        _replace_json(report_path, report)
        return candidate


def _reviewer(env_file):
    """The META call, shared by a full iteration and by a log inspection."""
    async def reflect(strategy, digests, limit, tried, project_runs):
        from langsmith import tracing_context
        model = AzureModel(env_file=env_file, max_calls=3, strategy=EMPTY, role_parameters={"META": {"max_output_tokens": 12000}})
        prompts = {role: (PROMPT_DIR / f"{role}.md").read_text(encoding="utf-8") for role in STRATEGY_ROLES}
        totals = {"scenarios": len(digests), "passed": sum(d["passed"] for d in digests),
                  "requests": sum(d["requests"] for d in digests)}
        with tracing_context(enabled=False):
            return await model("META", {"role_prompts": prompts, "strategy": strategy, "totals": totals, "runs": digests,
                                        "project_runs": project_runs, "tried": tried, "max_proposals": limit})
    return reflect


async def inspect(db, project=None, *, reflect, limit=10, max_proposals=2, strategy=None):
    """Read real run logs and report where the optimizer did well or badly. Nothing is run or installed:
    the proposals it returns are untested until an iteration measures them on the benchmark."""
    strategy = load_strategy() if strategy is None else check_strategy(strategy)
    runs = read_project_runs(db, project, limit)
    if not runs:
        raise ValueError("분석할 끝난 실행이 없습니다.")
    reply = await reflect(strategy, [], max_proposals, [], runs)
    proposals, malformed = read_proposals(reply, strategy, max_proposals)
    return {"runs": [{"run": row["scenario"], "requests": row["requests"], **row["outcome"]} for row in runs],
            "findings": read_findings(reply), "reviewer_reason": _clip_long(reply.get("reason")),
            "untested_proposals": proposals, "malformed_proposals": malformed}


async def _run(args):
    from .__main__ import optimizer_version
    from .scenario_benchmark import ROUNDS, check_initial, read_catalog, run_suite
    scenarios = read_catalog()
    history = [json.loads((Path(d) / "meta-report.json").read_text()) for d in args.history]
    for scenario in scenarios:
        await check_initial(scenario)
    if args.limit:
        tune, holdout = split_scenarios(scenarios, history=history)
        scenarios = [*tune[:args.limit], *holdout[:args.limit]]
    config = {"optimizer_version": optimizer_version(), "model": MODEL, "rounds": ROUNDS, "request_limit": args.max_calls}
    project_runs = read_project_runs(args.runs_from, args.project, args.run_limit) if args.runs_from else []
    report = await improve(scenarios, args.output, run_suite=run_suite, reflect=_reviewer(args.env_file), config=config,
                           env_file=args.env_file, max_proposals=args.max_proposals, min_saving=args.min_saving,
                           baseline_from=args.baseline_from, baseline_repeats=args.baseline_repeats,
                           project_runs=project_runs, history=history,
                           exposure_db=Path(args.output).parent / ".meta-confirmations.sqlite")
    print(json.dumps({key: report.get(key) for key in ("status", "baseline", "noise", "findings", "reviewer_reason", "proposals", "probes",
                                                      "composed_tune", "holdout_result", "holdout_exposure",
                                                      "candidate_proposals", "candidate")},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Improve the optimizer's strategy notes from its own benchmark runs")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="one iteration: baseline, proposals, probes, held-out confirmation")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--env-file", type=Path)
    run.add_argument("--max-calls", type=int, default=100, help="request limit per scenario")
    run.add_argument("--max-proposals", type=int, default=2)
    run.add_argument("--min-saving", type=float, default=0.05, help="required fall in requests on the tuning partition")
    run.add_argument("--limit", type=int, default=0, help="use up to N scenarios from each partition")
    run.add_argument("--baseline-from", type=Path, nargs="+",
                     help="reuse baseline directories measured under the same strategy and optimizer version")
    run.add_argument("--baseline-repeats", type=int, default=2,
                     help="measure the baseline this many times; a note must save more than the repeats differ")
    run.add_argument("--history", type=Path, nargs="*", default=[],
                     help="earlier output directories with scenario assignments and measured proposals")
    run.add_argument("--runs-from", type=Path, help="run database whose real runs the reviewer should also read")
    run.add_argument("--project", help="read only this project's versions from --runs-from")
    run.add_argument("--run-limit", type=int, default=10, help="newest finished runs to read")
    look = sub.add_parser("inspect", help="read real run logs and report where the optimizer did well or badly (one request)")
    look.add_argument("db", type=Path, help="run database, for example .rsi/runs.sqlite")
    look.add_argument("--project", help="only this project's versions")
    look.add_argument("--run-limit", type=int, default=10, help="newest finished runs to read")
    look.add_argument("--max-proposals", type=int, default=2)
    look.add_argument("--env-file", type=Path)
    take = sub.add_parser("adopt", help="install the confirmed strategy from an output directory")
    take.add_argument("output", type=Path)
    sub.add_parser("show", help="print the installed strategy")
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(_run(args))
    elif args.command == "inspect":
        print(json.dumps(asyncio.run(inspect(args.db, args.project, reflect=_reviewer(args.env_file), limit=args.run_limit,
                                             max_proposals=args.max_proposals)), ensure_ascii=False, indent=2))
    elif args.command == "adopt":
        print(json.dumps(adopt(args.output), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(load_strategy(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
