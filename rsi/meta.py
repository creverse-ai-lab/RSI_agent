"""The outer loop: improve the optimizer itself from its own benchmark runs.

The inner loop repairs one task pipeline. This loop treats the optimizer as the thing under repair. Its
editable surface is deliberately small: strategy notes appended to the roles that diagnose, judge
feasibility, route and design (model.STRATEGY_ROLES). Graders and audits stay fixed, so a note cannot
improve a result by weakening the measurement.

One iteration:
  1. Run the benchmark with the current strategy (baseline) on a tuning half and a held-out half.
  2. A reviewer role reads digests of the tuning runs only and proposes notes.
  3. Each proposal is probed alone on the tuning half against the baseline.
  4. The proposals that pass are composed and confirmed on the held-out half.
  5. The confirmed strategy is written beside the report. A person adopts it with `adopt`.
"""
import argparse
import asyncio
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from .model import (MAX_NOTE_CHARS, MAX_NOTES_PER_ROLE, MODEL, PROMPT_DIR, STRATEGY_FILE, STRATEGY_ROLES, AzureModel,
                    check_strategy, load_strategy)
from .reliability import readiness

TEXT_LIMIT = 200
EMPTY = {"version": 0, "notes": {}}


def _rank(name):
    return hashlib.sha256(name.encode()).hexdigest()


def split_scenarios(scenarios):
    """Halve the catalog within each kind, in an order fixed by the project names."""
    tune, holdout = [], []
    for kind in sorted({row["kind"] for row in scenarios}):
        rows = sorted((row for row in scenarios if row["kind"] == kind), key=lambda r: _rank(r["manifest"]["project"]))
        tune.extend(rows[0::2])
        holdout.extend(rows[1::2])
    return tune, holdout


def _clip(text):
    text = " ".join(str(text).split())
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT - 1] + "…"


def _clip_long(text):
    return None if not isinstance(text, str) else " ".join(text.split())[:2000]


def _ready(run):
    grade = (run or {}).get("grade", {})
    return not (run or {}).get("execution_error") and grade.get("score") is not None and readiness(grade) == "ready"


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
    for rd in checkpoint.get("rounds", []):
        repairs = []
        cases = [{"route": case["route"], "ready_at_start": _ready(start.get(case["case_id"])),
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
            "requests_outside_rounds": {scope: roles for scope, roles in usage.items() if not scope.startswith("round:")},
            "rounds": rounds,
            "final_status": row.get("final_status"), "release_reasons": [_clip(r) for r in row.get("release_reasons", [])],
            **({"error": _clip(row["error"])} if "error" in row else {})}


def read_run(directory, project):
    """Return (checkpoint, {scope: {role: requests}}) of a scenario's saved run."""
    path = Path(directory) / f"{project}.sqlite"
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


def compare(base, trial, *, min_saving):
    """Paired verdict on the same scenarios. Requests must fall by min_saving unless outcomes improve."""
    before = {row["project"]: row for row in base}
    after = {row["project"]: row for row in trial}
    if before.keys() != after.keys():
        raise ValueError("The two runs cover different scenarios")
    regressions = sorted(key for key in before if before[key]["passed"] and not after[key]["passed"])
    gains = sorted(key for key in before if not before[key]["passed"] and after[key]["passed"])
    used = {name: sum(row["requests"] for row in rows.values()) for name, rows in (("before", before), ("after", after))}
    saving = 1 - used["after"] / used["before"] if used["before"] else 0.0
    tokens = {name: sum(row.get("input_tokens", 0) + row.get("output_tokens", 0) for row in rows.values())
              for name, rows in (("before", before), ("after", after))}
    accepted = not regressions and (bool(gains) or saving >= min_saving)
    return {"accepted": accepted, "regressions": regressions, "gains": gains, "requests": used,
            "request_saving": round(saving, 4), "tokens": tokens,
            "passed": {"before": sum(r["passed"] for r in before.values()), "after": sum(r["passed"] for r in after.values())}}


def tried_proposals(reports):
    """What earlier iterations already probed and measured, so the reviewer does not propose it again."""
    rows = []
    for report in reports:
        for probe in report.get("probes", []):
            proposal = probe["proposal"]
            rows.append({key: proposal[key] for key in ("action", "role", "text", "id") if key in proposal}
                        | {"kept": report.get("status") == "confirmed" and bool(probe.get("accepted")),
                           "regressions": len(probe.get("regressions", [])),
                           "request_saving": probe.get("request_saving")})
    return rows


async def improve(scenarios, output, *, run_suite, reflect, config, env_file=None, max_proposals=2,
                  min_saving=0.05, strategy=None, baseline_from=None, history=(), log=print):
    """Run one iteration. `run_suite` and `reflect` are injected so the loop can be tested without a model.

    `baseline_from` reuses a baseline directory measured under the same strategy instead of running it again.
    """
    strategy = load_strategy() if strategy is None else check_strategy(strategy)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tune, holdout = split_scenarios(scenarios)
    names = lambda rows: [row["manifest"]["project"] for row in rows]  # noqa: E731
    report = {"status": "running", "strategy_before": strategy, "min_saving": min_saving,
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
        result = compare(base, trial, min_saving=saving)
        if result["regressions"]:
            # A grader can disagree with itself between runs. Count a failure only if it repeats.
            again = await measure(label + "-recheck", [row for row in rows if row["manifest"]["project"]
                                                       in result["regressions"]], notes)
            repeated = sorted(row["project"] for row in again if not row["passed"])
            result["rechecked"] = {"failed_first": result["regressions"], "failed_again": repeated}
            if not repeated:
                merged = [{**row, "passed": True} if row["project"] in result["regressions"] else row for row in trial]
                result = {**compare(base, merged, min_saving=saving), "rechecked": result["rechecked"]}
        return result

    baseline_dir = output / "baseline"
    if baseline_from is None:
        baseline = await measure("baseline", [*tune, *holdout], strategy)
    else:
        baseline_dir = Path(baseline_from)
        saved = json.loads((baseline_dir / "results.json").read_text())
        if saved["config"].get("strategy") != strategy:
            raise ValueError("The reused baseline was measured under a different strategy")
        baseline = saved["scenarios"]
        report["baseline_reused_from"] = str(baseline_dir)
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
    reply = await reflect(strategy, digests, max_proposals, tried)
    proposals, malformed = read_proposals(reply, strategy, max_proposals)
    repeated = {row["text"].strip().lower() for row in tried if "text" in row and not row["kept"]}
    malformed.extend({"proposal": p, "reason": "an earlier iteration already measured and rejected this note"}
                     for p in proposals if p.get("text", "").strip().lower() in repeated)
    proposals = [p for p in proposals if p.get("text", "").strip().lower() not in repeated]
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
        return {"proposal": proposal, **await verdict(f"probe-{index + 1}", tune, base_tune, candidate, min_saving)}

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
            together = await verdict("composed-tune", tune, base_tune, apply_proposals(strategy, chosen), min_saving)
        except ValueError as error:
            together = {"accepted": False, "error": str(error)}
        report["composed_tune"] = together
        if not together["accepted"]:
            chosen = chosen[:1]
    candidate = apply_proposals(strategy, chosen)
    report["candidate"] = candidate
    report["holdout_result"] = held = await verdict("holdout", holdout, base_holdout, candidate, 0.0)
    if not held["accepted"]:
        report["status"] = "holdout_failed"
        return save()
    report["status"] = "confirmed"
    (output / "strategy.candidate.json").write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n")
    return save()


def adopt(output, target=None):
    """Install a confirmed strategy. This is the human decision; nothing adopts a strategy automatically."""
    output = Path(output)
    report = json.loads((output / "meta-report.json").read_text())
    if report.get("status") != "confirmed":
        raise ValueError(f"No confirmed strategy in {output}: status is {report.get('status')}")
    candidate = check_strategy(json.loads((output / "strategy.candidate.json").read_text()))
    target = STRATEGY_FILE if target is None else Path(target)
    current = load_strategy(target)
    if candidate.get("parent") != current["version"]:
        raise ValueError(f"The candidate was derived from version {candidate.get('parent')}, "
                         f"but version {current['version']} is installed")
    target.write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n")
    return candidate


async def _run(args):
    from langsmith import tracing_context

    from .__main__ import optimizer_version
    from .scenario_benchmark import ROUNDS, check_initial, read_catalog, run_suite
    scenarios = read_catalog()
    for scenario in scenarios:
        await check_initial(scenario)
    if args.limit:
        tune, holdout = split_scenarios(scenarios)
        scenarios = [*tune[:args.limit], *holdout[:args.limit]]
    config = {"optimizer_version": optimizer_version(), "model": MODEL, "rounds": ROUNDS, "request_limit": args.max_calls}

    async def reflect(strategy, digests, limit, tried):
        model = AzureModel(env_file=args.env_file, max_calls=3, strategy=EMPTY)
        prompts = {role: (PROMPT_DIR / f"{role}.md").read_text(encoding="utf-8") for role in STRATEGY_ROLES}
        totals = {"scenarios": len(digests), "passed": sum(d["passed"] for d in digests),
                  "requests": sum(d["requests"] for d in digests)}
        with tracing_context(enabled=False):
            return await model("META", {"role_prompts": prompts, "strategy": strategy, "totals": totals,
                                        "runs": digests, "tried": tried, "max_proposals": limit})

    report = await improve(scenarios, args.output, run_suite=run_suite, reflect=reflect, config=config,
                           env_file=args.env_file, max_proposals=args.max_proposals, min_saving=args.min_saving,
                           baseline_from=args.baseline_from,
                           history=[json.loads((Path(d) / "meta-report.json").read_text()) for d in args.history])
    print(json.dumps({key: report.get(key) for key in ("status", "baseline", "reviewer_reason", "proposals", "probes", "composed_tune",
                                                        "holdout_result", "candidate")}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Improve the optimizer's strategy notes from its own benchmark runs")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="one iteration: baseline, proposals, probes, held-out confirmation")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--env-file", type=Path)
    run.add_argument("--max-calls", type=int, default=100, help="request limit per scenario")
    run.add_argument("--max-proposals", type=int, default=2)
    run.add_argument("--min-saving", type=float, default=0.05, help="required fall in requests on the tuning half")
    run.add_argument("--limit", type=int, default=0, help="use only the first N scenarios of each half")
    run.add_argument("--baseline-from", type=Path, help="reuse a baseline directory measured under the same strategy")
    run.add_argument("--history", type=Path, nargs="*", default=[],
                     help="output directories of earlier iterations whose measured proposals the reviewer should see")
    take = sub.add_parser("adopt", help="install the confirmed strategy from an output directory")
    take.add_argument("output", type=Path)
    sub.add_parser("show", help="print the installed strategy")
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(_run(args))
    elif args.command == "adopt":
        print(json.dumps(adopt(args.output), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(load_strategy(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
