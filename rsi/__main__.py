"""Run from the workspace root with python -m rsi."""
import argparse
import asyncio
import json
import sqlite3
import sys
from pathlib import Path

from langsmith import tracing_context

from .cases import repair_record
from .frozen_pool import compare_frozen_pool, validate_frozen_pool
from .model import AzureModel, MODEL, PROMPT_DIR
from .reliability import build_scoring_sheet, validate_full_score_exception
from .research_report import round_research_metrics
from .pipeline import execute
from .store import Store
from .workflow import build_graph, checkpoint_pool, digest, validate_manifest


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def review(record, full=False, fact_labels=None):
    cp = record["checkpoint"]
    summary = {key: record[key] for key in ("id", "project", "version", "status")}
    if full:
        return {**summary, "checkpoint": cp}
    final = cp.get("final", {})
    blocked = bool(cp.get("rubric_blocked") or cp.get("release_blocked"))
    reviewed = record["status"] in {"pending", "held", "approved", "rejected"}
    rows = []
    for r in cp.get("rounds", []):
        cases = []
        for case in r["cases"]:
            row = {"id": case["case_id"], "route": case["route"], "reason": case.get("reason"),
                   "incomplete": case.get("incomplete", case["route"] == "error"),
                   "repair_attempted": case.get("repair_attempted")}
            if "evaluator_audit" in case:
                row["evaluator_status"] = case["evaluator_audit"].get("status")
            if "frozen_diagnostic" in case:
                probe = case["frozen_diagnostic"]
                row["frozen_diagnostic"] = {k: probe[k] for k in ("id", "status", "reason", "incomplete") if k in probe}
                if "judgments" in probe:
                    row["frozen_diagnostic"]["judgment_count"] = len(probe["judgments"])
                if "candidate_diagnostic" in case:
                    row["candidate_diagnostic"] = {k: case["candidate_diagnostic"][k]
                                                   for k in ("status", "reason", "incomplete")
                                                   if k in case["candidate_diagnostic"]}
                row["diagnostic_decision"] = case.get("diagnostic_decision")
            if case["route"] == "change":
                row["repair_log"] = repair_record(case)
            cases.append(row)
        checks = {candidate: {key: {"status": result["status"], "reason": result.get("reason")}
                              for key, result in results.items()}
                  for candidate, results in r.get("evaluator_checks", {}).items()}
        composition = r.get("composition") or {}
        labels = (fact_labels or {}).get(str(r["round"]))
        rows.append({"round": r["round"], "cases": cases, "research_metrics": round_research_metrics(r, fact_labels=labels),
            "evaluator_checks": checks,
            "held_scopes": r.get("held_scopes", []),
            "composition": {k: composition[k] for k in ("status", "action", "reason", "sources", "pipeline_id")
                            if k in composition},
            "comparisons": {k: v["comparison"] for k, v in r["candidates"].items()},
            "rubric_version": r.get("rubric_version", 1), "rubric_audit": r.get("rubric_audit"),
            "selected": r["selected"]})
    audit = cp.get("selector_audit") or {}
    synthetic = cp.get("synthetic_controls") or {}
    return {**summary, "phase": cp.get("phase"), "rounds": rows,
            "research_features": cp.get("spec", {}).get("research_features", {}),
            "synthetic_controls": {key: synthetic[key] for key in ("status", "reason", "label_source", "audit")
                                   if key in synthetic},
            "pool_coverage": cp.get("pool_coverage"), "selector_summary": audit.get("summary"),
            "selector_paired": audit.get("paired"), "working_pipeline": cp.get("pipeline"),
            "recommended": cp.get("pipeline") if reviewed and not blocked else None,
            "release_blocked": blocked, "release_reasons": final.get("release_reasons", []),
            "final_status": final.get("status", "complete") if final else None, "final": final.get("comparison")}


def optimizer_version():
    files = [*PROMPT_DIR.glob("*.md"), *(PROMPT_DIR.parent / f for f in
              ("workflow.py", "rubric.py", "reliability.py", "pipeline.py", "cases.py", "model.py",
               "composition.py", "scope.py", "codechecks.py", "frozen_pool.py", "diagnostics.py", "choice_context.py", "judgment.py"))]
    files.extend(PROMPT_DIR.parent.parent / name for name in ("requirements.txt", "constraints.txt"))
    return digest({p.name: p.read_text() for p in files})


def read_fact_labels(path, record):
    data = load(path)
    if not isinstance(data, dict) or data.get("run_id") != record["id"] or not isinstance(data.get("rounds"), dict):
        raise ValueError("Expected fact labels for this run_id keyed by round, case ID and fact ID")
    cp = record["checkpoint"]
    rounds = {str(r["round"]): r for r in cp.get("rounds", [])}
    for number, cases in data["rounds"].items():
        if number not in rounds or not isinstance(cases, dict):
            raise ValueError("Unknown fact-label round or invalid case mapping")
        known = {case["case_id"] for case in rounds[number]["cases"]}
        for key, rows in cases.items():
            facts = cp["spec"].get("required_facts", []) + cp.get("case_required_facts", {}).get(key, [])
            if (key not in known or not isinstance(rows, dict) or set(rows) - {fact["id"] for fact in facts}
                    or any(label not in ("present", "missing") for label in rows.values())):
                raise ValueError("Unknown case/fact ID or invalid present/missing label")
    return data["rounds"]


def pool_spec(spec):
    """Use historical human-sourced criterion text when an old run has no scoring sheet."""
    if not isinstance(spec, dict) or spec.get("metric") not in ("semantic", "exact"):
        raise ValueError("A frozen pool needs a specification with metric exact or semantic")
    if spec["metric"] == "exact":
        return spec
    if not isinstance(spec.get("guide", ""), str):
        raise ValueError("The evaluation guide must be text")
    validate_full_score_exception(spec)
    requirements, preferences = spec.get("requirements", []), spec.get("preferences", [])
    if not isinstance(requirements, list) or not isinstance(preferences, list):
        raise ValueError("The evaluation requirements and preferences must be lists")
    if any(not isinstance(item, dict) for item in requirements + preferences):
        raise ValueError("Each evaluation criterion must be an object")
    # Do not infer a missing rule from any candidate or its human rating.
    source_rows = [{"question": item.get("check") or item.get("requirement"),
                    "scoring_rule": item.get("requirement"), **item} for item in requirements]
    sheet = build_scoring_sheet({**spec, "requirements": source_rows, "preferences": preferences})
    if "scoring_sheet" in spec and spec["scoring_sheet"] != sheet:
        raise ValueError("Frozen scoring_sheet does not match the specification's source criteria")
    return {**spec, "scoring_sheet": sheet}


def export_frozen_pool(record, synthetic=False):
    cp, manifest = record["checkpoint"], record["manifest"]
    if "spec" not in cp or "initial_dev" not in cp:
        raise ValueError("Baseline development outputs have not been checkpointed")
    if synthetic:
        pool = cp.get("synthetic_controls", {}).get("pool")
        if not pool:
            raise ValueError("This run has no generated synthetic control pair")
        return {"run_id": record["id"], "spec": pool_spec(cp["spec"]), "pool": pool}
    return {"run_id": record["id"], "spec": pool_spec(cp["spec"]),
            "pool": checkpoint_pool(manifest["dev"], cp) + manifest.get("frozen_controls", [])}


async def check_pool(args):
    data = load(args.file)
    if not isinstance(data, dict):
        raise ValueError("A frozen pool file must contain spec and pool")
    spec, pool = pool_spec(data.get("spec")), data.get("pool")
    validate_frozen_pool(pool)
    if args.case_id:
        pool = [row for row in pool if row["id"] == args.case_id]
        if not pool:
            raise ValueError(f"Unknown frozen case ID: {args.case_id}")
    if spec["metric"] == "exact" and any("expected" not in c for c in pool):
        raise ValueError("Exact pool cases need an expected output")
    if args.max_calls < 1:
        raise ValueError("max-calls must be positive")
    model = AzureModel(env_file=args.env_file, max_calls=args.max_calls) if spec["metric"] == "semantic" else None
    with tracing_context(enabled=False):
        report = await compare_frozen_pool(model, spec, pool)
    return {**report, "requests": model.stats["attempts"] if model else 0}


async def run(args, store):
    manifest = load(args.manifest)
    validate_manifest(manifest)
    cfg = {"model": MODEL, "rounds": args.rounds, "max_calls": args.max_calls,
           "concurrency": args.concurrency, "optimizer_version": optimizer_version()}
    record = store.begin(manifest["project"], manifest, cfg)
    if record["status"] == "running":
        run_id = record["id"]
        print(f"run {run_id} · version {record['version']}", file=sys.stderr, flush=True)
        left = args.max_calls - store.attempts(run_id)
        model = AzureModel(env_file=args.env_file, concurrency=args.concurrency, max_calls=max(0, left),
                           on_attempt=lambda role: store.reserve_attempt(run_id, role, args.max_calls))
        graph = build_graph(model, manifest, store, run_id, record["approved_pipeline"], args.rounds)
        with tracing_context(enabled=False):
            await graph.ainvoke({"checkpoint": record["checkpoint"]})
        record = store.get(run_id)
    return {**review(record), "requests": store.attempts(record["id"]),
            "requests_by_role": store.requests_by_role(record["id"])}


def main():
    parser = argparse.ArgumentParser(description="범용 RSI 실험 및 승인")
    parser.add_argument("--db", type=Path, default=Path(".rsi/runs.sqlite"))
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("manifest", type=Path)
    run_cmd.add_argument("--rounds", type=int, choices=(1, 2, 3), default=3)
    run_cmd.add_argument("--max-calls", type=int, default=300)
    run_cmd.add_argument("--concurrency", type=int, default=4)
    run_cmd.add_argument("--env-file", type=Path)
    pool_export = sub.add_parser("pool-export", help="동결한 개발 출력과 평가 명세를 JSON으로 내보내기")
    pool_export.add_argument("run_id")
    pool_export.add_argument("--synthetic", action="store_true", help="합성 대조쌍만 독립 검수용으로 내보내기")
    pool_check = sub.add_parser("pool-check", help="저장된 후보를 기존·현재 평가기로 독립 채점해 비교")
    pool_check.add_argument("file", type=Path)
    pool_check.add_argument("--env-file", type=Path)
    pool_check.add_argument("--max-calls", type=int, default=300)
    pool_check.add_argument("--case-id", help="지정한 개발 사례만 비교")
    show = sub.add_parser("review")
    show.add_argument("run_id")
    detail = show.add_mutually_exclusive_group()
    detail.add_argument("--full", action="store_true")
    detail.add_argument("--fact-labels", type=Path, help="동결 기준판에 대한 독립 누락 라벨로 탐지 결과 대조")
    decision = sub.add_parser("decide")
    decision.add_argument("run_id")
    decision.add_argument("decision", choices=("approve", "hold", "reject"))
    export = sub.add_parser("export")
    export.add_argument("project")
    invoke = sub.add_parser("invoke")
    invoke.add_argument("project")
    invoke.add_argument("input_json", type=Path)
    invoke.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "pool-check":
            data = asyncio.run(check_pool(args))
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return
        if args.command != "run" and not args.db.expanduser().is_file():
            raise ValueError(f"Run database not found: {args.db}")
        with Store(args.db) as store:
            if args.command == "run":
                if min(args.max_calls, args.concurrency) < 1:
                    raise ValueError("max-calls and concurrency must be positive")
                data = asyncio.run(run(args, store))
            elif args.command == "pool-export":
                data = export_frozen_pool(store.get(args.run_id), synthetic=args.synthetic)
            elif args.command == "review":
                record = store.get(args.run_id)
                labels = read_fact_labels(args.fact_labels, record) if args.fact_labels else None
                data = {**review(record, args.full, labels), "requests": store.attempts(args.run_id),
                        "requests_by_role": store.requests_by_role(args.run_id)}
            elif args.command == "decide":
                data = review(store.decide(args.run_id, args.decision))
            else:
                plan = store.approved(args.project)
                if plan is None:
                    raise ValueError("이 프로젝트에 사람이 승인한 버전이 없습니다.")
                if args.command == "export":
                    data = plan
                else:
                    async def task(role, payload):
                        return await model(role, payload)
                    model = AzureModel(env_file=args.env_file) if any(s["op"] == "llm" for s in plan["steps"]) else None
                    data = asyncio.run(execute(task, plan, load(args.input_json)))
        print(json.dumps(data, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"RSI: {exc}\n")


if __name__ == "__main__":
    main()
