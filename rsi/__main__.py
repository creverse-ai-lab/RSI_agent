"""Run from the workspace root with python -m rsi."""
import argparse
import asyncio
import json
import sqlite3
import sys
from functools import partial
from pathlib import Path

from langsmith import tracing_context

from .cases import repair_record
from .contrast import directions
from .frozen_pool import compare_frozen_pool, validate_frozen_pool
from .history import iter_rounds
from .model import AzureModel, MODEL, PIPELINE_FORMS, PROMPT_DIR, PROMPT_FORMS
from .optimization_layers import (check_role_validation, configure_run_roles, layer_budget, layer_enabled, resolve_layers,
                                  setup_requests)
from .reliability import build_scoring_sheet, validate_full_score_exception
from .research_report import round_research_metrics
from .parameters import calibrate, read_profiles
from .policy_memory import MAX_SOURCES, load_policy_memory
from .role_search import minimum_trials, validate_role_search
from .pipeline import execute
from .store import Store
from .usage import price_rates
from .axes import axis_scores, frozen_criteria, pick_focus
from .importer import OUTPUT_TOKENS, import_pipeline
from .session import decide, open_checkpointer, run_to_review
from .fewshot import check_held_out_examples
from .v2 import (COST_REPEATS, MAX_PHASE_ROUNDS, MAX_PHASES, legacy_provenance, provenance, replay_v2, run_v2, uncalibrated,
                 validate_v2)
from .workflow import (DEFAULT_PATIENCE, MAX_ROUNDS, baseline_pipeline, build_graph, checkpoint_pool, digest, frozen_weights,
                       unknown_keys, validate_manifest)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def review(record, full=False, fact_labels=None):
    cp = record["checkpoint"]
    summary = {key: record[key] for key in ("id", "project", "version", "status")}
    manifest = record.get("manifest", {})
    if "optimization_layers" in manifest:
        summary["optimization_layers"] = {name: layer_enabled(manifest, name)
                                          for name in ("cognify", "optimas")}
    parameters = cp.get("effective_role_parameters", record.get("config", {}).get("role_parameters"))
    if parameters:
        summary["role_parameters"] = parameters
    if "rsi_model_search" in cp and not full:
        summary["rsi_model_search"] = cp["rsi_model_search"]
    if cp.get("human_attention"):
        summary["human_attention"] = cp["human_attention"]
    if cp.get("stop_reason"):
        summary["stop_reason"] = cp["stop_reason"]
    if "regression_checks" in cp:
        summary["regression_checks"] = cp["regression_checks"]
    if cp.get("final", {}).get("exposure"):
        summary["final_exposure"] = cp["final"]["exposure"]
    if "v2" in cp:
        # A run saved before composition and planning became replaceable holds the selection policy alone.
        policies = cp["v2"].get("policies") or {"selection": cp["v2"]["policy"]}
        summary["v2"] = {
            "selection_version": policies["selection"]["version"],
            "versions": {name: row["version"] for name, row in policies.items()},
            "phases": [{k: v for k, v in row.items() if k != "round_log"} for row in cp["v2"]["phases"]],
            "changes": [{k: v for k, v in row.items() if k not in ("before_source", "after_source", "diff")}
                        for row in cp["v2"]["changes"]],
            **({"policy_memory": cp["v2"]["policy_memory"]} if "policy_memory" in cp["v2"] else {})}
    if full:
        return {**summary, "checkpoint": cp}
    final = cp.get("final", {})
    blocked = bool(cp.get("rubric_blocked") or cp.get("release_blocked"))
    reviewed = record["status"] in {"pending", "held", "approved", "rejected"}
    rows = []
    for r in iter_rounds(cp):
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
            plans = [{"id": item["id"], **{k: item[k] for k in ("repair_plan", "plan_review") if k in item}}
                     for item in case.get("items", []) if "repair_plan" in item or "plan_review" in item]
            if plans:
                row["repair_plans"] = plans
            if case["route"] == "change" or case.get("items"):
                log = repair_record(case)
                # Historical runs have no per-item sequence. Show recorded attempts in changes
                # and leave any other finding visible with the reason it was held.
                accounted = {s["id"] for s in case.get("repair_steps", [])}
                accounted.update(entry["id"] for entry in log["changes"] if entry.get("repair_attempted"))
                selected = case.get("experiment", {}).get("ids", [])
                unattempted = [
                    {"id": item["id"], "claim": item.get("claim"),
                     "reason": (case.get("reason") if item["id"] in selected else item.get("reason")) or item.get("reason"),
                     "validity": item.get("validity", {}).get("status"),
                     "feasibility": item.get("feasibility", {}).get("status")}
                    for item in case.get("items", [])
                    if item["id"] not in accounted and not item.get("repair_attempted")
                ]
                if unattempted:
                    log["unattempted_items"] = unattempted
                row["repair_log"] = log
            cases.append(row)
        checks = {candidate: {key: {"status": result["status"], "reason": result.get("reason")}
                              for key, result in results.items()}
                  for candidate, results in r.get("evaluator_checks", {}).items()}
        composition = r.get("composition") or {}
        labels = (fact_labels or {}).get(str(r["round"]))
        rows.append({**{k: r[k] for k in ("round", "phase", "phase_round") if k in r}, "cases": cases,
            **({"joint_search": r["joint_search"]} if "joint_search" in r else {}),
            "research_metrics": round_research_metrics(r, fact_labels=labels),
            "evaluator_checks": checks,
            "held_scopes": r.get("held_scopes", []),
            "composition": {k: composition[k] for k in ("status", "action", "reason", "sources", "carried",
                                                        "carry_skipped", "pipeline_id", "audit")
                            if k in composition},
            **({"redesign": {k: r["redesign"][k] for k in ("status", "trigger", "reason", "changes", "pipeline_id", "outcome")
                             if k in r["redesign"]}} if r.get("redesign") else {}),
            **({"frontier": r["frontier"]} if r.get("frontier") else {}),
            **({"few_shot": r["few_shot"]} if r.get("few_shot") else {}),
            **({"memory_withheld": r["memory_withheld"]} if r.get("memory_withheld") else {}),
            **({"step_rewards": r["step_rewards"]} if (r.get("step_rewards") or {}).get("steps") else {}),
            **({"step_search": r["step_search"]} if (r.get("step_search") or {}).get("status") not in (None, "skipped", "disabled") else {}),
            "comparisons": {k: v["comparison"] for k, v in r["candidates"].items()},
            "rubric_version": r.get("rubric_version", 1), "rubric_audit": r.get("rubric_audit"),
            "selected": r["selected"]})
    audit = cp.get("selector_audit") or {}
    synthetic = cp.get("synthetic_controls") or {}
    return {**summary, "phase": cp.get("phase"), "rounds": rows,
            "research_features": cp.get("spec", {}).get("research_features", {}),
            **({"contrast": {**cp["contrast"], "directions": directions(cp.get("spec", {}))}} if cp.get("contrast") else {}),
            "synthetic_controls": {key: synthetic[key] for key in ("status", "reason", "label_source", "audit")
                                   if key in synthetic},
            "pool_coverage": cp.get("pool_coverage"), "selector_summary": audit.get("summary"),
            "selector_paired": audit.get("paired"), "working_pipeline": cp.get("pipeline"),
            "recommended": cp.get("pipeline") if reviewed and not blocked else None,
            "release_blocked": blocked, "release_reasons": final.get("release_reasons", []),
            "final_status": final.get("status", "complete") if final else None, "final": final.get("comparison")}


def import_model(env_file, deployment=MODEL):
    """A model client for one import: the second proposal after a rejected one and one retried request, with room
    for long prompts in the answer."""
    return AzureModel(env_file=env_file, model=deployment, max_calls=3,
                      role_parameters={"IMPORT": {"max_output_tokens": OUTPUT_TOKENS}})


def optimizer_version():
    files = [*PROMPT_DIR.glob("*.md"), *(PROMPT_DIR.parent / "policies").glob("*.py"), *(PROMPT_DIR.parent / f for f in
              ("workflow.py", "rubric.py", "reliability.py", "pipeline.py", "cases.py", "replanning.py", "preservation.py", "model.py",
               "composition.py", "scope.py", "codechecks.py", "frozen_pool.py", "diagnostics.py", "choice_context.py", "judgment.py", "usage.py", "parameters.py", "joint_search.py", "profile_guard.py",
               "role_search.py", "search_policy.py", "role_bench.py", "role_reward.py", "optimization_layers.py",
               "sandbox.py", "redesign.py", "fewshot.py", "memory.py", "step_reward.py", "meta.py", "case_graph.py",
               "session.py", "trial.py", "regression_checks.py", "exposure.py", "axes.py", "contrast.py", "history.py", "v2.py", "v2_cost.py", "policy_memory.py",
               "store.py", "__main__.py"))]
    # Left out: importer.py and casefile.py convert input before a run (the manifest itself is in the run identity),
    # report.py, research_report.py and dashboard.py present runs, and scenario_benchmark.py is a tool of its own.
    files.append(PROMPT_DIR.parent / "strategy.json")
    files.extend(PROMPT_DIR.parent.parent / name for name in ("requirements.txt", "constraints.txt"))
    return digest({str(p.relative_to(PROMPT_DIR.parent.parent)): p.read_text() for p in files})


def read_fact_labels(path, record):
    data = load(path)
    if not isinstance(data, dict) or data.get("run_id") != record["id"] or not isinstance(data.get("rounds"), dict):
        raise ValueError("Expected fact labels for this run_id keyed by round, case ID and fact ID")
    cp = record["checkpoint"]
    rounds = {str(r["round"]): r for r in iter_rounds(cp)}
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
    deployment = getattr(args, "model", MODEL)
    settings, _ = read_profiles([load(path) for path in getattr(args, "parameters", [])], deployment)
    model = AzureModel(env_file=args.env_file, max_calls=args.max_calls, model=deployment,
                       role_parameters=settings) if spec["metric"] == "semantic" else None
    with tracing_context(enabled=False):
        report = await compare_frozen_pool(model, spec, pool)
    return {**report, "requests": model.stats["attempts"] if model else 0}


def warn(text):
    print(f"RSI warning: {text}", file=sys.stderr, flush=True)


def read_manifest(path):
    data = load(path)
    if unknown := unknown_keys(data):
        warn(f"{path}: unknown manifest keys, ignored: {', '.join(unknown)}")
    return resolve_layers(data)


def prepare_run(args, store, *, weighted=False):
    """Settings that run and run-v2 share. Whatever is invalid fails here, before a run version replaces an earlier one.

    Returns (manifest, configuration, model client factory).
    """
    if any(type(number) is not int or number < 1 for number in (args.max_calls, args.concurrency)):
        raise ValueError("max-calls and concurrency must be positive integers")
    if type(args.rounds) is not int or not 1 <= args.rounds <= MAX_ROUNDS:
        raise ValueError(f"rounds must be between 1 and {MAX_ROUNDS}")
    manifest = read_manifest(args.manifest)
    # Recorded in the stored manifest, so a resumed run keeps the criteria choices it was started with.
    if getattr(args, "spec_from", None) is not None:
        manifest["spec_from"] = args.spec_from
    if getattr(args, "axis_review", False):
        manifest["axis_review"] = True
    if getattr(args, "focus_axis", None) is not None:
        manifest["focus_axis"] = args.focus_axis
    if getattr(args, "pipeline_form", "free") == "preserve":
        manifest["pipeline_form"] = "preserve"
    if getattr(args, "revise_on_rejection", None) is not None:
        manifest["revise_on_rejection"] = args.revise_on_rejection
    validate_manifest(manifest)
    check_role_validation(manifest)
    if manifest.get("axis_review") and manifest.get("metric") == "exact":
        raise ValueError("axis_review reviews the semantic scoring sheet; an exact metric grades by the reference output")
    if "meta_modules" in manifest:
        warn("meta_modules applies only to --meta-task files; the optimized manifest ignores it")
    if manifest.get("weights") is not None and not weighted:
        warn("weights are used by run-v2 only; run ignores them")
    if "spec_from" in manifest:
        # Checked before a run version is created, so a wrong run ID or guide does not leave a failed version.
        frozen = frozen_criteria(store.get(manifest["spec_from"]), manifest.get("guide", ""),
                                 manifest.get("metric", "semantic"), manifest.get("design", []),
                                 manifest.get("design_validation"))
        if weighted:
            frozen_weights(manifest, frozen)
        if manifest.get("focus_axis", "auto") != "auto":
            pick_focus(axis_scores({"scoring_sheet": build_scoring_sheet(frozen)}, {}), manifest["focus_axis"])
    deployment = getattr(args, "model", MODEL)
    rates = price_rates(getattr(args, "usd_per_million", None), getattr(args, "cache_write_usd_per_million", None))
    long_prices = getattr(args, "long_usd_per_million", None)
    threshold = getattr(args, "long_context_above", None)
    if threshold is not None and (threshold <= 0 or not rates):
        raise ValueError("--long-context-above requires a positive input-token limit and short-context rates")
    if long_prices is not None:
        if threshold is None:
            raise ValueError("--long-usd-per-million requires --long-context-above and short-context rates")
        rates["long_context"] = price_rates(long_prices[:3], long_prices[3])
    if deployment.startswith("gpt-6-astra") and rates and "cache_write" not in rates:
        raise ValueError("Astra pricing requires --cache-write-usd-per-million")
    cfg = {"model": deployment, "rounds": args.rounds, "max_calls": args.max_calls,
           "concurrency": args.concurrency, "optimizer_version": optimizer_version()}
    patience = getattr(args, "patience", DEFAULT_PATIENCE)
    if type(patience) is not int or patience < 1:
        raise ValueError("--patience must be at least 1")
    prompt_form = getattr(args, "prompt_form", "free")
    if prompt_form == "free":
        prompt_form = manifest.get("prompt_form", "free")
    if prompt_form != "free":
        # Recorded only when set, so earlier runs keep the configuration identity they were started with.
        cfg["prompt_form"] = prompt_form
    if patience != DEFAULT_PATIENCE:
        cfg["patience"] = patience
    if rates is not None:
        cfg["usd_per_million_tokens"] = rates
    if threshold is not None:
        cfg["long_context_above_input_tokens"] = threshold
    settings, tariffs = read_profiles([load(path) for path in getattr(args, "parameters", [])], deployment)
    if deployment in tariffs and rates is not None and tariffs[deployment] != {
            "rates": rates, "long_context_above_input_tokens": threshold}:
        raise ValueError("Conflicting profile and CLI tariff for the same deployment")
    if settings:
        cfg["role_parameters"] = settings
    if tariffs:
        cfg["model_tariffs"] = tariffs
    if "rsi_model_search" in manifest:
        minimum = (minimum_trials(validate_role_search(manifest["rsi_model_search"])) + layer_budget(manifest)
                   + setup_requests(manifest, weighted))
        if args.max_calls < minimum:
            raise ValueError(f"Role calibration and graph setup require at least {minimum} remaining requests")
    runtime_tariffs = dict(tariffs)
    if rates is not None:
        runtime_tariffs[deployment] = {"rates": rates, "long_context_above_input_tokens": threshold}
    client = partial(AzureModel, env_file=args.env_file, model=deployment, concurrency=args.concurrency,
                     model_tariffs=runtime_tariffs, role_parameters=settings)
    return manifest, cfg, client


def begin_run(client, args, store, manifest, cfg, tasks=()):
    """Start or resume the run. Returns (record, client of the optimized task), without a client when the run is finished.

    The client checks the model name, the endpoint and the key when it is created, without a request. It is created
    before the new version, so a setting that fails there leaves the earlier run as it was.
    """
    run = {}

    def prepare(approved):
        baseline_pipeline(manifest, approved)
        # The approved pipeline's examples reach the roles of the run, and through them its benchmark tasks.
        check_held_out_examples(approved, *tasks)
        # Every request is reserved in the store first.
        run["client"] = client(
            max_calls=args.max_calls, prompt_form=cfg.get("prompt_form", "free"),
            pipeline_form=manifest.get("pipeline_form", "free"),
            on_profile_attempt=lambda role, params: store.reserve_attempt(run["id"], role, args.max_calls, params),
            on_metered_usage=lambda ticket, *counts: store.record_usage(run["id"], ticket, *counts))

    record = store.begin(manifest["project"], manifest, cfg, validate_baseline=prepare)
    if record["status"] == "running":
        run["id"] = record["id"]
        run["client"].max_calls = max(0, args.max_calls - store.attempts(record["id"]))
    return record, run.get("client")


def announce(record):
    """The run ID on stderr before anything runs: `run <id> · version <n> · status <status>`. The dashboard reads the
    first two words and the third field; any status but running means an existing run was returned and nothing ran.
    The explanation for a person follows on its own line, so its wording decides nothing."""
    line = f"run {record['id']} · version {record['version']} · status {record['status']}"
    if record["status"] != "running":
        line += "\nthe same manifest and options returned this existing run; nothing was run"
    print(line, file=sys.stderr, flush=True)


def run_summary(record, store):
    return {**review(record), "usage": store.usage_report(record), "requests": store.attempts(record["id"]),
            "requests_by_role": store.requests_by_role(record["id"])}


async def run(args, store):
    manifest, cfg, client = prepare_run(args, store)
    record, model = begin_run(client, args, store, manifest, cfg)
    announce(record)
    if record["status"] == "running":
        manifest = record["manifest"]
        run_id = record["id"]
        with tracing_context(enabled=False):
            cp = record["checkpoint"]
            if "rsi_model_search" in manifest:
                cp = await configure_run_roles(model, manifest, store, record, validate_role_search(manifest["rsi_model_search"]))
            if cp.get("phase") != "rsi_model_search":
                # The graph pauses at its approval interrupt; `decide` resumes the same thread later.
                async with open_checkpointer(store.path) as saver:
                    graph = build_graph(model, manifest, store, run_id, record["approved_pipeline"], args.rounds,
                                        checkpointer=saver, patience=getattr(args, "patience", DEFAULT_PATIENCE))
                    await run_to_review(graph, run_id, cp, persistent=saver is not None)
        record = store.get(run_id)
    return run_summary(record, store)


async def run_two_layer(args, store):
    manifest, cfg, client = prepare_run(args, store, weighted=True)
    tasks = [read_manifest(path) for path in args.meta_task]
    validate_v2(manifest, tasks, args.phases, args.rounds, args.meta_cost_repeats)
    if type(args.meta_max_calls) is not int or args.meta_max_calls < 1:
        raise ValueError("--meta-max-calls must be positive")
    memory = None
    if (run_ids := getattr(args, "policy_memory_from", None)) and not tasks:
        raise ValueError("--policy-memory-from needs --meta-task: without benchmark tasks no policy change is proposed")
    if run_ids:
        # Checked before a run version is created, so a wrong source neither starts nor supersedes a run.
        memory = await load_policy_memory(store, run_ids, manifest, tasks)
        for latest in store.runs(manifest["project"], 1):
            used = store.get(latest["id"])["config"].get("v2", {}).get("policy_memory", [])
            if [row["run_id"] for row in used] == sorted(run_ids) and used != memory["sources"]:
                raise ValueError("The evidence of a policy memory source changed since this run was started")
    known = provenance(manifest, tasks, memory)

    def configured(provenance):
        return {**cfg, "patience": args.patience,
                "v2": {"phases": args.phases, "meta_tasks": digest(tasks), "meta_max_calls": args.meta_max_calls,
                       "meta_cost_repeats": args.meta_cost_repeats, "provenance": digest(provenance),
                       **({"policy_memory": memory["sources"]} if memory else {})}}
    cfg = configured(known)
    for latest in store.runs(manifest["project"], 1):
        # An interrupted run started before fingerprints kept case IDs, or before its target carried its calibration,
        # continues if nothing else differs.
        latest = store.get(latest["id"])
        for older in (configured(legacy_provenance(known)), configured(uncalibrated(known))):
            if (latest["status"], latest["manifest"], latest["config"]) == ("running", manifest, older):
                cfg = older
    client = partial(client, v2_planning=True)
    record, model = begin_run(client, args, store, manifest, cfg, tasks)
    announce(record)
    if record["status"] == "running":
        run_id = record["id"]
        # Each arm gets a fresh budget and the prompt and structure constraints of its own task.
        bench_call = {task["project"]: partial(
            client, max_calls=args.meta_max_calls, prompt_form=task.get("prompt_form", "free"),
            pipeline_form=task.get("pipeline_form", "free"),
            on_profile_attempt=lambda role, params: store.reserve_meta_attempt(run_id, role, params),
            on_metered_usage=lambda ticket, *counts: store.record_usage(run_id, ticket, *counts)) for task in tasks}

        with tracing_context(enabled=False):
            async with open_checkpointer(store.path) as saver:
                record = await run_v2(model, record["manifest"], store, record, phases=args.phases, rounds=args.rounds,
                                      tasks=tasks, bench_call=bench_call, patience=args.patience, checkpointer=saver,
                                      cost_repeats=args.meta_cost_repeats, memory=memory)
    return run_summary(record, store)


def main():
    parser = argparse.ArgumentParser(description="범용 RSI 실험 및 승인")
    parser.add_argument("--db", type=Path, default=Path(".rsi/runs.sqlite"))
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("manifest", type=Path)
    run_cmd.add_argument("--rounds", type=int, choices=range(1, MAX_ROUNDS + 1), default=3, metavar=f"1..{MAX_ROUNDS}",
                         help="회차 수의 상한")
    run_cmd.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, metavar="N",
                         help="지표가 N회차 연속 개선되지 않으면 멈추고 사람의 확인을 요청 (기본 2)")
    run_cmd.add_argument("--max-calls", type=int, default=300)
    two = sub.add_parser("run-v2", help="v2: 개발 사례만으로 Phase를 반복하고 Phase 사이에 RSI의 합성·계획·선택 코드 중 하나를 한 번 검증해 교체")
    two.add_argument("manifest", type=Path)
    two.add_argument("--phases", type=int, choices=range(1, MAX_PHASES + 1), default=2, metavar=f"1..{MAX_PHASES}")
    two.add_argument("--rounds", type=int, choices=range(1, MAX_PHASE_ROUNDS + 1), default=MAX_PHASE_ROUNDS,
                     metavar=f"1..{MAX_PHASE_ROUNDS}", help="Phase당 회차 수의 상한")
    two.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, metavar="N")
    two.add_argument("--max-calls", type=int, default=300, help="대상 과제의 전체 요청 예산 (모든 Phase와 최종 확인 포함)")
    two.add_argument("--meta-task", action="append", type=Path, default=[], metavar="MANIFEST",
                     help="정책 코드 비교에 쓰는 독립 과제 (초기 파이프라인 포함). 없으면 코드 변경을 건너뜀")
    two.add_argument("--meta-max-calls", type=int, default=150, help="비교 실행 하나(과제×코드 버전)의 요청 예산")
    two.add_argument("--meta-cost-repeats", type=int, choices=COST_REPEATS, default=0,
                     help="품질이 같고 비용만 줄었을 때 전체 비교를 추가로 반복할 횟수. 0이면 비용만으로는 채택하지 않고 보류")
    two.add_argument("--policy-memory-from", action="append", default=[], metavar="RUN_ID",
                     help=f"같은 DB의 다른 과제에서 검증한 코드 변경을 제안의 참고 근거로 쓸 실행 (반복 지정, 최대 {MAX_SOURCES}개). "
                          "채택하려면 이 실행의 독립 과제에서 다시 검증해야 함")
    for command in (run_cmd, two):
        command.add_argument("--spec-from", metavar="RUN_ID", help="이전 실행의 평가 기준을 그대로 사용 (같은 가이드·지표만 허용)")
        command.add_argument("--axis-review", action="store_true", help="채점표 자체의 품질을 한 번 검수해 보고 (채점표는 바꾸지 않음)")
        command.add_argument("--focus-axis", metavar="auto|ID", help="회차마다 이 기준을 위반한 사례를 먼저 수정 (auto는 위반이 가장 많은 필수 기준)")
        command.add_argument("--concurrency", type=int, default=4)
        command.add_argument("--env-file", type=Path)
        command.add_argument("--model", default=MODEL, help="Azure 모델 배포 이름")
        command.add_argument("--pipeline-form", choices=PIPELINE_FORMS, default="free",
                             help="preserve는 단계 수·순서·연결·연산·실행 조건을 바꾸지 않고 기존 단계의 지시문·코드·예시만 수정")
        command.add_argument("--revise-on-rejection", nargs="+", metavar="STEP_ID",
                             help="작성 단계 ID와 하나 이상의 검증 단계 ID를 지정해 검증에서 거부되면 한 번 수정")
        command.add_argument("--prompt-form", choices=PROMPT_FORMS, default="free",
                             help="preserve: 수정 역할(R6·R7)에 기존 프롬프트 형태를 최대한 유지하라는 문장을 추가. free: 추가하지 않음")
        command.add_argument("--parameters", action="append", type=Path, default=[],
                             help="배포별 단가, 역할별 모델 설정 또는 calibrate-parameters 결과 JSON")
        command.add_argument("--usd-per-million", nargs=3, metavar=("INPUT", "CACHED", "OUTPUT"),
                             help="이 배포에 적용되는 100만 토큰당 USD 단가 (일반 입력, 캐시 입력, 출력)")
        command.add_argument("--long-context-above", type=int, metavar="TOKENS",
                             help="한 요청의 입력 토큰이 이 수를 초과하면 장문 단가 적용")
        command.add_argument("--long-usd-per-million", nargs=4, metavar=("INPUT", "CACHED", "OUTPUT", "WRITE"),
                             help="장문 요청의 일반 입력, 캐시 입력, 출력, 캐시 쓰기 단가")
        command.add_argument("--cache-write-usd-per-million", help="기본 캐시 쓰기의 100만 토큰당 USD 단가")
    tune = sub.add_parser("calibrate-parameters", help="같은 개발 예제에서 품질 기준을 충족하는 최저 추정비용 설정 선택")
    tune.add_argument("file", type=Path)
    tune.add_argument("--env-file", type=Path)
    tune.add_argument("--max-calls", type=int, default=60)
    pool_export = sub.add_parser("pool-export", help="동결한 개발 출력과 평가 명세를 JSON으로 내보내기")
    pool_export.add_argument("run_id")
    pool_export.add_argument("--synthetic", action="store_true", help="합성 대조쌍만 독립 검수용으로 내보내기")
    pool_check = sub.add_parser("pool-check", help="저장된 후보를 기존·현재 평가기로 독립 채점해 비교")
    pool_check.add_argument("file", type=Path)
    pool_check.add_argument("--env-file", type=Path)
    pool_check.add_argument("--model", default=MODEL)
    pool_check.add_argument("--parameters", action="append", type=Path, default=[])
    pool_check.add_argument("--max-calls", type=int, default=300)
    pool_check.add_argument("--case-id", help="지정한 개발 사례만 비교")
    reader = sub.add_parser("import-pipeline", help="기존 파이프라인의 소스 코드를 읽어 이 도구의 단계 형식으로 변환")
    reader.add_argument("files", nargs="+", type=Path, help="파이프라인 소스 파일 (최대 12개)")
    reader.add_argument("--env-file", type=Path)
    reader.add_argument("--model", default=MODEL, help="Azure 모델 배포 이름")
    show = sub.add_parser("review")
    show.add_argument("run_id")
    detail = show.add_mutually_exclusive_group()
    detail.add_argument("--full", action="store_true")
    detail.add_argument("--fact-labels", type=Path, help="동결 기준판에 대한 독립 누락 라벨로 탐지 결과 대조")
    again = sub.add_parser("replay-v2", help="저장된 v2 코드 변경을 당시 개발 결정에 다시 실행해 기록과 대조 (읽기 전용, 모델 호출 없음)")
    again.add_argument("run_id")
    decision = sub.add_parser("decide")
    decision.add_argument("run_id")
    decision.add_argument("decision", choices=("approve", "hold", "reject"))
    export = sub.add_parser("export")
    export.add_argument("project")
    invoke = sub.add_parser("invoke")
    invoke.add_argument("project")
    invoke.add_argument("input_json", type=Path)
    invoke.add_argument("--env-file", type=Path)
    invoke.add_argument("--model", default=None, help="기본값은 승인된 실행의 Azure 배포")
    args = parser.parse_args()
    try:
        if args.command == "calibrate-parameters":
            data = asyncio.run(calibrate(load(args.file), env_file=args.env_file, max_calls=args.max_calls))
            print(json.dumps(data, ensure_ascii=False, indent=2))
            if not data["role_parameters"]:
                parser.exit(2, "품질·비용 기준을 충족한 설정이 없습니다.\n")
            return
        if args.command == "import-pipeline":
            files = [{"name": path.name, "text": path.read_text(encoding="utf-8")} for path in args.files]
            data = asyncio.run(import_pipeline(import_model(args.env_file, args.model), files))
            print(json.dumps(data, ensure_ascii=False, indent=2))
            if data["pipeline"] is None:
                parser.exit(2, "변환할 파이프라인을 찾지 못했습니다.\n")
            return
        if args.command == "pool-check":
            data = asyncio.run(check_pool(args))
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return
        if args.command not in ("run", "run-v2") and not args.db.expanduser().is_file():
            raise ValueError(f"Run database not found: {args.db}")
        with Store(args.db, read_only=args.command not in {"run", "run-v2", "decide"}) as store:
            if args.command == "run-v2":
                data = asyncio.run(run_two_layer(args, store))
            elif args.command == "run":
                data = asyncio.run(run(args, store))
            elif args.command == "pool-export":
                data = export_frozen_pool(store.get(args.run_id), synthetic=args.synthetic)
            elif args.command == "review":
                record = store.get(args.run_id)
                labels = read_fact_labels(args.fact_labels, record) if args.fact_labels else None
                data = {**review(record, args.full, labels), "usage": store.usage_report(record), "requests": store.attempts(args.run_id),
                        "requests_by_role": store.requests_by_role(args.run_id)}
            elif args.command == "replay-v2":
                record = store.get(args.run_id)
                data = {**{key: record[key] for key in ("id", "project", "version", "status")},
                        "changes": asyncio.run(replay_v2(record["checkpoint"]))}
            elif args.command == "decide":
                data = review(asyncio.run(decide(store, store.path, args.run_id, args.decision)))
            else:
                version = store.approved_version(args.project)
                if version is None:
                    raise ValueError("이 프로젝트에 사람이 승인한 버전이 없습니다.")
                plan = version["pipeline"]
                if args.command == "export":
                    data = plan
                else:
                    model = None
                    if any(s["op"] == "llm" for s in plan["steps"]):
                        parameters = dict(version.get("role_parameters", {}))
                        if args.model and "TASK" in parameters:
                            parameters["TASK"] = {**parameters["TASK"], "model": args.model}
                        if args.model:
                            plan = {"steps": [
                                {**step, "parameters": {**step["parameters"], "model": args.model}}
                                if "parameters" in step else step for step in plan["steps"]]}
                        model = AzureModel(env_file=args.env_file, model=args.model or version["model"] or MODEL,
                                           role_parameters=parameters)
                    data = asyncio.run(execute(model, plan, load(args.input_json)))
        print(json.dumps(data, ensure_ascii=False, indent=2))
        if args.command == "replay-v2" and any(row["result"] == "mismatch" for row in data["changes"]):
            parser.exit(2, "저장된 기록과 일치하지 않는 변경이 있습니다.\n")
        if args.command in ("run", "run-v2") and data["status"] == "search_failed":
            parser.exit(2, "RSI role model search failed; see rsi_model_search and release_reasons.\n")
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"RSI: {exc}\n")


if __name__ == "__main__":
    main()
