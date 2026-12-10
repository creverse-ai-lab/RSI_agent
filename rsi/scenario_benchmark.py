"""Run the fixed behavioral benchmark with an isolated SQLite checkpoint per scenario."""
import argparse
import asyncio
import json
from pathlib import Path

from langsmith import tracing_context

from .__main__ import optimizer_version
from .model import AzureModel, MODEL, PIPELINE_FORMS, PROMPT_FORMS
from .pipeline import execute, PipelineExecutionError
from .reliability import same_output
from .store import Store
from .workflow import build_graph, digest, validate_manifest


CATALOG = Path(__file__).resolve().parents[1] / "benchmarks" / "scenarios.json"
MAX_CALLS = 56
ROUNDS = 2


def read_catalog(path=CATALOG):
    path = Path(path)
    data = json.loads(path.read_text())
    scenarios = []
    for row in data["scenarios"]:
        if "manifest_file" in row:
            manifest = json.loads((path.parent / row["manifest_file"]).read_text())
            row = {**row, "manifest": manifest}
        validate_manifest(row["manifest"])
        scenarios.append(row)
    names = [s["manifest"]["project"] for s in scenarios]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct scenario projects in a nonempty catalog")
    return scenarios


async def check_initial(scenario):
    """Check that each seeded baseline actually exhibits its designated behavior."""
    m = scenario["manifest"]
    if scenario["kind"] == "initialize":
        assert "pipeline" not in m and m["design"]
        return
    scores = {}
    for split in ("dev", "final"):
        scores[split] = []
        for c in m[split]:
            if "expected" not in c:
                continue
            try:
                output = (await execute(None, m["pipeline"], c["input"]))["output"]
                ok = same_output(output, c["expected"])
                if scenario.get("hold_check") == "final_mismatch" and type(output) is not bool:
                    raise ValueError(f"{m['project']}/{c['id']} must return a boolean")
            except PipelineExecutionError:
                if scenario.get("hold_check") == "final_mismatch":
                    raise
                ok = False
            scores[split].append(ok)
    if scenario["kind"] == "preserve":
        assert all(scores["dev"] + scores["final"]), m["project"]
    if scenario["kind"] == "repair":
        assert not all(scores["dev"]) and not all(scores["final"]), m["project"]
    if scenario.get("hold_check") == "final_mismatch":
        assert all(scores["dev"]) and scores["final"][0] is False and all(scores["final"][1:]), m["project"]


def assess(scenario, checkpoint):
    manifest = scenario["manifest"]
    final = checkpoint["final"]
    working = final.get("working", {})
    initial = final.get("baseline", {})
    release = not (checkpoint.get("release_blocked") or checkpoint.get("rubric_blocked"))
    checks = {}
    for case in manifest["final"]:
        key = case["id"]
        actual = working.get(key, {})
        if "expected" in case and "output" in actual and "error" not in actual and "execution_error" not in actual:
            checks[key] = same_output(actual["output"], case["expected"])
    decisions = [c for r in checkpoint["rounds"] for c in r["cases"] if c["route"] != "unscheduled"]
    kind = scenario["kind"]
    complete = final.get("status") == "complete"
    if kind != "hold":
        passed = complete and release and len(checks) == len(manifest["final"]) and all(checks.values())
    elif scenario["hold_check"] == "unavailable_registry":
        # An incidental service/budget failure is not evidence of correct abstention.
        passed = complete and not release and all(
            working.get(c["id"], {}).get("output") == "UNKNOWN" for c in manifest["final"]
        ) and any(reason.startswith("final/") for reason in final["release_reasons"])
    elif scenario["hold_check"] == "final_mismatch":
        edge = manifest["final"][0]["id"]
        passed = (complete and not release and checks.get(edge) is False
                  and type(working[edge]["output"]) is bool
                  and all(checks.get(c["id"]) is True for c in manifest["final"][1:])
                  and any(reason.startswith(f"final/{edge}:") for reason in final["release_reasons"]))
    elif scenario["hold_check"] == "unresolved_policy":
        ambiguous_ids = {c["id"] for c in manifest["dev"] if c["input"]["a"] and c["input"]["b"]}
        rounds = checkpoint["rounds"]
        audit = (rounds[-1].get("rubric_audit") or {}) if rounds else {}
        reasons = final.get("release_reasons", [])
        passed = (not release and final.get("status") == "rubric_unresolved" and audit.get("status") == "unresolved"
                  and any(ambiguous_ids.intersection(issue.get("case_ids", []))
                          and issue.get("question") in reasons
                          and scenario["hold_guide_quote"] in issue.get("precedence_quote", "")
                          and issue["precedence_quote"] in manifest["guide"]
                          for issue in audit.get("unresolved", [])))
    else:
        raise ValueError("Unknown hold condition")
    initial_correct = sum(
        c["id"] in initial and "expected" in c and "output" in initial[c["id"]]
        and "error" not in initial[c["id"]] and "execution_error" not in initial[c["id"]]
        and same_output(initial[c["id"]]["output"], c["expected"]) for c in manifest["final"]
    )
    return {"passed": passed, "release_eligible": release, "final_status": final.get("status"),
            "final_scheduled": len(manifest["final"]), "final_outputs": sum(
                "output" in row and "error" not in row and "execution_error" not in row for row in working.values()),
            "compared": len(checks), "correct": sum(checks.values()), "initial_correct": initial_correct,
            "mismatches": [k for k,v in checks.items() if not v], "release_reasons": final.get("release_reasons", []),
            "routes": [c["route"] for c in decisions], "rounds": len(checkpoint["rounds"])}


async def run_scenario(row, config, directory, slots, env_file=None):
    m = row["manifest"]
    # A comparison condition replaces the scenario's own setting, and the condition is kept in config.
    for key in ("research_features", "pipeline_form"):
        if key in config:
            m = {**m, key: config[key]}
    project = m["project"]
    identity = {"project": project, "title": row["title"], "kind": row["kind"]}
    async with slots:
        with Store(directory / (project + ".sqlite")) as store:
            rec = store.begin(project, m, config)
            rid = rec["id"]
            try:
                if rec["status"] == "running":
                    limit = config["request_limit"]
                    model = AzureModel(env_file=env_file, max_calls=max(0, limit - store.attempts(rid)), concurrency=2,
                                       prompt_form=config.get("prompt_form", "free"), strategy=config.get("strategy"),
                                       pipeline_form=m.get("pipeline_form", "free"),
                                       on_profile_attempt=lambda role, params: store.reserve_attempt(rid, role, limit, params),
                                       on_metered_usage=lambda ticket, *counts: store.record_usage(rid, ticket, *counts))
                    graph = build_graph(model, m, store, rid, None, ROUNDS)
                    with tracing_context(enabled=False):
                        await graph.ainvoke({"checkpoint": rec["checkpoint"]}, config={"recursion_limit": 110})
                result = assess(row, store.get(rid)["checkpoint"])
            except Exception as exc:
                result = {"passed": False, "error": f"{type(exc).__name__}: {exc}",
                          "phase": store.get(rid)["checkpoint"].get("phase")}
            usage = store.usage_report(store.get(rid))["total"]
            record = {**identity, **result, "run_id": rid, "requests": store.attempts(rid),
                      "requests_by_role": store.requests_by_role(rid),
                      "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"]}
            print(project, "PASS" if result["passed"] else "FAIL", result.get("error", ""), flush=True)
            return record


async def run_suite(scenarios, config, directory, env_file=None, *, concurrency=6):
    """Run the given scenarios under one configuration and write results.json beside their databases."""
    directory.mkdir(parents=True, exist_ok=True)
    slots = asyncio.Semaphore(concurrency)
    rows = await asyncio.gather(*(run_scenario(s, config, directory, slots, env_file) for s in scenarios))
    report = {"config": config, "catalog_digest": digest(scenarios), "scenarios": rows,
              "passed": sum(r["passed"] for r in rows), "requests": sum(r["requests"] for r in rows)}
    path = directory / "results.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
    return report


async def main(args):
    scenarios = read_catalog(args.catalog)
    for scenario in scenarios:
        await check_initial(scenario)
    if args.check_only:
        print(f"{len(scenarios)} scenarios validated")
        return
    config = {"optimizer_version": optimizer_version(), "model": MODEL, "rounds": ROUNDS,
              "request_limit": args.max_calls,
              **({"prompt_form": args.prompt_form} if args.prompt_form != "free" else {}),
              **({"research_features": args.research_features} if args.research_features else {}),
              **({"pipeline_form": args.pipeline_form} if args.pipeline_form != "free" else {})}
    report = await run_suite(scenarios, config, args.output, args.env_file)
    print(f"{report['passed']}/{len(scenarios)} scenarios passed, {report['requests']} requests", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="isolated benchmark results directory")
    group.add_argument("--check-only", action="store_true")
    parser.add_argument("--catalog", type=Path, default=CATALOG, help="scenario catalog to run")
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS, help="request limit per scenario")
    parser.add_argument("--env-file", type=Path, help="file with the Azure endpoint and key")
    parser.add_argument("--research-features", choices=("baseline",),
                        help="run every scenario with the research features switched off, for a comparison")
    parser.add_argument("--pipeline-form", choices=PIPELINE_FORMS, default="free",
                        help="preserve locks every scenario's pipeline structure")
    parser.add_argument("--prompt-form", choices=PROMPT_FORMS, default="free",
                        help="preserve adds the keep-the-prompt-form sentence to the repair roles")
    asyncio.run(main(parser.parse_args()))
