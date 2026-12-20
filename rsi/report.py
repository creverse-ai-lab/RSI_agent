"""Turn one stored run into the figures a reviewer compares: first pipeline against last.

Everything here is read from the run record. Nothing calls a model, so a report can be rebuilt at any
time from the database alone, by a local dashboard or by any other tool that reads the same tables.
"""
from datetime import datetime

from .contrast import directions
from .history import iter_rounds
from .replanning import repair_step_id
from .pipeline import step_shape, trace_task_calls
from .reliability import is_ready, run_score
from .workflow import DEFAULT_PATIENCE

EXAMPLE_LIMIT = 6


def arm_metrics(runs):
    """Aggregate one pipeline's runs over a set of cases."""
    rows = list(runs.values())
    scored = [score for score in map(run_score, rows) if score is not None]
    usage = [row.get("usage", {}) for row in rows]
    seconds = [row["elapsed_seconds"] for row in rows if "elapsed_seconds" in row]
    return {
        "cases": len(rows),
        "mean_score": sum(scored) / len(scored) if scored else None,
        "ready": sum(is_ready(row) for row in rows),
        "errors": sum(bool(row.get("execution_error") or "error" in row) for row in rows),
        "task_calls": sum(trace_task_calls(row.get("trace", [])) for row in rows),
        "input_tokens": sum(row.get("input_tokens", 0) for row in usage),
        "output_tokens": sum(row.get("output_tokens", 0) for row in usage),
        "mean_ms": 1000 * sum(seconds) / len(seconds) if seconds else None,
    }


def _delta(before, after):
    return None if before is None or after is None else after - before


def comparison_rows(split, before, after):
    """Rows of the first-against-last table. `better` says which direction is an improvement."""
    def row(key, label, unit, better, digits):
        return {"split": split, "key": key, "label": label, "unit": unit, "better": better, "digits": digits,
                "initial": before[key], "final": after[key], "delta": _delta(before[key], after[key])}
    return [
        row("mean_score", "평균 점수", "", "up", 3),
        row("ready", f"배포 가능 판정 (전체 {after['cases']}건)", "건", "up", 0),
        row("errors", "실행 오류", "건", "down", 0),
        row("task_calls", "모델 호출 수", "회", "down", 0),
        row("input_tokens", "입력 토큰", "", "down", 0),
        row("output_tokens", "출력 토큰", "", "down", 0),
        row("mean_ms", "사례당 처리 시간", "ms", "down", 1),
    ]


def case_rows(split, cases, before, after):
    rows = []
    for case in cases:
        key = case["id"]
        first, last = before.get(key), after.get(key)
        a, b = run_score(first), run_score(last)
        change = "unknown" if a is None or b is None else "improved" if b > a else "regressed" if b < a else "same"
        rows.append({"split": split, "id": key, "input": case["input"], "expected": case.get("expected"),
                     "has_expected": "expected" in case,
                     "initial_output": (first or {}).get("output"), "final_output": (last or {}).get("output"),
                     "initial_score": a, "final_score": b, "initial_ready": is_ready(first), "final_ready": is_ready(last),
                     "change": change})
    return rows


def pipeline_diff(before, after):
    """Step-by-step change by step ID, in the final order with removed steps placed where they were."""
    old = {step["id"]: step for step in before["steps"]}
    new = {step["id"]: step for step in after["steps"]}
    rows = []
    for step in after["steps"]:
        prior = old.get(step["id"])
        change = "added" if prior is None else "same" if prior == step else "changed"
        rows.append({"id": step["id"], "change": change, "before": prior, "after": step,
                     "before_shape": step_shape(prior) if prior else None, "after_shape": step_shape(step)})
    for index, step in enumerate(before["steps"]):
        if step["id"] not in new:
            rows.insert(min(index, len(rows)), {"id": step["id"], "change": "removed", "before": step, "after": None,
                                                "before_shape": step_shape(step), "after_shape": None})
    return rows


def _sources(rd):
    """Which stage produced each candidate of a round."""
    labels = {}
    for origin in (rd.get("joint_search") or {}).get("variants", {}):
        labels[origin] = "모델 설정 변경"
    for case in rd["cases"]:
        key = (case.get("repair_origin") or {}).get("candidate_id")
        if key:
            labels[key] = "항목별 수정"
    composed = (rd.get("composition") or {}).get("pipeline_id")
    if composed:
        labels[composed] = "수정 합성"
    for trial in (rd.get("redesign") or {}).get("trials", []):
        labels[trial["pipeline_id"]] = "전체 재설계"
    for stage, label in (("few_shot", "예시 부착"), ("step_search", "단계 지시문 탐색")):
        key = (rd.get(stage) or {}).get("pipeline_id")
        if key:
            labels[key] = label
    return labels


def _candidate_verdict(key, arm, rd):
    comparison = arm["comparison"]
    if rd.get("selected") == key:
        return "selected", "선택됨"
    if comparison.get("withheld"):
        return "withheld", "판정 보류: " + str(comparison["withheld"])
    if comparison.get("eligible"):
        return "eligible", "채택 가능했으나 다른 후보가 선택됨"
    pairs = comparison.get("pairs", {})
    worse = [case for case, pair in pairs.items()
             if pair.get("delta", 0) < 0 or pair.get("new_violations") or pair.get("readiness_regressed")]
    if worse:
        return "regressed", "다른 사례에서 회귀: " + ", ".join(worse)
    if any("error" in pair for pair in pairs.values()):
        return "error", "일부 사례를 채점하지 못함"
    return "no_gain", "점수 개선 없음"


def _located(rd):
    """The v2 phase of a round and its number inside that phase. Nothing for a v1 round."""
    return {key: rd[key] for key in ("phase", "phase_round") if key in rd}


def layer2(state):
    """What Layer 2 did: why each phase stopped, the policy versions in use, and each proposed change of RSI's code."""
    # A run saved before composition and planning became replaceable holds the selection policy alone.
    policies = state.get("policies") or {"selection": state["policy"]}
    return {"versions": {name: row["version"] for name, row in policies.items()},
            "phases": [{"phase": row["phase"], "rounds": row.get("rounds"), "stop": row.get("stop"),
                        "dev_mean_score": row.get("dev_mean_score"),
                        "policy_versions": row.get("policy_versions") or {"selection": row.get("policy_version")}}
                       for row in state.get("phases", [])],
            "changes": [{"phase": row.get("phase"), "module": row.get("module", None if "outcome" in row else "selection"),
                         **{key: row.get(key) for key in ("status", "outcome", "reason", "from_version", "to_version")}}
                        for row in state.get("changes", [])]}


def flow(record, checkpoint):
    """How the pipeline moved from its first version to the one under review, round by round."""
    rounds = []
    for rd in iter_rounds(checkpoint):
        sources = _sources(rd)
        candidates = []
        for key, arm in rd.get("candidates", {}).items():
            verdict, reason = _candidate_verdict(key, arm, rd)
            candidates.append({"id": key, "source": sources.get(key, "기타"), "verdict": verdict, "reason": reason,
                               "mean_gain": arm["comparison"].get("mean_gain"),
                               "steps": [step_shape(step) for step in arm["pipeline"]["steps"]]})
        candidates.sort(key=lambda row: (row["verdict"] != "selected", -(row["mean_gain"] or 0)))
        changed = rd.get("selected") in rd.get("candidates", {})
        rounds.append({"round": rd["round"], **_located(rd), "candidates": candidates, "changed": changed,
                       "outcome": "후보 채택" if changed else "판정 보류" if rd.get("selected") is None else "기존 유지",
                       "routes": [{"case_id": case["case_id"], "route": case["route"]} for case in rd["cases"]]})
    final = checkpoint.get("final") or {}
    return {"rounds": rounds,
            "initial_steps": [step_shape(step) for step in checkpoint.get("initial", {}).get("steps", [])],
            "final_steps": [step_shape(step) for step in checkpoint.get("pipeline", {}).get("steps", [])],
            "final_check": {"status": final.get("status"), "reasons": final.get("release_reasons", [])},
            "status": record["status"]}


def _modified(item, step):
    if step is None:
        return ("not_attempted", "시도 안 함") if not item.get("repair_attempted") else ("attempted", "시도함")
    return {"verified": ("verified", "수정함 (검수 통과)"), "covered": ("covered", "앞선 수정으로 해결"),
            "rejected": ("rejected", "시도했으나 기각"), "unattempted": ("not_attempted", "시도 안 함")}.get(
                step["outcome"], ("attempted", step["outcome"]))


_BY_STAGE = {"전체 재설계": "전체 재설계로", "예시 부착": "예시 부착으로", "단계 지시문 탐색": "단계 지시문 탐색으로",
             "모델 설정 변경": "모델 설정 변경으로", "수정 합성": "수정 합성으로"}
_SYSTEM_REASONS = (
    ("Duplicate plan; representative is ", "다른 수정 대상과 같은 수정이라 대표 항목만 진행했습니다. 대표 항목: "),
    ("Not selected; R6 supplied no item-specific reason", "이번 실험 대상으로 선택되지 않았습니다."),
    ("Eligible for experiment selection", "수정 대상으로 인정됐지만 이번 회차에서는 진행하지 않았습니다."),
    ("Insufficient remaining requests", "남은 요청 한도가 부족해 진행하지 못했습니다."),
)


def _plain(reason):
    """Reword the optimizer's own fixed English notices; model-written reasons are shown as written."""
    for prefix, text in _SYSTEM_REASONS:
        if reason.startswith(prefix):
            rest = reason[len(prefix):] if prefix.endswith(" ") else ""
            return text + rest
    return reason


def targets(checkpoint):
    """Every finding of every round: whether it was repaired, whether that repair is in the result, and why."""
    rows = []
    for rd in iter_rounds(checkpoint):
        selected = rd.get("selected")
        composed = rd.get("composition") or {}
        composed_selected = composed.get("pipeline_id") == selected and selected is not None
        chosen = rd.get("candidates", {}).get(selected)
        chosen_source = _sources(rd).get(selected, "기타") if chosen is not None else None
        for case in rd["cases"]:
            steps = {step["id"]: step for step in case.get("repair_steps", [])}
            candidate = (case.get("repair_origin") or {}).get("candidate_id")
            arm = rd.get("candidates", {}).get(candidate)
            in_selected = candidate is not None and candidate == selected
            # Composition names its sources by the round number inside the phase.
            in_composition = composed_selected and f"{rd.get('phase_round', rd['round'])}/{case['case_id']}" in composed.get("sources", [])
            for item in case.get("items", []):
                step = steps.get(item["id"])
                modified, modified_label = _modified(item, step)
                repaired = modified in ("verified", "covered")
                reflected = repaired and (in_selected or in_composition)
                pair = (chosen or {}).get("comparison", {}).get("pairs", {}).get(case["case_id"], {})
                solved_otherwise = (not reflected and chosen is not None and chosen_source != "항목별 수정"
                                    and item.get("validity", {}).get("status") == "confirmed"
                                    and (pair.get("delta", 0) > 0 or pair.get("readiness_after") == "ready"))
                if reflected:
                    reason = "검수를 통과했고 이 회차에 선택된 파이프라인에 들어갔습니다."
                elif solved_otherwise:
                    # The item repair did not go through, yet the selected whole-pipeline candidate fixed the case.
                    earlier = _plain((step or {}).get("reason") or item.get("reason") or "")
                    reflected, modified = True, "other_stage"
                    modified_label = _BY_STAGE.get(chosen_source, "다른 후보로") + " 해결"
                    reason = (f"항목별 수정 대신 이 회차에 선택된 '{chosen_source}' 후보가 이 사례를 해결했습니다."
                              + (f" 항목별 수정이 진행되지 않은 사유: {earlier}" if earlier else ""))
                elif repaired and arm is not None:
                    reason = "수정은 검수를 통과했지만 후보가 선택되지 않았습니다. " + _candidate_verdict(candidate, arm, rd)[1]
                else:
                    reason = _plain((step or {}).get("reason") or item.get("reason") or case.get("reason") or "")
                plan = item.get("repair_plan") or {}
                rows.append({
                    "round": rd["round"], **_located(rd), "case_id": case["case_id"], "id": item["id"], "claim": item.get("claim"),
                    "step": item.get("step"), "repair_step": repair_step_id(item) if plan else None, "need": item.get("need"),
                    "validity": item.get("validity", {}).get("status"),
                    "feasibility": item.get("feasibility", {}).get("status"),
                    "plan_review": item.get("plan_review", {}).get("status"), "action": plan.get("action"),
                    "modified": modified, "modified_label": modified_label, "reflected": reflected, "reason": reason})
    return rows


def _seconds(started, finished):
    try:
        return (datetime.fromisoformat(finished.replace("Z", "+00:00"))
                - datetime.fromisoformat(started.replace("Z", "+00:00"))).total_seconds()
    except (AttributeError, ValueError):
        return None


def cost(usage, requests_by_role):
    total = usage.get("total", {})
    if "all" in usage:  # v2: the run's own requests and the benchmark requests of its policy comparisons
        total = usage["all"]
        requests_by_role = {role: row["attempts"] for role, row in total.get("by_role", {}).items()}
    by_role = total.get("by_role", {})
    roles = [{"role": role, "requests": count, "input_tokens": by_role.get(role, {}).get("input_tokens"),
              "output_tokens": by_role.get(role, {}).get("output_tokens")}
             for role, count in sorted(requests_by_role.items(), key=lambda row: (-row[1], row[0]))]
    layer2 = {}
    for key, label in (("policy", "정책 제안"), ("meta", "정책 비교")):
        for row in usage.get(key, []) if key == "policy" else (usage.get(key) or {}).get("by_phase", []):
            layer2.setdefault(row["phase"], []).append(
                {"phase": label + (f" (Phase {row['phase']})" if row["phase"] else ""), **_usage(row["usage"])})
    rounds, phases = usage.get("rounds", []), [{"phase": "역할 모델 탐색", **_usage(usage.get("rsi_model_search"))},
                                               {"phase": "역할 모델 시험", **_usage(usage.get("role_validation"))},
                                               {"phase": "준비", **_usage(usage.get("setup"))}]
    for index, row in enumerate(rounds):
        located = f" (Phase {row['phase']})" if "phase" in row else ""
        phases.append({"phase": f"{row['round']}회차{located}", **_usage(row["usage"])})
        if index + 1 == len(rounds) or rounds[index + 1].get("phase") != row.get("phase"):
            phases += layer2.pop(row.get("phase"), [])  # a phase's policy proposal and comparison follow its rounds
    phases += [row for phase in sorted(layer2, key=lambda p: (p is None, p or 0)) for row in layer2[phase]]
    phases += [{"phase": "최종 검증", **_usage(usage.get("final"))}, {"phase": "구간 미기록", **_usage(usage.get("unattributed"))}]
    return {"requests": sum(requests_by_role.values()), "input_tokens": total.get("input_tokens"),
            "output_tokens": total.get("output_tokens"), "estimated_cost_usd": total.get("estimated_cost_usd"),
            "by_role": roles, "by_phase": [row for row in phases if row["requests"]]}


def _usage(block):
    block = block or {}
    return {"requests": block.get("attempts", 0), "input_tokens": block.get("input_tokens", 0),
            "output_tokens": block.get("output_tokens", 0)}


def build_report(record, *, usage=None, requests_by_role=None, versions=(), decisions=()):
    """The whole dashboard payload for one run. Sections are empty while the run has not reached them."""
    checkpoint, manifest, config = record["checkpoint"], record["manifest"], record["config"]
    report = {
        "run": {"id": record["id"], "project": record["project"], "version": record["version"],
                "status": record["status"], "phase": checkpoint.get("phase"), "metric": manifest.get("metric", "semantic"),
                "guide": manifest.get("guide", ""), "model": config.get("model"), "rounds_limit": config.get("rounds"),
                "request_limit": config.get("max_calls"), "prompt_form": config.get("prompt_form", "free"), "pipeline_form": manifest.get("pipeline_form", "free"), "patience": config.get("patience", DEFAULT_PATIENCE),
                "started_at": record.get("started_at"), "finished_at": record.get("finished_at"),
                "duration_seconds": _seconds(record.get("started_at"), record.get("finished_at"))},
        "release": {"blocked": bool(checkpoint.get("rubric_blocked") or checkpoint.get("release_blocked")),
                    "reasons": (checkpoint.get("final") or {}).get("release_reasons", []),
                    "attention": checkpoint.get("human_attention"),
                    "can_decide": record["status"] in ("pending", "held"),
                    "decisions": list(decisions)},
        "versions": list(versions),
        "comparison": [], "cases": [], "examples": [], "pipeline": None, "targets": targets(checkpoint),
        "flow": flow(record, checkpoint),
        "cost": cost(usage or {}, requests_by_role or {}),
    }
    spec, rounds = checkpoint.get("spec") or {}, list(iter_rounds(checkpoint))
    # Which criteria graded this run, whether they were carried over, and where the outputs still fail them.
    report["axes"] = {"rubric_version": spec.get("rubric_version"), "frozen_from": spec.get("frozen_from"),
                      "review": spec.get("axis_review"),
                      "rounds": [{**{k: rd.get(k) for k in ("round", "rubric_version", "focus_axis", "axis_scores", "axis_regressions")},
                                  **_located(rd)} for rd in rounds if "axis_scores" in rd]}
    if "v2" in checkpoint:
        report["v2"] = layer2(checkpoint["v2"])
    if checkpoint.get("contrast"):
        # What separated accepted from rejected design outputs, and the direction each pattern gives a revision.
        report["contrast"] = {**checkpoint["contrast"], "directions": directions(spec)}
    if "initial_dev" in checkpoint and "runs" in checkpoint:
        before, after = checkpoint["initial_dev"], checkpoint["runs"]
        report["comparison"] += comparison_rows("dev", arm_metrics(before), arm_metrics(after))
        report["cases"] += case_rows("dev", manifest["dev"], before, after)
    final = checkpoint.get("final") or {}
    if "exposure" in final:
        report["release"]["final_exposure"] = final["exposure"]
    if "regression_checks" in checkpoint:
        report["regression_checks"] = {
            **checkpoint["regression_checks"],
            "final_failures": (final.get("comparison") or {}).get("regression_check_failures", {}),
        }
    if "baseline" in final and "working" in final:
        report["comparison"] += comparison_rows("final", arm_metrics(final["baseline"]), arm_metrics(final["working"]))
        report["cases"] += case_rows("final", manifest["final"], final["baseline"], final["working"])
    improved = [row for row in report["cases"] if row["change"] == "improved"]
    # Held-out cases first: they were never used to choose the pipeline.
    report["examples"] = sorted(improved, key=lambda row: row["split"] != "final")[:EXAMPLE_LIMIT]
    if "initial" in checkpoint and "pipeline" in checkpoint:
        report["pipeline"] = {"changed": checkpoint["initial"] != checkpoint["pipeline"],
                              "initial": checkpoint["initial"], "final": checkpoint["pipeline"],
                              "steps": pipeline_diff(checkpoint["initial"], checkpoint["pipeline"])}
    return report
