"""Summarize recorded diagnosis, local repair, and development-set comparisons."""

from .workflow import digest


def _effect(comparison, case_id, baseline, rubric_version):
    pairs = comparison["pairs"]
    origin = pairs.get(case_id, {})
    scored = [pair for pair in pairs.values() if "delta" in pair]
    return {
        "baseline": baseline,
        "rubric_version": rubric_version,
        "originating_case": {key: origin[key] for key in (
            "delta", "readiness_before", "readiness_after", "readiness_regressed",
            "new_violations", "error", "rubric_gaps", "evidence_gaps",
        ) if key in origin},
        "development": {
            "cases": len(pairs),
            "scored": len(scored),
            "mean_gain": comparison["mean_gain"],
            "regressions": sum(pair["delta"] < 0 or bool(pair["new_violations"])
                               or pair.get("readiness_regressed", False) for pair in scored),
        },
        "eligible": comparison["eligible"],
    }


def _item(row, verified_ids):
    validity = row.get("validity", {})
    feasibility = row.get("feasibility", {})
    audit = row.get("audit", {})
    return {
        "id": row["id"],
        "claim": row.get("claim"),
        "fact_id": row.get("required_fact", {}).get("id"),
        "validity": validity.get("status"),
        "validity_reason": validity.get("reason"),
        "feasibility": feasibility.get("status"),
        "feasibility_reason": feasibility.get("reason"),
        "atomic_claims": validity.get("atomic_claims", []),
        "repair_attempted": bool(row.get("repair_attempted")),
        "local_audit": audit.get("status"),
        "local_audit_reason": audit.get("reason"),
        "locally_reflected": (row["id"] in verified_ids if verified_ids is not None else
                              row.get("status") == "applied" and audit.get("status") == "reflected"),
    }


def round_research_metrics(round_row, *, fact_labels=None):
    """Use optional independent labels on baseline facts, indexed by case and fact ID.

    Labels are `missing` or `present`. Leave unlabeled facts out of accuracy counts.
    """
    cases = {}
    for case in round_row["cases"]:
        case_id = case["case_id"]
        items = [_item(row, case.get("verified_ids")) for row in case.get("items", [])]
        row = {
            "counts": {
                "detected": len(items),
                "confirmed": sum(item["validity"] == "confirmed" for item in items),
                "rejected": sum(item["validity"] == "rejected" for item in items),
                "unconfirmed": sum(item["validity"] in {None, "unknown"} for item in items),
                "confirmed_and_possible": sum(item["validity"] == "confirmed"
                                              and item["feasibility"] == "possible" for item in items),
                "repair_attempted": sum(item["repair_attempted"] for item in items),
                "locally_reflected": sum(item["locally_reflected"] for item in items),
            },
            "items": items,
            "diagnostic_gaps": case.get("diagnostic_gaps", []),
            "probe_mode": case.get("probe_mode"),
            "repair_outcome": case.get("repair_outcome"),
            "local_side_effects": case.get("side_effects", []),
        }
        if "fact_coverage" in case:
            row["fact_coverage"] = case["fact_coverage"]
        post = case.get("post_repair_fact_coverage")
        if post is not None:
            row["post_repair_fact_coverage"] = post
        labels = (fact_labels or {}).get(case_id)
        if labels:
            detected = {item["fact_id"] for item in items if item["fact_id"] is not None}
            missing = {key for key, status in labels.items() if status == "missing"}
            present = {key for key, status in labels.items() if status == "present"}
            if missing or present:
                row["labeled_omissions"] = {
                    "labeled_missing": len(missing),
                    "labeled_present": len(present),
                    "detected_missing": sorted(missing & detected),
                    "missed": sorted(missing - detected),
                    "false_positives": sorted(present & detected),
                    "confirmed_missing": sorted(missing & {item["fact_id"] for item in items
                                                          if item["validity"] == "confirmed"}),
                    "reflected_missing": sorted(missing & {item["fact_id"] for item in items
                                                          if item["locally_reflected"]}),
                }
                if post is not None:
                    restored = {t["fact_id"] for t in post.get("transitions", []) if t["status"] == "restored"}
                    row["labeled_omissions"]["restored_in_output"] = sorted(missing & restored)
        candidate_id = case.get("repair_origin", {}).get("candidate_id")
        if candidate_id is None and case.get("candidate") is not None:
            candidate_id = digest(case["candidate"])
        arm = round_row.get("candidates", {}).get(candidate_id)
        if arm is not None:
            row["development_effect"] = {
                "candidate_id": candidate_id,
                **_effect(arm["comparison"], case_id, round_row.get("baseline"),
                          round_row.get("rubric_version", 1)),
            }
            provisional = round_row.get("provisional_comparisons", {}).get(candidate_id)
            if provisional is not None:
                row["exploration_effect"] = _effect(
                    provisional, case_id, round_row.get("exploration_baseline"),
                    (round_row.get("rubric_audit") or {}).get("version_before"),
                )
        cases[case_id] = row
    return cases
