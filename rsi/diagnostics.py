"""Plan frozen-output experiments and submit their evidence to the judgment layer."""
import hashlib
import json

from . import choice_context
from .judgment import judge_evidence
from .replanning import repair_step_id


def _has_text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_diagnostic(manifest):
    criteria = manifest.get("diagnostic_criteria", {})
    if not isinstance(criteria, dict) or any(
        not _has_text(key) or not _has_text(excerpt) or excerpt not in manifest.get("guide", "")
        for key, excerpt in criteria.items()
    ):
        raise ValueError("diagnostic_criteria must map criterion IDs to verbatim guide excerpts")
    if "frozen_diagnostic" not in manifest:
        return
    config = manifest["frozen_diagnostic"]
    if not isinstance(config, dict) or config.get("kind") not in ("choice_context", "evidence_review"):
        raise ValueError("Unsupported frozen_diagnostic kind")
    for key in ("id", "description", "repair_step", "repair_hint"):
        if not _has_text(config.get(key)):
            raise ValueError(f"frozen_diagnostic requires nonempty {key}")
    deps = config.get("depends_on")
    if (not isinstance(deps, list) or not deps or any(not isinstance(k, str) or k not in criteria for k in deps)
            or len(set(deps)) != len(deps)):
        raise ValueError("frozen_diagnostic.depends_on must list unique declared diagnostic criteria")
    pipeline = manifest.get("pipeline")
    if pipeline is not None:
        steps = pipeline.get("steps") if isinstance(pipeline, dict) else None
        if not isinstance(steps, list) or not any(
                isinstance(step, dict) and step.get("id") == config["repair_step"] for step in steps):
            raise ValueError("Frozen diagnostic repair_step must identify an existing pipeline step")

    if "judgment" in config:
        judgment = config["judgment"]
        if not isinstance(judgment, dict) or set(judgment) != {"criterion"} or not _has_text(judgment["criterion"]):
            raise ValueError("judgment needs a criterion describing the defect to test")
    if config["kind"] == "choice_context":
        choice_context.validate(config)
    elif "evidence_paths" in config:
        paths = config["evidence_paths"]
        if (not isinstance(paths, list) or not paths or any(
                not isinstance(path, list) or not path or path[0] not in ("input", "output")
                or any(not (_has_text(k) or type(k) is int and k >= 0) for k in path[1:])
                for path in paths)):
            raise ValueError("evidence_paths must address JSON values under input or output")


def diagnostic_rules(spec):
    sheet = spec.get("scoring_sheet", [])
    fallback = (len(sheet) == 1 and sheet[0]["id"] == "REFERENCE"
                and not spec.get("requirements") and not spec.get("preferences"))
    if (not sheet or fallback) and spec.get("diagnostic_criteria"):
        return [{"id": key, "kind": "requirement", "scoring_rule": excerpt}
                for key, excerpt in spec["diagnostic_criteria"].items()]
    return [row for row in sheet
            if row.get("kind") in ("requirement", "rubric") and
            (_has_text(row.get("scoring_rule")) or row.get("clarifications"))]


def diagnostic_for(spec, item, criterion_id=None):
    """Resolve an explicit R6 selection against the frozen, project-owned rubric."""
    config = spec.get("frozen_diagnostic")
    step = repair_step_id(item)
    if config is not None and config["repair_step"] in (item.get("step"), step):
        return config if criterion_id is None or criterion_id in config.get("depends_on", []) else None
    guide = spec.get("guide")
    if (spec.get("metric") != "semantic" or not _has_text(guide) or not _has_text(step) or step == "input"
            or item.get("validity", {}).get("status") != "confirmed"):
        return None
    sheet = spec.get("scoring_sheet", [])
    rules = diagnostic_rules(spec)
    if criterion_id is not None:
        rule = next((r for r in rules if r["id"] == criterion_id), None)
        if rule is None:
            return None
    elif sheet or rules:
        if len(rules) != 1:
            return None
        rule = rules[0]
    else:
        rule = None
    criterion = ("The claim is that the frozen output violates the following applicable requirement. "
                 "Use supported for a violation, not_supported for demonstrated compliance, "
                 "and inconclusive if applicability or compliance cannot be determined. ")
    if rule:
        terms = {k: rule[k] for k in ("question", "scoring_rule", "scope", "exceptions", "clarifications") if k in rule}
        if (rule["id"] == "REFERENCE" and any(rule is row for row in sheet)
                and not spec.get("requirements") and not spec.get("preferences")):
            # The built-in fallback explicitly delegates the required outcome to the guide.
            terms["guide"] = guide
        criterion += json.dumps(terms, ensure_ascii=False)
    else:
        criterion += guide
    return {"id": "evidence_review/" + (rule["id"] if rule else "guide"), "kind": "evidence_review",
            "depends_on": [rule["id"]] if rule else [], "repair_step": step,
            "description": criterion, "judgment": {"criterion": criterion},
            "repair_hint": "Test a narrowly scoped change that satisfies the selected requirement and preserves other behavior."}


def diagnostic_min_calls(config):
    """Cost of the first complete observation; verification may request one additional call."""
    if config["kind"] == "choice_context":
        return 4 + int("judgment" in config)
    return 1


def check_intervention(config, before, after):
    if config["kind"] == "choice_context":
        return choice_context.check_intervention(config, before, after)
    return {"passed": True, "reason": "No structural intervention constraint was declared."}


def _evidence(config, output, case_input):
    source = {"input": case_input, "output": output}
    if "evidence_paths" not in config:
        return source
    entries = {}
    for path in config["evidence_paths"]:
        value = source
        for key in path:
            if isinstance(value, dict) and isinstance(key, str) and key in value or isinstance(value, list) and type(key) is int and 0 <= key < len(value):
                value = value[key]
            else:
                raise ValueError(f"Missing frozen evidence at {path!r}")
        pointer = "/" + "/".join(str(key).replace("~", "~0").replace("/", "~1") for key in path)
        entries[pointer] = value
    return {"observations": entries}


def rejection_evidence(run, step):
    if not run or not run.get("execution_error"):
        return {}
    evidence = {"execution_error": run["execution_error"]}
    for row in run.get("trace", []):
        if row["id"] == step and "output" in row and not row.get("skipped"):
            evidence["observed_step"] = {"id": step, "output": row["output"]}
            break
    return evidence


async def run_frozen_diagnostic(call, config, output, *, case_input=None, run=None):
    """Safeguards constrain judgments. The same criterion applies before and after a repair."""
    if config["kind"] == "choice_context":
        report = await choice_context.collect(call, config, output)
        if report["status"] == "inconclusive" or "judgment" not in config:
            return report
        observation = report["status"]
        evidence = {k: report[k] for k in ("views", "choices", "trials")}
        report["observation_status"] = observation
    elif config["kind"] == "evidence_review":
        observation = None
        report = {"id": config["id"], "kind": config["kind"], "depends_on": config["depends_on"],
                  "frozen_output_sha256": hashlib.sha256(json.dumps(
                      output, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()).hexdigest()}
        try:
            evidence = _evidence(config, output, case_input)
        except ValueError as error:
            return {**report, "status": "inconclusive", "reason": str(error), "incomplete": True}
        if run and run.get("execution_error") and "evidence_paths" not in config:
            # A failed output gate can still provide direct evidence about an earlier draft.
            evidence.update(rejection_evidence(run, config["repair_step"]))
            report["frozen_evidence_sha256"] = hashlib.sha256(json.dumps(
                evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    else:
        raise ValueError("Unsupported frozen diagnostic kind")
    criterion = config.get("judgment", {}).get("criterion", config["description"])
    report["criterion"] = criterion
    if observation:
        criterion += "\n" + choice_context.JUDGE_CITATIONS
    finding = await judge_evidence(call, criterion=criterion, evidence=evidence)
    report.update(finding)
    if observation and finding["status"] == observation and not choice_context.source_grounded(config, report, finding):
        report.update(status="inconclusive", reason="The independent judgment lacks corroborated passage evidence in the required views.")
    elif observation and finding["status"] not in ("inconclusive", observation):
        report.update(status="inconclusive", reason="The independent judgment conflicts with the observed trials.")
    return report
