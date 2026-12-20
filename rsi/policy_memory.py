"""Verified module changes of other runs, for `run-v2 --policy-memory-from RUN_ID`.

A source is a finished v2 run of another task in the same database. It is read and replayed here and never written.
Its changes are evidence about one module: an edit that improved quality in a matched comparison can be offered again,
and a matched regression or a rollback is only a warning. What the proposer sees of this is decided in rsi.v2.
"""
import math
from collections import deque
from copy import deepcopy

from .role_search import role_case_identities, role_case_objects
from .v2 import (PASSING, decisions, fingerprint, incident_pattern, legacy_provenance, overlaps, provenance, replay_v2, sent,
                 shown)
from .workflow import QUALITY_SIGNALS, digest

MAX_SOURCES = 5
STAGES = ("edit", "static", "contract", "replay", "benchmark")
# Digests of the last few memories load_policy_memory built in this process. Any other value is read from the store again.
_loaded = deque(maxlen=4)


def _tasks(record):
    """The task fingerprints of a source, or an error when the run cannot show what its changes depend on."""
    if record["status"] not in ("pending", "approved"):
        raise ValueError(f"its status is {record['status']}, not pending or approved")
    state, final = record["checkpoint"].get("v2"), record["checkpoint"].get("final", {})
    if state is None:
        raise ValueError("it is not a v2 run")
    if state.get("stage") != "final" or final.get("status") != "complete" or "working" not in final:
        raise ValueError("its final evaluation is not complete")
    if "provenance" not in state:
        raise ValueError("it predates v2.4 and does not record which tasks it used")
    known = state["provenance"]
    own = provenance(record["manifest"], [])
    if "case_ids" not in known["target"]:
        own = legacy_provenance(own)
    if (digest(record["manifest"]) != record["manifest_hash"] or digest(record["config"]) != record["config_hash"]
            or known["target"] != own["target"] or known["target"]["project"] != digest(record["project"])
            or known.get("role_validation") != own.get("role_validation")
            or record["config"].get("v2", {}).get("provenance", digest(known)) != digest(known)):
        raise ValueError("its task record does not match its manifest or configuration")
    return known


def _matched(row, module, benchmarks):
    """Whether both versions really decided differently on the same input of a recorded independent task."""
    counts = row.get("decisions", {})
    return (digest(row["project"]) in benchmarks and counts.get("module") == module and "interrupted" not in counts
            and 0 < counts["changed"] <= counts["matched"] <= min(counts["current"], counts["proposed"]))


def _attributed(row, module):
    """Whether nothing but the changed decisions can explain the result. Planning comparisons recorded before the
    count existed made the findings and plans of each arm apart, so a matched order there says nothing about the rest."""
    return row["decisions"].get("unattributed", 1 if module == "planning" else 0) == 0


def _improved(row):
    current, proposed, gain = row["current"], row["proposed"], row["mean_gain"]
    # Comparison averages the paired deltas, so rounding can differ from subtracting two means.
    return (bool(set(QUALITY_SIGNALS) & set(row["improvements"])) and current["pipeline"] != proposed["pipeline"]
            and 0 <= gain <= 1 and ("score" in row["improvements"]) == (gain > 0)
            and math.isclose(proposed["mean_score"] - current["mean_score"], gain, abs_tol=1e-12))


def _quality_gains(change, benchmarks):
    """Recover the distinct tasks that support promotion, only for a consistent set of results."""
    if change["status"] != "adopted" or change["outcome"] != "quality_improved":
        return []
    if (change["verification"] != [{"stage": stage, "status": "passed"} for stage in STAGES]
            or any("input_sha256" not in row for row in change["replay"])):
        return []
    improved = set()
    for row in change.get("benchmark", []):
        project = digest(row["project"])
        if project not in benchmarks or row["status"] not in PASSING:
            return []
        if row["status"] == "improved":
            if (not _matched(row, change["module"], benchmarks) or not _attributed(row, change["module"])
                    or not _improved(row)):
                return []
            improved.add(benchmarks[project])
    return sorted(improved)


async def _edits(record, known):
    """Every stored edit of a source with what it may be used for."""
    state = record["checkpoint"]["v2"]
    # The same inputs under another name are still one benchmark.
    benchmarks = {task["project"]: digest(task["inputs"]) for task in known["meta"]}
    rolled_back = {(row["module"], row["from_version"]) for row in state["changes"] if row["status"] == "rolled_back"}
    log = {row["phase"]: row.get("round_log", []) for row in state["phases"]}
    versions = {row["phase"]: row.get("policy_versions", {}) for row in state["phases"]}
    # The adopted copy is either still installed in this run or the basis of a later replacement.
    sources = {(row["module"], row["from_version"]): row["before_source"] for row in state["changes"]
               if row["status"] == "adopted"}
    sources.update({(name, policy["version"]): policy["source"] for name, policy in state["policies"].items()})
    edits = []
    for change, replayed in zip(state["changes"], await replay_v2(record["checkpoint"]), strict=True):
        if replayed["result"] == "mismatch":
            raise ValueError(f"the change of phase {change['phase']} does not match its own record")
        if "after_source" not in change:
            continue
        module = change.get("module", "selection")
        edit = {"run_id": record["id"], "phase": change["phase"], "module": module, "outcome": change["outcome"],
                "use": "excluded"}
        edits.append(edit)
        if replayed["result"] != "changed":
            edit["reason"] = f"replay_{replayed['result']}"
            continue
        rows = change.get("benchmark", [])
        repeats = [row for repeat in change.get("cost_runs", []) for row in repeat]
        regressed = {benchmarks[digest(row["project"])] for row in [*rows, *repeats]
                     if row["status"] == "regressed" and _matched(row, module, benchmarks)}
        version = change.get("to_version")
        undone = (module, version) in rolled_back
        applied = (type(version) is int and version > change["from_version"]
                   and versions.get(change["phase"] + 1, {}).get(module) == version
                   and sources.get((module, version)) == change["after_source"])
        improved = _quality_gains(change, benchmarks) if applied and not undone else []
        if not (improved or regressed or undone):
            edit["reason"] = "no_verified_quality_effect"
            continue
        changed = {row["incident"] for row in change["replay"] if row["cited"] and row["changed"]}
        edit.update(use="reusable" if improved else "warning",
                    before_sha256=change["before_sha256"], after_sha256=change["after_sha256"],
                    after_source=change["after_source"], rolled_back=undone,
                    improved=improved, regressed=sorted(regressed),
                    patterns=[incident_pattern(module, row) for row in decisions(change["phase"], log[change["phase"]])[module]
                              if row["id"] in changed])
    return edits


def _direct(known):
    """The tasks of one run itself, with the project that chose its roles."""
    return [known["target"], *known["meta"], *([known["role_validation"]] if "role_validation" in known else [])]


def _calibration(project):
    """Digests of what the role calibration of a task sends and no case of it holds as input, source_id or ID."""
    raw, cases = project.get("rsi_model_search"), fingerprint({**project, "rsi_model_search": None}, True)
    return ({digest(value) for _, value in role_case_identities(raw)} | {digest(value) for value in role_case_objects(raw)}
            ) - {key for field in ("inputs", "source_ids", "case_ids") for key in cases[field]}


def _conflict(one, other, calibration=frozenset()):
    """Two runs may choose their roles on the same project, and calibrate them on the same values (`calibration`, sent
    by both and held by no case of either). Any other shared data would make them dependent.

    A fingerprint recorded before case IDs were kept cannot show whether a source_id names one of its cases, so any
    source_id facing it counts as shared.
    """
    one, other = ({**task, **{key: [value for value in task[key] if value not in calibration]
                              for key in ("inputs", "source_ids")}} for task in (one, other))
    unknown = ("case_ids" not in one and other["source_ids"]) or ("case_ids" not in other and one["source_ids"])
    return (overlaps(one, other) or bool(unknown)) and not (one.get("roles_only") and other.get("roles_only"))


async def load_policy_memory(store, run_ids, manifest, tasks):
    """Read the named runs, or raise ValueError when one of them cannot be trusted for this task and its benchmarks."""
    if not 1 <= len(run_ids) <= MAX_SOURCES or len(set(run_ids)) != len(run_ids):
        raise ValueError(f"policy memory takes 1 to {MAX_SOURCES} distinct runs")
    own, mine = provenance(manifest, tasks), sent(manifest, *tasks)
    target, inputs = _direct(own)[0], {key for task in _direct(own)[1:] for key in task["inputs"]}
    # The pipeline the run will start from shows its examples too. Kept out of `for_tasks`, which run_v2 recomputes
    # without a store; a source that later reads this run finds them in its approved pipeline.
    showing = (set(mine) | {key for task in _direct(own) for key in task.get("sent", [])}
               | shown(store.approved(manifest["project"]), manifest))
    memory = {"for_tasks": digest([own, mine]), "sources": [], "tasks": [], "edits": []}
    for run_id in sorted(run_ids):  # The order in which they were named carries no evidence.
        record = store.get(run_id)
        try:
            known = _tasks(record)
            # A payload sent whole and an example input are in no fingerprint. Their digests go on with the source's
            # target to later runs. Examples that two runs both show are no case of either, so they may coincide.
            # R7 replies of a run show more: those of its graphs are in its state ("shown"); a run recorded before
            # they were kept still shows its first and last pipelines.
            cp = record["checkpoint"]
            theirs = sorted(set(sent(record["manifest"])).union(
                *(shown(pipeline, record["manifest"]) for pipeline in (record["approved_pipeline"], cp.get("initial"),
                                                                        cp["pipeline"])), cp["v2"].get("shown", [])))
            used = [{**known["target"], **({"sent": theirs} if theirs else {})}, *_direct(known)[1:], *known["inherited"]]
            # Only the two targets are read from manifests, so only there can a value be told to be calibration alone.
            mutual = _calibration(record["manifest"]) & _calibration(manifest)
            if (any(_conflict(task, other, mutual if task is used[0] and other is target else ()) for task in used
                    for other in _direct(own))
                    or showing & ({key for task in used[1:] for key in task["inputs"]} | set(used[0]["inputs"]) - mutual)
                    or (inputs | set(target["inputs"]) - mutual) & {key for task in used for key in task.get("sent", [])}):
                raise ValueError("it shares a project, an input or a source_id with this task, its benchmark tasks "
                                 "or its role validation")
            memory["edits"].extend(await _edits(record, known))
        except (KeyError, TypeError, AttributeError, StopIteration) as error:
            raise ValueError(f"Run {run_id} cannot be a policy memory source: unreadable record ({type(error).__name__})") from None
        except ValueError as error:
            raise ValueError(f"Run {run_id} cannot be a policy memory source: {error}") from None
        memory["sources"].append({"run_id": run_id, "sha256": digest({key: record[key] for key in ("manifest", "config", "checkpoint")})})
        memory["tasks"].extend(task for task in used if task not in memory["tasks"])
    _loaded.append(digest(memory))
    return memory


async def check_policy_memory(store, memory, manifest, tasks):
    """The memory to use for these tasks as the store holds its sources now, or ValueError.

    A memory this process loaded unchanged needs only its sources to be as they were. Any other is loaded again,
    with its replays, and must come out the same: the edits a caller passes are not trusted.
    """
    memory = deepcopy(memory)  # The caller's object may change while this waits.
    if digest(memory) not in _loaded:
        fresh = await load_policy_memory(store, [row["run_id"] for row in memory["sources"]], manifest, tasks)
        if fresh != memory:
            raise ValueError("The policy memory does not match its sources")
        return fresh
    check_sources(store, memory)
    return memory


def check_sources(store, memory):
    """Raise ValueError if a source was decided against or altered since the memory was read. No replay."""
    for row in memory["sources"]:
        record = store.get(row["run_id"])
        if (record["status"] not in ("pending", "approved") or digest(record["manifest"]) != record["manifest_hash"]
                or digest(record["config"]) != record["config_hash"]
                or digest({key: record[key] for key in ("manifest", "config", "checkpoint")}) != row["sha256"]):
            raise ValueError(f"Run {row['run_id']} cannot be a policy memory source: it changed since it was read")
