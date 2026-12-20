"""Optional RSI adaptations of joint workflow search and globally validated role selection."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from .fewshot import check_held_out_examples, held_elsewhere
from .joint_search import validate_joint_search
from .model import BudgetExceeded
from .role_search import minimum_trials, role_case_identities, role_case_objects, search_roles, validate_role_search


def _calibration_project():
    guide = ("Return the code of the last accepted entry in input order. Only entries whose "
             "state is exactly 'accepted' qualify. If none qualify return JSON null. "
             "Use a deterministic pipeline; the legacy field is unreliable.")
    rows = [
        ([("accepted", "A"), ("rejected", "B")], "A0", "A"),
        ([("rejected", "X"), ("accepted", "D"), ("accepted", "E")], "D", "E"),
        ([("accepted", "K"), ("rejected", "L")], "L", "K"),
        ([], None, None),
        ([("accepted", ""), ("rejected", "visible")], "visible", ""),
        ([("accepted", "M"), ("accepted", "N")], "M", "N"),
        ([("Accepted", "P")], "P", None),
        ([("pending", "Q"), ("accepted", "Q")], "Q", "Q"),
    ]
    cases = [{"id": f"validation-{i}", "input": {"entries": [{"state": s, "code": c} for s, c in entries],
               "legacy": legacy}, "expected": expected} for i, (entries, legacy, expected) in enumerate(rows)]
    return {"project": "role-validation-entry-history", "guide": guide, "metric": "exact",
            "research_features": "baseline", "case_slots_per_round": 1,
            "pipeline": {"steps": [{"id": "result", "op": "select", "sources": ["input"], "arg": "legacy"}]},
            "design": cases[:2], "dev": cases[2:4], "final": cases[4:]}


def _key(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _identities(project):
    """Inputs and origins of a project's cases, with what its role calibration cases send."""
    for split in ("design", "dev", "final", "frozen_controls", "design_validation"):
        for case in project.get(split, []):
            yield ("input", _key(case["input"]))
            yield ("source_id", _key(case["source_id"])) if "source_id" in case else ("case_id", _key(case["id"]))
    for key, value in role_case_identities(project.get("rsi_model_search")):
        yield (key, _key(value))
    for value in role_case_objects(project.get("rsi_model_search")):
        yield ("sent", _key(value))


def _shares_data(one, other):
    """The same input, or an explicit source_id that names the other's source or case. Two case IDs alone are
    local names in unrelated projects, such as dev-0 in both."""
    mine, theirs = set(_identities(one)), set(_identities(other))

    def named(ids, kinds):
        return {key for kind, key in ids if kind in kinds}
    return bool(named(mine, ("input",)) & named(theirs, ("input",))
                or named(mine, ("sent",)) & named(theirs, ("input",))
                or named(theirs, ("sent",)) & named(mine, ("input",))
                or named(mine, ("source_id",)) & named(theirs, ("source_id", "case_id"))
                or named(theirs, ("source_id",)) & named(mine, ("case_id",)))


def _validation(raw):
    if raw is True:
        raw = {}
    if not isinstance(raw, dict) or raw.keys() - {"validation_project", "max_trials_per_role", "calls_per_trial"}:
        raise ValueError("Invalid optimization_layers.optimas settings")
    project = raw.get("validation_project", _calibration_project())
    if (not isinstance(project, dict) or project.get("metric") != "exact" or
            {"optimization_layers", "rsi_model_search", "joint_search"} & project.keys()):
        raise ValueError("Use an independent exact validation_project without nested search")
    n, limit = raw.get("max_trials_per_role", 2), raw.get("calls_per_trial", 32)
    if type(n) is not int or n < 1 or type(limit) is not int or limit < 2:
        raise ValueError("Optimas needs positive max_trials_per_role and calls_per_trial >= 2")
    return {"validation_project": project, "max_trials_per_role": n, "calls_per_trial": limit}


def check_validation_project(manifest):
    """The validation project's own cases, and that it shares no data with the target.

    rsi.workflow.validate_manifest asks this once the target's own cases passed, so a malformed target gets the
    message it gets without Optimas. It is not in resolve_layers: a stored run is rebuilt to be decided or reviewed
    under the checks it was started with.
    """
    from .workflow import validate_manifest
    if not layer_enabled(manifest, "optimas"):
        return
    project = manifest["optimization_layers"]["optimas"]["validation_project"]
    validate_manifest(project)
    if _shares_data(project, manifest):
        raise ValueError("Optimas validation examples overlap the target project")


def check_role_validation(manifest):
    """Refuse a validation project that could not run as a task of its own.

    Checked when a run starts and not in resolve_layers, so a run that is already stored can still be decided.
    """
    from .workflow import baseline_pipeline
    if not layer_enabled(manifest, "optimas"):
        return
    project = manifest["optimization_layers"]["optimas"]["validation_project"]
    if project["project"] == manifest["project"]:
        raise ValueError("The Optimas validation_project needs a project name other than the target's")
    if "spec_from" in project:
        raise ValueError("The Optimas validation_project must derive its own evaluation criteria, without spec_from")
    baseline_pipeline(project, None)
    # The other way round, baseline_pipeline checks the target's pipeline against this project.
    check_held_out_examples(project.get("pipeline"), manifest)


def resolve_layers(manifest):
    """Compile explicit switches without changing legacy manifests or caller-owned data."""
    if not isinstance(manifest, dict) or "optimization_layers" not in manifest:
        return manifest
    layers = manifest["optimization_layers"]
    if not isinstance(layers, dict) or layers.keys() - {"cognify", "optimas"}:
        raise ValueError("optimization_layers supports cognify and optimas")
    result = dict(manifest)
    if "cognify" in layers:
        cognify = layers["cognify"]
        if cognify is False:
            result.pop("joint_search", None)
        else:
            if cognify is True and "joint_search" in result:
                cognify = result["joint_search"]
            if cognify is True:
                raw_search = manifest.get("rsi_model_search")
                search = validate_role_search(raw_search)
                # TASK search has its own budget and historical default effort range.
                efforts = raw_search.get("reasoning_efforts", ["low", "medium"]) if isinstance(raw_search, dict) else ["low", "medium"]
                cognify = {"profiles": [{"model": model, "reasoning_effort": effort,
                                         "max_output_tokens": search["max_output_tokens"]}
                                        for model in search["models"] for effort in efforts],
                           "max_candidates": 4}
            validate_joint_search(cognify)
            if "joint_search" in result and result["joint_search"] != cognify:
                raise ValueError("Conflicting cognify and joint_search configurations")
            result["joint_search"] = cognify
    optimas = layers.get("optimas", False)
    if optimas is not False:
        if "rsi_model_search" not in result:
            raise ValueError("optimas requires rsi_model_search with role candidate models")
        optimas = _validation(optimas)
        result["optimization_layers"] = {**layers, "optimas": optimas}
    return result


def setup_requests(manifest, weighted):
    """Requests before the first round: R1 and R2, or R1 alone in a v2 run without design cases (rsi.workflow)."""
    return 1 if weighted and not manifest.get("design") else 2


def layer_enabled(manifest, name):
    return name in manifest.get("optimization_layers", {}) and manifest["optimization_layers"][name] is not False


def role_validation(manifest):
    """The project on which Optimas chooses the roles, in a list that is empty without Optimas."""
    manifest = resolve_layers(manifest)
    return [manifest["optimization_layers"]["optimas"]["validation_project"]] if layer_enabled(manifest, "optimas") else []


def layer_budget(manifest):
    if not layer_enabled(manifest, "optimas"):
        return 0
    cfg = manifest["optimization_layers"]["optimas"]
    search = validate_role_search(manifest["rsi_model_search"])
    profiles = len(search["models"]) * len(search["reasoning_efforts"])
    return (1 + len(search["roles"]) * min(profiles, cfg["max_trials_per_role"])) * cfg["calls_per_trial"]


class _ValidationClient:
    def __init__(self, client, project, profiles, limit):
        self.client = client
        # The validation project is a task of its own, so the constraints of the target do not apply to it.
        self.forms = project.get("prompt_form", "free"), project.get("pipeline_form", "free")
        self.default_parameters = client.default_parameters
        self.role_parameters = {**client.role_parameters, **profiles}
        self.limit = limit
        self.called = Counter()
        self.failed = []
        self.request_failed = False

    @property
    def remaining(self):
        return min(self.client.remaining, self.limit - self.called.total())

    async def dispatch(self, role, payload, profile):
        if self.remaining < 1:
            self.failed.append("validation request budget exhausted")
            raise BudgetExceeded(self.failed[-1])
        self.called[role] += 1
        try:
            return await self.client.validation_call(role, payload, profile, forms=self.forms)
        except (ValueError, RuntimeError, OSError) as error:
            self.failed.append(str(error))
            self.request_failed |= isinstance(error, (RuntimeError, OSError)) and not isinstance(error, BudgetExceeded)
            raise

    async def __call__(self, role, payload):
        return await self.dispatch(role, payload, self.role_parameters.get(role, self.default_parameters))

    async def task_with_parameters(self, payload, parameters):
        return await self.dispatch("TASK", payload, parameters)


class _ValidationCheckpoint:
    """The graph's store for a throwaway validation run: it keeps the checkpoint and no history."""

    def save(self, _run_id, checkpoint):
        self.checkpoint = checkpoint

    pending = save

    def final_exposure(self, _run_id, _cases):
        return None

    def recall(self, _run_id, _limit, project=None):
        return []

    def remember(self, *_args):
        pass


async def _global_trial(project, profiles, model, cap):
    from .workflow import build_graph
    client = _ValidationClient(model, project, profiles, cap)
    store = _ValidationCheckpoint()
    try:
        graph = build_graph(client, project, store, "role-validation", None, 1)
        await graph.ainvoke({"checkpoint": {}})
        checkpoint = store.checkpoint
        final = checkpoint["final"]
        working = final.get("working", {})
        scores = {}
        for case in project["final"]:
            row = working.get(case["id"], {})
            if "output" in row and not row.get("execution_error") and not row.get("error"):
                scores[case["id"]] = row["grade"]["score"]
        errors = [row.get("reason", "diagnosis error") for rd in checkpoint["rounds"] for row in rd["cases"]
                  if row.get("route") == "error"]
        return {"scores": scores, "valid": len(scores) == len(project["final"]) and not (client.failed or errors),
                "release_blocked": checkpoint["release_blocked"], "called": dict(client.called),
                "reasons": [*final.get("release_reasons", []), *client.failed, *errors],
                **({"request_failed": True} if client.request_failed else {})}
    except (KeyError, ValueError, RuntimeError, OSError) as error:
        return {"scores": {}, "valid": False, "release_blocked": True,
                "called": dict(client.called), "reasons": [str(error), *client.failed],
                **({"request_failed": True} if client.request_failed else {})}


async def validate_role_changes(manifest, report, incumbent, model, save_state, state, setup=2):
    from .role_reward import align_roles
    cfg = manifest["optimization_layers"]["optimas"]
    trials = dict(state or {})
    lost = []  # Trials a failed request voided: reported, but run again on resume rather than read back.

    async def evaluate(profiles):
        key = _key(profiles)
        if key not in trials:
            if model.remaining < cfg["calls_per_trial"] + setup:
                raise BudgetExceeded("Insufficient remaining budget for Optimas validation and target setup")
            # Its R7 must not show the target's held-out inputs either.
            with held_elsewhere(manifest):
                trial = await _global_trial(cfg["validation_project"], profiles, model, cfg["calls_per_trial"])
            if trial.get("request_failed"):
                lost.append({"profiles": dict(profiles), "result": trial})
                return trial
            trials[key] = {"profiles": dict(profiles), "result": trial}
            save_state(dict(trials))
        return trials[key]["result"]

    aligned = await align_roles(report, incumbent, evaluate, cfg["max_trials_per_role"])
    return {**aligned, "global_validation": {"project": cfg["validation_project"]["project"],
            "metric": "exact", "runs": [*trials.values(), *lost]}}


def _code_version():
    """The probes, the request format, the selection rules and the validation graph all live in this package,
    so a change to any module makes earlier searches unusable."""
    here = Path(__file__).parent
    return _key({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(here.glob("*.py"))})


def search_fingerprint(model, manifest, config, incumbent):
    """Two runs with the same fingerprint would send the same search and validation requests and price them alike."""
    return _key({"config": {k: v for k, v in config.items() if k != "reuse"}, "incumbent": incumbent,
                 "client": model.role_search_identity(),
                 "optimas": manifest["optimization_layers"]["optimas"] if layer_enabled(manifest, "optimas") else None,
                 "code": _code_version()})


def reusable_search(report):
    """Only a search that ran to its end is reused: no role stopped for budget, no probe was a failed request or met
    a missing deployment, and every Optimas validation trial is valid. Read back too, for rows kept before this rule."""
    local = report.get("local_role_search", report)
    return (all(row.get("stop_reason") != "insufficient_tier_budget" for row in local["selection"].values())
            and not any(outcome["status"] in ("call_error", "deployment_unavailable", "skipped_unavailable")
                        for rows in local["trials"].values() for row in rows for outcome in row["outcomes"])
            and all(run["result"]["valid"] for run in report.get("global_validation", {}).get("runs", [])))


async def configure_run_roles(model, manifest, store, record, config, weighted=False):
    """Choose the RSI role profiles once per run. The phase stays rsi_model_search when no profile qualifies.

    `weighted` is set for a v2 run, whose setup may need one request fewer (setup_requests).
    """
    setup = setup_requests(manifest, weighted)
    cp = record["checkpoint"]
    if "effective_role_parameters" in cp:
        model.role_parameters.update(cp["effective_role_parameters"])
        return cp
    run_id = record["id"]
    incumbent = {role: model.role_parameters.get(role, model.default_parameters) for role in config["roles"]}
    fingerprint = search_fingerprint(model, manifest, config, incumbent)  # Before the search changes the profiles.
    progress = cp.get("role_search_observations", {})
    report = cp.get("rsi_model_search")
    if (report is None and not progress and config["reuse"] and (kept := store.role_search(fingerprint))
            and reusable_search(kept["report"])):
        # An earlier run finished this search with the same inputs, so its result is used without a request.
        report = {**kept["report"], "reused_from": {"run_id": kept["run_id"], "created_at": kept["created_at"]}}
        model.role_parameters.update(report["role_parameters"])
        cp = {**cp, "rsi_model_search": report, "phase": "specify",
              "effective_role_parameters": dict(model.role_parameters)}
        store.save(run_id, cp)
        return cp
    if report is None:
        reserved = layer_budget(manifest) + setup  # Keep Optimas validation and R1/R2 setup funded.
        minimum = minimum_trials(config, progress) + reserved
        if model.remaining < minimum:
            raise ValueError(f"Role calibration and graph setup require at least {minimum} remaining requests")
        cp = {**cp, "phase": "rsi_model_search"}
        store.save(run_id, cp)

        def save_progress(observations):
            store.save(run_id, {**cp, "role_search_observations": observations})

        report = await search_roles(config, incumbent, model.measure_role_profile, progress, save_progress,
                                    max_new_trials=model.remaining - reserved)
        cp = {k: v for k, v in cp.items() if k != "role_search_observations"}
        cp["rsi_model_search"] = report
        store.save(run_id, cp)
    if set(config["roles"]) == set(report["role_parameters"]) and layer_enabled(manifest, "optimas"):
        cp = {**cp, "phase": "role_validation"}
        store.save(run_id, cp)

        def save_validation(state):
            store.save(run_id, {**cp, "role_validation": state})

        report = await validate_role_changes(manifest, report, incumbent, model, save_validation,
                                             cp.get("role_validation", {}), setup)
        cp.pop("role_validation", None)
        cp["rsi_model_search"] = report
    missing = [role for role in config["roles"] if role not in report["role_parameters"]]
    if missing:
        reason = "No eligible measured RSI model profile for " + ", ".join(missing)
        cp.update(phase="rsi_model_search", release_blocked=True,
                  final={"status": "role_search_failed", "release_reasons": [reason]})
        # A run that ended here never started its v2 phases; the state run_v2 kept for resuming is not reported.
        store.fail_role_search(run_id, {k: v for k, v in cp.items() if k != "v2"})
        return cp
    model.role_parameters.update(report["role_parameters"])
    cp.update(phase="specify", effective_role_parameters=dict(model.role_parameters))
    store.save(run_id, cp)
    if reusable_search(report):
        store.keep_role_search(fingerprint, run_id, report)
    return cp
