"""Optional RSI adaptations of joint workflow search and globally validated role selection."""
from collections import Counter
import hashlib
import json

from .joint_search import validate_joint_search
from .model import BudgetExceeded
from .role_search import validate_role_search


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
    for split in ("design", "dev", "final", "frozen_controls"):
        for case in project.get(split, []):
            yield ("input", _key(case["input"]))
            yield ("source_id", _key(case.get("source_id", case["id"])))


def _validation(raw, target):
    from .workflow import validate_manifest
    if raw is True:
        raw = {}
    if not isinstance(raw, dict) or raw.keys() - {"validation_project", "max_trials_per_role", "calls_per_trial"}:
        raise ValueError("Invalid optimization_layers.optimas settings")
    project = raw.get("validation_project", _calibration_project())
    if (not isinstance(project, dict) or project.get("metric") != "exact" or
            {"optimization_layers", "rsi_model_search", "joint_search"} & project.keys()):
        raise ValueError("Use an independent exact validation_project without nested search")
    validate_manifest(project)
    if set(_identities(project)).intersection(_identities(target)):
        raise ValueError("Optimas validation examples overlap the target project")
    n, limit = raw.get("max_trials_per_role", 2), raw.get("calls_per_trial", 32)
    if type(n) is not int or n < 1 or type(limit) is not int or limit < 2:
        raise ValueError("Optimas needs positive max_trials_per_role and calls_per_trial >= 2")
    return {"validation_project": project, "max_trials_per_role": n, "calls_per_trial": limit}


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
        optimas = _validation(optimas, result)
        result["optimization_layers"] = {**layers, "optimas": optimas}
    return result


def layer_enabled(manifest, name):
    return name in manifest.get("optimization_layers", {}) and manifest["optimization_layers"][name] is not False


def layer_budget(manifest):
    if not layer_enabled(manifest, "optimas"):
        return 0
    cfg = manifest["optimization_layers"]["optimas"]
    search = validate_role_search(manifest["rsi_model_search"])
    profiles = len(search["models"]) * len(search["reasoning_efforts"])
    return (1 + len(search["roles"]) * min(profiles, cfg["max_trials_per_role"])) * cfg["calls_per_trial"]


class _ValidationClient:
    def __init__(self, client, profiles, limit):
        self.client = client
        self.default_parameters = client.default_parameters
        self.role_parameters = {**client.role_parameters, **profiles}
        self.limit = limit
        self.called = Counter()
        self.failed = []

    @property
    def remaining(self):
        return min(self.client.remaining, self.limit - self.called.total())

    async def dispatch(self, role, payload, profile):
        if self.remaining < 1:
            self.failed.append("validation request budget exhausted")
            raise BudgetExceeded(self.failed[-1])
        self.called[role] += 1
        try:
            return await self.client.validation_call(role, payload, profile)
        except (ValueError, RuntimeError, OSError) as error:
            self.failed.append(str(error))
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
    client = _ValidationClient(model, profiles, cap)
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
                "reasons": [*final.get("release_reasons", []), *client.failed, *errors]}
    except (KeyError, ValueError, RuntimeError, OSError) as error:
        return {"scores": {}, "valid": False, "release_blocked": True,
                "called": dict(client.called), "reasons": [str(error), *client.failed]}


async def validate_role_changes(manifest, report, incumbent, model, save_state, state):
    from .role_reward import align_roles
    cfg = manifest["optimization_layers"]["optimas"]
    trials = dict(state or {})

    async def evaluate(profiles):
        key = _key(profiles)
        if key not in trials:
            if model.remaining < cfg["calls_per_trial"] + 2:
                raise BudgetExceeded("Insufficient remaining budget for Optimas validation and target setup")
            trial = await _global_trial(cfg["validation_project"], profiles, model, cfg["calls_per_trial"])
            trials[key] = {"profiles": dict(profiles), "result": trial}
            save_state(dict(trials))
        return trials[key]["result"]

    aligned = await align_roles(report, incumbent, evaluate, cfg["max_trials_per_role"])
    return {**aligned, "global_validation": {"project": cfg["validation_project"]["project"],
            "metric": "exact", "runs": list(trials.values())}}
