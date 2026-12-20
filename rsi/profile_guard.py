"""Constrain generated pipelines to TASK deployments and settings supplied by the project, and keep held-out
inputs out of the worked examples R7 writes into them."""
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar

from .fewshot import HELD_ELSEWHERE, check_generated_examples, held_inputs
from .optimization_layers import role_validation

# Set by run_v2 for every graph it builds (watched_examples). A context variable, as HELD_ELSEWHERE.
EXAMPLES = ContextVar("examples", default=None)


@contextmanager
def watched_examples(refused, keep):
    """Within this block, every graph built refuses R7 examples whose input digest is among `refused`, and passes the
    digests of the other example inputs of each R7 reply to `keep` before the reply is used."""
    token = EXAMPLES.set((frozenset(refused), keep))
    try:
        yield
    finally:
        EXAMPLES.reset(token)


class _ByDigest:
    """`held` of check_generated_examples for inputs known only by digest (rsi.workflow.digest is the sha256 of the
    canonical form). Keeps the digest of every other input it is asked about."""

    def __init__(self, refused):
        self.refused, self.seen = refused, set()

    def get(self, key):
        found = hashlib.sha256(key.encode()).hexdigest()
        if found in self.refused:
            return True
        self.seen.add(found)
        return None


class _ProfileGuard:
    def __init__(self, call, profiles, held, examples):
        self._call = call
        self._held = held
        self._examples = examples
        self._allowed = frozenset(tuple(sorted(profile.items())) for profile in profiles)

    def __getattr__(self, name):
        return getattr(self._call, name)

    async def __call__(self, role, payload):
        reply = await self._call(role, payload)
        if role == "R7":
            check_generated_examples(reply, self._held)
            if self._examples:
                refused, keep = self._examples
                shown = _ByDigest(refused)
                check_generated_examples(reply, shown)
                keep(shown.seen)
        return reply

    async def task_with_parameters(self, payload, parameters):
        if tuple(sorted(parameters.items())) not in self._allowed:
            raise ValueError("TASK step parameters are outside this project's allowed profiles")
        dispatch = getattr(self._call, "task_with_parameters", None)
        if dispatch is None:
            raise ValueError("TASK executor does not support explicit step parameters")
        return await dispatch(payload, parameters)


def guard_task_profiles(call, manifest, approved):
    profiles = list(manifest.get("joint_search", {}).get("profiles", []))
    default = getattr(call, "role_parameters", {}).get("TASK", getattr(call, "default_parameters", None))
    if default is not None:
        profiles.append(default)
    for pipeline in (manifest.get("pipeline"), approved):
        if pipeline:
            profiles.extend(step["parameters"] for step in pipeline["steps"] if "parameters" in step)
    return _ProfileGuard(call, profiles, {**HELD_ELSEWHERE.get(), **held_inputs(manifest, *role_validation(manifest))},
                         EXAMPLES.get())
