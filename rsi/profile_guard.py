"""Constrain generated pipelines to TASK deployments and settings supplied by the project."""


class _ProfileGuard:
    def __init__(self, call, profiles):
        self._call = call
        self._allowed = frozenset(tuple(sorted(profile.items())) for profile in profiles)

    def __getattr__(self, name):
        return getattr(self._call, name)

    async def __call__(self, role, payload):
        return await self._call(role, payload)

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
    return _ProfileGuard(call, profiles)
