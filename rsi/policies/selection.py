def run(candidates):
    best = max(candidates, key=lambda c: (c["mean_gain"], c["readiness_gain"], c["resolved_violations"],
                                          c["criteria_gain"], -c["task_calls"], c["id"]))
    return best["id"]
