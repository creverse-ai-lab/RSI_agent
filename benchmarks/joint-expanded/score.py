"""Independently score frozen held-out outputs and compare costs from both RSI arms."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rsi.reliability import same_output
from rsi.joint_search import inference_cost


def describe(folder):
    report = json.loads((folder / "result.json").read_text())
    with sqlite3.connect((folder / "runs.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        saved = db.execute("select manifest, checkpoint, config from runs where id=?", (report["id"],)).fetchone()
    manifest, cp, config = map(json.loads, saved)
    if manifest != json.loads((folder / "manifest.json").read_text()):
        raise ValueError(f"Frozen and stored manifest disagree at {folder}")
    cases = manifest["final"]
    rows = {}
    for arm in ("baseline", "working"):
        runs = cp["final"].get(arm, {})
        correct, wrong, missing = [], [], []
        for case in cases:
            key = case["id"]
            run = runs.get(key, {})
            if "output" not in run or "execution_error" in run or "error" in run:
                missing.append(key)
            elif same_output(run["output"], case["expected"]):
                correct.append(key)
            else:
                wrong.append(key)
        rows[arm] = {"correct": correct, "wrong": wrong, "missing": missing,
                     "task_usd": None if missing else inference_cost(runs)}
    rd = cp["rounds"][0]
    profiles = []
    for key, origin in rd.get("joint_search", {}).get("variants", {}).items():
        comp = (rd["candidates"][key]["comparison"] if key in rd["candidates"]
                else origin["rejected_comparison"])
        correct = 0
        failed = []
        for case in manifest["dev"]:
            pair = comp["pairs"][case["id"]]
            if "error" in pair or "after" not in pair or pair.get("readiness_after") == "invalid":
                failed.append(case["id"])
            elif same_output(pair["after"], case["expected"]):
                correct += 1
        profiles.append({"parent": "initial" if origin["parent"] == rd["baseline"] else "repair",
                         "parameters": origin["parameters"], "correct": correct, "total": len(manifest["dev"]),
                         "failed": failed, "rejected_by_audit": "rejected_comparison" in origin})
    return {"optimizer_version": config["optimizer_version"], "final": rows,
            "pipeline": cp["pipeline"], "release_blocked": cp["release_blocked"],
            "reasons": cp["final"]["release_reasons"], "profiles": profiles,
            "requests": report["requests"], "round_usd": report["usage"]["rounds"][0]["usage"]["estimated_cost_range_usd"],
            "experiment_usd": report["usage"]["total"]["estimated_cost_range_usd"]}


def main(out):
    result = {}
    for folder in sorted(out.glob("*/control/manifest.json")):
        project = folder.parents[1]
        manifest = json.loads(folder.read_text())
        joint = json.loads((project / "joint/manifest.json").read_text())
        del joint["joint_search"]
        if manifest != joint:
            raise ValueError(f"Unpaired inputs at {project}")
        arms = {arm: describe(project / arm) for arm in ("control", "joint")}
        if arms["control"]["optimizer_version"] != arms["joint"]["optimizer_version"]:
            raise ValueError(f"Unpaired optimizer versions at {project}")
        result[project.name] = arms
    if not result:
        raise ValueError("Missing frozen projects")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
