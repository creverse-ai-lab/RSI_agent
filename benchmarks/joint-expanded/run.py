"""Freeze the six manifests together, then run paired Azure evaluations in separate databases."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

from cases import manifests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rsi.workflow import validate_manifest

ARMS = ("control", "joint")
PROFILES = [{"model": "gpt-6-luna", "reasoning_effort": effort, "max_output_tokens": 800}
            for effort in ("low", "medium")]


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    for manifest in manifests():
        for arm in ARMS:
            spec = dict(manifest)
            if arm == "joint":
                spec["joint_search"] = {"profiles": PROFILES, "max_candidates": 4}
            validate_manifest(spec)
            folder = out / manifest["project"] / arm
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "manifest.json"
            payload = json.dumps(spec, indent=2) + "\n"
            if path.exists() and path.read_text() != payload:
                raise ValueError(f"Refusing to replace frozen input at {path}")
            if not path.exists():
                path.write_text(payload)


async def run(folder, env_file, slots):
    async with slots:
        command = [sys.executable, "-m", "rsi", "--db", str(folder / "runs.sqlite"), "run",
                   str(folder / "manifest.json"), "--rounds", "1", "--max-calls", "84",
                   "--model", "gpt-6-astra", "--parameters", str(ROOT / "examples/joint-search-tariffs.json"),
                   "--env-file", str(env_file)]
        with (folder / "result.tmp").open("w") as output:
            process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, stdout=output)
            status = await process.wait()
        if status == 0:
            (folder / "result.tmp").replace(folder / "result.json")
        print(folder.parent.name, folder.name, status, flush=True)
        return status


async def main(args):
    out = args.out.resolve()
    freeze(out)
    if args.freeze_only:
        return
    slots = asyncio.Semaphore(2)
    statuses = await asyncio.gather(*(run(p.parent, args.env_file.resolve(), slots)
                                      for p in sorted(out.glob("*/*/manifest.json"))
                                      if not (p.parent / "result.json").exists()))
    if any(statuses):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--freeze-only", action="store_true")
    asyncio.run(main(parser.parse_args()))
