"""Check that pool tasks reproduce on this machine, inside the rollout sandbox.

For each task: the unmutated snapshot must match the pool's recorded baseline (same
collected tests and outcomes, exit 0), and the mutated tree must fail the way the pool
accepted it (`accepted_mutant`). Tasks that do not reproduce are listed so every arm of
an evaluation can exclude the same ones.
"""

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .isolation import launcher
from .pool import (
    DEFAULT_POOL,
    REPORTER,
    accepted_mutant,
    coverage_key,
    materialize,
    suite,
)
from .rollout import checked_tasks


def check(pool: Path, task: dict | None, spec: dict, python: Path, omp: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="rft-verify-") as temp:
        work = Path(temp).resolve()
        wd = work / spec["name"]
        if task is None:
            shutil.copytree(pool / "repos" / spec["name"], wd)
        else:
            materialize(pool, task, wd)
        result = suite(wd, spec, python, launcher(work, omp, python, reporter=REPORTER))
    if task is None:
        ok = (
            result["exit"] == 0
            and "items" in result
            and coverage_key(result) == spec["coverage"]
        )
    else:
        ok = accepted_mutant(result, spec["coverage"])
    return {
        "ok": ok,
        "exit": result["exit"],
        "seconds": round(result["seconds"], 2),
        "failed": sorted(result.get("failed", ())),
        "log_tail": "" if ok else result["log"][-1500:],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--split", choices=("train", "heldout"), default="heldout")
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--omp", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pool = args.pool.resolve()
    python = args.python.absolute()
    tasks, specs = checked_tasks(pool, args.split)
    repos = sorted({task["repo"] for task in tasks})
    with ThreadPoolExecutor(args.workers) as workers:
        clean = dict(
            zip(
                repos,
                workers.map(
                    lambda name: check(pool, None, specs[name], python, args.omp),
                    repos,
                ),
            )
        )
        mutated = dict(
            zip(
                (task["id"] for task in tasks),
                workers.map(
                    lambda task: check(
                        pool, task, specs[task["repo"]], python, args.omp
                    ),
                    tasks,
                ),
            )
        )
    bad = [
        task["id"]
        for task in tasks
        if not mutated[task["id"]]["ok"] or not clean[task["repo"]]["ok"]
    ]
    summary = {
        "split": args.split,
        "tasks": len(tasks),
        "reproduced": len(tasks) - len(bad),
        "not_reproduced": bad,
        "clean": clean,
        "mutated": mutated,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    for name, row in clean.items():
        print(f"clean {name}: {'ok' if row['ok'] else 'FAIL'} ({row['seconds']}s)")
    print(f"mutated: {summary['reproduced']}/{len(tasks)} reproduced; bad={bad}")


if __name__ == "__main__":
    main()
