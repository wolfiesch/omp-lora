#!/usr/bin/env python3
"""Roll out the agent on the SWE-smith pool: N independent rollouts per task, same harness as swe/run_arm.py.

    python3 swe/smith_rollout.py --arm base --serve-model qwen4-35b-a3b --reps 4 --capture-context \\
        --mirror /vol/smith-v2 [--shard 0/2]

Each rollout is a fresh container of the task's image: swe/prep.sh, then the agent stage from swe/smith.py (bug
applied, FAIL_TO_PASS test files hidden, history squashed to one commit), then stock OMP with the SWE-bench
prompt. Rollout k of task T is stored under the stem `T.r<k>` (events/, patches/, contexts/, results/); its
result row carries instance_id=T and rep=k, the layout rft/export.py --swe-run reads. Grade with
swe/smith_score.py grade --run OUT/<arm>. --shard i/n keeps the tasks whose id hashes to i mod n, so two boxes
split one pool and a task stays on its box when the task list is later narrowed (tasks-valid.json).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swe.prompt import render  # noqa: E402
from swe.run_arm import add_run_args, pending, run_all  # noqa: E402
from swe.smith import TASKS, agent_env, load_tasks, prep_script  # noqa: E402


def rollouts(tasks: list[dict], reps: int) -> list[dict]:
    return [
        {
            **t,
            "instance_id": f"{t['instance_id']}.r{k}",
            "base_id": t["instance_id"],
            "rep": k,
        }
        for t in tasks
        for k in range(reps)
    ]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_args(ap)
    ap.add_argument("--tasks", type=Path, default=TASKS)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument(
        "--shard", default="0/1", help="i/n: keep tasks whose id hash %% n == i"
    )
    args = ap.parse_args()

    tasks = load_tasks(args.tasks, args.shard)
    if args.only:
        tasks = [t for t in tasks if t["instance_id"] in set(args.only)]
    runs = rollouts(tasks, args.reps)
    out = args.out / args.arm
    todo = pending(args, out, runs)
    envs: dict[str, dict] = {}

    def prepare(task: dict):
        if task["image"] not in envs:
            envs[task["image"]] = agent_env(task["image"])
        return render(task["problem_statement"]), prep_script(task), envs[task["image"]]

    def finish_row(task: dict, row: dict) -> None:
        row.update(
            rollout_id=task["instance_id"],
            instance_id=task["base_id"],
            rep=task["rep"],
            lang=task["lang"],
            kind=task["kind"],
        )

    errors = run_all(
        args,
        out,
        runs,
        todo,
        prepare=prepare,
        finish_row=finish_row,
        extra_meta={
            "pool": "swe-smith",
            "tasks_file_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
            "reps": args.reps,
            "shard": args.shard,
            "pool_tasks": len(tasks),
        },
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
