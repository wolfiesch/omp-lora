#!/usr/bin/env python3
"""Score one arm's patches with the official SWE-bench harness (swebench 4.1.0, `swebench.harness.run_evaluation`).

    python3 swe/score.py --arm base [--workers 6] [--python /work/venv-swe4/bin/python]
    python3 swe/score.py --arm gold-check --gold --only ID...      # harness sanity check with the dataset's gold patches

Reads OUT/<arm>/patches/*.diff, writes OUT/<arm>/score/{predictions.jsonl,harness.log,logs/...} and
OUT/<arm>/harness.json: per-instance resolved flag plus the harness's own list buckets. Patches that are
empty are passed to the harness as empty predictions, which it reports as unresolved.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", type=Path, default=Path("/work/swe-out"))
    ap.add_argument(
        "--instances", type=Path, default=ROOT / "data/swe/instances-100.jsonl"
    )
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/swe/tasks-100.json")
    ap.add_argument("--python", default="/work/venv-swe4/bin/python")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="per-instance test timeout in the harness",
    )
    ap.add_argument(
        "--gold",
        action="store_true",
        help="evaluate the dataset's gold patches instead of the arm's",
    )
    ap.add_argument("--only", nargs="*")
    ap.add_argument(
        "--mirror",
        type=Path,
        help="copy harness.json and logs here, e.g. /vol/swe/<arm>/harness",
    )
    args = ap.parse_args()

    arm_dir = args.out / args.arm
    work = arm_dir / "score"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    ids = [t["instance_id"] for t in json.loads(args.tasks.read_text())["tasks"]]
    if args.only:
        ids = [i for i in ids if i in set(args.only)]
    gold = {
        r["instance_id"]: r["patch"]
        for r in map(json.loads, args.instances.read_text().splitlines())
    }
    preds = []
    for iid in ids:
        if args.gold:
            patch = gold[iid]
        else:
            path = arm_dir / "patches" / f"{iid}.diff"
            if not path.exists():  # the task errored before a patch existed
                continue
            patch = path.read_text()
        preds.append(
            {"instance_id": iid, "model_name_or_path": args.arm, "model_patch": patch}
        )
    pred_path = work / "predictions.jsonl"
    pred_path.write_text("".join(json.dumps(p) + "\n" for p in preds))
    print(
        f"{args.arm}: scoring {len(preds)} predictions ({sum(not p['model_patch'].strip() for p in preds)} empty)",
        flush=True,
    )

    cmd = [
        args.python,
        "-m",
        "swebench.harness.run_evaluation",
        "-d",
        str(args.instances),
        "-p",
        str(pred_path),
        "-i",
        *[p["instance_id"] for p in preds],
        "--max_workers",
        str(args.workers),
        "--timeout",
        str(args.timeout),
        "--cache_level",
        "instance",
        "--namespace",
        "swebench",
        "-id",
        args.arm,
        "--report_dir",
        str(work),
    ]
    with (work / "harness.log").open("w") as log:
        code = subprocess.run(
            cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=False
        ).returncode
    if code:
        print(
            f"run_evaluation exited {code}; see {work / 'harness.log'}", file=sys.stderr
        )

    per = {}
    for iid in ids:
        rep = work / "logs/run_evaluation" / args.arm / args.arm / iid / "report.json"
        if rep.exists():
            per[iid] = json.loads(rep.read_text())[iid]
    resolved = sorted(i for i, r in per.items() if r.get("resolved"))
    summary = {
        "arm": args.arm,
        "harness": "swebench 4.1.0 run_evaluation --namespace swebench --cache_level instance",
        "gold": args.gold,
        "n_tasks": len(ids),
        "n_predictions": len(preds),
        "n_reports": len(per),
        "resolved_ids": resolved,
        "n_resolved": len(resolved),
        "no_report_ids": [i for i in ids if i not in per],
        "per_instance": per,
    }
    (arm_dir / "harness.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        f"{args.arm}: resolved {len(resolved)}/{len(ids)}; no harness report for {len(summary['no_report_ids'])}",
        flush=True,
    )
    if args.mirror:
        args.mirror.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(arm_dir / "harness.json", args.mirror / "harness.json")
        # /vol (S3 mount) rejects chmod/utime, so plain copies only (no copystat)
        for src in (work / "logs").rglob("*"):
            if src.is_file():
                dst = args.mirror / "logs" / src.relative_to(work / "logs")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        shutil.copyfile(work / "harness.log", args.mirror / "harness.log")
    return code


if __name__ == "__main__":
    sys.exit(main())
