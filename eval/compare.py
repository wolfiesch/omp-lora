#!/usr/bin/env python3
"""Paired comparison of replay.py runs on the same turns.

Every replay turn conditions on the teacher's own history, so two runs over the same val windows
score the same (window, turn) pairs. This keeps the turns all runs share, reports each run's
metrics on them, and for each run after the first gives the difference from the first with a 95%
bootstrap interval that resamples windows (turns of one window are correlated).

    python3 eval/compare.py data/eval/replay-vllm-base-lorasrv-v1 data/eval/replay-vllm-v1
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# name -> (numerator, denominator) per row; rows that are not ok count for neither, as in replay.py
METRICS = {
    "Turns with only valid calls": lambda r: (r["invalid"] == 0, 1),
    "Invalid calls": lambda r: (r["invalid"], r["calls"]),
    "Invalid edit calls": lambda r: (len(_edit_errors(r)), r["edits"] + sum(not e.startswith("edit parse") for e in _edit_errors(r))),
    "Ungrounded edits": lambda r: (r["ungrounded_edits"], r["edits"]),
    "Same tool as teacher": lambda r: (r["tool"] == r["teacher_tool"], 1),
    "Output tokens per turn": lambda r: (r["output_tokens"], 1),
}
PERCENT = {"Output tokens per turn": False}


def _edit_errors(r: dict) -> list[str]:
    return [e for e in r["errors"] if e.startswith("edit")]


def load(run: Path) -> dict[tuple[str, int], dict]:
    rows = {}
    with open(run / "results.jsonl") as f:
        for line in f:
            r = json.loads(line)
            rows[(r["id"], r["turn"])] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="replay.py --out directories; the first is the reference")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = [load(p) for p in args.runs]
    keys = set(runs[0]).intersection(*runs[1:])
    keys = {k for k in keys if all(run[k]["ok"] for run in runs)}
    windows = sorted({w for w, _ in keys})
    # sums[run][metric][window] = [numerator, denominator]
    sums = [{m: {w: [0, 0] for w in windows} for m in METRICS} for _ in runs]
    for i, run in enumerate(runs):
        for k in keys:
            for m, f in METRICS.items():
                num, den = f(run[k])
                cell = sums[i][m][k[0]]
                cell[0] += num
                cell[1] += den

    def value(i: int, m: str, ws: list[str]) -> float:
        num = sum(sums[i][m][w][0] for w in ws)
        den = sum(sums[i][m][w][1] for w in ws)
        return num / den if den else float("nan")

    rng = random.Random(args.seed)
    samples = [rng.choices(windows, k=len(windows)) for _ in range(args.resamples)]
    fmt = lambda m, v: f"{100 * v:.1f}%" if PERCENT.get(m, True) else f"{v:.0f}"  # noqa: E731
    names = [p.name for p in args.runs]
    print(f"{len(windows)} windows, {len(keys)} turns scored ok in every run\n")
    print("| Metric | n (ref) | " + " | ".join(names) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in names) + " |")
    for m in METRICS:
        den = sum(sums[0][m][w][1] for w in windows)
        cells = [fmt(m, value(0, m, windows))]
        for i in range(1, len(runs)):
            diff = value(i, m, windows) - value(0, m, windows)
            boot = sorted(value(i, m, s) - value(0, m, s) for s in samples)
            lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]
            sign = lambda v: ("+" if v >= 0 else "") + (f"{100 * v:.1f}" if PERCENT.get(m, True) else f"{v:.0f}")  # noqa: E731
            cells.append(f"{fmt(m, value(i, m, windows))} ({sign(diff)} [{sign(lo)}, {sign(hi)}])")
        print(f"| {m} | {den} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
