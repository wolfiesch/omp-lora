"""Compare held-out rollout arms: pass counts, per-repo counts, budget aborts, paired bootstrap CIs.

    python3 -m rft.compare_arms base=data/rft/rollouts/heldout600-base \
        rft-public=data/rft/rollouts/heldout600-rft-public [rft-dpo=...] \
        --pairs rft-public:base rft-dpo:rft-public rft-dpo:base --out data/rft/dpo/compare.json

Each arm is a rollout directory with rollouts.jsonl. Rollouts are averaged over reps within a task;
the bootstrap resamples tasks (the unit the arms share) with replacement and takes the mean paired
difference of per-task pass rates. Only tasks present in every compared arm are used.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (path / "rollouts.jsonl").read_text().splitlines()
        if line.strip()
    ]


def per_task(rows: list[dict]) -> dict[str, tuple[float, int]]:
    """task -> (pass rate over its reps, rep count)."""
    acc: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        acc[r["task"]].append(bool(r["passed"]))
    return {t: (sum(v) / len(v), len(v)) for t, v in acc.items()}


def budget_abort(r: dict) -> bool:
    return str(r.get("detail", "")).startswith("hit the ")


def summarize(rows: list[dict]) -> dict:
    repos: dict[str, dict] = defaultdict(lambda: {"rollouts": 0, "passed": 0})
    for r in rows:
        repos[r["repo"]]["rollouts"] += 1
        repos[r["repo"]]["passed"] += bool(r["passed"])
    walls = sorted(r["wall_s"] for r in rows)
    return {
        "rollouts": len(rows),
        "tasks": len({r["task"] for r in rows}),
        "passed": sum(bool(r["passed"]) for r in rows),
        "pass_rate": sum(bool(r["passed"]) for r in rows) / max(1, len(rows)),
        "budget_aborts": sum(budget_abort(r) for r in rows),
        "other_omp_failures": sum(
            str(r.get("detail", "")).startswith("OMP failed") for r in rows
        ),
        "failed_with_tests_run": sum(
            (not r["passed"])
            and not budget_abort(r)
            and not str(r.get("detail", "")).startswith("OMP failed")
            for r in rows
        ),
        "per_repo": dict(sorted(repos.items())),
        "wall_s_median": walls[len(walls) // 2] if walls else None,
        "wall_s_max": walls[-1] if walls else None,
        "mean_turns": sum(r.get("turns", 0) for r in rows) / max(1, len(rows)),
        "mean_output_tokens": sum(r.get("output_tokens", 0) for r in rows)
        / max(1, len(rows)),
    }


def paired(
    a: dict[str, tuple[float, int]],
    b: dict[str, tuple[float, int]],
    resamples: int,
    seed: int,
) -> dict:
    tasks = sorted(set(a) & set(b))
    d = [a[t][0] - b[t][0] for t in tasks]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(
        sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)
    )
    lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    better = sum(x > 0 for x in d)
    worse = sum(x < 0 for x in d)
    return {
        "tasks": n,
        "mean_diff_pass_rate": sum(d) / n,
        "ci95": [lo, hi],
        "tasks_better": better,
        "tasks_worse": worse,
        "tasks_tied": n - better - worse,
        "resamples": resamples,
        "seed": seed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("arms", nargs="+", help="NAME=DIR")
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B, report A minus B")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows = {}
    for spec in args.arms:
        name, _, d = spec.partition("=")
        rows[name] = load(Path(d))
    report = {"arms": {n: summarize(r) for n, r in rows.items()}, "paired": {}}
    for spec in args.pairs:
        a, _, b = spec.partition(":")
        report["paired"][f"{a} - {b}"] = paired(
            per_task(rows[a]), per_task(rows[b]), args.resamples, args.seed
        )

    print(
        f"{'arm':<14}{'passed':>8}{'rate':>8}{'abort':>7}{'omp-fail':>9}{'tests-fail':>11}  per repo"
    )
    for n, s in report["arms"].items():
        repos = "  ".join(
            f"{k} {v['passed']}/{v['rollouts']}" for k, v in s["per_repo"].items()
        )
        print(
            f"{n:<14}{s['passed']:>5}/{s['rollouts']:<3}{s['pass_rate']:>7.3f}{s['budget_aborts']:>7}"
            f"{s['other_omp_failures']:>9}{s['failed_with_tests_run']:>11}  {repos}"
        )
    for k, p in report["paired"].items():
        print(
            f"{k}: {p['mean_diff_pass_rate']:+.4f} (95% CI {p['ci95'][0]:+.4f} to {p['ci95'][1]:+.4f}) "
            f"over {p['tasks']} tasks; better {p['tasks_better']}, worse {p['tasks_worse']}, tied {p['tasks_tied']}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
