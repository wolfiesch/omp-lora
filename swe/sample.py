#!/usr/bin/env python3
"""Draw the fixed SWE-bench Verified subset: proportional by repo (at least one per repo), proportional by
the difficulty annotation within each repo, seeded.

    uv run --with pyarrow python swe/sample.py --out data/swe        # downloads the public parquet once

Writes OUT/tasks-100.json (ids, strata, image names, dataset digest) and OUT/instances-100.jsonl (the full
dataset rows for the harness; never mounted into an agent container).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

DATASET = "princeton-nlp/SWE-bench_Verified"
PARQUET_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/test-00000-of-00001.parquet"


def largest_remainder(
    quota: dict, total: int, floor: dict | None, rng: random.Random
) -> dict:
    """Integer allocation of `total` proportional to `quota` (real numbers), each key at least floor[key]."""
    floor = floor or {}
    alloc = {k: max(floor.get(k, 0), int(q)) for k, q in quota.items()}
    # Remainders decide who gains a unit; random tie-break, seeded. Keys already lifted by their floor are last.
    order = sorted(quota, key=lambda k: (-(quota[k] - int(quota[k])), rng.random()))
    while sum(alloc.values()) < total:
        for k in order:
            if sum(alloc.values()) >= total:
                break
            if alloc[k] < math.ceil(quota[k]):
                alloc[k] += 1
    if sum(alloc.values()) != total:
        raise SystemExit(
            f"cannot allocate {total} over {quota} with floors {floor}: got {alloc}"
        )
    return alloc


def image_name(instance_id: str) -> str:
    return f"swebench/sweb.eval.x86_64.{instance_id.lower().replace('__', '_1776_')}:latest"


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    by_repo = defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)
    rng = random.Random(seed)
    repos = sorted(by_repo)
    repo_alloc = largest_remainder(
        {r: n * len(by_repo[r]) / len(rows) for r in repos},
        n,
        {r: 1 for r in repos},
        rng,
    )
    picked = []
    for repo in repos:
        strata = defaultdict(list)
        for r in by_repo[repo]:
            strata[r["difficulty"]].append(r)
        k = repo_alloc[repo]
        alloc = largest_remainder(
            {d: k * len(v) / len(by_repo[repo]) for d, v in strata.items()},
            k,
            None,
            rng,
        )
        for d in sorted(strata):
            pool = sorted(strata[d], key=lambda r: r["instance_id"])
            picked += rng.sample(pool, alloc[d])
    return sorted(picked, key=lambda r: (r["repo"], r["instance_id"]))


def load_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=Path("data/swe"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--parquet",
        type=Path,
        help="local copy of the dataset parquet (default: download to OUT/cache)",
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    parquet = a.parquet or a.out / "cache" / "swe-bench-verified-test.parquet"
    if not parquet.exists():
        parquet.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PARQUET_URL, parquet)
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    rows = load_rows(parquet)
    chosen = sample(rows, a.n, a.seed)
    tasks = [
        {
            "instance_id": r["instance_id"],
            "repo": r["repo"],
            "difficulty": r["difficulty"],
            "version": r["version"],
            "base_commit": r["base_commit"],
            "image": image_name(r["instance_id"]),
        }
        for r in chosen
    ]
    meta = {
        "dataset": DATASET,
        "split": "test",
        "dataset_parquet_sha256": digest,
        "dataset_rows": len(rows),
        "seed": a.seed,
        "n": len(tasks),
        "method": "repo quota = n * repo_rows / rows by largest remainder with at least 1 per repo; within a repo the quota is "
        "split over the difficulty annotation by largest remainder; instances drawn without replacement with "
        "random.Random(seed).sample from the id-sorted stratum",
        "per_repo": dict(sorted(Counter(t["repo"] for t in tasks).items())),
        "per_difficulty": dict(sorted(Counter(t["difficulty"] for t in tasks).items())),
        "tasks": tasks,
    }
    (a.out / "tasks-100.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (a.out / "instances-100.jsonl").open("w") as fh:
        for r in chosen:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("n", "per_repo", "per_difficulty", "dataset_parquet_sha256")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
