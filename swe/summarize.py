#!/usr/bin/env python3
"""Build data/swe/summary.json from the per-arm results pulled from the box.

    python3 swe/summarize.py --arms base rft-public [rft-dpo] --dir data/swe

Reads DIR/<arm>/{results/*.json,harness.json,load.jsonl,relay.jsonl,run.json} and DIR/tasks-100.json. Compares every
pair of arms (later minus earlier) with a paired bootstrap over tasks (10000 resamples, seed 0): mean difference in
resolve rate and its 95% percentile interval, plus the discordant-pair counts.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

XML_LEAK = re.compile(r"<function=|</tool_call>")


def load_jsonl(path: Path) -> list[dict]:
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line]
        if path.exists()
        else []
    )


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def has_xml_leak(events_dir: Path, iid: str) -> bool:
    plain = events_dir / f"{iid}.jsonl"
    gz = events_dir / f"{iid}.jsonl.gz"
    if plain.exists():
        fh = plain.open("r", encoding="utf-8")
    elif gz.exists():
        fh = gzip.open(gz, "rt", encoding="utf-8")
    else:
        return False
    with fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("type") != "message_end":
                continue
            m = ev.get("message") or {}
            if m.get("role") != "assistant":
                continue
            for b in m.get("content") or []:
                if b.get("type") == "text" and XML_LEAK.search(b.get("text") or ""):
                    return True
    return False


def arm_summary(arm_dir: Path, tasks: list[dict], gold_bad: set[str]) -> tuple[dict, dict[str, bool]]:
    rows = {}
    for t in tasks:
        f = arm_dir / "results" / f"{t['instance_id']}.json"
        rows[t["instance_id"]] = (
            json.loads(f.read_text()) if f.exists() else {"status": "missing"}
        )
    harness = json.loads((arm_dir / "harness.json").read_text())
    resolved_ids = set(harness["resolved_ids"])
    resolved = {iid: iid in resolved_ids for iid in rows}
    ok = [r for r in rows.values() if r["status"] == "ok"]

    def breakdown(key: str) -> dict:
        out: dict[str, dict] = defaultdict(lambda: {"n": 0, "resolved": 0})
        for t in tasks:
            b = out[t[key]]
            b["n"] += 1
            b["resolved"] += resolved[t["instance_id"]]
        return {
            k: v | {"rate": round(v["resolved"] / v["n"], 3)}
            for k, v in sorted(out.items())
        }

    def mean(key: str) -> float | None:
        vals = [r[key] for r in ok if r.get(key) is not None]
        return round(statistics.fmean(vals), 2) if vals else None

    patched = [r for r in ok if not r["empty_patch"]]
    events_dir = arm_dir / "events"
    xml_leak_tasks = sum(
        has_xml_leak(events_dir, t["instance_id"]) for t in tasks
    )
    summary = {
        "n_tasks": len(tasks),
        "resolved": sum(resolved.values()),
        "resolve_rate": round(sum(resolved.values()) / len(tasks), 3),
        "resolved_excl_gold_unresolvable": sum(v for i, v in resolved.items() if i not in gold_bad),
        "n_excl_gold_unresolvable": len(tasks) - len(gold_bad),
        "empty_patch": sum(r["empty_patch"] for r in ok),
        "empty_patch_non_timeout": sum(
            bool(r.get("empty_patch")) and not bool(r.get("timed_out")) for r in ok
        ),
        "xml_leak_tasks": xml_leak_tasks,
        "resolved_le_30k_tok": sum(
            1
            for i, r in rows.items()
            if resolved[i] and (r.get("output_tokens") or 0) <= 30000
        ),
        "resolved_le_50k_tok": sum(
            1
            for i, r in rows.items()
            if resolved[i] and (r.get("output_tokens") or 0) <= 50000
        ),
        "timed_out": sum(bool(r.get("timed_out")) for r in ok),
        "timed_out_with_patch": sum(
            bool(r.get("timed_out")) and not r["empty_patch"] for r in ok
        ),
        "task_errors": sum(r["status"] != "ok" for r in rows.values()),
        "patched_but_unresolved": sum(
            not resolved[i]
            for i, r in rows.items()
            if r["status"] == "ok" and not r["empty_patch"]
        ),
        "no_harness_report_nonempty_patch": sum(1 for i in harness["no_report_ids"] if not rows[i].get("empty_patch", True)),
        "mean_wall_s": mean("wall_s"),
        "mean_turns": mean("turns"),
        "mean_tool_calls": mean("tool_calls"),
        "mean_tool_errors": mean("tool_errors"),
        "mean_output_tokens": mean("output_tokens"),
        "mean_wall_s_patched": round(statistics.fmean(r["wall_s"] for r in patched), 2)
        if patched
        else None,
        "by_repo": breakdown("repo"),
        "by_difficulty": breakdown("difficulty"),
        "resolved_ids": sorted(i for i, v in resolved.items() if v),
    }
    load = load_jsonl(arm_dir / "load.jsonl")
    if load:
        summary["load"] = {
            "samples": len(load),
            "load1_max": round(max(r["load1"] for r in load), 1),
            "load1_mean": round(statistics.fmean(r["load1"] for r in load), 1),
            "steal_pct_max": max(r["steal_pct"] for r in load),
            "iowait_pct_max": max(r["iowait_pct"] for r in load),
            "sys_pct_max": max(r["sys_pct"] for r in load),
            "vllm_running_max": max((r.get("vllm_running") or 0) for r in load),
            "vllm_waiting_max": max((r.get("vllm_waiting") or 0) for r in load),
            "kv_cache_max": round(max((r.get("kv_cache") or 0) for r in load), 3),
        }
    relay = load_jsonl(arm_dir / "relay.jsonl")
    if relay:
        done = [
            r["dur_s"]
            for r in relay
            if r["status"] == 200
            and r["path"].endswith("completions")
            and r["dur_s"] is not None
        ]
        comp_rows = [
            r
            for r in relay
            if r["path"].endswith("completions") and r.get("dur_s") is not None
        ]
        tot_dur = sum(r["dur_s"] for r in comp_rows)
        tot_tok = sum(r.get("output_tokens") or 0 for r in ok)
        summary["relay"] = {
            "requests": len(relay),
            "non_200": sum(r["status"] != 200 for r in relay),
            "client_closed": sum(bool(r.get("client_closed")) for r in relay),
            "request_s_p50": quantile(done, 0.5),
            "request_s_p95": quantile(done, 0.95),
            "ttfb_s_p95": quantile(
                [r["ttfb_s"] for r in relay if r["ttfb_s"] is not None], 0.95
            ),
            "decode_tok_per_s": round(tot_tok / tot_dur, 1) if tot_dur else None,
        }
    return summary, resolved


def paired_bootstrap(
    a: list[int], b: list[int], draws: int = 10000, seed: int = 0
) -> dict:
    n = len(a)
    rng = random.Random(seed)
    diffs = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return {
        "diff": round(sum(b) / n - sum(a) / n, 4),
        "ci95": [
            round(diffs[int(0.025 * draws)], 4),
            round(diffs[int(0.975 * draws) - 1], 4),
        ],
        "draws": draws,
        "seed": seed,
        "only_b": sum(1 for x, y in zip(a, b) if y and not x),
        "only_a": sum(1 for x, y in zip(a, b) if x and not y),
        "both": sum(1 for x, y in zip(a, b) if x and y),
        "neither": sum(1 for x, y in zip(a, b) if not x and not y),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arms", nargs="+", required=True, help="first arm is the baseline"
    )
    ap.add_argument("--dir", type=Path, default=Path("data/swe"))
    args = ap.parse_args()
    meta = json.loads((args.dir / "tasks-100.json").read_text())
    tasks = meta["tasks"]
    gold_file = args.dir / "gold-check.json"
    gold_bad = set(json.loads(gold_file.read_text())["unresolved"]) if gold_file.exists() else set()
    arms, flags = {}, {}
    for arm in args.arms:
        arms[arm], flags[arm] = arm_summary(args.dir / arm, tasks, gold_bad)
        run = (
            json.loads((args.dir / arm / "run.json").read_text())
            if (args.dir / arm / "run.json").exists()
            else {}
        )
        arms[arm]["run"] = {
            k: run.get(k)
            for k in (
                "serve_model",
                "omp_version",
                "omp_sha256",
                "prompt_sha256",
                "max_time",
                "concurrency",
                "started",
            )
        }
    ids = [t["instance_id"] for t in tasks]
    base = args.arms[0]
    compare = {
        f"{b}-{a}": {"minuend": b, "subtrahend": a}
        | paired_bootstrap([int(flags[a][i]) for i in ids], [int(flags[b][i]) for i in ids])
        for n, a in enumerate(args.arms)
        for b in args.arms[n + 1 :]
    }
    out = {
        "tasks_file": "tasks-100.json",
        "dataset": meta["dataset"],
        "seed": meta["seed"],
        "baseline_arm": base,
        "arms": arms,
        "paired_bootstrap_resolve_rate": compare,
    }
    (args.dir / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for arm, s in arms.items():
        tps = (s.get("relay") or {}).get("decode_tok_per_s")
        print(
            f"{arm}: resolved {s['resolved']}/{s['n_tasks']}  empty {s['empty_patch']} (xml_leak {s['xml_leak_tasks']})  "
            f"timeout {s['timed_out']}  errors {s['task_errors']}  wall {s['mean_wall_s']}s  turns {s['mean_turns']}  "
            f"tok/s {tps}"
        )
    for k, v in compare.items():
        print(
            f"{k}: {v['diff']:+.3f} 95% CI {v['ci95']}  (only {v['minuend']}: {v['only_b']}, only {v['subtrahend']}: {v['only_a']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
