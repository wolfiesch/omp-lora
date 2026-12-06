#!/usr/bin/env python3
"""Counts how often SFT windows carry environment-specific markers a model should not learn.

Reads one or more {train,val}.jsonl from build_sft.py and reports, per message class (trained
assistant turns, context-only assistant turns, tool results, user messages, the shared system prompt
and tool schemas), how many messages and windows contain each marker, plus how large a share of
trained turns are `todo` or `eval` calls.

Markers are deliberately broader than the build filter (`build_sft.EnvFilter`): every `.omp/agent`
path counts, and private hosts, home directories and the private-project pattern come from the
privacy config (privacy.local.json, else privacy.example.json; see tools/privacy_audit.py).

    uv run python tools/env_audit.py data/sft-v3/train.jsonl            # table
    uv run python tools/env_audit.py data/sft-v4/train.jsonl --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from privacy_audit import compile_markers, load_config, resolve_markers


def markers() -> dict[str, re.Pattern]:
    cfg, _ = load_config()
    resolved = resolve_markers(cfg)
    hosts = [
        re.escape(h) for h in resolved.get("private_host", {}).get("literals", [])
    ] + [r"\.ts\.net"]
    homes = {os.path.expanduser("~"), *cfg.get("home_paths", [])}
    out = {
        "ssh://": re.compile(r"ssh://"),
        "skill://": re.compile(r"skill://"),
        "scratchpad": re.compile(r"\.omp/agent/scratchpad"),
        "~/.omp/agent (any)": re.compile(r"\.omp/agent"),
        ".omp (any, build_sft rule)": re.compile(r"\.omp\b"),
        "home path": re.compile(
            "|".join(
                re.escape(h.rstrip("/"))
                for h in sorted(homes, key=len, reverse=True)
                if h.rstrip("/")
            )
        ),
        "private host": re.compile(r"(?<!\w)(?:" + "|".join(hosts) + r")(?!\w)"),
    }
    if "private_project" in resolved:
        out["private project (info)"] = compile_markers(
            {"p": resolved["private_project"]}
        )["p"]["re"]
    return out


def text_of(m: dict) -> str:
    c = m.get("content")
    text = c if isinstance(c, str) else json.dumps(c or "", ensure_ascii=False)
    return text + "".join(
        f"{t['function']['name']} {t['function']['arguments']}"
        for t in m.get("tool_calls", [])
    )


def audit(paths: list[str]) -> dict:
    pats = markers()
    classes = ["trained", "context assistant", "tool result", "user"]
    msgs = {
        c: Counter() for c in classes
    }  # class -> marker -> messages with marker; "_n" total
    wins = {
        c: Counter() for c in classes
    }  # class -> marker -> windows with marker; "_n" total
    prompt_hits: Counter = Counter()
    seen_prompts: set[str] = set()
    calls = {"trained": Counter(), "context": Counter()}
    shares: list[tuple[float, float]] = []
    n_windows = 0
    reasoning = Counter()
    for path in paths:
        with open(path) as fh:
            for line in fh:
                rec = json.loads(line)
                n_windows += 1
                in_window = {c: set() for c in classes}
                n_trained = n_todo = n_eval = 0
                for m in rec["messages"]:
                    role = m["role"]
                    if role == "system":
                        key = m["content"] + json.dumps(rec["tools"], sort_keys=True)
                        if key not in seen_prompts:
                            seen_prompts.add(key)
                            prompt_hits["_n"] += 1
                            for name, p in pats.items():
                                prompt_hits[name] += bool(p.search(key))
                        continue
                    if role == "assistant":
                        cls = "trained" if m.get("weight") else "context assistant"
                        names = [t["function"]["name"] for t in m.get("tool_calls", [])]
                        bucket = calls["trained" if m.get("weight") else "context"]
                        for n in names:
                            bucket[n] += 1
                        if m.get("weight"):
                            n_trained += 1
                            n_todo += "todo" in names
                            n_eval += "eval" in names
                        if p := m.get("reasoning_content"):
                            for name, pat in pats.items():
                                reasoning[name] += bool(pat.search(p))
                            reasoning["_n"] += 1
                    elif role == "tool":
                        cls = "tool result"
                    else:
                        cls = "user"
                    text = text_of(m)
                    msgs[cls]["_n"] += 1
                    hit = {name for name, p in pats.items() if p.search(text)}
                    for name in hit:
                        msgs[cls][name] += 1
                    in_window[cls] |= hit
                for cls in classes:
                    wins[cls]["_n"] += 1
                    for name in in_window[cls]:
                        wins[cls][name] += 1
                if n_trained:
                    shares.append((n_todo / n_trained, n_eval / n_trained))
                    wins["trained"]["_turns_todo"] += n_todo
                    wins["trained"]["_turns_eval"] += n_eval
                    wins["trained"]["_turns"] += n_trained
                    wins["trained"]["_win_todo"] += n_todo > 0
                    wins["trained"]["_win_eval"] += n_eval > 0
                    wins["trained"]["_win_todo_half"] += n_todo * 2 >= n_trained
                    wins["trained"]["_win_eval_half"] += n_eval * 2 >= n_trained
    ctx_todo_eval = {k: calls["context"][k] for k in ("todo", "eval")}
    return {
        "windows": n_windows,
        "messages": {c: dict(v) for c, v in msgs.items()},
        "windows_with": {c: dict(v) for c, v in wins.items()},
        "prompts": dict(prompt_hits),
        "reasoning": dict(reasoning),
        "trained_calls": calls["trained"].most_common(30),
        "context_calls": calls["context"].most_common(30),
        "context_todo_eval": ctx_todo_eval,
        "mean_window_share": {
            "todo": sum(s[0] for s in shares) / max(1, len(shares)),
            "eval": sum(s[1] for s in shares) / max(1, len(shares)),
        },
    }


def pct(a: int, b: int) -> str:
    return f"{a:>7,} ({100 * a / b:5.1f}%)" if b else f"{a:>7,}"


def report(res: dict) -> str:
    out = [f"windows: {res['windows']:,}"]
    names = list(markers())
    out.append("\nmessages (turns) containing each marker")
    out.append(f"{'class':<20}{'n':>9}  " + "  ".join(f"{n[:18]:>16}" for n in names))
    for cls, d in res["messages"].items():
        n = d.get("_n", 0)
        out.append(
            f"{cls:<20}{n:>9,}  "
            + "  ".join(f"{pct(d.get(k, 0), n):>16}" for k in names)
        )
    out.append("\nwindows containing each marker in the class")
    n_w = res["windows"]
    out.append(f"{'class':<20}{'n':>9}  " + "  ".join(f"{n[:18]:>16}" for n in names))
    for cls, d in res["windows_with"].items():
        out.append(
            f"{cls:<20}{n_w:>9,}  "
            + "  ".join(f"{pct(d.get(k, 0), n_w):>16}" for k in names)
        )
    p = res["prompts"]
    out.append(
        f"\ndistinct system prompt + tool sets: {p.get('_n', 0)}; with marker: "
        + ", ".join(f"{k}={v}" for k, v in p.items() if k != "_n")
    )
    r = res["reasoning"]
    out.append(
        f"reasoning_content (masked from loss, visible as context): {r.get('_n', 0):,} turns; with marker: "
        + ", ".join(f"{k}={v}" for k, v in r.items() if k != "_n")
    )
    t = res["windows_with"]["trained"]
    out.append(
        f"\ntrained turns: {t.get('_turns', 0):,}; todo calls {pct(t.get('_turns_todo', 0), t.get('_turns', 0))}, "
        f"eval calls {pct(t.get('_turns_eval', 0), t.get('_turns', 0))}"
    )
    out.append(
        f"windows with >=1 todo turn {pct(t.get('_win_todo', 0), n_w)}, >=1 eval turn {pct(t.get('_win_eval', 0), n_w)}; "
        f">=50% todo {pct(t.get('_win_todo_half', 0), n_w)}, >=50% eval {pct(t.get('_win_eval_half', 0), n_w)}"
    )
    ms = res["mean_window_share"]
    out.append(
        f"mean per-window share of trained turns: todo {100 * ms['todo']:.1f}%, eval {100 * ms['eval']:.1f}%"
    )
    out.append(
        f"context calls: todo {res['context_todo_eval']['todo']:,}, eval {res['context_todo_eval']['eval']:,}"
    )
    out.append(
        "trained calls by tool: "
        + ", ".join(f"{k}={v}" for k, v in res["trained_calls"][:12])
    )
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default="", help="also write the raw counts here")
    args = ap.parse_args()
    res = audit(args.files)
    print(report(res))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
