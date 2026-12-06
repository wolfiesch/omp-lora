#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tokenizers"]
# ///
"""Privacy gate for MTP sequences (data/mtp/seqs.jsonl).

Decodes every record's token ids and runs the privacy config's markers (private and public groups of
privacy.local.json, else privacy.example.json) plus generic patterns over the decoded text, separately
for generated spans (`turn >= 0`, the training targets) and context. Exits 1 on any hit in the decoded
text that is not public harness text.

A hit is allowed only when it is one of the literal `agent://`, `history://`, `session://`, `ssh://`
schemes AND sits in a system turn AND its line occurs verbatim in a captured stock prompt
(data/prompts, data/mtp/prompts). Emails on the reserved example.com/org/net domains are fixture data,
reported apart. Also checks the structure: ids and turn align, and every record sharing a `prefix_key`
carries the identical prefix and `prefix_len`.

Usage: uv run mtp/scan_seqs.py [--seqs data/mtp/seqs.jsonl] [--json out.json]
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from privacy_audit import compile_markers, iter_matches, load_config, resolve_markers  # noqa: E402

HEADER = re.compile(r"<\|im_start\|>([A-Za-z_]+)")
SCHEMES = {
    ("ai_session_ref", "agent://"),
    ("ai_session_ref", "history://"),
    ("ai_session_ref", "session://"),
    ("ssh_uri", "ssh://"),
}
FIXTURE_EMAIL = re.compile(r"@example\.(?:com|org|net)$|^git@", re.I)
META = ("id", "run", "task", "agent", "variant", "prefix_key")


def generic(cfg: dict) -> dict[str, re.Pattern]:
    hosts = "|".join(
        re.escape(h) for h in sorted(cfg.get("env_hosts", []), key=len, reverse=True)
    )
    pats = {
        "g:users_path": r"/Users/",
        "g:home_path": r"/home/(?!user\b)[A-Za-z0-9_.-]",
        "g:omp_agent_dir": r"\.omp/agent",
        "g:email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "g:token": r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})",
        "g:abs_user_dir": r"/(?:Users|home)/[A-Za-z0-9_.-]+/(?:\.ssh|\.aws|\.config)",
    }
    if hosts:
        pats["g:env_host"] = rf"(?<![A-Za-z0-9._-])(?:{hosts})(?![A-Za-z0-9_-])"
    return {k: re.compile(v, re.I if k == "g:env_host" else 0) for k, v in pats.items()}


def stock_lines() -> set[str]:
    lines: set[str] = set()
    files = [
        *(ROOT / "data/prompts").glob("*/*/*.json"),
        *(ROOT / "data/mtp/prompts").glob("*/*/*/*.json"),
    ]
    for f in files:
        system = json.loads(f.read_text()).get("system")
        if isinstance(system, str):
            lines.update(x.strip() for x in system.splitlines())
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seqs", type=Path, default=ROOT / "data/mtp/seqs.jsonl")
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "data/mtp/hf/skeleton/tokenizer-compat/tokenizer.json",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="privacy config (default: privacy.local.json, else the example)",
    )
    ap.add_argument("--json", type=Path, help="write the counts here")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    cfg, cfg_path = load_config(a.config)
    compiled = compile_markers(resolve_markers(cfg, ("public_markers",)))
    extra = generic(cfg)
    tok = Tokenizer.from_file(str(a.tokenizer))
    stock = stock_lines()

    flagged: dict[str, Counter] = {"generated": Counter(), "context": Counter()}
    allowed: dict[tuple[str, str], Counter] = defaultdict(
        Counter
    )  # (marker, label) -> stock line -> hits
    fixtures: Counter = Counter()
    meta: Counter = Counter()  # record fields (id, run, task, ...): bookkeeping, not model input
    roles: Counter = Counter()
    seqs_hit: dict[str, set] = {"generated": set(), "context": set()}
    bad_lines: dict[str, Counter] = defaultdict(Counter)
    problems: list[str] = []
    prefixes: dict[str, tuple[int, list[int], str]] = {}
    tokens = {"generated": 0, "context": 0}
    n = 0

    for line in a.seqs.read_text().splitlines():
        r = json.loads(line)
        n += 1
        ids, turn, P = r["ids"], r["turn"], r["prefix_len"]
        if len(ids) != len(turn):
            problems.append(f"{r['id']}: ids/turn length differ")
        if any(t >= 0 for t in turn[:P]):
            problems.append(f"{r['id']}: generated tokens inside the prefix")
        got = prefixes.setdefault(r["prefix_key"], (P, ids[:P], r["id"]))
        if got[0] != P or got[1] != ids[:P]:
            problems.append(
                f"{r['id']}: prefix differs from {got[2]} (key {r['prefix_key']})"
            )
        for k in META:
            for name, c in compiled.items():
                for _ in iter_matches(str(r.get(k, "")), c):
                    meta[f"{k}:{name}"] += 1
        role = ""
        for is_gen, grp in groupby(range(len(ids)), key=lambda i: turn[i] >= 0):
            idx = list(grp)
            text = tok.decode([ids[i] for i in idx], skip_special_tokens=False)
            span = "generated" if is_gen else "context"
            tokens[span] += len(idx)
            heads = [(m.start(), m.group(1)) for m in HEADER.finditer(text)]
            starts = [h[0] for h in heads]

            def role_at(pos: int, carried: str, heads=heads, starts=starts) -> str:
                j = bisect.bisect_right(starts, pos) - 1
                return heads[j][1] if j >= 0 else carried

            for name, c in compiled.items():
                for m in iter_matches(text, c):
                    label = m.group(0).lower() if c["ignore_case"] else m.group(0)
                    where = role_at(m.start(), role)
                    ls = text.rfind("\n", 0, m.start()) + 1
                    le = text.find("\n", m.end())
                    ln = text[ls : le if le >= 0 else len(text)].strip()
                    if (
                        (name, label) in SCHEMES
                        and not is_gen
                        and where == "system"
                        and ln in stock
                    ):
                        allowed[(name, label)][ln[:150]] += 1
                        roles[(name, where)] += 1
                    else:
                        flagged[span][name] += 1
                        seqs_hit[span].add(r["id"])
                        bad_lines[name][ln[:110]] += 1
            for name, pat in extra.items():
                for m in pat.finditer(text):
                    if name == "g:email" and FIXTURE_EMAIL.search(m.group(0)):
                        fixtures[m.group(0)] += 1
                        continue
                    flagged[span][name] += 1
                    seqs_hit[span].add(r["id"])
            if heads:
                role = heads[-1][1]

    print(
        f"privacy config: {cfg_path}   sequences: {n}   tokens: generated {tokens['generated']:,} context {tokens['context']:,}"
    )
    print(
        f"prefix keys: {len(prefixes)} (each shared by all of its records, identical ids and prefix_len: {'yes' if not any('prefix differs' in p for p in problems) else 'NO'})"
    )
    print("\nFLAGGED hits (anything not public harness text):")
    names = sorted({*flagged["generated"], *flagged["context"]})
    if not names:
        print("  none")
    for k in names:
        print(
            f"  {k:28s} generated {flagged['generated'][k]:6d}   context {flagged['context'][k]:6d}"
        )
    for k, ex in bad_lines.items():
        for line, v in ex.most_common(3):
            print(f"    e.g. {k} x{v}: {line}")
    print(
        f"  sequences with a flagged generated hit: {len(seqs_hit['generated'])}, context: {len(seqs_hit['context'])}"
    )
    print(
        "\nALLOWED public harness hits (scheme literal, system turn, line verbatim in a captured stock prompt):"
    )
    for (name, label), lines in sorted(allowed.items()):
        print(
            f"  {name:16s} {label:12s} {sum(lines.values()):6d} hits in {len(lines)} distinct stock lines"
        )
    print(
        "\nFixture emails (reserved example domains, synthetic git authors):",
        dict(fixtures) or "none",
    )
    print(
        "\nstructure problems:",
        problems[:10] if problems else "none",
        f"({len(problems)})" if problems else "",
    )
    if a.json:
        a.json.write_text(
            json.dumps(
                {
                    "sequences": n,
                    "tokens": tokens,
                    "flagged": {k: dict(v) for k, v in flagged.items()},
                    "allowed": {
                        f"{k[0]} {k[1]}": sum(v.values()) for k, v in allowed.items()
                    },
                    "fixture_emails": dict(fixtures),
                    "metadata": dict(meta),
                    "problems": problems,
                },
                indent=1,
            )
        )
    return 1 if names or problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
