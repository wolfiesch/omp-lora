#!/usr/bin/env python3
"""Convert OMP session logs into tool-calling SFT segments.

Each session file is a tree of entries linked by parentId. The active branch is
the path from the last entry back to the root. Compaction entries split that
branch into segments: a later segment opens with the compaction summary,
replays the kept tail as context (train=false), then continues with new turns.

Output: sharded JSONL, one segment per line, in OpenAI chat format with
tool_calls, plus per-message `train` flags and the assistant's source model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

TOOL_RESULT_CAP = 12_000
USER_TEXT_CAP = 40_000

PRIVACY_CONFIGS = ("privacy.local.json", "privacy.example.json")


def load_privacy(path: str | None) -> dict:
    """Owner-specific rules live in the privacy config, not in this file: home directories to anonymize
    and the tool / text patterns of sessions that are dropped whole (personal accounts, identity data)."""
    here = Path(__file__).resolve().parent
    for p in [Path(path)] if path else [here / n for n in PRIVACY_CONFIGS]:
        if p.is_file():
            cfg = json.loads(p.read_text())
            homes = {os.path.expanduser("~"), *cfg.get("home_paths", [])}
            return {
                "homes": sorted(h.rstrip("/") for h in homes if h.rstrip("/")),
                "exclude_tools_re": cfg.get("exclude_tools_re"),
                "exclude_text_re": cfg.get("exclude_text_re"),
                "config": p.name,
            }
    raise SystemExit(f"no privacy config found; copy privacy.example.json to privacy.local.json (tried {path or ', '.join(PRIVACY_CONFIGS)})")


SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Header plus base64 body, with or without the END line (tool output may be truncated).
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----\s*(?:[A-Za-z0-9+/=]{16,}\s*)+(?:-----END [A-Z ]*PRIVATE KEY-----)?"
        ),
        "<PRIVATE_KEY>",
    ),
    (re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}"), "<API_KEY>"),
    (re.compile(r"\bsk-(?:ant-|proj-|or-v1-)?(?![A-Za-z0-9_\-]*@)(?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{20,}"), "<API_KEY>"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}"), "<GITHUB_TOKEN>"),
    (re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}"), "<GITLAB_TOKEN>"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<AWS_KEY_ID>"),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}"), "<SLACK_TOKEN>"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "<GOOGLE_KEY>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"), "<HF_TOKEN>"),
    (re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"), "<NPM_TOKEN>"),
    (re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_\-]{33}\b"), "<TELEGRAM_TOKEN>"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "<JWT>"),
    (re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/\-]{24,}=*"), r"\1 <TOKEN>"),
    # key = value assignments; value must look random (has a digit, 16+ token chars).
    (
        re.compile(
            r"(?i)\b([A-Za-z0-9_]*(?:api[_-]?key|secret|token|passw(?:or)?d|credential)[A-Za-z0-9_]*)"
            r"(\s*[:=]\s*[\"']?)(?=[A-Za-z0-9+/_=\-]*\d)[A-Za-z0-9+/_=\-]{16,}"
        ),
        r"\1\2<REDACTED>",
    ),
    # Local part starts with an alphanumeric at a token start, so a diff line that adds a decorator
    # (`+@name.attr`) and attribute-style code are not emails.
    (re.compile(r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "<EMAIL>"),
    (re.compile(r"\b[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.ts\.net\b", re.I), "<TAILNET_HOST>"),
    (re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"), "<TAILNET_IP>"),
]

EMAIL_KEEP = re.compile(r"@(?:example\.(?:com|org)|users\.noreply\.github\.com|openssh\.com|libssh\.org)$|^git@", re.I)


def scrub(text: str, counts: Counter, home: re.Pattern[str] | None) -> str:
    for pat, repl in SECRET_PATTERNS:
        if repl == "<EMAIL>":
            def _email(m: re.Match[str]) -> str:
                if EMAIL_KEEP.search(m.group(0)):
                    return m.group(0)
                counts["EMAIL"] += 1
                return "<EMAIL>"
            text = pat.sub(_email, text)
            continue
        text, n = pat.subn(repl, text)
        if n:
            counts[repl.split(">")[0].split("<")[-1] or "REDACTED"] += n
    if home:
        text = home.sub("~", text)
    return text


def scrub_value(value, s):
    """Scrub every string inside decoded tool arguments. Scrubbing the JSON text instead breaks it:
    the email pattern reads the `n` of an escaped newline as a local part of a decorator line."""
    if isinstance(value, str):
        return s(value)
    if isinstance(value, list):
        return [scrub_value(v, s) for v in value]
    if isinstance(value, dict):
        return {k: scrub_value(v, s) for k, v in value.items()}
    return value


def cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} chars omitted ...]\n{text[-tail:]}"


def content_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        t = block.get("type")
        if t == "text":
            parts.append(block.get("text", ""))
        elif t == "image":
            parts.append("[image omitted]")
    return "\n".join(parts)


def active_path(entries: dict, order: list[str]) -> list[dict]:
    if not order:
        return []
    path = []
    seen = set()
    cur = order[-1]
    while cur and cur in entries and cur not in seen:
        seen.add(cur)
        e = entries[cur]
        path.append(e)
        cur = e.get("parentId")
    path.reverse()
    return path


def convert_entry(e: dict, s) -> list[dict]:
    """Return chat messages for one tree entry (may be empty)."""
    t = e.get("type")
    if t == "message":
        m = e["message"]
        role = m.get("role")
        if role == "user":
            return [{"role": "user", "content": cap(s(content_text(m.get("content"))), USER_TEXT_CAP)}]
        if role == "assistant":
            if m.get("stopReason") in ("error", "aborted"):
                return []
            text, thinking, calls = [], [], []
            for b in m.get("content") or []:
                bt = b.get("type")
                if bt == "text":
                    text.append(b.get("text", ""))
                elif bt == "thinking" and b.get("thinking"):
                    thinking.append(b["thinking"])
                elif bt == "toolCall":
                    calls.append(
                        {
                            "id": b.get("id"),
                            "type": "function",
                            "function": {
                                "name": b.get("name"),
                                "arguments": json.dumps(scrub_value(b.get("arguments") or {}, s), ensure_ascii=False),
                            },
                        }
                    )
            msg = {"role": "assistant", "content": s("\n".join(text))}
            if thinking:
                msg["reasoning_content"] = s("\n\n".join(thinking))
            if calls:
                msg["tool_calls"] = calls
            msg["model"] = m.get("model")
            return [msg]
        if role == "toolResult":
            return [
                {
                    "role": "tool",
                    "tool_call_id": m.get("toolCallId"),
                    "name": m.get("toolName"),
                    "content": cap(s(content_text(m.get("content"))), TOOL_RESULT_CAP),
                    "is_error": bool(m.get("isError")),
                }
            ]
        return []
    if t == "custom_message":
        body = content_text(e.get("content"))
        if not body.strip():
            return []
        return [{"role": "user", "content": cap(s(body), USER_TEXT_CAP), "source": e.get("customType")}]
    if t == "branch_summary":
        return [{"role": "user", "content": s(e.get("summary", "")), "source": "branch_summary"}]
    return []


def repair(messages: list[dict]) -> list[dict]:
    """Drop tool calls without results and results without calls."""
    result_ids = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    call_ids = set()
    out = []
    for m in messages:
        if m["role"] == "assistant" and "tool_calls" in m:
            kept = [c for c in m["tool_calls"] if c["id"] in result_ids]
            if kept:
                m["tool_calls"] = kept
                call_ids.update(c["id"] for c in kept)
            else:
                del m["tool_calls"]
            if not m["content"] and "tool_calls" not in m and "reasoning_content" not in m:
                continue
        if m["role"] == "tool" and m["tool_call_id"] not in call_ids:
            continue
        out.append(m)
    return out


def process_file(path: str, root: str, privacy: dict) -> tuple[list[dict], Counter, str | None]:
    exclude_tools = re.compile(privacy["exclude_tools_re"]) if privacy["exclude_tools_re"] else None
    exclude_text = re.compile(privacy["exclude_text_re"]) if privacy["exclude_text_re"] else None
    homes = privacy["homes"]
    home = re.compile("(?:" + "|".join(re.escape(h) for h in sorted(homes, key=len, reverse=True)) + r")(?![A-Za-z0-9_])") if homes else None
    stats: Counter = Counter()
    entries: dict = {}
    order: list[str] = []
    header = None
    try:
        with open(path, "rb") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    stats["bad_lines"] += 1
                    continue
                if e.get("type") == "session":
                    header = e
                    continue
                if "id" in e:
                    entries[e["id"]] = e
                    order.append(e["id"])
    except OSError as exc:
        return [], Counter({"read_errors": 1}), str(exc)

    path_entries = active_path(entries, order)
    tool_names = set()
    for e in path_entries:
        if e.get("type") == "message" and e["message"].get("role") == "assistant":
            for b in e["message"].get("content") or []:
                if b.get("type") == "toolCall":
                    tool_names.add(b.get("name") or "")
                    if exclude_text and exclude_text.search(json.dumps(b.get("arguments") or {})):
                        stats["excluded_personal_text"] += 1
                        return [], stats, None
    if exclude_tools and any(exclude_tools.match(n) for n in tool_names):
        stats["excluded_personal_tool"] += 1
        return [], stats, None

    scrub_counts: Counter = Counter()

    def s(text: str) -> str:
        return scrub(text, scrub_counts, home)

    rel = os.path.relpath(path, root)
    is_sub = rel.count(os.sep) >= 2
    segments: list[dict] = []
    cur: list[dict] = []
    seg_index = 0

    def flush():
        nonlocal seg_index
        msgs = repair(cur)
        n_train = sum(1 for m in msgs if m["role"] == "assistant" and m.get("train", True))
        if n_train:
            calls = [c for m in msgs if m["role"] == "assistant" and m.get("train", True) for c in m.get("tool_calls", [])]
            errs = sum(1 for m in msgs if m["role"] == "tool" and m["is_error"])
            segments.append(
                {
                    "id": f"{(header or {}).get('id', Path(path).stem)}:{seg_index}",
                    "source": rel,
                    "cwd": s((header or {}).get("cwd", "")),
                    "subagent": is_sub,
                    "models": sorted({m["model"] for m in msgs if m["role"] == "assistant" and m.get("model")}),
                    "tools": sorted({c["function"]["name"] for c in calls}),
                    "n_train_assistant": n_train,
                    "n_tool_calls": len(calls),
                    "n_tool_errors": errs,
                    "messages": msgs,
                }
            )
        seg_index += 1

    idx_of = {e["id"]: i for i, e in enumerate(path_entries)}
    for i, e in enumerate(path_entries):
        if e.get("type") == "compaction":
            flush()
            cur = [{"role": "user", "content": s(e.get("summary") or ""), "source": "compaction"}]
            k = idx_of.get(e.get("firstKeptEntryId"))
            if k is not None and k < i:
                for kept in path_entries[k:i]:
                    if kept.get("type") == "compaction":
                        continue
                    for m in convert_entry(kept, s):
                        if m["role"] == "assistant":
                            m["train"] = False
                        cur.append(m)
            continue
        cur.extend(convert_entry(e, s))
    flush()

    stats["files_kept"] += 1 if segments else 0
    stats["files_empty"] += 0 if segments else 1
    stats["segments"] += len(segments)
    for k, v in scrub_counts.items():
        stats[f"scrub_{k}"] += v
    return segments, stats, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", default=os.path.expanduser("~/.omp/agent/sessions"))
    ap.add_argument("--out", default="data/segments")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0, help="process only the first N files (smoke test)")
    ap.add_argument("--keep-home", action="store_true", help="keep home-directory paths (default: replace the home directories in the privacy config with ~)")
    ap.add_argument("--privacy", help="privacy config (default privacy.local.json, then privacy.example.json)")
    ap.add_argument("--shard-size", type=int, default=2000, help="segments per output shard")
    args = ap.parse_args()

    root = args.sessions
    files = sorted(str(p) for p in Path(root).rglob("*.jsonl"))
    if args.limit:
        files = files[: args.limit]
    privacy = load_privacy(args.privacy)
    if args.keep_home:
        privacy["homes"] = []
    print(f"privacy config: {privacy['config']}; home anonymization: {'off' if args.keep_home else ', '.join(privacy['homes'])}", file=sys.stderr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("part-*.jsonl"):
        old.unlink()

    totals: Counter = Counter()
    errors = []
    shard, n_in_shard, fh = 0, 0, None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_file, f, root, privacy): f for f in files}
        for done, fut in enumerate(as_completed(futs), 1):
            segs, st, err = fut.result()
            totals.update(st)
            if err:
                errors.append((futs[fut], err))
            for seg in segs:
                if fh is None or n_in_shard >= args.shard_size:
                    if fh:
                        fh.close()
                    fh = open(out / f"part-{shard:05d}.jsonl", "w", encoding="utf-8")
                    shard, n_in_shard = shard + 1, 0
                fh.write(json.dumps(seg, ensure_ascii=False) + "\n")
                n_in_shard += 1
                totals["train_assistant_msgs"] += seg["n_train_assistant"]
                totals["tool_calls"] += seg["n_tool_calls"]
                for m in seg["models"]:
                    totals[f"model:{m}"] += 1
            if done % 1000 == 0:
                print(f"{done}/{len(files)} files, {totals['segments']} segments", file=sys.stderr, flush=True)
    if fh:
        fh.close()
    totals["files_total"] = len(files)
    report = {"totals": dict(sorted(totals.items())), "errors": errors[:50]}
    (out / "stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
