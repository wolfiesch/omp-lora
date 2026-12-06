#!/usr/bin/env python3
"""Offline replay eval: score a model's next turn on held-out SFT windows.

The task eval (run.py) is near its ceiling for base Qwen4; this one measures the
behaviour the LoRA trains, on real sessions it never saw. For every trained
assistant turn of each val window from build_sft.py, the window up to that turn
goes to an OpenAI-compatible server in the request shape OMP sends (messages
with prior reasoning, plus the window's tools), and the reply is scored:

- ok: the server returned a reply (no HTTP or parse error, not cut at max tokens)
- valid: every call names an offered tool and matches its schema, and edit
  inputs pass OMP's own hashline parser (tools/edit-validate)
- grounded: every `[PATH#TAG]` an edit anchors to appears earlier in the window
- same tool: the first call's tool ("text" when there is none) matches the teacher's
- output tokens per turn

Turns of one window run in order so the server's prompt cache reuses the shared
prefix. Results append to <out>/results.jsonl, so a rerun with the same --out
resumes; <out>/summary.md is rewritten at the end.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from build_sft import EDIT_TAG, SEEN_TAG, EditValidator, call_args, message_text, schema_error  # noqa: E402


def first_tool(msg: dict) -> str:
    calls = msg.get("tool_calls") or []
    return calls[0]["function"]["name"] if calls else "text"


def request(base_url: str, body: dict, timeout: float) -> tuple[dict | None, str]:
    req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp), ""
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return None, f"request failed: {e}"


def score_turn(reply: dict, schemas: dict, seen: set[str], cwd: str, editor: EditValidator) -> dict:
    calls = reply.get("tool_calls") or []
    errors, edits, ungrounded = [], 0, 0
    for c in calls:
        name = c["function"]["name"]
        args = call_args(c)
        if name not in schemas:
            errors.append(f"unknown tool {name}")
            continue
        if not isinstance(args, dict):
            errors.append(f"{name}: arguments not a JSON object")
            continue
        if err := schema_error(schemas[name], args):
            errors.append(f"{name} schema {err}")
            continue
        if name == "edit":
            edits += 1
            if err := editor.error(args["input"], cwd):
                errors.append(f"edit parse: {err[:120]}")
            ungrounded += bool(set(EDIT_TAG.findall(args["input"])) - seen)
    return {"calls": len(calls), "invalid": len(errors), "errors": errors, "edits": edits, "ungrounded_edits": ungrounded}


def summarize(rows: list[dict], label: str) -> str:
    n = len(rows)
    ok = [r for r in rows if r["ok"]]
    calls = sum(r["calls"] for r in ok)
    invalid = sum(r["invalid"] for r in ok)
    edits = sum(r["edits"] for r in ok)
    # Edit calls rejected before parsing (schema, non-object arguments) are not in `edits`.
    edit_errors = [e for r in ok for e in r["errors"] if e.startswith("edit")]
    edit_calls = edits + sum(not e.startswith("edit parse") for e in edit_errors)
    toks = [r["output_tokens"] for r in ok]
    pct = lambda a, b: f"{100 * a / max(b, 1):.1f}% ({a}/{b})"  # noqa: E731
    lines = [
        f"# OMP replay eval: {label}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Windows / turns | {len({r['id'] for r in rows})} / {n} |",
        f"| Reply ok | {pct(len(ok), n)} |",
        f"| Truncated at max tokens | {sum(r['finish'] == 'length' for r in rows)} |",
        f"| Turns with only valid calls | {pct(sum(r['invalid'] == 0 for r in ok), len(ok))} |",
        f"| Invalid calls | {pct(invalid, calls)} |",
        f"| Ungrounded edits | {pct(sum(r['ungrounded_edits'] for r in ok), edits)} |",
        f"| Invalid edit calls (schema or parse) | {pct(len(edit_errors), edit_calls)} |",
        f"| Same tool as teacher | {pct(sum(r['tool'] == r['teacher_tool'] for r in ok), len(ok))} |",
        f"| Output tokens per turn (mean / median) | {statistics.fmean(toks) if toks else 0:.0f} / {statistics.median(toks) if toks else 0:.0f} |",
        f"| Teacher output chars per turn (median) | {statistics.median(r['teacher_chars'] for r in rows) if rows else 0:.0f} |",
        "",
        "| Teacher tool | Turns | Same tool | Invalid calls |",
        "| --- | --- | --- | --- |",
    ]
    by_tool: dict[str, list[dict]] = {}
    for r in ok:
        by_tool.setdefault(r["teacher_tool"], []).append(r)
    for tool, rs in sorted(by_tool.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {tool} | {len(rs)} | {pct(sum(r['tool'] == tool for r in rs), len(rs))} | "
                     f"{pct(sum(r['invalid'] for r in rs), sum(r['calls'] for r in rs))} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", default=str(ROOT / "data/sft-v1/val.jsonl"))
    ap.add_argument("--limit", type=int, default=50,
                    help="windows with a scored turn to replay (val is shuffled, so the first N are a sample)")
    ap.add_argument("--teacher-tool", default="", help="score only turns where the teacher called this tool (e.g. edit)")
    ap.add_argument("--base-url", default="http://127.0.0.1:18090/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--engine", choices=["llama.cpp", "vllm"], default="llama.cpp",
                    help="request flags: llama.cpp gets the thinking flags OMP sends it; vllm uses the model's defaults")
    ap.add_argument("--extra-body", default="{}", help="JSON object merged into every request body")
    ap.add_argument("--workers", type=int, default=1, help="windows replayed concurrently (turns of a window stay in order)")
    ap.add_argument("--max-tokens", type=int, default=16384, help="OMP's default for this model")
    ap.add_argument("--temperature", type=float, default=None, help="default: the server's, as OMP sends none")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    done = set()
    if results.exists():
        done = {(r["id"], r["turn"]) for r in map(json.loads, results.read_text().splitlines())}
    editor = EditValidator()
    lock = threading.Lock()
    # Same thinking flags and token budget OMP sends the llama.cpp server (captured request). On
    # vLLM the Qwen4 encoder's defaults already match: reasoning effort high, prior thinking kept.
    flags = {"enable_thinking": True, "preserve_thinking": True, "chat_template_kwargs": {"preserve_thinking": True}} \
        if args.engine == "llama.cpp" else {}
    flags |= json.loads(args.extra_body)
    scored = lambda m: m.get("weight") == 1 and (  # noqa: E731
        not args.teacher_tool or any(c["function"]["name"] == args.teacher_tool for c in m.get("tool_calls", [])))
    windows = []
    with open(args.windows) as fi:
        for line in fi:
            if len(windows) == args.limit:
                break
            rec = json.loads(line)
            if any(scored(m) for m in rec["messages"]):
                windows.append(rec)

    def replay_window(wi: int, rec: dict, fo) -> None:
        meta, msgs = rec["meta"], rec["messages"]
        schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in rec["tools"]}
        history = [{k: v for k, v in m.items() if k != "weight"} for m in msgs]
        for k, m in enumerate(msgs):
            if not scored(m) or (meta["id"], k) in done:
                continue
            seen = {t for p in msgs[:k] for t in SEEN_TAG.findall(message_text(p))}
            body = {"model": args.model, "messages": history[:k], "tools": rec["tools"],
                    "max_completion_tokens": args.max_tokens, "seed": 0} | flags
            if args.temperature is not None:
                body["temperature"] = args.temperature
            t0 = time.time()
            resp, err = request(args.base_url, body, args.timeout)
            row = {"id": meta["id"], "turn": k, "agent": meta["agent"], "variant": meta["variant"],
                   "teacher_tool": first_tool(m), "teacher_chars": len(m.get("content") or "") + sum(
                       len(c["function"]["arguments"]) for c in m.get("tool_calls", [])),
                   "wall_s": round(time.time() - t0, 1)}
            if resp is None:
                row |= {"ok": False, "finish": "error", "error": err, "calls": 0, "invalid": 0, "edits": 0,
                        "ungrounded_edits": 0, "tool": None, "output_tokens": 0}
            else:
                choice = resp["choices"][0]
                reply = choice["message"]
                row |= {"ok": choice.get("finish_reason") != "length", "finish": choice.get("finish_reason"),
                        "tool": first_tool(reply), "output_tokens": (resp.get("usage") or {}).get("completion_tokens", 0),
                        "prompt_tokens": (resp.get("usage") or {}).get("prompt_tokens", 0)}
                with lock:  # one edit-validate coprocess serves every worker
                    row |= score_turn(reply, schemas, seen, meta.get("cwd") or "/", editor)
            with lock:
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                print(f"[{wi + 1}/{len(windows)}] turn {k}: {row['finish']} {row['tool']} vs {row['teacher_tool']} "
                      f"invalid={row['invalid']} {row['wall_s']}s {row.get('error', '')}", flush=True)

    with open(results, "a") as fo, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in [pool.submit(replay_window, wi, rec, fo) for wi, rec in enumerate(windows)]:
            fut.result()
    editor.proc.stdin.close()
    editor.proc.wait()
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    (out / "summary.md").write_text(summarize(rows, args.label or out.name))
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
