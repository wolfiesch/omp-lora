#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tiktoken>=0.9", "transformers==5.26.*", "xgrammar", "numpy"]
# ///
"""Self-distillation sequences for the MTP head: the model's own OMP agent trajectories as token ids.

Sources (all rendered with Qwen4's own chat encoder, `train/format.py` thinking controls, so token ids
match what the server renders):

  eval runs   data/eval/<run>/sessions/**/*.jsonl, OMP session logs of Qwen4 (Q4_K_M via llama-server) on the
              eval tasks. Every assistant turn is the model's own output: reasoning, content, tool calls and the
              closing <|im_end|>. The system prompt and tool schemas are not in the logs; the captured ones
              (data/prompts/omp-*/{intent,plain}/<agent>.json) are attached and the variant is picked per session
              by the server-reported prompt token counts (`usage.input + usage.cacheRead`), which the rendered
              prefix must reproduce.
  windows     SFT-window JSONL ({messages, tools}, build_sft.py schema; assistant turns with weight 1 are the
              generated ones). This is the entry point for later bf16 vLLM rollouts of base + LoRA.

Privacy: messages and the captured prompt are scrubbed (mtp/scrub.py) before they are tokenized; the prompt variant
is still fitted on the unscrubbed render, because the server saw the real text. `mtp/scan_seqs.py` is the gate.

Runs where a LoRA adapter was active are kept apart (`label` = lora) and are excluded from the default output.

Output (data/mtp/seqs.jsonl, one record per sequence):
  id, source, run, task, label, split, agent, variant, ids (token ids), turn (per token: index of the generated
  assistant turn, -1 for context), prefix_len / prefix_key (leading tokens shared by every sequence with that
  key: system prompt + tools + date/cwd reminder; trunk states of the prefix are stored once), plus fidelity stats.

Usage:
  uv run mtp/data.py eval --out data/mtp/seqs.jsonl
  uv run mtp/data.py eval --ids-from <old seqs.jsonl> --out data/mtp/seqs.jsonl   # the same sessions, rebuilt
  uv run mtp/data.py windows data/rollouts/train.jsonl --label base-bf16 --out data/mtp/seqs-vllm.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LORA_RUN = re.compile(
    r"v3|v1|epoch|lora|-s0\.\d|sft"
)  # run dirs whose adapter was active (mac-probe-nif-s0 is scale 0 = base)
SKIP_RUN = re.compile(r"^(replay|reference|mac-logs)")
SPLITS = ("train", "val", "test")


def load_format():
    spec = importlib.util.spec_from_file_location(
        "omp_lora_format", ROOT / "train/format.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def split_of(task: str, fractions=(0.60, 0.15, 0.25)) -> str:
    """Deterministic split by task name: reruns of one task never straddle train and eval."""
    h = int(hashlib.sha256(task.encode()).hexdigest()[:8], 16) / 2**32
    return (
        SPLITS[0]
        if h < fractions[0]
        else SPLITS[1]
        if h < fractions[0] + fractions[1]
        else SPLITS[2]
    )


def encode(fmt, enc, messages: list[dict], tools: list[dict], generated: list[bool]):
    """Token ids, per-token generated-turn index (-1 = context) and the start offset of every assistant turn."""
    segs = enc.encode(messages, tools, **fmt.THINKING)
    ids: list[int] = []
    turn_of: list[int] = []
    starts: list[int] = []
    turn = -1
    for s in segs:
        if s.tag == "asst/role" and s.text.startswith("<|im_start|>"):
            turn += 1
            starts.append(len(ids))
        toks = enc.tok.tokenize_segment(s.text, allow_special=s.allow_special)
        gen = s.trainable and s.tag != "asst/role" and generated[turn]
        ids.extend(toks)
        turn_of.extend([turn if gen else -1] * len(toks))
    if turn + 1 != len(generated):
        raise ValueError(
            f"rendered {turn + 1} assistant turns, record has {len(generated)}"
        )
    return ids, turn_of, starts


# ---------------------------------------------------------------- eval session logs


def session_files(run_dir: Path) -> list[Path]:
    return sorted(
        p for p in run_dir.glob("sessions/**/*.jsonl") if p.name != "changes.jsonl"
    )


def load_prompts(prompt_dir: Path, extra_dir: Path) -> dict:
    """{(variant, agent): captured prompt}. `prompt_dir` holds the default variants (intent/plain, tools/capture_prompts.py);
    `extra_dir` holds `mtp/capture_variants.py` captures (noagents, lean), keyed `<name>-intent` / `<name>-plain`."""
    prompts = {}
    for f in prompt_dir.glob("*/*.json"):
        rec = json.loads(f.read_text())
        prompts[(f.parent.name, rec["agent"])] = rec
    if not prompts:
        raise SystemExit(f"no captured prompts under {prompt_dir}")
    for f in sorted(extra_dir.glob("*/omp-*/*/*.json")):
        rec = json.loads(f.read_text())
        prompts[(f"{f.parents[2].name}-{f.parent.name}", rec["agent"])] = rec
    return prompts


def read_session(path: Path):
    """(header, messages, turn_usage): active-path chat messages as extract.py builds them, no scrubbing."""
    import extract

    entries, order, header = {}, [], None
    with open(path, "rb") as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "session":
                header = e
            elif "id" in e:
                entries[e["id"]] = e
                order.append(e["id"])
    if any(e.get("type") == "compaction" for e in entries.values()):
        return header, None, "compaction"
    msgs, usage, reminder, agent = [], [], None, None
    for e in extract.active_path(entries, order):
        if (
            e.get("type") == "custom"
            and e.get("customType") == "date-cwd-reminder"
            and reminder is None
        ):
            reminder = e["data"]["reminder"]
        if e.get("type") == "custom" and e.get("customType") == "session_init":
            agent = (e.get("data") or {}).get("agent") or e.get("agent")
        for m in extract.convert_entry(e, lambda t: t):
            msgs.append(m)
            if m["role"] == "assistant":
                u = e["message"].get("usage") or {}
                usage.append(u.get("input", 0) + u.get("cacheRead", 0))
    return (
        {"header": header, "reminder": reminder, "agent": agent},
        extract.repair(msgs),
        usage,
    )


def build_eval(fmt, enc, args) -> tuple[list[dict], Counter]:
    import build_sft
    from scrub import Scrubber

    prompts = load_prompts(Path(args.prompts), Path(args.extra_prompts))
    variants = sorted({v for v, _ in prompts})
    only = (
        {
            json.loads(line)["id"]
            for line in Path(args.ids_from).read_text().splitlines()
        }
        if args.ids_from
        else None
    )
    scrub = Scrubber()
    run_pref: dict[str, str] = {}
    stats: Counter = Counter()
    out = []
    eval_dir = ROOT / "data/eval"
    runs = sorted(
        d.name
        for d in eval_dir.iterdir()
        if d.is_dir() and not SKIP_RUN.match(d.name) and (d / "sessions").is_dir()
    )
    for run in runs:
        label = "lora" if LORA_RUN.search(run) else "base"
        if label == "lora" and not args.include_lora:
            stats["runs_skipped_lora"] += 1
            continue
        for path in session_files(eval_dir / run):
            sid = (
                f"{run}/{path.relative_to(eval_dir / run / 'sessions').with_suffix('')}"
            )
            if only is not None and sid not in only:
                continue
            info, msgs, usage = read_session(path)
            stats["sessions"] += 1
            if msgs is None:
                stats[f"skip_{usage}"] += 1
                continue
            if (
                not any(m["role"] == "assistant" for m in msgs)
                or msgs[0]["role"] != "user"
            ):
                stats["skip_no_assistant"] += 1
                continue
            cwd = (info["header"] or {}).get("cwd", "")
            task = Path(cwd).name if "/work/" in cwd else path.stem  # work/<task>-<rep>
            task = re.sub(r"-\d+$", "", task)
            agent = info["agent"] or (
                "main" if path.parent.name == "sessions" else "task"
            )
            gen_flags = [True] * sum(m["role"] == "assistant" for m in msgs)
            best = None
            # the variant that fit the previous session of this run goes first; stop at the first good fit
            pref = run_pref.get(run)
            for variant in sorted(variants, key=lambda v: v != pref):
                prompt = prompts.get((variant, agent))
                if prompt is None:
                    continue
                if best is not None and best[0] <= args.max_prompt_mismatch:
                    break
                rec_msgs = [{"role": "system", "content": prompt["system"]}]
                first = msgs[0]["content"]
                prefix = info["reminder"] or build_sft.fill(
                    prompt["user_prefix"], cwd, 0
                )
                rec_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prefix},
                            {"type": "text", "text": first},
                        ],
                    }
                )
                for m in msgs[1:]:
                    if m["role"] == "assistant":
                        r = {"role": "assistant", "content": m.get("content") or ""}
                        if m.get("reasoning_content"):
                            r["reasoning_content"] = m["reasoning_content"]
                        if m.get("tool_calls"):
                            schemas = {
                                t["function"]["name"]: t["function"].get(
                                    "parameters", {}
                                )
                                for t in prompt["tools"]
                            }
                            r["tool_calls"] = [
                                build_sft.normalize_call(c, schemas)
                                for c in m["tool_calls"]
                            ]
                        rec_msgs.append(r)
                    elif m["role"] == "tool":
                        rec_msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": m["tool_call_id"],
                                "name": m["name"],
                                "content": m["content"],
                            }
                        )
                    else:
                        rec_msgs.append({"role": m["role"], "content": m["content"]})
                try:
                    ids, turn_of, starts = encode(
                        fmt, enc, rec_msgs, prompt["tools"], gen_flags
                    )
                except Exception as exc:  # noqa: BLE001
                    stats["encode_error"] += 1
                    print(f"{path}: {exc}", file=sys.stderr)
                    continue
                # server prompt tokens for each assistant turn vs our prefix up to that turn's header
                err = [
                    abs(starts[i] - u) for i, u in enumerate(usage[: len(starts)]) if u
                ]
                score = max(err) if err else 10**9
                if best is None or score < best[0]:
                    best = (score, variant, rec_msgs, prompt)
            if best is None:
                stats["skip_no_prompt"] += 1
                continue
            score, variant, rec_msgs, prompt = best
            if score <= args.max_prompt_mismatch:
                run_pref[run] = variant
            if score > args.max_prompt_mismatch:
                stats["skip_prompt_mismatch"] += 1
                print(f"mismatch {score}: {path}", file=sys.stderr)
                continue
            # the variant was fitted on the real text (the server saw it); the sequence is the scrubbed render,
            # tokenized once, so `turn` and `prefix_len` describe exactly the ids that are stored
            ids, turn_of, _ = encode(
                fmt,
                enc,
                [scrub.message(m) for m in rec_msgs],
                scrub.value(prompt["tools"]),
                gen_flags,
            )
            first_user = next(
                i
                for i, t in enumerate(ids)
                if t == enc.tok.tokenize_segment("<|im_start|>", allow_special=True)[0]
                and i > 0
            )
            n_gen = sum(t >= 0 for t in turn_of)
            stats["kept"] += 1
            stats["tokens"] += len(ids)
            stats["gen_tokens"] += n_gen
            stats[f"kept_{label}"] += 1
            # shared prefix = system + tools (up to the first user header); the date/cwd reminder sits in the user turn.
            out.append(
                {
                    "id": sid,
                    "source": "eval",
                    "run": run,
                    "task": task,
                    "label": label,
                    "split": split_of(task),
                    "agent": agent,
                    "variant": variant,
                    "ids": ids,
                    "turn": turn_of,
                    "prefix_key": f"{variant}/{agent}",
                    "prefix_len": first_user,
                    "prompt_mismatch": score,
                    "server_prompt_tokens": usage,
                }
            )
    stats.update({f"scrub_{k}": v for k, v in scrub.counts.items()})
    return out, stats


# ---------------------------------------------------------------- SFT-window / rollout JSONL


def build_windows(fmt, enc, args) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    out = []
    for line in Path(args.windows).read_text().splitlines():
        rec = json.loads(line)
        msgs = [{k: v for k, v in m.items() if k != "weight"} for m in rec["messages"]]
        generated = [
            m.get("weight", 1) == 1 for m in rec["messages"] if m["role"] == "assistant"
        ]
        ids, turn_of, _ = encode(fmt, enc, msgs, rec["tools"], generated)
        meta = rec.get("meta", {})
        task = meta.get("task") or meta.get("group") or meta.get("id", "")
        agent = meta.get("agent", "main")
        first_user = next(
            i
            for i, t in enumerate(ids)
            if i > 0
            and t == enc.tok.tokenize_segment("<|im_start|>", allow_special=True)[0]
        )
        stats["kept"] += 1
        stats["tokens"] += len(ids)
        stats["gen_tokens"] += sum(t >= 0 for t in turn_of)
        out.append(
            {
                "id": meta.get("id", f"w{stats['kept']}"),
                "source": "windows",
                "run": args.label,
                "task": task,
                "label": args.label,
                "split": split_of(task),
                "agent": agent,
                "variant": meta.get("variant", ""),
                "ids": ids,
                "turn": turn_of,
                "prefix_key": f"{meta.get('variant', '')}/{agent}",
                "prefix_len": first_user,
            }
        )
    return out, stats


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="data/eval/*/sessions logs")
    e.add_argument("--prompts", default=str(ROOT / "data/prompts/omp-19.4.1"))
    e.add_argument(
        "--extra-prompts",
        default=str(ROOT / "data/mtp/prompts"),
        help="mtp/capture_variants.py output (noagents, lean harness variants)",
    )
    e.add_argument(
        "--include-lora",
        action="store_true",
        help="also emit runs with a LoRA adapter active (label=lora)",
    )
    e.add_argument(
        "--max-prompt-mismatch",
        type=int,
        default=64,
        help="skip sessions whose rendered prompt length differs from the server's by more tokens than this",
    )
    e.add_argument(
        "--ids-from",
        help="only the sessions whose ids are in this seqs.jsonl (rebuild a fixed set, e.g. after a scrub change)",
    )
    w = sub.add_parser(
        "windows", help="SFT-window JSONL (build_sft.py schema), e.g. vLLM rollouts"
    )
    w.add_argument("windows")
    w.add_argument("--label", default="base")
    for p in (e, w):
        p.add_argument("--out", default=str(ROOT / "data/mtp/seqs.jsonl"))
    args = ap.parse_args()

    fmt = load_format()
    _, enc = fmt.load()
    seqs, stats = (
        build_eval(fmt, enc, args)
        if args.cmd == "eval"
        else build_windows(fmt, enc, args)
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fo:
        fo.writelines(json.dumps(s) + "\n" for s in seqs)
    per = defaultdict(lambda: Counter())
    for s in seqs:
        c = per[s["split"]]
        c["sequences"] += 1
        c["tokens"] += len(s["ids"])
        c["generated_tokens"] += sum(t >= 0 for t in s["turn"])
    tasks = defaultdict(set)
    for s in seqs:
        tasks[s["split"]].add(s["task"])
    summary = {
        "stats": dict(stats),
        "by_split": {k: {**v, "tasks": len(tasks[k])} for k, v in per.items()},
        "mismatch_max": max((s.get("prompt_mismatch", 0) for s in seqs), default=0),
    }
    Path(args.out).with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=1)
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
