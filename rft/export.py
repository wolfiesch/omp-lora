# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tiktoken>=0.9", "transformers==5.26.*", "xgrammar"]
# ///
"""Export grounded rollout SFT, trajectory DPO, and rendered MTP traces."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run import load_events
from rft.pool import read_jsonl
from train.format import THINKING, load

EDIT = re.compile(r"^\[([^\]\n]+)#([0-9a-f]{4})\]", re.I | re.M)
SEARCH_TAG = re.compile(r"^### (.+)#([0-9a-f]{4})(?:\]|\s|$)", re.I | re.M)
HOME_PATH = re.compile(r"/(?:Users|home)/[^\s`/'\"<>\\]+")
GROUNDING_TOOLS = {"read", "edit", "grep", "find", "lsp"}


def text_of(content):
    return (
        content
        if isinstance(content, str)
        else "\n".join(p.get("text", "") for p in content or [])
    )


def clean_paths(value, row: dict):
    work = row["work"]
    cwd = row["cwd"]
    root = f"/workspace/{row['repo']}"
    pairs = {}
    for path, replacement in ((cwd, root), (work, "/workspace")):
        pairs[path] = replacement
        if path.startswith("/private/tmp/"):
            pairs[path.removeprefix("/private")] = replacement
        elif path.startswith("/tmp/"):
            pairs["/private" + path] = replacement

    def walk(item):
        if isinstance(item, str):
            for path, replacement in sorted(pairs.items(), key=lambda p: -len(p[0])):
                item = item.replace(path, replacement)
            if row["split"] != "fixture" and HOME_PATH.search(item):
                raise ValueError("unaccounted-for home path")
            return item
        if isinstance(item, dict):
            return {k: walk(v) for k, v in item.items()}
        if isinstance(item, list):
            return [walk(v) for v in item]
        return item

    return walk(value)


def anchor(path: str, cwd: str) -> str:
    if path.startswith(cwd + "/"):
        return path[len(cwd) + 1 :]
    return (
        path.removeprefix("./").removeprefix("/private/tmp/")
        if path.startswith("/private/tmp/")
        else path.removeprefix("./")
    )


def trajectory(
    row: dict, context: dict, events: list[dict]
) -> tuple[dict, list[int], bool, bool]:
    cwd = f"/workspace/{row['repo']}"
    if not context["system"] or not context["tools"]:
        raise ValueError("missing captured system or tools")
    clean = clean_paths(context, row)
    system = "\n\n".join(text_of(m["content"]) for m in clean["system"])
    messages = [{"role": "system", "content": system}, clean["user"]]
    schemas = {
        entry["function"]["name"]: entry
        for entry in clean["tools"]
        if entry.get("type") == "function"
    }
    expected, seen = {}, set()
    output_tokens = []
    grounded = True
    looping = False
    last_call, consecutive = None, 0
    edit = False
    calls_error = False
    for event in events:
        if event.get("type") != "message_end":
            continue
        m = event["message"]
        if m["role"] == "assistant":
            blocks = clean_paths(m.get("content", []), row)
            assistant = {
                "role": "assistant",
                "content": "".join(p["text"] for p in blocks if p["type"] == "text"),
                "weight": 1,
            }
            if reasoning := "".join(
                p.get("thinking", "") for p in blocks if p["type"] == "thinking"
            ):
                assistant["reasoning_content"] = reasoning
            calls = []
            for part in blocks:
                if part["type"] != "toolCall":
                    continue
                name, args, call_id = part["name"], part["arguments"], part["id"]
                if (
                    name not in schemas
                    or not isinstance(args, dict)
                    or call_id in expected
                ):
                    raise ValueError(f"invalid tool call: {name}")
                expected[call_id] = name
                if name == "edit":
                    edit = True
                    anchors = EDIT.findall(args.get("input", ""))
                    if not anchors or any(
                        (anchor(p, cwd), tag.upper()) not in seen for p, tag in anchors
                    ):
                        grounded = False
                serialized = json.dumps(args, ensure_ascii=False)
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": serialized},
                    }
                )
                call_key = name, json.dumps(args, ensure_ascii=False, sort_keys=True)
                consecutive = consecutive + 1 if call_key == last_call else 1
                last_call = call_key
                looping |= consecutive >= 3
            if calls:
                assistant["tool_calls"] = calls
            messages.append(assistant)
            output_tokens.append((m.get("usage") or {}).get("output", 0))
        elif m["role"] == "toolResult":
            call_id = m["toolCallId"]
            name = expected.pop(call_id, None)
            if name is None or name != m.get("toolName"):
                raise ValueError("orphaned tool result")
            content = clean_paths(text_of(m["content"]), row)
            calls_error |= bool(m.get("isError"))
            if not m.get("isError") and name in GROUNDING_TOOLS:
                seen.update(
                    (anchor(p, cwd), tag.upper()) for p, tag in EDIT.findall(content)
                )
                for p, tag in SEARCH_TAG.findall(content):
                    seen.add((anchor(p, cwd), tag.upper()))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": content,
                }
            )
    if not output_tokens:
        raise ValueError("no assistant turns")
    # Interrupted trajectories are still useful to inspect, but never positive examples.
    grounded = (
        grounded
        and not expected
        and not calls_error
        and not context.get("mutated_context", False)
    )
    chars = len(json.dumps(messages, ensure_ascii=False)) + len(
        json.dumps(clean["tools"], ensure_ascii=False)
    )
    record = {
        "messages": messages,
        "tools": clean["tools"],
        "meta": {
            "id": f"{row['task']}-{row['rep']}",
            "task": row["task"],
            "repo": row["repo"],
            "split": row["split"],
            "group": row["repo"],
            "agent": "main",
            "variant": "plain",
            "cwd": cwd,
            "omp_version": row.get("omp_version"),
            "teachers": [row["model"]],
            "n_train": len(output_tokens),
            "est_tokens": chars // 3,
            "edit": edit,
            "recovery": calls_error,
        },
    }
    return record, output_tokens, grounded, looping


def rendered_turns(encoder, record: dict, usage: list[int]) -> list[dict]:
    segments = encoder.encode(record["messages"], record["tools"], **THINKING)
    out = []
    pieces, ids = [], []
    for segment in segments:
        label = segment.tag
        if label == "asst/role" and segment.text.startswith("<|im_start|>"):
            if pieces:
                out.append(
                    {
                        "text": "".join(pieces),
                        "token_ids": ids,
                        "output_tokens": usage[len(out)],
                    }
                )
            pieces, ids = [], []
        if label.startswith(("asst/", "tc/")):
            pieces.append(segment.text)
            ids.extend(
                encoder.tok.tokenize_segment(
                    segment.text, allow_special=segment.allow_special
                )
            )
    if pieces:
        out.append(
            {
                "text": "".join(pieces),
                "token_ids": ids,
                "output_tokens": usage[len(out)],
            }
        )
    if len(out) != len(usage):
        raise ValueError("rendered assistant count differs from events")
    return out


def fixture_inputs(run: Path, prompt: Path):
    fixture = json.loads(prompt.read_bytes())
    for row in read_jsonl(run / "results.jsonl"):
        key = f"{row['task']}-{row['rep']}"
        events = load_events(run / "events" / f"{key}.jsonl")
        user = next(
            e["message"]
            for e in events
            if e.get("type") == "message_end" and e["message"]["role"] == "user"
        )
        cwd = str(run / "work" / key)
        prefix = (
            (fixture.get("user_prefix") or "")
            .replace("{{CWD}}", cwd)
            .replace("{{DATE}}", "2000-01-01")
        )
        context = {
            "system": [{"role": "system", "content": fixture["system"]}],
            "tools": fixture["tools"],
            "user": {
                "role": "user",
                "content": ([{"type": "text", "text": prefix}] if prefix else [])
                + user["content"],
            },
        }
        yield (
            row
            | {
                "split": "fixture",
                "repo": row["task"],
                "work": cwd,
                "cwd": cwd,
                "omp_version": fixture["omp_version"],
            },
            context,
            events,
        )


def run_inputs(run: Path):
    manifest = json.loads((run / "run.json").read_bytes())
    if manifest["split"] != "train":
        raise ValueError("held-out rollouts cannot be exported as training or MTP data")
    for row in read_jsonl(run / "rollouts.jsonl"):
        if row["split"] != "train":
            raise ValueError("unexpected held-out record in training run")
        context = (
            json.loads((run / row["context"]).read_bytes()) if row["context"] else None
        )
        yield (
            row | {"omp_version": manifest["omp_version"]},
            context,
            load_events(run / row["events"]),
        )


def write_row(fh, row: dict):
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def export(inputs, encoder, out: Path, keep: int, val_fraction: float = 0.05) -> dict:
    counts = Counter()
    groups = defaultdict(list)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "traces.jsonl").open("w") as traces:
        for row, context, events in inputs:
            counts["rollouts"] += 1
            trace = {
                k: row[k]
                for k in (
                    "task",
                    "repo",
                    "split",
                    "rep",
                    "model",
                    "passed",
                    "output_tokens",
                )
            }
            if context is None:
                write_row(
                    traces, trace | {"error": "no captured request", "assistant": []}
                )
                counts["missing_context"] += 1
                continue
            try:
                record, usage, grounded, looping = trajectory(row, context, events)
                rendered = rendered_turns(encoder, record, usage)
            except ValueError as exc:
                write_row(traces, trace | {"error": str(exc), "assistant": []})
                counts["invalid_trajectory"] += 1
                continue
            write_row(
                traces,
                trace
                | record
                | {"assistant": rendered, "grounded": grounded, "looping": looping},
            )
            good = row["passed"] and not row["tool_errors"] and grounded and not looping
            bad = not row["passed"] or row["tool_errors"] > 0 or looping
            counts["grounded_pass"] += good
            groups[row["task"]].append((row, record, good, bad))
    with (
        (out / "sft.jsonl").open("w") as sft,
        (out / "val.jsonl").open("w") as val,
        (out / "dpo.jsonl").open("w") as pairs,
    ):
        # Validation comes only from training repos. Keep every rep of a task in one split.
        eligible = sorted(
            task for task, rows in groups.items() if any(good for _, _, good, _ in rows)
        )
        if len(eligible) > 1 and val_fraction:
            import hashlib

            ranked = sorted(
                eligible, key=lambda task: hashlib.sha256(task.encode()).digest()
            )
            val_tasks = set(ranked[: max(1, round(len(eligible) * val_fraction))])
        else:
            val_tasks = set()
        for task, rows in sorted(groups.items()):
            chosen = sorted(
                ((row, rec) for row, rec, good, _ in rows if good),
                key=lambda r: (r[0]["turns"], r[0]["output_tokens"], r[0]["rep"]),
            )[:keep]
            rejected = sorted(
                ((row, rec) for row, rec, _, bad in rows if bad),
                key=lambda r: (r[0]["passed"], -r[0]["tool_errors"], r[0]["rep"]),
            )
            for row, record in chosen:
                write_row(val if task in val_tasks else sft, record)
                counts["val" if task in val_tasks else "sft"] += 1
                if task in val_tasks:
                    continue
                context = record["messages"][:2]
                for loser, sample in rejected:
                    if (
                        sample["messages"][:2] == context
                        and sample["tools"] == record["tools"]
                    ):
                        write_row(
                            pairs,
                            {
                                "task": task,
                                "prompt": context,
                                "tools": record["tools"],
                                "chosen": record["messages"][2:],
                                "rejected": sample["messages"][2:],
                                "chosen_rep": row["rep"],
                                "rejected_rep": loser["rep"],
                            },
                        )
                        counts["dpo"] += 1
                        break
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run",
        type=Path,
        required=True,
        action="append",
        help="rollout run dir (repeat to combine)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument(
        "--fixture-prompt",
        type=Path,
        help="historical eval trajectory fixture mode; not public training data",
    )
    args = ap.parse_args()
    if args.keep < 1 or not 0 <= args.val_fraction < 1:
        ap.error("invalid --keep or --val-fraction")
    _, encoder = load()
    source = (
        row
        for run in args.run
        for row in (
            fixture_inputs(run.resolve(), args.fixture_prompt)
            if args.fixture_prompt
            else run_inputs(run.resolve())
        )
    )
    print(
        json.dumps(
            export(source, encoder, args.out, args.keep, args.val_fraction),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
