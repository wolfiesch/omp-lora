# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tiktoken>=0.9", "transformers==5.26.*", "xgrammar"]
# ///
"""Export grounded rollout SFT, trajectory DPO, and rendered MTP traces."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run import STREAM_DELTAS, load_events
from extract import SECRET_PATTERNS
from rft.pool import read_jsonl
from train.format import THINKING, load

# The rollout host's DNS search domains reach the sandbox's /etc/resolv.conf, so tool results can name tailnet
# hosts. The repos are public, so the host environment is the only private source and only its names are rewritten.
ENV_LEAKS = [(p, r) for p, r in SECRET_PATTERNS if r.startswith("<TAILNET")]

EDIT = re.compile(r"^\[([^\]\n]+)#([0-9a-f]{4})\]", re.I | re.M)
SEARCH_TAG = re.compile(r"^### (.+)#([0-9a-f]{4})(?:\]|\s|$)", re.I | re.M)
HOME_PATH = re.compile(r"/(?:Users|home)/[^\s`/'\"<>\\]+")
XML_LEAK = re.compile(r"<function=|<tool_call>|</tool_call>")
# OMP drops unknown arguments to these tools and runs the call with its defaults (read without a selector returns
# the file from line 1, glob without a pattern lists the directory, grep ignores an unknown filter), so the call
# stripped of them is the call that executed.
IGNORED_ARG_TOOLS = {"read", "glob", "grep"}
GROUNDING_TOOLS = {"read", "edit", "grep", "find", "lsp"}
EDIT_VALIDATE = (
    Path(__file__).resolve().parents[1]
    / "tools/edit-validate/target/release/edit-validate"
)

_TYPES = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def schema_error(schema: dict, value, path: str = "$") -> str | None:
    """Validate tool arguments against OMP's JSON Schema subset."""
    if "anyOf" in schema:
        if all(schema_error(s, value, path) for s in schema["anyOf"]):
            return f"{path}: matches no anyOf branch"
        return None
    kinds = schema.get("type")
    if kinds is not None:
        kinds = kinds if isinstance(kinds, list) else [kinds]
        if not any(_TYPES.get(k, lambda v: True)(value) for k in kinds):
            return f"{path}: expected {'/'.join(kinds)}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: {value!r} not in enum"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"{path}: below minimum"
        if "maximum" in schema and value > schema["maximum"]:
            return f"{path}: above maximum"
    if (
        isinstance(value, str)
        and "pattern" in schema
        and not re.search(schema["pattern"], value)
    ):
        return f"{path}: does not match pattern"
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            return f"{path}: too few items"
        if "items" in schema:
            for i, item in enumerate(value):
                if err := schema_error(schema["items"], item, f"{path}[{i}]"):
                    return err
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}: missing {key}"
        for key, item in value.items():
            if key in props:
                if err := schema_error(props[key], item, f"{path}.{key}"):
                    return err
            elif schema.get("additionalProperties") is False:
                return f"{path}: unexpected {key}"
    return None


class EditValidator:
    """OMP's hashline parser as a line-oriented coprocess."""

    def __init__(self, binary: Path = EDIT_VALIDATE):
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def error(self, text: str, cwd: str) -> str | None:
        self.proc.stdin.write(json.dumps({"id": 0, "input": text, "cwd": cwd}) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        return None if resp["ok"] else resp["error"]

    def close(self) -> None:
        if self.proc.poll() is None:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=5)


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
    row: dict,
    context: dict,
    events: list[dict],
    *,
    edit_validator: EditValidator | None = None,
    strip_ignored_args: bool = False,
    allow_bash_errors: bool = False,
    mask_bad_turns: bool = False,
) -> tuple[dict, list[int], bool, bool, dict]:
    cwd = f"/workspace/{row['repo']}"
    if not context["system"] or not context["tools"]:
        raise ValueError("missing captured system or tools")
    # OMP's auto-compaction hands off: it replaces the first user message with a handoff document, so the
    # captured context matches only the requests before it. Such a rollout keeps that prefix.
    handoff_prefix = False
    if context.get("mutated_context") and set(context.get("mutation", {})) == {"user"}:
        cut = next(
            (
                i
                for i, e in enumerate(events)
                if e.get("type") == "auto_compaction_start"
            ),
            None,
        )
        if cut is not None:
            events = events[:cut]
            handoff_prefix = True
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
    nonbash_error = False
    call_turn: dict[str, int] = {}
    bad_turns: set[int] = set()
    ungrounded_edit = False
    schema_ok = True
    schema_err_msg = None
    edit_ok = True
    edit_err_msg = None
    xml_leak = False
    uses_web_search = False
    stripped_args = 0
    for event in events:
        if event.get("type") != "message_end":
            continue
        m = event["message"]
        if m["role"] == "assistant":
            blocks = clean_paths(m.get("content", []), row)
            content_text = "".join(p["text"] for p in blocks if p["type"] == "text")
            if XML_LEAK.search(content_text):
                xml_leak = True
            assistant = {
                "role": "assistant",
                "content": content_text,
                "weight": 1,
            }
            if reasoning := "".join(
                p.get("thinking", "") for p in blocks if p["type"] == "thinking"
            ):
                assistant["reasoning_content"] = reasoning
            calls = []
            turn_bad = False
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
                param_schema = schemas[name].get("function", {}).get("parameters") or {}
                if strip_ignored_args and name in IGNORED_ARG_TOOLS:
                    props = param_schema.get("properties", {})
                    kept = {k: v for k, v in args.items() if k in props}
                    stripped_args += len(args) - len(kept)
                    args = kept
                if err := schema_error(param_schema, args):
                    schema_ok = False
                    turn_bad = True
                    if schema_err_msg is None:
                        schema_err_msg = f"{name}: {err}"
                # Offline task boxes: a web_search call is never worth training.
                if name == "web_search":
                    uses_web_search = True
                    turn_bad = True
                expected[call_id] = name
                if name == "edit":
                    edit = True
                    edit_input = args.get("input", "")
                    anchors = EDIT.findall(edit_input)
                    if not anchors or any(
                        (anchor(p, cwd), tag.upper()) not in seen for p, tag in anchors
                    ):
                        grounded = False
                        ungrounded_edit = True
                        turn_bad = True
                    if edit_validator is not None:
                        if e_err := edit_validator.error(edit_input, cwd):
                            edit_ok = False
                            turn_bad = True
                            if edit_err_msg is None:
                                edit_err_msg = e_err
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
            for call in calls:
                call_turn[call["id"]] = len(messages)
            if turn_bad:
                bad_turns.add(len(messages))
            messages.append(assistant)
            output_tokens.append((m.get("usage") or {}).get("output", 0))
        elif m["role"] == "toolResult":
            call_id = m["toolCallId"]
            name = expected.pop(call_id, None)
            if name is None or name != m.get("toolName"):
                raise ValueError("orphaned tool result")
            content = clean_paths(text_of(m["content"]), row)
            if m.get("isError"):
                calls_error = True
                if name != "bash":
                    nonbash_error = True
                    if call_id in call_turn:
                        bad_turns.add(call_turn[call_id])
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
    # Masking turns replaces the hard drop for per-turn defects (ungrounded edits, tool errors); bash
    # exits are test runs, so they never disqualify when --allow-bash-errors or --mask-bad-turns is set.
    if mask_bad_turns:
        for index in bad_turns:
            messages[index]["weight"] = 0
    errored = nonbash_error if (allow_bash_errors or mask_bad_turns) else calls_error
    grounded = (
        not expected
        and (handoff_prefix or not context.get("mutated_context", False))
        and (mask_bad_turns or (not ungrounded_edit and not errored))
    )
    if mask_bad_turns and not any(
        m.get("weight") == 1 for m in messages if m["role"] == "assistant"
    ):
        grounded = False
    flags = {
        "schema_ok": schema_ok,
        "schema_error": schema_err_msg,
        "edit_ok": edit_ok,
        "edit_error": edit_err_msg,
        "xml_leak": xml_leak,
        "uses_web_search": uses_web_search,
        "max_turn_tokens": max(output_tokens, default=0),
        "stripped_args": stripped_args,
        "nonbash_errors": nonbash_error,
        "bash_errors": calls_error and not nonbash_error,
        "masked_turns": len(bad_turns) if mask_bad_turns else 0,
        "handoff_prefix": handoff_prefix,
    }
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
    return record, output_tokens, grounded, looping, flags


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


def load_events_any(path_no_ext: Path) -> list[dict]:
    # Append, never with_suffix: SWE-smith ids and rollout stems (`<org>__<repo>.<sha>.<bug>.r0`) contain dots.
    plain = path_no_ext.with_name(path_no_ext.name + ".jsonl")
    if plain.exists():
        return load_events(plain)
    gz = path_no_ext.with_name(path_no_ext.name + ".jsonl.gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return [
                json.loads(line)
                for line in fh
                if line.strip() and not line.startswith(STREAM_DELTAS)
            ]
    raise FileNotFoundError(f"missing events for {path_no_ext}")


def swe_run_inputs(run: Path):
    run_meta = (
        json.loads((run / "run.json").read_bytes())
        if (run / "run.json").exists()
        else {}
    )
    score_file = next(
        (run / n for n in ("harness.json", "scores.json") if (run / n).exists()),
        None,
    )
    if score_file is None:
        raise ValueError(f"missing harness.json or scores.json in {run}")
    score_data = json.loads(score_file.read_bytes())
    resolved_ids = set(score_data.get("resolved_ids") or ())
    resolved_map = score_data.get("resolved") or {}
    model = run_meta.get("serve_model") or run_meta.get("omp_model") or "qwen4-35b-a3b"
    for rf in sorted((run / "results").glob("*.json")):
        row = json.loads(rf.read_bytes())
        if row.get("status") != "ok":
            continue
        stem = rf.stem
        iid = row["instance_id"]
        rep = int(row.get("rep", 0))
        ctx_path = run / "contexts" / f"{stem}.json"
        if not ctx_path.exists() and stem != iid:
            ctx_path = run / "contexts" / f"{iid}.json"
        context = json.loads(ctx_path.read_bytes()) if ctx_path.exists() else None
        ev_stem = run / "events" / stem
        if not any(
            (run / "events" / f"{stem}{ext}").exists()
            for ext in (".jsonl", ".jsonl.gz")
        ):
            ev_stem = run / "events" / iid
        passed = (
            bool(resolved_map[stem])
            if stem in resolved_map
            else bool(resolved_map[iid])
            if iid in resolved_map
            else (stem in resolved_ids or iid in resolved_ids)
        )
        yield (
            {
                "task": iid,
                "repo": row.get("repo", iid.split("__")[0]).replace("/", "__"),
                "split": "train",
                "rep": rep,
                "model": model,
                "passed": passed,
                "output_tokens": row.get("output_tokens", 0),
                "turns": row.get("turns", 0),
                "tool_errors": row.get("tool_errors", 0),
                "work": "/testbed",
                "cwd": "/testbed",
                "omp_version": run_meta.get("omp_version"),
            },
            context,
            load_events_any(ev_stem),
        )


def scrub_env(v, key: str = ""):
    """Rewrite tailnet names inside every string. JSON-encoded tool-call arguments are decoded first:
    rewriting the encoded text could swallow the `n` of an escaped newline into a host name."""
    if isinstance(v, str):
        if key == "arguments":
            try:
                args = json.loads(v)
            except json.JSONDecodeError:
                pass
            else:
                new = scrub_env(args)
                return v if new == args else json.dumps(new, ensure_ascii=False)
        for pat, repl in ENV_LEAKS:
            v = pat.sub(repl, v)
        return v
    if isinstance(v, list):
        return [scrub_env(i) for i in v]
    if isinstance(v, dict):
        return {k: scrub_env(i, k) for k, i in v.items()}
    return v


def write_row(fh, row: dict):
    fh.write(json.dumps(scrub_env(row), ensure_ascii=False) + "\n")


def _msg_tokens(m: dict) -> int:
    return len(json.dumps(m, ensure_ascii=False)) // 3 + 8


def window_record(
    record: dict, max_tokens: int, *, context_share: float = 0.25
) -> tuple[list[dict], int]:
    """Slice a long rollout into request-anchored <=max_tokens windows.

    Returns (windows, dropped_empty_or_ungrounded_windows). Each window opens with
    [system, first_user], replays up to context_share preceding context at weight=0
    (always keeping the immediately preceding block if it fits), never splits an
    assistant+tool block, trains each weight=1 turn in at most one window, and
    demotes edits whose anchors fell outside the window's kept context to weight=0.
    """
    if max_tokens <= 0 or record["meta"]["est_tokens"] <= max_tokens:
        return [record], 0

    header = record["messages"][:2]
    tools = record["tools"]
    cwd = record["meta"]["cwd"]
    base_tokens = (
        sum(_msg_tokens(m) for m in header)
        + len(json.dumps(tools, ensure_ascii=False)) // 3
    )
    if base_tokens >= max_tokens:
        return [], 1

    blocks: list[list[dict]] = []
    for m in record["messages"][2:]:
        if m["role"] == "tool" and blocks and blocks[-1][0]["role"] == "assistant":
            blocks[-1].append(m)
        else:
            blocks.append([m])

    block_tokens = [sum(_msg_tokens(m) for m in blk) for blk in blocks]
    block_has_train = [
        any(m["role"] == "assistant" and m.get("weight") == 1 for m in blk)
        for blk in blocks
    ]

    def clone_block(blk: list[dict], *, mask: bool) -> list[dict]:
        out = []
        for m in blk:
            c = dict(m)
            if mask and c["role"] == "assistant":
                c["weight"] = 0
            out.append(c)
        return out

    windows: list[dict] = []
    dropped = 0
    cursor = 0
    n_blocks = len(blocks)
    while cursor < n_blocks:
        while cursor < n_blocks and not block_has_train[cursor]:
            cursor += 1
        if cursor >= n_blocks:
            break
        budget = max_tokens - base_tokens
        if block_tokens[cursor] > budget:
            dropped += 1
            cursor += 1
            continue

        # Collect preceding context at weight=0 without overflowing the remaining budget.
        ctx_indices: list[int] = []
        ctx_tokens = 0
        ctx_cap = min(int(max_tokens * context_share), budget - block_tokens[cursor])
        for j in range(cursor - 1, -1, -1):
            bt = block_tokens[j]
            if (
                j == cursor - 1
                and ctx_tokens == 0
                and bt <= budget - block_tokens[cursor]
            ):
                ctx_indices.append(j)
                ctx_tokens += bt
                continue
            if ctx_tokens + bt > ctx_cap:
                break
            ctx_indices.append(j)
            ctx_tokens += bt
        ctx_indices.reverse()

        train_tokens = block_tokens[cursor]
        end = cursor + 1
        while (
            end < n_blocks and ctx_tokens + train_tokens + block_tokens[end] <= budget
        ):
            train_tokens += block_tokens[end]
            end += 1
        while end > cursor + 1 and not block_has_train[end - 1]:
            end -= 1
            train_tokens -= block_tokens[end]

        win_msgs = (
            [dict(m) for m in header]
            + [m for j in ctx_indices for m in clone_block(blocks[j], mask=True)]
            + [
                m
                for j in range(cursor, end)
                for m in clone_block(blocks[j], mask=False)
            ]
        )

        # Re-check per-window hashline grounding; demote edits missing visible tags.
        seen: set[tuple[str, str]] = set()
        for m in win_msgs:
            if m["role"] == "tool" and m.get("name") in GROUNDING_TOOLS:
                content = m.get("content") or ""
                seen.update(
                    (anchor(p, cwd), tag.upper()) for p, tag in EDIT.findall(content)
                )
                for p, tag in SEARCH_TAG.findall(content):
                    seen.add((anchor(p, cwd), tag.upper()))
            elif m["role"] == "assistant" and m.get("weight") == 1:
                for tc in m.get("tool_calls") or []:
                    if tc.get("function", {}).get("name") == "edit":
                        try:
                            args = json.loads(tc["function"]["arguments"])
                        except json.JSONDecodeError:
                            args = {}
                        anchors = EDIT.findall(args.get("input", ""))
                        if not anchors or any(
                            (anchor(p, cwd), tag.upper()) not in seen
                            for p, tag in anchors
                        ):
                            m["weight"] = 0
                            break

        n_train = sum(
            1 for m in win_msgs if m["role"] == "assistant" and m.get("weight") == 1
        )
        if n_train == 0:
            dropped += 1
        else:
            chars = len(json.dumps(win_msgs, ensure_ascii=False)) + len(
                json.dumps(tools, ensure_ascii=False)
            )
            windows.append(
                {
                    "messages": win_msgs,
                    "tools": tools,
                    "meta": {
                        **record["meta"],
                        "id": f"{record['meta']['id']}-w{len(windows)}",
                        "n_train": n_train,
                        "est_tokens": chars // 3,
                    },
                }
            )
        cursor = end

    return windows, dropped


def export(
    inputs,
    encoder,
    out: Path,
    keep: int,
    val_fraction: float = 0.05,
    *,
    allow_web_search: bool = False,
    max_turn_tokens: int = 0,
    edit_validator: EditValidator | None = None,
    strip_ignored_args: bool = False,
    allow_bash_errors: bool = False,
    mask_bad_turns: bool = False,
    window_tokens: int = 0,
    max_windows: int = 0,
) -> dict:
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
                record, usage, grounded, looping, flags = trajectory(
                    row,
                    context,
                    events,
                    edit_validator=edit_validator,
                    strip_ignored_args=strip_ignored_args,
                    allow_bash_errors=allow_bash_errors,
                    mask_bad_turns=mask_bad_turns,
                )
                rendered = rendered_turns(encoder, record, usage)
            except ValueError as exc:
                write_row(traces, trace | {"error": str(exc), "assistant": []})
                counts["invalid_trajectory"] += 1
                continue
            write_row(
                traces,
                trace
                | record
                | {
                    "assistant": rendered,
                    "grounded": grounded,
                    "looping": looping,
                    "flags": flags,
                },
            )
            counts["stripped_args"] += flags["stripped_args"]
            # Masking keeps a web_search turn as untrained context instead of dropping the rollout.
            ws_ok = allow_web_search or mask_bad_turns or not flags["uses_web_search"]
            turn_tok_ok = (
                max_turn_tokens <= 0 or flags["max_turn_tokens"] <= max_turn_tokens
            )
            turn_defects_ok = mask_bad_turns or (
                flags["schema_ok"] and flags["edit_ok"]
            )
            if not turn_defects_ok and not flags["schema_ok"]:
                counts["drop_schema_invalid"] += 1
            if not turn_defects_ok and not flags["edit_ok"]:
                counts["drop_edit_invalid"] += 1
            counts["masked_turns"] += flags["masked_turns"]
            counts["rollouts_cut_at_handoff"] += flags["handoff_prefix"]
            counts["rollouts_with_masked_turns"] += bool(flags["masked_turns"])
            counts["rollouts_with_bash_errors"] += flags["bash_errors"]
            if flags["xml_leak"]:
                counts["drop_xml_leak"] += 1
            if not ws_ok:
                counts["drop_web_search"] += 1
            if not turn_tok_ok:
                counts["drop_max_turn_tokens"] += 1
            errors_ok = (
                mask_bad_turns or not flags["nonbash_errors"]
                if (allow_bash_errors or mask_bad_turns)
                else not row["tool_errors"]
            )
            good = (
                row["passed"]
                and errors_ok
                and grounded
                and not looping
                and turn_defects_ok
                and not flags["xml_leak"]
                and ws_ok
                and turn_tok_ok
            )
            bad = not row["passed"] or not errors_ok or looping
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
                emitted, w_dropped = window_record(record, window_tokens)
                if len(emitted) > 1 or w_dropped:
                    counts["windowed_records"] += 1
                counts["windows_dropped_ungrounded"] += w_dropped
                if max_windows and len(emitted) > max_windows:
                    # Evenly spaced, first and last kept: a long rollout must not outweigh many short ones.
                    counts["windows_capped"] += len(emitted) - max_windows
                    span = len(emitted) - 1
                    emitted = [
                        emitted[round(i * span / max(1, max_windows - 1))]
                        for i in range(max_windows)
                    ]
                dest_fh = val if task in val_tasks else sft
                dest_key = "val" if task in val_tasks else "sft"
                for win in emitted:
                    write_row(dest_fh, win)
                    counts[dest_key] += 1
                if window_tokens:
                    counts["windows_emitted"] += len(emitted)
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
        action="append",
        default=[],
        help="rollout run dir (repeat to combine)",
    )
    ap.add_argument(
        "--swe-run",
        type=Path,
        action="append",
        default=[],
        help="Docker SWE rollout run dir with contexts/ + harness/scores (repeat to combine)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument(
        "--allow-web-search",
        action="store_true",
        help="keep passing rollouts that called web_search",
    )
    ap.add_argument(
        "--max-turn-tokens",
        type=int,
        default=0,
        help="drop rollouts whose max single-turn output tokens exceed N (0: no cap)",
    )
    ap.add_argument(
        "--no-edit-validate",
        action="store_true",
        help="skip checking edit arguments with tools/edit-validate",
    )
    ap.add_argument(
        "--strip-ignored-args",
        action="store_true",
        help="drop arguments OMP ignores from read/glob/grep calls instead of rejecting the rollout",
    )
    ap.add_argument(
        "--allow-bash-errors",
        action="store_true",
        help="ignore isError on bash (failing test reproductions); other tool errors still disqualify",
    )
    ap.add_argument(
        "--mask-bad-turns",
        action="store_true",
        help="set weight=0 on assistant turns with schema, edit-validate, ungrounded-edit, web_search or non-bash tool-error defects instead of dropping the rollout",
    )
    ap.add_argument(
        "--window-tokens",
        type=int,
        default=0,
        help="slice passing rollouts longer than N est_tokens into request-anchored windows (0: no slicing)",
    )
    ap.add_argument(
        "--max-windows-per-rollout",
        type=int,
        default=0,
        help="keep at most N evenly spaced windows of one rollout, first and last included (0: no cap)",
    )
    ap.add_argument(
        "--fixture-prompt",
        type=Path,
        help="historical eval trajectory fixture mode; not public training data",
    )
    args = ap.parse_args()
    if (
        args.keep < 1
        or not 0 <= args.val_fraction < 1
        or args.max_windows_per_rollout < 0
    ):
        ap.error("invalid --keep, --val-fraction or --max-windows-per-rollout")
    if not args.run and not args.swe_run:
        ap.error("pass at least one --run or --swe-run")
    _, encoder = load()
    edit_validator = (
        EditValidator()
        if not args.no_edit_validate and EDIT_VALIDATE.exists()
        else None
    )
    source = (
        row
        for kind, path in (
            [("rft", r) for r in args.run] + [("swe", r) for r in args.swe_run]
        )
        for row in (
            fixture_inputs(path.resolve(), args.fixture_prompt)
            if kind == "rft" and args.fixture_prompt
            else run_inputs(path.resolve())
            if kind == "rft"
            else swe_run_inputs(path.resolve())
        )
    )
    try:
        summary = export(
            source,
            encoder,
            args.out,
            args.keep,
            args.val_fraction,
            allow_web_search=args.allow_web_search,
            max_turn_tokens=args.max_turn_tokens,
            edit_validator=edit_validator,
            strip_ignored_args=args.strip_ignored_args,
            allow_bash_errors=args.allow_bash_errors,
            mask_bad_turns=args.mask_bad_turns,
            window_tokens=args.window_tokens,
            max_windows=args.max_windows_per_rollout,
        )
    finally:
        if edit_validator is not None:
            edit_validator.close()
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
