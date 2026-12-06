#!/usr/bin/env python3
"""Stage 2: extracted segments -> weighted SFT windows with current OMP prompts.

extract.py stays a faithful log conversion; every training policy lives here:

- Teachers: only assistant turns from TEACHERS are trained; other turns stay as
  context (weight 0). Segments with no trainable turn are dropped.
- Errors: a turn whose tool call returned an error is context only; the turn
  after it (the recovery) stays trained and is up-weighted when sampling.
- Validity: every tool call is checked against the tool schemas the current
  OMP build sends for that agent type (data/prompts, see
  tools/capture_prompts.py) and hashline `edit` inputs go through OMP's own
  parser (tools/edit-validate). An invalid call makes its turn context only.
  Before checking, calls are rewritten where the old shape has an exact
  current equivalent (normalize_call): null optionals dropped, `i` dropped
  where the tool has none, bash `cwd` folded into `cd DIR && ...`.
- Intent: segments whose calls all carry `i` get the intent-tracing prompt
  variant; every other segment gets the plain variant with `i` stripped.
- Prompts: each window gets the captured system prompt and tools for its agent
  type and intent variant, with the session's cwd and local start date filled
  into the date/cwd reminder OMP prepends to the first user turn.
- Windows: segments are cut into windows of 16-32k estimated tokens (prompt
  included). Each trained turn appears in exactly one window; later windows keep
  the first user turn plus some preceding turns as weight-0 context. Like OMP's
  context rollover, every window also shows the latest genuine user message
  before its context (carried over from an earlier segment of the session when
  the segment opens at a compaction) and at least the block right before its
  first trained turn; a window with no room for both is dropped, so no trained
  turn ever answers a request or tool result the window does not show.
- Window context: a window whose context calls a tool missing from its prompt's
  tools (retired tools such as hub, yield, context_notes) is dropped, so the model
  never sees calls it cannot make. A trained edit whose hashline tags
  (`[PATH#TAG]`) appear nowhere earlier in the window is context only in that
  window: training on it would teach the model to invent tags it cannot see.
- Sampling: --main-share sets the share of main-agent windows in both splits.
  Output lines are shuffled, so consecutive records rarely share a session.
- Holdout: session groups (a session plus its subagents) that touch omp-lora
  (cwd or tool arguments) are excluded everywhere, so eval tasks never leak.
  Groups that started in the last --val-days days form the validation pool.
- Environment (`--env-filter`, on by default; `--no-env-filter` reproduces v3): the teachers' own
  environment must not become behavior. A trained turn whose text or calls mention `ssh://`,
  `skill://`, an OMP-internal `.omp` path, or a private host (the privacy config's `env_hosts`
  and ssh aliases) is context only; so is a trained `todo` call. A window is dropped when any assistant
  call in it, trained or not, touches one of those, since showing them teaches that they exist.
  Trained `eval` turns are kept only in windows where eval is at most --eval-max-share of the
  assistant turns, and at most --eval-cap per window. Each reason is counted in manifest.json.
- Home (`--anonymize-home`, on by default): the owner's home directories become `~` in every
  message, call argument, and the session cwd; inside a quoted string of call arguments they
  become /home/user instead, because `~` does not expand in quotes (shell, Python, JS).

Output: data/sft/{train,val}.jsonl, one OpenAI-format record per window with
`messages` (assistant messages carry `weight` 0/1), `tools`, and `meta`;
data/sft/manifest.json holds the counts behind every decision.
"""

from __future__ import annotations

import argparse
import glob
import heapq
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
from privacy_audit import load_config  # noqa: E402

# Owner-specific names (teacher models, sessions dir, time zone, home directories, private hosts) live in
# the privacy config: privacy.local.json, else privacy.example.json.
PRIVACY, _ = load_config()
SESSIONS = Path(PRIVACY["sessions_dir"]).expanduser()
EDIT_VALIDATE = ROOT / "tools/edit-validate/target/release/edit-validate"
TEACHERS = frozenset(PRIVACY["teachers"])
HOLDOUT_MARK = "omp-lora"
EDIT_TAG = re.compile(r"^\[[^\]\n]*#([0-9A-Fa-f]{4})\]", re.M)  # file headers in an edit input
SEEN_TAG = re.compile(r"#([0-9A-Fa-f]{4})\b")  # tags as read, grep and edit results print them
LOCAL_TZ = ZoneInfo(PRIVACY["timezone"])  # OMP stamps the reminder with the local date
# Measured with the Qwen4 tokenizer (llama-server /tokenize): 12.7M chars of segment
# text -> 4.2M tokens on a part-00007 sample. Prompts tokenize denser (system 4.1,
# tools 3.7 chars/token), so 3.0 slightly overestimates window size.
CHARS_PER_TOKEN = 3.0
MSG_OVERHEAD = 8  # chat-template tokens per message
SESSION_TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z)_")


# ---------------------------------------------------------------- inputs

def load_prompts(prompt_dir: Path) -> dict[tuple[str, str], dict]:
    prompts = {}
    for f in prompt_dir.glob("*/*.json"):
        rec = json.loads(f.read_text())
        rec["tool_schemas"] = {t["function"]["name"]: t["function"].get("parameters", {}) for t in rec["tools"]}
        rec["prompt_chars"] = len(rec["system"]) + len(json.dumps(rec["tools"])) + len(rec.get("user_prefix") or "")
        prompts[(f.parent.name, rec["agent"])] = rec
    if not prompts:
        raise SystemExit(f"no captured prompts under {prompt_dir}; run tools/capture_prompts.py capture")
    return prompts


def session_group(source: str) -> tuple[str, datetime]:
    """Group id (parent session file stem) and its UTC start, from the session filename."""
    group = source.split("/")[1].removesuffix(".jsonl")
    m = SESSION_TS.match(group)
    return group, datetime.strptime(m.group(1), "%Y-%m-%dT%H-%M-%S-%fZ").replace(tzinfo=timezone.utc)


def agent_type(source: str, subagent: bool) -> str | None:
    if not subagent:
        return "main"
    try:
        with open(SESSIONS / source) as fh:
            for _, line in zip(range(40), fh):
                if '"session_init"' in line:
                    return json.loads(line).get("agent")
    except FileNotFoundError:
        pass
    return None


# ---------------------------------------------------------------- validation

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
    """Validate the JSON Schema subset OMP tool parameters use."""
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
    if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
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

    def __init__(self):
        if not EDIT_VALIDATE.exists():
            raise SystemExit(f"missing {EDIT_VALIDATE}; run: cargo build --release --manifest-path tools/edit-validate/Cargo.toml")
        self.proc = subprocess.Popen([str(EDIT_VALIDATE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def error(self, text: str, cwd: str) -> str | None:
        self.proc.stdin.write(json.dumps({"id": 0, "input": text, "cwd": cwd}) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        return None if resp["ok"] else resp["error"]


def call_args(call: dict):
    try:
        return json.loads(call["function"]["arguments"] or "{}")
    except json.JSONDecodeError:
        return None


def normalize_call(call: dict, schemas: dict) -> dict:
    """Rewrite argument shapes the current schema expresses differently, without changing the call:
    drop null optionals (strict-mode padding OMP ignores), drop the intent field `i` where the tool
    has none, and fold the removed bash `cwd` parameter into the command as `cd DIR && ...`."""
    name = call["function"]["name"]
    schema = schemas.get(name)
    args = call_args(call) if schema is not None else None
    if not isinstance(args, dict):
        return call
    props, required = schema.get("properties", {}), schema.get("required", [])
    new = {k: v for k, v in args.items() if v is not None or k in required}
    if "i" not in props:
        new.pop("i", None)
    if name == "bash" and "cwd" in new and "cwd" not in props and isinstance(new.get("command"), str):
        cwd = new.pop("cwd")
        if isinstance(cwd, str) and cwd:
            rest = cwd[2:] if cwd == "~" or cwd.startswith("~/") else None  # keep ~ unquoted so it expands
            target = shlex.quote(cwd) if rest is None else "~" + (f"/{shlex.quote(rest)}" if rest else "")
            new["command"] = f"cd {target} && {new['command']}"
    if new == args:
        return call
    return {**call, "function": {**call["function"], "arguments": json.dumps(new, ensure_ascii=False)}}


def call_error(call: dict, schemas: dict, cwd: str, editor: EditValidator) -> str | None:
    """Why a historical tool call would be invalid against the current build, or None."""
    name = call["function"]["name"]
    if name not in schemas:
        return f"unknown tool {name}"
    try:
        args = json.loads(call["function"]["arguments"] or "{}")
    except json.JSONDecodeError:
        return "arguments not JSON"
    if err := schema_error(schemas[name], args):
        return f"{name} schema {err}"
    if name == "edit" and (err := editor.error(args["input"], cwd)):
        return "edit parse"
    return None


# ---------------------------------------------------------------- pass 1: analyze

def message_text(m: dict) -> str:
    """Content plus call arguments: everywhere a hashline tag can become visible to the model."""
    text = m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content") or "")
    return text + "".join(c["function"]["arguments"] for c in m.get("tool_calls", []))

def edit_tags(m: dict) -> set[str]:
    """Hashline tags the message's edit calls anchor to."""
    tags = set()
    for c in m.get("tool_calls", []):
        if c["function"]["name"] == "edit" and isinstance(args := call_args(c), dict):
            tags.update(EDIT_TAG.findall(args.get("input", "")))
    return tags



class EnvFilter:
    """Finds the owner's environment in text: ssh:// and skill:// paths, OMP-internal `.omp` paths,
    and private hosts. `first(text)` names the marker that occurs first, or None."""

    def __init__(self, hosts: list[str]):
        names = "|".join(re.escape(h) for h in sorted(hosts, key=len, reverse=True))
        self.rx = re.compile("|".join([
            r"(?P<ssh>ssh://)",
            r"(?P<skill>skill://)",
            r"(?P<omp_agent>\.omp\b)",
            rf"(?P<host>(?<!\w)(?:{names})(?!\w)|\.ts\.net\b)",
        ]))

    def first(self, text: str) -> str | None:
        m = self.rx.search(text)
        return m.lastgroup if m else None

    def call(self, m: dict) -> str | None:
        """Marker in the tool calls (names and arguments) of an assistant message."""
        calls = m.get("tool_calls")
        return self.first("\n".join(c["function"]["name"] + " " + c["function"]["arguments"] for c in calls)) if calls else None


def private_hosts() -> list[str]:
    """The config's `env_hosts` plus every non-wildcard `Host` alias of its `auto_seed.ssh_config` that is
    not in `env_host_skip` (ordinary words)."""
    hosts = set(PRIVACY.get("env_hosts", []))
    skip = set(PRIVACY.get("env_host_skip", []))
    if ssh := PRIVACY.get("auto_seed", {}).get("ssh_config"):
        config = Path(ssh).expanduser()
        if config.exists():
            for line in config.read_text().splitlines():
                if m := re.match(r"\s*Host\s+(.+)", line):
                    hosts.update(n for n in m.group(1).split() if not set("*?!") & set(n) and n not in skip)
    return sorted(hosts)


def home_patterns() -> tuple[re.Pattern, re.Pattern]:
    """(plain, code): the owner's home directories; `code` also captures a quote right before one."""
    homes = {os.path.expanduser("~"), *PRIVACY.get("home_paths", [])}
    names = "|".join(re.escape(h.rstrip("/")) for h in sorted(homes, key=len, reverse=True) if h.rstrip("/"))
    home = rf"(?:{names})(?![\w-])"
    return re.compile(home), re.compile(rf"(?P<q>['\"`]?){home}")


def scrub_home(x, plain: re.Pattern, code: re.Pattern):
    """Replace the home directory with `~` in every string of a record. Tool-call arguments are
    parsed first: a home path that follows a quote inside them becomes /home/user."""
    def in_code(v):
        if isinstance(v, str):
            return code.sub(lambda m: m["q"] + "/home/user" if m["q"] else "~", v)
        if isinstance(v, list):
            return [in_code(i) for i in v]
        if isinstance(v, dict):
            return {k: in_code(i) for k, i in v.items()}
        return v

    def call(c: dict) -> dict:
        raw = c["function"]["arguments"]
        if not plain.search(raw):
            return c
        try:
            new = json.dumps(in_code(json.loads(raw)), ensure_ascii=False)
        except json.JSONDecodeError:
            new = plain.sub("~", raw)
        return {**c, "function": {**c["function"], "arguments": new}}

    if isinstance(x, str):
        return plain.sub("~", x)
    if isinstance(x, list):
        return [scrub_home(i, plain, code) for i in x]
    if isinstance(x, dict):
        out = {k: scrub_home(v, plain, code) for k, v in x.items() if k != "tool_calls"}
        if "tool_calls" in x:
            out["tool_calls"] = [call(c) for c in x["tool_calls"]]
        return out
    return x


def tokens(m: dict) -> int:
    n = len(m["content"]) if isinstance(m.get("content"), str) else len(json.dumps(m.get("content") or ""))
    n += len(m.get("reasoning_content") or "")
    n += sum(len(c["function"]["name"]) + len(c["function"]["arguments"]) for c in m.get("tool_calls", []))
    return math.ceil(n / CHARS_PER_TOKEN) + MSG_OVERHEAD


def touches_holdout(seg: dict) -> bool:
    if HOLDOUT_MARK in (seg.get("cwd") or ""):
        return True
    return any(HOLDOUT_MARK in c["function"]["arguments"]
               for m in seg["messages"] if m["role"] == "assistant" for c in m.get("tool_calls", []))


def plan_windows(seg_id: str, msgs: list[dict], weights: list[int], toks: list[int], prompt_tokens: int,
                 lo: int, hi: int, ctx_frac: float, carry_tokens: int | None = None) -> list[tuple]:
    """(request, ctx_start, train_start, end) message ranges after the anchor message 0.

    Every window shows the latest genuine user message before its context (`request`: its index,
    -1 for `carry_tokens`' message from an earlier segment, None when the anchor or the context
    already holds it) and at least the block right before its first trained block, the way OMP's
    context rollover keeps the latest request plus a recent tail. A window that cannot fit both
    is dropped (request None, ctx_start -1)."""
    # Blocks start at a non-tool message and absorb the tool results that follow.
    starts = [i for i in range(1, len(msgs)) if msgs[i]["role"] != "tool"]
    bounds = list(zip(starts, starts[1:] + [len(msgs)]))
    btok = [sum(toks[a:b]) for a, b in bounds]
    req, last = [], None  # req[j]: latest genuine user block before block j
    for j, (s, _) in enumerate(bounds):
        req.append(last)
        if msgs[s]["role"] == "user" and not msgs[s].get("source"):
            last = j
    rng = random.Random(seg_id)
    fixed = prompt_tokens + toks[0]
    windows, pos = [], 0
    while pos < len(bounds):
        budget = rng.randint(lo, hi) - fixed
        r = req[pos]
        need = btok[r] if r is not None else (carry_tokens or 0)
        ctx, a = 0, pos
        while a > 0 and (ctx + btok[a - 1] <= budget * ctx_frac or a == pos):
            a -= 1
            ctx += btok[a]
        if r is not None and a <= r:
            need = 0
        used, end = ctx + need, pos
        while end < len(bounds) and (end == pos or used + btok[end] <= budget):
            used += btok[end]
            end += 1
        if any(weights[i] for i in range(bounds[pos][0], bounds[end - 1][1])):
            if used > hi - fixed:
                windows.append((None, -1, bounds[pos][0], bounds[end - 1][1]))
            else:
                request = None if not need else (bounds[r][0] if r is not None else -1)
                windows.append((request, bounds[a][0], bounds[pos][0], bounds[end - 1][1]))
        pos = end
    return windows


def analyze_shard(job: tuple[str, dict]) -> tuple[list[dict], Counter, dict[str, bool]]:
    path, cfg = job
    prompts = cfg["prompts"]
    env = EnvFilter(cfg["private_hosts"]) if cfg["env_filter"] else None
    editor = EditValidator()
    stats: Counter = Counter()
    groups_touch: dict[str, bool] = {}
    out = []
    # Latest genuine user message per session, carried into its later segments: after a context
    # rollover OMP keeps the latest request even when it falls before the retained tail.
    last_request: dict[str, dict] = {}
    with open(path, "rb") as fh:
        while True:
            offset = fh.tell()
            line = fh.readline()
            if not line:
                break
            seg = json.loads(line)
            stats["segments"] += 1
            group, start = session_group(seg["source"])
            touch = touches_holdout(seg)
            groups_touch[group] = groups_touch.get(group, False) or touch
            agent = agent_type(seg["source"], seg["subagent"])
            msgs = seg["messages"]
            session = seg["id"].rsplit(":", 1)[0]
            carry = None if not msgs or not msgs[0].get("source") else last_request.get(session)
            for m in reversed(msgs):
                if m["role"] == "user" and not m.get("source"):
                    last_request[session] = {"role": "user", "content": m["content"]}
                    break
            calls = [c for m in msgs if m["role"] == "assistant" for c in m.get("tool_calls", [])]
            # Intent prompts only when every call to a tool that requires `i` carries it; any other
            # segment uses the plain variant with `i` stripped, so mixed sessions keep their turns.
            intent_prompt = prompts.get(("intent", agent))
            needs_i = {n for n, s in intent_prompt["tool_schemas"].items() if "i" in s.get("required", [])} if intent_prompt else set()
            labeled = [isinstance(a := call_args(c), dict) and "i" in a for c in calls if c["function"]["name"] in needs_i]
            variant = "intent" if labeled and all(labeled) else "plain"
            prompt = prompts.get((variant, agent))
            if prompt is None:
                stats[f"drop_segment_no_prompt:{agent}"] += 1
                continue
            if not msgs or msgs[0]["role"] != "user":
                stats["drop_segment_no_anchor"] += 1
                continue
            errored = {m["tool_call_id"] for m in msgs if m["role"] == "tool" and m.get("is_error")}
            weights, flags = [0] * len(msgs), [0] * len(msgs)  # flags: 1 edit, 2 recovery
            after_error = False
            for i, m in enumerate(msgs):
                if m["role"] == "tool":
                    after_error = after_error or m.get("is_error", False)
                    continue
                if m["role"] != "assistant":
                    continue
                recovery, after_error = after_error, False
                stats["assistant_turns"] += 1
                if not m.get("train", True):
                    stats["ctx_replay"] += 1
                    continue
                if m.get("model") not in TEACHERS:
                    stats["ctx_non_teacher"] += 1
                    continue
                tcalls = [normalize_call(c, prompt["tool_schemas"]) for c in m.get("tool_calls", [])]
                if any(c["id"] in errored for c in tcalls):
                    stats["ctx_errored_call"] += 1
                    continue
                errs = [e for c in tcalls if (e := call_error(c, prompt["tool_schemas"], seg.get("cwd") or "/", editor))]
                if errs:
                    stats["ctx_invalid_call"] += 1
                    for e in errs:
                        stats["invalid:" + re.sub(r"\$\S*: |'.*?' |\d+", "", e)[:80]] += 1
                    continue
                if env and (marker := env.first(message_text(m)) or ("todo" if any(c["function"]["name"] == "todo" for c in tcalls) else None)):
                    stats[f"ctx_env:{marker}"] += 1
                    continue
                weights[i] = 1
                flags[i] = (1 if any(c["function"]["name"] == "edit" for c in tcalls) else 0) | (2 if recovery else 0)
                stats["trained_turns"] += 1
                stats[f"trained_by:{m['model']}"] += 1
                stats["trained_recovery"] += bool(recovery)
                stats["trained_edit"] += flags[i] & 1
            if not any(weights):
                stats["drop_segment_no_trainable"] += 1
                continue
            toks = [tokens(m) for m in msgs]
            ptok = math.ceil(prompt["prompt_chars"] / CHARS_PER_TOKEN)
            windows = []
            names = prompt["tool_schemas"]
            unknown = [m["role"] == "assistant" and any(c["function"]["name"] not in names for c in m.get("tool_calls", []))
                       for m in msgs]
            seen = [set(SEEN_TAG.findall(message_text(m))) for m in msgs]
            anchored = [edit_tags(m) if weights[i] else set() for i, m in enumerate(msgs)]
            call_env = [env.call(m) if env and m["role"] == "assistant" else None for m in msgs]
            is_eval = [m["role"] == "assistant" and any(c["function"]["name"] == "eval" for c in m.get("tool_calls", [])) for m in msgs]
            carry_tokens = tokens(carry) if carry else None
            for r, a, c, b in plan_windows(seg["id"], msgs, weights, toks, ptok, cfg["min_tokens"], cfg["max_tokens"],
                                           cfg["ctx_frac"], carry_tokens):
                if a < 0:
                    stats["drop_window_no_room_for_request"] += 1
                    continue
                rtok = 0 if r is None else carry_tokens if r < 0 else toks[r]
                est = ptok + toks[0] + rtok + sum(toks[a:b])
                if est > cfg["max_tokens"] * 1.25:
                    stats["drop_window_oversize"] += 1
                    continue
                if any(unknown[a:b]):
                    stats["drop_window_unknown_tool"] += 1
                    continue
                if hit := next((k for k in call_env[a:b] if k), None):
                    stats[f"drop_window_env_call:{hit}"] += 1
                    continue
                visible, ctx_only, f = set(seen[0]) | (set(seen[r]) if r is not None and r >= 0 else set()), [], 0
                for i in range(a, b):
                    if i >= c and weights[i]:
                        if anchored[i] - visible:
                            ctx_only.append(i)
                        else:
                            f |= flags[i]
                    visible |= seen[i]
                stats["window_ctx_ungrounded_edit"] += len(ctx_only)
                if env:
                    # eval is the teachers' heavy-scripting tool: keep it as an occasional one
                    trained_eval = [i for i in range(c, b) if weights[i] and is_eval[i] and i not in ctx_only]
                    if sum(is_eval[a:b]) > cfg["eval_max_share"] * sum(m["role"] == "assistant" for m in msgs[a:b]):
                        demoted, reason = trained_eval, "window_ctx_eval_share"
                    else:
                        demoted, reason = trained_eval[cfg["eval_cap"]:], "window_ctx_eval_cap"
                    ctx_only.extend(demoted)
                    stats[reason] += len(demoted)
                n_train = sum(weights[c:b]) - len(ctx_only)
                if not n_train:
                    stats["drop_window_no_trainable"] += 1
                    continue
                stats["window_with_request" if r is None or r >= 0 else "window_with_carried_request"] += r is not None
                windows.append({"req": r, "ctx": a, "train": c, "end": b, "est_tokens": est, "edit": bool(f & 1),
                                "recovery": bool(f & 2), "n_train": n_train, "ctx_only": ctx_only})
            stats[f"segments_kept:{variant}"] += 1
            out.append({"file": path, "offset": offset, "id": seg["id"], "group": group, "start": start.timestamp(),
                        "agent": agent, "variant": variant, "touch": touch,
                        "weights": "".join(map(str, weights)), "windows": windows,
                        "carry": carry if any(w["req"] == -1 for w in windows) else None})
    editor.proc.stdin.close()
    editor.proc.wait()
    return out, stats, groups_touch


# ---------------------------------------------------------------- pass 2: emit

def fill(text: str, cwd: str, start: float) -> str:
    date = datetime.fromtimestamp(start, LOCAL_TZ).strftime("%Y-%m-%d")
    return text.replace("{{CWD}}", cwd).replace("{{DATE}}", date)


def render(seg: dict, info: dict, win: dict, prompt: dict, split: str) -> dict:
    msgs, weights = seg["messages"], info["weights"]
    cwd = seg.get("cwd") or "/"
    anchor = msgs[0]["content"]
    if prompt.get("user_prefix"):
        anchor = [{"type": "text", "text": fill(prompt["user_prefix"], cwd, info["start"])}, {"type": "text", "text": anchor}]
    out = [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": anchor}]
    if win["req"] is not None:
        out.append(dict(info["carry"]) if win["req"] < 0 else {"role": "user", "content": msgs[win["req"]]["content"]})
    for i in range(win["ctx"], win["end"]):
        m = msgs[i]
        if m["role"] == "assistant":
            rec = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                rec["reasoning_content"] = m["reasoning_content"]
            if m.get("tool_calls"):
                rec["tool_calls"] = [normalize_call(c, prompt["tool_schemas"]) for c in m["tool_calls"]]
            rec["weight"] = int(i >= win["train"] and weights[i] == "1" and i not in win["ctx_only"])
        elif m["role"] == "tool":
            rec = {"role": "tool", "tool_call_id": m["tool_call_id"], "name": m["name"], "content": m["content"]}
        else:
            rec = {"role": m["role"], "content": m["content"]}
        out.append(rec)
    teachers = sorted({msgs[i].get("model") for i in range(win["train"], win["end"])
                       if weights[i] == "1" and i not in win["ctx_only"]})
    return {
        "messages": out,
        "tools": prompt["tools"],
        "meta": {"id": info["id"], "window": [win["ctx"], win["train"], win["end"]], "request": win["req"], "split": split, "cwd": cwd,
                 "agent": info["agent"], "variant": info["variant"], "group": info["group"],
                 "omp_version": prompt["omp_version"], "teachers": teachers, "n_train": win["n_train"],
                 "est_tokens": win["est_tokens"], "edit": win["edit"], "recovery": win["recovery"]},
    }


def weighted_sample(items: list, weight, k: int, rng: random.Random) -> list:
    """k items without replacement, P proportional to weight (Efraimidis-Spirakis)."""
    return [it for _, it in heapq.nlargest(k, ((rng.random() ** (1 / weight(it)), it) for it in items), key=lambda x: x[0])]


def sample_split(items: list, weight, k: int, main_share: float | None, rng: random.Random) -> list:
    """weighted_sample, with main-agent windows drawn to `main_share` of k when set."""
    if main_share is None:
        return weighted_sample(items, weight, k, rng)
    main = [it for it in items if it[0]["agent"] == "main"]
    sub = [it for it in items if it[0]["agent"] != "main"]
    k_main = min(len(main), round(k * main_share))
    return weighted_sample(main, weight, k_main, rng) + weighted_sample(sub, weight, k - k_main, rng)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", action="extend", nargs="+", default=None,
                    help="segment dir from extract.py; repeat to merge machines (default: data/segments). "
                         "A session present in several dirs is kept from the first one listed.")
    ap.add_argument("--prompts", default="", help="captured prompt dir (default: data/prompts/omp-<installed version>)")
    ap.add_argument("--out", default=str(ROOT / "data/sft"))
    ap.add_argument("--n-train", type=int, default=40000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--val-days", type=float, default=14)
    ap.add_argument("--min-tokens", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--ctx-frac", type=float, default=0.25, help="share of a later window spent on weight-0 preceding turns")
    ap.add_argument("--edit-bonus", type=float, default=2.0)
    ap.add_argument("--recovery-bonus", type=float, default=2.0)
    ap.add_argument("--main-share", type=float, default=None,
                    help="share of main-agent windows in each split (default: as sampled)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--env-filter", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the teachers' own environment (ssh://, skill://, .omp paths, private hosts, todo, "
                         "heavy eval use) out of the trained turns; --no-env-filter reproduces v3")
    ap.add_argument("--eval-cap", type=int, default=1, help="trained eval turns kept per window (env filter)")
    ap.add_argument("--eval-max-share", type=float, default=0.25,
                    help="windows where eval is a larger share of assistant turns train no eval turn (env filter)")
    ap.add_argument("--anonymize-home", action=argparse.BooleanOptionalAction, default=True,
                    help="replace the owner's home directory with ~ in every message")
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    args = ap.parse_args()

    if args.prompts:
        prompt_dir = Path(args.prompts)
    else:
        version = subprocess.run(["omp", "--version"], capture_output=True, text=True, check=True).stdout.strip().split("/")[-1]
        prompt_dir = ROOT / "data/prompts" / f"omp-{version}"
    prompts = load_prompts(prompt_dir)
    seg_dirs = args.segments or [str(ROOT / "data/segments")]
    dir_of = {s: i for i, d in enumerate(seg_dirs) for s in glob.glob(os.path.join(d, "*.jsonl"))}
    shards = sorted(dir_of, key=lambda s: (dir_of[s], s))
    if args.limit_shards:
        shards = shards[: args.limit_shards]
    cfg = {"prompts": prompts, "min_tokens": args.min_tokens, "max_tokens": args.max_tokens, "ctx_frac": args.ctx_frac,
           "env_filter": args.env_filter, "private_hosts": private_hosts(), "eval_cap": args.eval_cap,
           "eval_max_share": args.eval_max_share}
    home = home_patterns() if args.anonymize_home else None

    t0 = time.time()
    infos, stats, touched = [], Counter(), defaultdict(bool)
    with Pool(args.workers) as pool:
        for out, st, gt in pool.imap_unordered(analyze_shard, [(s, cfg) for s in shards]):
            infos.extend(out)
            stats.update(st)
            for g, t in gt.items():
                touched[g] |= t
    if len(seg_dirs) > 1:
        first: dict[str, int] = {}
        for info in infos:
            first[info["group"]] = min(first.get(info["group"], len(seg_dirs)), dir_of[info["file"]])
        kept = [info for info in infos if dir_of[info["file"]] == first[info["group"]]]
        stats["segments_dropped_duplicate_session"] = len(infos) - len(kept)
        infos = kept
    # Workers finish in any order; sampling below must see the same sequence every run.
    infos.sort(key=lambda i: (i["file"], i["offset"]))
    print(f"pass 1: {len(shards)} shards, {len(infos)} segments kept in {time.time() - t0:.0f}s", flush=True)

    latest = max(i["start"] for i in infos)
    cutoff = latest - timedelta(days=args.val_days).total_seconds()
    pools: dict[str, list] = {"train": [], "val": []}
    groups = {"holdout_excluded": set(), "train": set(), "val": set()}
    for info in infos:
        if touched[info["group"]]:
            groups["holdout_excluded"].add(info["group"])
            stats["windows_excluded_omp_lora"] += len(info["windows"])
            continue
        split = "val" if info["start"] >= cutoff else "train"
        groups[split].add(info["group"])
        pools[split].extend((info, w) for w in info["windows"])

    # One stream per split, so adding training data never reshuffles the validation sample.
    rngs = {split: random.Random(f"{args.seed}:{split}") for split in ("train", "val")}
    def score(item):
        w = item[1]
        return 1 + args.edit_bonus * w["edit"] + args.recovery_bonus * w["recovery"]
    picked = {
        "train": sample_split(pools["train"], score, args.n_train, args.main_share, rngs["train"]),
        "val": sample_split(pools["val"], lambda _: 1.0, args.n_val, args.main_share, rngs["val"]),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Counter] = {}
    for split, items in picked.items():
        # Render in file order (one sequential pass over the shards), then write the lines shuffled.
        items.sort(key=lambda it: (it[0]["file"], it[0]["offset"], it[1]["train"]))
        sm = summary[split] = Counter()
        handle, cur_file, cur_off, seg = None, None, None, None
        tmp = out_dir / f".{split}.sorted.jsonl"
        offsets = []
        with open(tmp, "wb") as fo:
            for info, win in items:
                if info["file"] != cur_file:
                    if handle:
                        handle.close()
                    handle, cur_file, cur_off = open(info["file"], "rb"), info["file"], None
                if info["offset"] != cur_off:
                    handle.seek(info["offset"])
                    seg, cur_off = json.loads(handle.readline()), info["offset"]
                rec = render(seg, info, win, prompts[(info["variant"], info["agent"])], split)
                if home:
                    rec = scrub_home(rec, *home)
                offsets.append(fo.tell())
                fo.write((json.dumps(rec, ensure_ascii=False) + "\n").encode())
                sm["windows"] += 1
                sm["trained_turns"] += win["n_train"]
                sm["est_tokens"] += win["est_tokens"]
                sm["edit_windows"] += win["edit"]
                sm["recovery_windows"] += win["recovery"]
                sm[f"agent:{info['agent']}"] += 1
                sm[f"variant:{info['variant']}"] += 1
        if handle:
            handle.close()
        rngs[split].shuffle(offsets)
        with open(tmp, "rb") as fi, open(out_dir / f"{split}.jsonl", "wb") as fo:
            for off in offsets:
                fi.seek(off)
                fo.write(fi.readline())
        tmp.unlink()

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "args": vars(args), "prompt_dir": str(prompt_dir), "teachers": sorted(TEACHERS),
        "val_cutoff_utc": datetime.fromtimestamp(cutoff, timezone.utc).isoformat(),
        "groups": {k: len(v) for k, v in groups.items()},
        "pool_windows": {k: len(v) for k, v in pools.items()},
        "selected": {k: dict(sorted(v.items())) for k, v in summary.items()},
        "analysis": dict(sorted(stats.items())),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in ("groups", "pool_windows", "selected")}, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
