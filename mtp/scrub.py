"""Privacy scrub for MTP training sequences, applied to the chat messages and the captured prompt
(system text and tool schemas) before they are tokenized, so token ids, `turn` and `prefix_len`
come out of one render of the scrubbed text.

Rules, in order, over every string (tool-call arguments are decoded first):
  1. extract.scrub, the SFT scrubber: API keys and tokens, emails, tailnet names and addresses
  2. bullets of the owner's custom agents in the task tool's agent list are dropped
  3. markers from the privacy config (privacy.local.json, else privacy.example.json) are rewritten:
     home directory -> /home/user, username -> user, private hosts -> host.example,
     other custom agent names -> custom-agent, emails the gate would flag -> <EMAIL>,
     runs of `../` (paths out of the work directory) -> ../

Public harness text is left alone: the literal `agent://`, `history://`, `session://` and `ssh://`
schemes of the stock system prompt. `tools/privacy_audit.py` markers are the gate; `mtp/scan_seqs.py`
decodes finished sequences and runs them.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import extract  # noqa: E402
from privacy_audit import compile_markers, load_config, resolve_markers  # noqa: E402

REPLACE = {
    "home_path": "/home/user",
    "username": "user",
    "private_host": "host.example",
    "custom_agent": "custom-agent",
    "email": "<EMAIL>",
    "outside_repo_path": "../",
}


class Scrubber:
    def __init__(self, config: str | None = None) -> None:
        cfg, _ = load_config(config)
        markers = resolve_markers(cfg, ("public_markers",))
        compiled = compile_markers(markers)
        self.rules = [(n, compiled[n], r) for n, r in REPLACE.items() if n in compiled]
        agents = sorted(
            markers.get("custom_agent", {}).get("literals", []), key=len, reverse=True
        )
        self.bullets = (
            re.compile(
                r"^[-*] `(?:" + "|".join(map(re.escape, agents)) + r")`[^\n]*\n", re.M
            )
            if agents
            else None
        )
        self.counts: Counter = Counter()

    def text(self, s: str) -> str:
        s = extract.scrub(s, self.counts, None)
        if self.bullets:
            s, n = self.bullets.subn("", s)
            self.counts["custom_agent_bullet"] += n
        for name, c, repl in self.rules:

            def sub(m: re.Match, name=name, c=c, repl=repl) -> str:
                if c["ignore"] and c["ignore"].search(m.group(0)):
                    return m.group(0)
                self.counts[name] += 1
                return repl

            s = c["re"].sub(sub, s)
        return s

    def value(self, v):
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, list):
            return [self.value(i) for i in v]
        if isinstance(v, dict):
            return {k: self.value(i) for k, i in v.items()}
        return v

    def call(self, c: dict) -> dict:
        raw = c["function"]["arguments"]
        if not isinstance(raw, str):
            return {**c, "function": {**c["function"], "arguments": self.value(raw)}}
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            new = self.text(raw)
        else:
            scrubbed = self.value(args)
            new = raw if scrubbed == args else json.dumps(scrubbed, ensure_ascii=False)
        return {**c, "function": {**c["function"], "arguments": new}}

    def message(self, m: dict) -> dict:
        return {
            k: [self.call(c) for c in v]
            if k == "tool_calls"
            else v
            if k == "tool_call_id"
            else self.value(v)
            for k, v in m.items()
        }
