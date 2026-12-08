#!/usr/bin/env python3
"""Rebuild request contexts the relay failed to capture, from the rollout's own OMP event stream.

Before swe/relay.py skipped tool-less requests, --capture-context recorded OMP's startup model probe instead of the
agent request. Under one OMP binary and config the agent request's system prompt and tool schemas do not depend on
the task, and its first user message is OMP's date/cwd system-reminder followed by the prompt that the event
stream records verbatim. This script takes system + tools from the run's correctly captured contexts (all of which
must agree), rebuilds the user message from events/<stem>.jsonl[.gz], and sets mutated_context when OMP handed off
(auto-compaction replaced the first user message) and then sent another request. It first proves the rebuild
reproduces every correctly captured user message exactly and that each captured mutated flag agrees with the
handoff rule. The only other mutation source seen is OMP's background-job status widget, a side request with its own
system prompt and tools that never touches the agent's context; with --write those captured flags are corrected
(marked "mutated_context_from": "events"). A disagreement the relay's recorded mutation cannot explain keeps
mutated_context=True. Rebuilt files carry "rebuilt": "events".

    python3 swe/rebuild_contexts.py RUN            # check only
    python3 swe/rebuild_contexts.py RUN --write    # check, then rewrite probe-only and side-request contexts
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

REMINDER = (
    "<system-reminder>\nToday: {date}; current working directory: '{cwd}'. "
    "Do not repeat this information in your reply.\n</system-reminder>"
)


def events_of(run: Path, stem: str) -> list[dict] | None:
    for ext, opener in ((".jsonl", open), (".jsonl.gz", gzip.open)):
        path = run / "events" / f"{stem}{ext}"
        if path.exists():
            with opener(path, "rt") as fh:
                return [json.loads(line) for line in fh if line.strip()]
    return None


def rebuild_user(events: list[dict]) -> dict:
    session = next(e for e in events if e.get("type") == "session")
    first = next(
        e["message"]
        for e in events
        if e.get("type") == "message_start" and e["message"].get("role") == "user"
    )
    reminder = REMINDER.format(date=session["timestamp"][:10], cwd=session["cwd"])
    return {
        "role": "user",
        "content": [{"type": "text", "text": reminder}, *first["content"]],
    }


def handed_off(events: list[dict]) -> bool:
    """True when OMP compacted the context (a handoff) and then sent another request on the replaced context."""
    start = next(
        (i for i, e in enumerate(events) if e.get("type") == "auto_compaction_start"),
        None,
    )
    return start is not None and any(
        e.get("type") == "turn_start" for e in events[start:]
    )


def side_request(ctx: dict) -> bool:
    """The relay's recorded first mutation is a request with a different system prompt and different tools."""
    m = ctx.get("mutation", {})
    return "system" in m and "tools" in m


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    good, bad = {}, []
    for rf in sorted((args.run / "results").glob("*.json")):
        if json.loads(rf.read_bytes()).get("status") != "ok":
            continue
        cp = args.run / "contexts" / rf.name
        ctx = json.loads(cp.read_bytes()) if cp.exists() else None
        if ctx and ctx["tools"] and not ctx.get("rebuilt"):
            good[rf.stem] = ctx
        elif not ctx or not ctx["tools"]:
            bad.append(rf.stem)
    if not good:
        sys.exit("no correctly captured context to take system + tools from")
    template = next(iter(good.values()))
    shared = {
        json.dumps([c["system"], c["tools"]], sort_keys=True) for c in good.values()
    }
    mutated = sum(c["mutated_context"] for c in good.values())
    if len(shared) != 1:
        sys.exit(
            f"{len(shared)} distinct system/tools among {len(good)} captured contexts; cannot rebuild"
        )
    user_mismatch, side, unexplained = [], [], []
    for s, c in good.items():
        events = events_of(args.run, s)
        if rebuild_user(events) != c["user"]:
            user_mismatch.append(s)
        elif handed_off(events) != c["mutated_context"]:
            (side if side_request(c) else unexplained).append(s)
    print(
        f"captured {len(good)} ({mutated} mutated): user rebuild matches {len(good) - len(user_mismatch)}, "
        f"mutated flag matches handoff {len(good) - len(user_mismatch) - len(side) - len(unexplained)}, "
        f"side-request false positives {len(side)}, unexplained {len(unexplained)} {unexplained[:3]}; "
        f"probe-only {len(bad)}"
    )
    if user_mismatch:
        sys.exit(f"rebuilt user message differs from capture for {user_mismatch[:5]}")
    if not args.write:
        return 0
    for s in side:  # a side request never touched the agent's context
        c = good[s] | {"mutated_context": False, "mutated_context_from": "events"}
        (args.run / "contexts" / f"{s}.json").write_text(
            json.dumps(c, ensure_ascii=False) + "\n"
        )
    for s in unexplained:  # conservative: these never become training positives
        c = good[s] | {"mutated_context": True}
        (args.run / "contexts" / f"{s}.json").write_text(
            json.dumps(c, ensure_ascii=False) + "\n"
        )
    written = 0
    for stem in bad:
        events = events_of(args.run, stem)
        if events is None:
            continue
        ctx = {
            "system": template["system"],
            "user": rebuild_user(events),
            "tools": template["tools"],
            "mutated_context": handed_off(events),
            "rebuilt": "events",
        }
        (args.run / "contexts" / f"{stem}.json").write_text(
            json.dumps(ctx, ensure_ascii=False) + "\n"
        )
        written += 1
    print(f"rebuilt {written} contexts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
