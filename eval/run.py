#!/usr/bin/env python3
"""Run the OMP agentic eval against one model and score it.

Each task gets a fresh working directory, one headless `omp -p --mode json`
run, then its deterministic check. Results land in <out>/results.jsonl with a
Markdown summary beside them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tasks import TASKS, Task  # noqa: E402
from tasks_hard import HARD_TASKS  # noqa: E402

SUITES = {"core": TASKS, "hard": HARD_TASKS, "all": TASKS + HARD_TASKS}

OMP_FLAGS = [
    "-p",
    "--mode",
    "json",
    "--no-skills",
    "--no-rules",
    "--no-context-files",
    "--no-extensions",
    "--no-title",
    "--approval-mode",
    "yolo",
]
# lean: six core tools, no LSP; full: OMP's default built-in tool set.
HARNESS_FLAGS = {
    "lean": ["--no-lsp", "--tools", "read,grep,glob,edit,write,bash"],
    "full": [],
}


def materialize(task: Task, wd: Path) -> None:
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    for rel, content in task.files.items():
        p = wd / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    if task.setup:
        task.setup(wd)


def final_answer(events: list[dict]) -> str:
    for ev in reversed(events):
        if ev.get("type") == "message_end" and ev["message"].get("role") == "assistant":
            texts = [
                b.get("text", "")
                for b in ev["message"].get("content", [])
                if b.get("type") == "text"
            ]
            if any(t.strip() for t in texts):
                return "\n".join(texts)
    return ""


def metrics(events: list[dict]) -> dict:
    tools, errors = Counter(), Counter()
    turns = out_tokens = 0
    stop = None
    for ev in events:
        if ev.get("type") == "tool_execution_end":
            tools[ev["toolName"]] += 1
            if ev.get("isError"):
                errors[ev["toolName"]] += 1
        elif (
            ev.get("type") == "message_end" and ev["message"].get("role") == "assistant"
        ):
            turns += 1
            out_tokens += (ev["message"].get("usage") or {}).get("output", 0)
            stop = ev["message"].get("stopReason")
    return {
        "turns": turns,
        "tool_calls": sum(tools.values()),
        "tool_errors": sum(errors.values()),
        "tools": dict(tools),
        "errors_by_tool": dict(errors),
        "output_tokens": out_tokens,
        "last_stop": stop,
    }


def omp_command(
    prompt: str,
    wd: Path,
    sessions: Path,
    *,
    profile: str,
    model: str,
    harness: str,
    max_time: int,
    thinking: str = "",
) -> list[str]:
    return [
        "omp",
        *(["--profile", profile] if profile else []),
        "--model",
        model,
        *OMP_FLAGS,
        *HARNESS_FLAGS[harness],
        *(["--max-time", str(max_time)] if max_time else []),
        "--cwd",
        str(wd),
        "--session-dir",
        str(sessions),
        *(["--thinking", thinking] if thinking else []),
        prompt,
    ]


def drive_omp(
    prompt: str,
    wd: Path,
    events_path: Path,
    sessions: Path,
    *,
    profile: str,
    model: str,
    harness: str,
    max_time: int,
    thinking: str = "",
    env: dict | None = None,
    kill_group: bool = False,
    launcher: tuple[str, ...] = (),
) -> dict:
    """One headless OMP run in `wd`; its JSON events stream to `events_path`.

    Returns exit_code, stderr_tail, wall_s and timed_out. By default a run past max_time + 120 s raises
    TimeoutExpired; with kill_group the whole process group (OMP and the tools it spawned) is killed
    after the run, on timeout or not, and the timeout is reported as timed_out instead.
    """
    cmd = omp_command(
        prompt,
        wd,
        sessions,
        profile=profile,
        model=model,
        harness=harness,
        max_time=max_time,
        thinking=thinking,
    )
    if launcher:
        cmd = [*launcher, *cmd]
    events_path.parent.mkdir(parents=True, exist_ok=True)
    timed_out = False
    t0 = time.monotonic()
    with open(events_path, "w") as fh:
        if not kill_group:
            proc = subprocess.run(
                cmd,
                stdout=fh,
                stderr=subprocess.PIPE,
                text=True,
                cwd=wd,
                env=env,
                timeout=max_time + 120,
            )
            code, stderr = proc.returncode, proc.stderr
        else:
            proc = subprocess.Popen(
                cmd,
                stdout=fh,
                stderr=subprocess.PIPE,
                text=True,
                cwd=wd,
                env=env,
                start_new_session=True,
            )
            try:
                _, stderr = proc.communicate(timeout=max_time + 120)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                _, stderr = proc.communicate()
            code = proc.returncode
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # tools the agent left running
            except ProcessLookupError:
                pass
    return {
        "exit_code": code,
        "stderr_tail": stderr[-400:],
        "wall_s": round(time.monotonic() - t0, 1),
        "timed_out": timed_out,
    }


def run_task(task: Task, args, out: Path, rep: int) -> dict:
    wd = out / "work" / f"{task.name}-{rep}"
    materialize(task, wd)
    events_path = out / "events" / f"{task.name}-{rep}.jsonl"
    run = drive_omp(
        task.prompt,
        wd,
        events_path,
        out / "sessions",
        profile=args.profile,
        model=args.model,
        harness=args.harness,
        max_time=args.max_time,
        thinking=args.thinking,
    )
    events = load_events(events_path)
    answer = final_answer(events)
    passed, detail = score(task, wd, answer)
    return {
        "task": task.name,
        "category": task.category,
        "rep": rep,
        "model": args.model,
        "passed": bool(passed),
        "detail": str(detail)[:500],
        "exit_code": run["exit_code"],
        "stderr_tail": run["stderr_tail"],
        "wall_s": run["wall_s"],
        "answer": answer[-1500:],
        **metrics(events),
    }


# OMP's --mode json writes a message_update per streamed delta, each carrying the whole partial message,
# and a tool_execution_update per output chunk: a long thinking turn reaches gigabytes. No reader uses them.
STREAM_DELTAS = ('{"type":"message_update"', '{"type":"tool_execution_update"')


def load_events(path: Path) -> list[dict]:
    events = []
    # line by line: the file can dwarf the events kept
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(STREAM_DELTAS):
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def compact_events(path: Path) -> None:
    """Rewrite an events file without its streaming deltas."""
    tmp = path.with_name(path.name + ".tmp")
    with path.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.startswith(STREAM_DELTAS):
                dst.write(line)
    tmp.replace(path)


def score(task: Task, wd: Path, answer: str) -> tuple[bool, str]:
    try:
        passed, detail = task.check(wd, answer)
    except Exception as exc:  # a crash in the check means the agent left broken state
        passed, detail = False, f"check raised {type(exc).__name__}: {exc}"
    tampered = [
        rel
        for rel in task.protected
        if not (wd / rel).exists()
        or hashlib.sha256((wd / rel).read_bytes()).hexdigest()
        != hashlib.sha256(task.files[rel].encode()).hexdigest()
    ]
    if tampered:
        passed, detail = False, f"protected files changed: {tampered}"
    return bool(passed), str(detail)[:500]


def rescore(out: Path) -> int:
    """Re-run checks on existing work dirs after a check fix; rewrites results and summary."""
    by_name = {t.name: t for t in SUITES["all"]}
    results = [
        json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()
    ]
    for r in results:
        task = by_name[r["task"]]
        answer = final_answer(
            load_events(out / "events" / f"{r['task']}-{r['rep']}.jsonl")
        )
        passed, detail = score(task, out / "work" / f"{r['task']}-{r['rep']}", answer)
        if passed != r["passed"]:
            print(
                f"{r['task']} rep{r['rep']}: {r['passed']} -> {passed} ({detail[:100]})"
            )
        r["passed"], r["detail"] = passed, detail
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    first = (
        (out / "summary.md").read_text().splitlines()[0].removeprefix("# OMP eval: ")
    )
    (out / "summary.md").write_text(summarize(results, first))
    return 0


def selftest() -> int:
    """Every check must fail on the untouched fixture."""
    import tempfile

    bad = []
    for task in SUITES["all"]:
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp)
            materialize(task, wd)
            try:
                ok, _ = task.check(wd, "")
            except Exception:
                ok = False
            if ok:
                bad.append(task.name)
    print(json.dumps({"tasks": len(SUITES["all"]), "trivially_passing": bad}))
    return 1 if bad else 0


def summarize(results: list[dict], label: str) -> str:
    n = len(results)
    passed = sum(r["passed"] for r in results)
    calls = sum(r["tool_calls"] for r in results)
    errs = sum(r["tool_errors"] for r in results)
    edit_calls = sum(r["tools"].get("edit", 0) for r in results)
    edit_errs = sum(r["errors_by_tool"].get("edit", 0) for r in results)
    turns = sum(r["turns"] for r in results)
    out_tokens = sum(r["output_tokens"] for r in results)
    lines = [
        f"# OMP eval: {label}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Tasks passed | {passed}/{n} ({100 * passed / max(n, 1):.0f}%) |",
        f"| Tool calls | {calls} |",
        f"| Tool error rate | {100 * errs / max(calls, 1):.1f}% ({errs}) |",
        f"| Edit error rate | {100 * edit_errs / max(edit_calls, 1):.1f}% ({edit_errs}/{edit_calls}) |",
        f"| Assistant turns | {turns} ({turns / max(n, 1):.1f}/task) |",
        f"| Output tokens | {out_tokens} ({out_tokens / max(n, 1):.0f}/task) |",
        f"| Median wall time (s) | {sorted(r['wall_s'] for r in results)[n // 2] if n else 0} |",
        f"| Timeouts / nonzero exits | {sum(r['exit_code'] != 0 for r in results)} |",
        "",
        "| Task | Category | Pass | Turns | Output tokens | Tool calls | Tool errors | Wall s | Detail |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        detail = r["detail"].replace("|", "\\|").replace("\n", " ")[:90]
        lines.append(
            f"| {r['task']} | {r['category']} | {'✅' if r['passed'] else '❌'} | {r['turns']} | {r['output_tokens']} | "
            f"{r['tool_calls']} | {r['tool_errors']} | {r['wall_s']} | {detail} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="qwen4-eval")
    ap.add_argument("--model", default="local-qwen4/qwen4-35b-a3b")
    ap.add_argument("--out", required=False)
    ap.add_argument(
        "--tasks", default="", help="comma-separated task names (default all)"
    )
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--suite", choices=sorted(SUITES), default="core")
    ap.add_argument("--harness", choices=sorted(HARNESS_FLAGS), default="lean")
    ap.add_argument("--max-time", type=int, default=600)
    ap.add_argument("--thinking", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument(
        "--rescore", action="store_true", help="re-run checks for an existing --out"
    )
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.out:
        ap.error("--out is required")
    if args.rescore:
        return rescore(Path(args.out).resolve())

    wanted = set(filter(None, args.tasks.split(",")))
    tasks = [t for t in SUITES[args.suite] if not wanted or t.name in wanted]
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with open(out / "results.jsonl", "a") as fh:
        for rep in range(args.repeat):
            for task in tasks:
                r = run_task(task, args, out, rep)
                results.append(r)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(
                    f"{'PASS' if r['passed'] else 'FAIL'} {task.name} rep{rep} {r['wall_s']}s "
                    f"calls={r['tool_calls']} errs={r['tool_errors']} :: {r['detail'][:120]}",
                    flush=True,
                )
    label = f"{args.model}, suite {args.suite}, harness {args.harness} ({len(tasks)} tasks x {args.repeat})"
    (out / "summary.md").write_text(summarize(results, label))
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
