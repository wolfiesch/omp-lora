#!/usr/bin/env python3
"""Smoke-check SWE-smith tasks and grade rollouts against FAIL_TO_PASS + PASS_TO_PASS.

    SMITH='uv run --with "swesmith[validate] @ git+https://github.com/SWE-bench/SWE-smith@9b74ac0" --with docker'
    $SMITH python swe/smith_score.py smoke --per-repo 1 --out data/smith/smoke
    $SMITH python swe/smith_score.py smoke --per-repo 0 --write-valid data/smith/tasks-valid.json
    $SMITH python swe/smith_score.py grade --run /work/smith-out/base --tasks data/smith/tasks-valid.json --jobs 6

Every check runs in a fresh container of the task's image with no network. Test logs are parsed by SWE-smith's
own repository profiles (log_parser), pinned to the commit swe/smith_sample.py used, after three repairs that
keep names stable from run to run: the script's stderr joins its stdout inside the container (docker exec keeps
them apart, so the `set -x` end marker could land mid-output), ANSI colour codes are stripped, and a trailing
duration ("12ms", "(6.2 s)") is dropped from test names on both sides, since the published FAIL_TO_PASS and
PASS_TO_PASS lists of the vitest repositories carry the timings of the run that made them. Jest suite lines
("PASS Web src/x.test.tsx") count as `suite::<name>`, the form react-hook-form's lists use.

smoke   per task: (1) the agent stage prepares (swe/prep.sh then the smith prep: bug in, hidden tests out, one
        commit) and hides every FAIL_TO_PASS file; (2) the bug stage, run with the agent's environment; (3) the
        gold stage (bug reverted). A FAIL_TO_PASS test counts only if it fails on the bug and passes on gold; a
        PASS_TO_PASS test only if it passes on gold. A task is ok when the agent stage prepares, at least one
        FAIL_TO_PASS test counts, and at most 10% of PASS_TO_PASS is dropped. Writes OUT/smoke.json;
        --write-valid PATH writes the ok tasks with their lists reduced to the tests that count.
grade   per rollout in RUN/results with status ok: the patch in RUN/patches is split (swe/smith.py
        split_model_patch); an empty patch or a test edit is unresolved without a run, otherwise the patch is
        applied on the bug stage and the test command decides. Writes RUN/grades/<stem>.json, logs in
        RUN/grade-logs/, and RUN/scores.json {"resolved": {stem: bool}} for rft/export.py --swe-run.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swe.run_arm import AGENT_ENV, cpu_args, sh  # noqa: E402
from swe.smith import (  # noqa: E402
    APPLY_FAIL,
    TASKS,
    agent_env,
    eval_script,
    load_tasks,
    prep_script,
    split_model_patch,
)


class Box:
    """One throwaway container: no network, bounded CPU and memory, removed on exit."""

    def __init__(self, image: str, cpus: float, memory: str):
        self.name = f"smith-{uuid.uuid4().hex[:12]}"
        made = sh(
            [
                "docker",
                "run",
                "-d",
                "--name",
                self.name,
                "--network",
                "none",
                *cpu_args(cpus),
                "--memory",
                memory,
                "--memory-swap",
                memory,
                "--pids-limit",
                "8192",
                "--label",
                "smith-score=1",
                "-w",
                "/testbed",
                image,
                "sleep",
                "infinity",
            ],
            timeout=600,
        )
        if made.returncode:
            raise RuntimeError("docker run: " + made.stderr.strip()[-300:])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        sh(["docker", "rm", "-f", "-v", self.name], timeout=120)

    def run(
        self, script: str | Path, env: dict | None = None, timeout: float = 600
    ) -> tuple[int | None, str, float]:
        """Copy the script in, run it with stdin closed (test runners must not eat the rest of the script)."""
        sh(
            ["docker", "exec", "-i", self.name, "sh", "-c", "cat > /tmp/.smith.sh"],
            stdin=script,
            timeout=60,
        )
        env_args = [a for k, v in (env or {}).items() for a in ("-e", f"{k}={v}")]
        t0 = time.monotonic()
        try:
            p = subprocess.run(
                [
                    "docker",
                    "exec",
                    *env_args,
                    self.name,
                    "bash",
                    "-c",
                    "bash /tmp/.smith.sh 2>&1",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=timeout,
            )
            return p.returncode, ANSI.sub("", p.stdout), time.monotonic() - t0
        except subprocess.TimeoutExpired as exc:
            out = (
                exc.stdout.decode(errors="replace")
                if isinstance(exc.stdout, bytes)
                else exc.stdout or ""
            )
            return (
                None,
                ANSI.sub("", out) + "\n>>>>> Tests Timed Out\n",
                time.monotonic() - t0,
            )


ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
DURATION = re.compile(r"\s+\(?\d+(?:\.\d+)?\s*m?s\)?$")
JEST_SUITE = re.compile(r"^[ \t]*(PASS|FAIL)[ \t]+([^\n]+?)[ \t]*$", re.M)
PASSING = ("PASSED", "XFAIL")


def norm(name: str) -> str:
    return DURATION.sub("", name.strip())


def parse(task: dict, log_path: Path) -> dict | None:
    """Normalized test name -> status from a test log, or None when the log has no complete test run."""
    from swesmith.harness.grading import read_test_output
    from swesmith.profiles import registry

    out, found = read_test_output(str(log_path))
    if not found:
        return None
    rp = registry.get_from_inst({"instance_id": task["instance_id"]})
    sm = {norm(k): v for k, v in rp.log_parser(out).items()}
    for kind, name in JEST_SUITE.findall(out):
        sm.setdefault("suite::" + norm(name), "PASSED" if kind == "PASS" else "FAILED")
    return sm


def passing(names: list[str], sm: dict | None) -> list[str]:
    return [n for n in names if sm is not None and sm.get(norm(n)) in PASSING]


def report(task: dict, sm: dict | None) -> dict:
    """Resolved (every FAIL_TO_PASS and PASS_TO_PASS test passes) and the success counts."""
    f2p = passing(task["FAIL_TO_PASS"], sm)
    p2p = passing(task["PASS_TO_PASS"], sm)
    return {
        "resolved": sm is not None
        and len(f2p) == len(task["FAIL_TO_PASS"])
        and len(p2p) == len(task["PASS_TO_PASS"]),
        "log_parsed": sm is not None,
        "parsed_tests": len(sm or {}),
        "f2p_pass": len(f2p),
        "f2p_total": len(task["FAIL_TO_PASS"]),
        "p2p_pass": len(p2p),
        "p2p_total": len(task["PASS_TO_PASS"]),
    }


def smoke_one(task: dict, args) -> dict:
    out = args.out / "logs"
    out.mkdir(parents=True, exist_ok=True)
    stem = task["instance_id"]
    row = {"instance_id": stem, "repo": task["repo"], "lang": task["lang"], "ok": False}
    try:
        env = {**AGENT_ENV, **agent_env(task["image"])}
        with Box(task["image"], args.cpus, args.memory) as box:
            setup = (
                f"mkdir -p {AGENT_ENV['HOME']}\n" + (ROOT / "swe/prep.sh").read_text()
            )
            code, log, _ = box.run(
                setup + "\n" + prep_script(task), env=env, timeout=900
            )
            (out / f"{stem}.agent.log").write_text(log)
            row["agent_prep"] = log.strip().splitlines()[-1] if log.strip() else ""
            row["agent_prep_ok"] = (
                code == 0
                and f"f2p_deleted={len(task['f2p_files'])} f2p_missing=0" in log
            )
        sms = {}
        for stage, kwargs, stage_env in (
            ("bug", {}, env),
            ("gold", {"gold": True}, None),
        ):
            with Box(task["image"], args.cpus, args.memory) as box:
                script = (
                    f"mkdir -p {AGENT_ENV['HOME']}\n" if stage_env else ""
                ) + eval_script(task, **kwargs)
                code, log, secs = box.run(script, env=stage_env, timeout=args.timeout)
            path = out / f"{stem}.{stage}.log"
            path.write_text(log)
            sms[stage] = parse(task, path)
            row[stage] = {
                **report(task, sms[stage]),
                "secs": round(secs, 1),
                "timed_out": code is None,
            }
        gold_pass = set(
            passing(task["FAIL_TO_PASS"] + task["PASS_TO_PASS"], sms["gold"])
        )
        bug_pass = set(passing(task["FAIL_TO_PASS"], sms["bug"]))
        row["f2p_drop"] = [
            n for n in task["FAIL_TO_PASS"] if n in bug_pass or n not in gold_pass
        ]
        row["p2p_drop"] = [n for n in task["PASS_TO_PASS"] if n not in gold_pass]
        row["ok"] = bool(
            row["agent_prep_ok"]
            and sms["bug"] is not None
            and len(row["f2p_drop"]) < len(task["FAIL_TO_PASS"])
            and len(row["p2p_drop"]) <= 0.1 * len(task["PASS_TO_PASS"])
        )
    except Exception as exc:  # report the task, keep the batch going
        row["error"] = f"{type(exc).__name__}: {exc}"[:400]
    print(
        f"{'OK  ' if row['ok'] else 'FAIL'} {stem} prep={row.get('agent_prep_ok')} "
        f"f2p_drop={len(row.get('f2p_drop', []))}/{len(task['FAIL_TO_PASS'])} "
        f"p2p_drop={len(row.get('p2p_drop', []))}/{len(task['PASS_TO_PASS'])} "
        f"bug={row.get('bug')} gold={row.get('gold')} {row.get('error', '')}",
        flush=True,
    )
    return row


def grade_one(stem: str, row: dict, task: dict, args) -> dict:
    run = args.run
    patch = (
        (run / "patches" / f"{stem}.diff").read_text()
        if (run / "patches" / f"{stem}.diff").exists()
        else ""
    )
    split = split_model_patch(patch, task)
    g = {
        "stem": stem,
        "instance_id": task["instance_id"],
        "rep": row.get("rep"),
        "repo": task["repo"],
        "dropped_tests": split["dropped_tests"],
        "test_edits": split["test_edits"],
        "resolved": False,
    }
    if not split["patch"].strip():
        g["reason"] = "empty_patch"
    elif split["test_edits"]:
        g["reason"] = "test_edit"
    else:
        logs = run / "grade-logs"
        logs.mkdir(exist_ok=True)
        try:
            with Box(task["image"], args.cpus, args.memory) as box:
                code, log, secs = box.run(
                    eval_script(task, split["patch"]), timeout=args.timeout
                )
        except RuntimeError as exc:
            g["reason"] = "harness_error"
            g["error"] = str(exc)[:300]
            return g
        path = logs / f"{stem}.log"
        path.write_text(log)
        g["secs"] = round(secs, 1)
        if APPLY_FAIL in log:
            g["reason"] = "patch_apply_failed"
        elif code is None:
            g["reason"] = "timeout"
        else:
            g.update(report(task, parse(task, path)))
            g["reason"] = "resolved" if g["resolved"] else "tests_failed"
    return g


def cmd_smoke(args) -> int:
    tasks = load_tasks(args.tasks, args.shard)
    prev = args.out / "smoke.json"
    # one file per smoked task, so a killed batch keeps its work
    rows_dir = args.out / "rows"
    done = {
        r["instance_id"]: r
        for r in (json.loads(prev.read_text())["tasks"] if prev.exists() else [])
    }
    for p in sorted(rows_dir.glob("*.json")) if rows_dir.exists() else ():
        r = json.loads(p.read_text())
        done[r["instance_id"]] = r
    if args.only:
        tasks = [t for t in tasks if t["instance_id"] in set(args.only)]
    elif args.per_repo:
        seen = Counter()
        picked = []
        for t in tasks:
            if seen[t["repo"]] < args.per_repo:
                seen[t["repo"]] += 1
                picked.append(t)
        tasks = picked
    else:  # the whole pool (or shard): resume, skipping tasks already smoked
        tasks = [t for t in tasks if t["instance_id"] not in done]
    print(f"smoke: {len(tasks)} task(s)", flush=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    def work(task):
        row = smoke_one(task, args)
        (rows_dir / f"{row['instance_id']}.json").write_text(json.dumps(row) + "\n")
        return row

    with cf.ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(work, tasks))
    merged = {**done, **{r["instance_id"]: r for r in rows}}
    allrows = sorted(merged.values(), key=lambda r: r["instance_id"])
    prev.write_text(
        json.dumps(
            {"ok": sum(r["ok"] for r in allrows), "n": len(allrows), "tasks": allrows},
            indent=1,
        )
        + "\n"
    )
    bad = [r["instance_id"] for r in rows if not r["ok"]]
    print(
        f"smoke: {len(rows) - len(bad)}/{len(rows)} ok"
        + (f"; failed: {' '.join(bad)}" if bad else "")
    )
    if args.write_valid:
        write_valid(args.tasks, merged, args.write_valid)
    return 1 if bad else 0


def write_valid(src: Path, rows: dict, dest: Path) -> None:
    """The tasks smoke found ok, each list reduced to the tests that count; tasks never smoked are left out."""
    doc = json.loads(src.read_text())
    keep = []
    for t in doc["tasks"]:
        r = rows.get(t["instance_id"])
        if not (r and r["ok"]):
            continue
        f2p_drop, p2p_drop = set(r["f2p_drop"]), set(r["p2p_drop"])
        keep.append(
            {
                **t,
                "FAIL_TO_PASS": [n for n in t["FAIL_TO_PASS"] if n not in f2p_drop],
                "PASS_TO_PASS": [n for n in t["PASS_TO_PASS"] if n not in p2p_drop],
                "validated": {
                    "f2p_dropped": len(f2p_drop),
                    "p2p_dropped": len(p2p_drop),
                },
            }
        )
    doc.update(
        tasks=keep,
        validated_from={
            "path": str(src.relative_to(ROOT))
            if src.is_relative_to(ROOT)
            else src.name,
            "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "tasks": len(doc["tasks"]),
        },
    )
    dest.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"valid: {len(keep)} of {len(rows)} smoked tasks ok -> {dest}")


def cmd_grade(args) -> int:
    tasks = {t["instance_id"]: t for t in load_tasks(args.tasks)}
    grades = args.run / "grades"
    grades.mkdir(parents=True, exist_ok=True)
    todo = []
    skipped = Counter()
    for rf in sorted((args.run / "results").glob("*.json")):
        row = json.loads(rf.read_text())
        if row.get("status") != "ok":
            continue
        if (
            row["instance_id"] not in tasks
        ):  # not in --tasks (smoke rejected it): never graded or exported
            skipped["task_not_in_tasks_file"] += 1
            (grades / rf.name).unlink(missing_ok=True)
            continue
        if (grades / rf.name).exists() and not args.force:
            continue
        todo.append((rf.stem, row, tasks[row["instance_id"]]))
    print(
        f"grade: {len(todo)} rollout(s) to grade; skipped {dict(skipped)}", flush=True
    )

    def work(item):
        g = grade_one(*item, args)
        (grades / f"{g['stem']}.json").write_text(json.dumps(g, indent=1) + "\n")
        print(
            f"{g['stem']} {g['reason']} f2p={g.get('f2p_pass')}/{g.get('f2p_total')} secs={g.get('secs')}",
            flush=True,
        )
        return g

    with cf.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(work, todo))
    every = [json.loads(p.read_text()) for p in sorted(grades.glob("*.json"))]
    resolved = {g["stem"]: g["resolved"] for g in every}
    summary = {
        "graded": len(every),
        "resolved": sum(resolved.values()),
        "reasons": dict(Counter(g["reason"] for g in every)),
        "tasks_with_a_pass": len({g["instance_id"] for g in every if g["resolved"]}),
    }
    (args.run / "scores.json").write_text(
        json.dumps({**summary, "resolved": resolved}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))
    return 1 if any(g["reason"] == "harness_error" for g in every) else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "grade"):
        p = sub.add_parser(name)
        p.add_argument("--tasks", type=Path, default=TASKS)
        p.add_argument(
            "--shard",
            default="0/1",
            help="smoke: i/n of the pool (swe/smith.py load_tasks)",
        )
        p.add_argument("--jobs", type=int, default=4)
        p.add_argument("--cpus", type=float, default=4)
        p.add_argument("--memory", default="8g")
        p.add_argument("--timeout", type=int, default=1200, help="seconds per test run")
        if name == "smoke":
            p.add_argument("--out", type=Path, default=ROOT / "data/smith/smoke")
            p.add_argument("--per-repo", type=int, default=1)
            p.add_argument("--only", nargs="*")
            p.add_argument("--write-valid", type=Path, help="write the ok tasks here")
        else:
            p.add_argument(
                "--run",
                type=Path,
                required=True,
                help="rollout dir: results/, patches/",
            )
            p.add_argument(
                "--force",
                action="store_true",
                help="regrade rollouts that already have a grade",
            )
    args = ap.parse_args()
    return cmd_smoke(args) if args.cmd == "smoke" else cmd_grade(args)


if __name__ == "__main__":
    sys.exit(main())
