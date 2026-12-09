#!/usr/bin/env python3
"""Run one arm of the SWE-bench Verified study on the GPU box.

Each task gets its own container from the instance's SWE-bench image, on an internal docker network whose only
reachable peer is the host relay (swe/relay.py), which forwards to the box's vLLM server. The OMP binary is mounted
read-only; HOME, the OMP profile and its models.yml are fresh per task. After OMP exits the repo diff against the
pruned-history baseline becomes the prediction. Scoring is separate (swe/score.py).

    python3 swe/run_arm.py --arm base --serve-model qwen4-35b-a3b
    python3 swe/run_arm.py --arm rft-public --serve-model rft-public
    python3 swe/run_arm.py --arm smoke --serve-model qwen4-35b-a3b --only astropy__astropy-12907

Output (OUT/<arm>): events/<id>.jsonl (OMP --mode json stream minus its streaming deltas), patches/<id>.diff,
results/<id>.json, relay.jsonl,
load.jsonl, run.json. With --mirror DIR each task that finishes with status ok is copied to DIR/<arm>/ (new files
only: DIR may be an S3-backed volume, so a failed attempt is never mirrored and cannot shadow its retry), and a run
restarted with the same --mirror skips tasks already there.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run import compact_events, load_events, metrics, omp_command  # noqa: E402
from rft.rollout import PROVIDER, STOCK_PROFILE, URL_LINE  # noqa: E402
from swe.prompt import PROMPT, render  # noqa: E402
from swe.relay import Relay  # noqa: E402

# The internal task network; SWE_SUBNET picks another /16 on hosts where 172.30.0.0/16 is already routed.
NETWORK = "swe-int"
SUBNET = os.environ.get("SWE_SUBNET", "172.30.0.0/16")
GATEWAY = SUBNET.rsplit(".", 2)[0] + ".0.1"
MODEL = "local-qwen4/qwen4-35b-a3b"  # the same OMP model config for every arm; the relay picks what is served
HOME = "/tmp/swe-home"
SESSIONS = "/tmp/swe-sessions"
PATH = "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
AGENT_ENV = {
    "HOME": HOME,
    "PATH": PATH,
    "PI_INTENT_TRACING": "0",
    "CI": "1",
    "TERM": "dumb",
    "PYTHONDONTWRITEBYTECODE": "1",
}
GITCONFIG = (
    "[safe]\n\tdirectory = *\n[user]\n\tname = agent\n\temail = agent@example.invalid\n"
)


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cpu_args(cpus: float) -> list[str]:
    """docker CPU flags for one container. `--cpus` alone bounds CPU time, but nproc, os.cpu_count() and the
    jest and pytest-xdist worker defaults still see every host core, so each test run forks a worker per host
    core (a dozen containers of those OOMed a 32-core host). A cpuset of the same width sizes them to the share.
    """
    host = os.cpu_count() or 1
    n = min(host, max(1, math.ceil(cpus)))
    start = random.randrange(host - n + 1)
    return ["--cpus", str(cpus), "--cpuset-cpus", f"{start}-{start + n - 1}"]


def sh(
    cmd: list[str],
    *,
    stdin: str | Path | None = None,
    timeout: float | None = None,
    out=None,
) -> subprocess.CompletedProcess:
    """Run a docker command; stdin is text or a file path, stdout is captured unless `out` is a file."""
    fh = open(stdin) if isinstance(stdin, Path) else None
    try:
        return subprocess.run(
            cmd,
            input=stdin if isinstance(stdin, str) else None,
            stdin=fh,
            stdout=out or subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
    finally:
        if fh:
            fh.close()


def ensure_network() -> None:
    if sh(["docker", "network", "inspect", NETWORK]).returncode:
        made = sh(
            [
                "docker",
                "network",
                "create",
                "--internal",
                "--subnet",
                SUBNET,
                "-o",
                "com.docker.network.bridge.enable_icc=false",
                NETWORK,
            ]
        )
        if made.returncode:
            raise SystemExit(f"docker network create failed: {made.stderr}")


def run_task(
    task: dict,
    args,
    port: int,
    out: Path,
    prompt_text: str,
    extra_prep: str | None = None,
    env: dict | None = None,
) -> dict:
    """One rollout in a fresh container. `extra_prep` is a bash script run after prep.sh (it may move the
    baseline in /tmp/swe-baseline); `env` overrides AGENT_ENV entries for this task."""
    iid = task["instance_id"]
    name = f"swe-{args.arm}-{iid}".replace("__", "-")[:100]
    row = {
        "instance_id": iid,
        "arm": args.arm,
        "repo": task["repo"],
        "difficulty": task["difficulty"],
        "started": utc(),
        "status": "error",
    }
    patch = ""
    t_start = time.monotonic()
    try:
        sh(["docker", "rm", "-f", name])
        created = sh(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "--network",
                NETWORK,
                *cpu_args(args.cpus),
                "--memory",
                args.memory,
                "--memory-swap",
                args.memory,
                "--pids-limit",
                "8192",
                "--label",
                f"swe-arm={args.arm}",
                "-v",
                f"{args.omp}:/usr/local/bin/omp:ro",
                "-w",
                "/testbed",
                task["image"],
                "sleep",
                "infinity",
            ],
            timeout=300,
        )
        if created.returncode:
            row["error"] = "docker run: " + created.stderr.strip()[-300:]
            return row
        row["image_id"] = sh(
            ["docker", "inspect", "--format", "{{.Image}}", name]
        ).stdout.strip()
        models_yml = URL_LINE.sub(
            lambda m: m.group(1) + f"http://{GATEWAY}:{port}/t/{iid}/v1", PROVIDER
        )
        setup = (
            f"set -e; mkdir -p {HOME}/.omp/profiles/{STOCK_PROFILE}/agent {SESSIONS}; "
            f"cat > {HOME}/.gitconfig <<'EOF'\n{GITCONFIG}EOF\n"
            f"cat > {HOME}/.omp/profiles/{STOCK_PROFILE}/agent/models.yml <<'EOF'\n{models_yml}EOF\n"
        )
        env_args = [
            a
            for k, v in {**AGENT_ENV, **(env or {})}.items()
            for a in ("-e", f"{k}={v}")
        ]
        done = sh(["docker", "exec", *env_args, name, "bash", "-c", setup], timeout=60)
        if done.returncode:
            row["error"] = "setup: " + done.stderr.strip()[-300:]
            return row
        prep = sh(
            ["docker", "exec", *env_args, "-i", name, "bash", "-s"],
            stdin=Path(__file__).with_name("prep.sh"),
            timeout=600,
        )
        if prep.returncode:
            row["error"] = "prep: " + (prep.stderr + prep.stdout).strip()[-300:]
            return row
        row["prep"] = prep.stdout.strip()
        if extra_prep:
            more = sh(
                ["docker", "exec", *env_args, "-i", name, "bash", "-s"],
                stdin=extra_prep,
                timeout=600,
            )
            if more.returncode:
                row["error"] = (
                    "extra prep: " + (more.stderr + more.stdout).strip()[-300:]
                )
                return row
            row["extra_prep"] = more.stdout.strip()[-300:]
        cmd = omp_command(
            prompt_text,
            Path("/testbed"),
            Path(SESSIONS),
            profile=STOCK_PROFILE,
            model=MODEL,
            harness="full",
            max_time=args.max_time,
            thinking="",
        )
        events_path = out / "events" / f"{iid}.jsonl"
        events_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        timed_out = False
        with events_path.open("w") as fh:
            try:
                limit = (
                    ["timeout", "-k", "15", str(args.max_time + 120)]
                    if args.max_time
                    else []
                )
                proc = sh(
                    ["docker", "exec", *env_args, "-w", "/testbed", name, *limit, *cmd],
                    out=fh,
                    timeout=args.max_time + 200 if args.max_time else None,
                )
                code, stderr = proc.returncode, proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out, code, stderr = True, None, str(exc.stderr or "")
        row["wall_s"] = round(time.monotonic() - t0, 1)
        row["exit_code"] = code
        row["stderr_tail"] = stderr[-400:]
        compact_events(events_path)
        counts = metrics(load_events(events_path))
        row.update(counts)
        # OMP's --max-time stops the run itself, often with a stopReason other than "aborted".
        if code in (124, 137) or timed_out or (args.max_time and row["wall_s"] >= args.max_time):
            timed_out = True
        row["timed_out"] = timed_out
        sh(
            ["docker", "exec", name, "sh", "-c", "kill -9 -1; true"], timeout=30
        )  # anything the agent left running
        got = sh(
            ["docker", "exec", *env_args, "-i", "-w", "/testbed", name, "bash", "-s"],
            stdin=Path(__file__).with_name("collect.sh"),
            timeout=300,
        )
        if got.returncode:
            row["error"] = "collect: " + got.stderr.strip()[-300:]
            return row
        patch = got.stdout
        row["collect_notes"] = got.stderr.strip()[-300:]
        row["status"] = "ok"
    except Exception as exc:  # one broken task must not stop the arm
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        sh(["docker", "rm", "-f", "-v", name])
        row["task_s"] = round(time.monotonic() - t_start, 1)
        row["ended"] = utc()
    if row["status"] == "ok":
        (out / "patches").mkdir(exist_ok=True)
        (out / "patches" / f"{iid}.diff").write_text(patch)
        row["patch_bytes"] = len(patch.encode())
        row["empty_patch"] = not patch.strip()
    return row


def sample_loop(
    out: Path, stop: threading.Event, state: dict, *, scrape_vllm: bool = True
) -> None:
    """Every 30 s: host load, cpu steal/iowait share, vLLM queue depth, containers running, tasks done."""

    def cpu():
        f = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        return sum(f), f[2], f[4], f[7]  # total, system, iowait, steal

    prev = cpu()
    while not stop.wait(30):
        cur = cpu()
        d = [b - a for a, b in zip(prev, cur)]
        prev = cur
        row = {
            "t": utc(),
            "load1": os.getloadavg()[0],
            "sys_pct": round(100 * d[1] / d[0], 1),
            "iowait_pct": round(100 * d[2] / d[0], 1),
            "steal_pct": round(100 * d[3] / d[0], 1),
            "done": state["done"],
            "running": state["running"],
        }
        if scrape_vllm:
            try:
                text = (
                    urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5)
                    .read()
                    .decode()
                )
                for key, name in (
                    ("vllm_running", "vllm:num_requests_running"),
                    ("vllm_waiting", "vllm:num_requests_waiting"),
                    ("kv_cache", "vllm:kv_cache_usage_perc"),
                ):
                    m = re.search(
                        rf"^{re.escape(name)}(?:{{[^}}]*}})? ([\d.e+-]+)$", text, re.M
                    )
                    row[key] = float(m.group(1)) if m else None
            except OSError as exc:
                row["vllm_error"] = str(exc)[:80]
        with (out / "load.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")


def mirror(out: Path, dest: Path, iid: str) -> None:
    for sub, ext in (
        ("events", "jsonl"),
        ("patches", "diff"),
        ("results", "json"),
        ("contexts", "json"),
    ):
        src = out / sub / f"{iid}.{ext}"
        if src.exists() and not (dest / sub / src.name).exists():
            (dest / sub).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest / sub / src.name)


def add_run_args(ap: argparse.ArgumentParser) -> None:
    """Arguments shared by every rollout driver built on run_all (this file, swe/smith_rollout.py)."""
    ap.add_argument("--arm", required=True)
    ap.add_argument(
        "--serve-model",
        required=True,
        help="model name the relay asks vLLM for (base name or adapter name)",
    )
    ap.add_argument("--only", nargs="*", help="instance ids (default all)")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max-time", type=int, default=600)
    ap.add_argument("--cpus", type=float, default=3)
    ap.add_argument("--memory", default="12g")
    ap.add_argument("--omp", type=Path, default=Path("/work/omp/omp"))
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path, default=Path("/work/swe-out"))
    ap.add_argument(
        "--mirror", type=Path, help="copy finished tasks here (e.g. /vol/swe)"
    )
    ap.add_argument(
        "--capture-context",
        action="store_true",
        help="record first-turn system prompt, user message, and tool schemas per task",
    )
    ap.add_argument(
        "--api-key-env",
        default=None,
        help="env var holding upstream API bearer token (kept on host only)",
    )
    ap.add_argument(
        "--extra-body",
        default=None,
        help="JSON object merged into upstream chat/completions request bodies",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="model requests allowed per task (0 = no cap); the relay refuses the next one, which ends the run",
    )


def pending(args, out: Path, tasks: list[dict]) -> list[dict]:
    """Tasks without an ok result, after copying back what a previous box mirrored."""
    (out / "results").mkdir(parents=True, exist_ok=True)
    if args.mirror:  # resume: finished tasks from a previous box
        src = args.mirror / args.arm
        for sub in ("events", "patches", "results", "contexts"):
            for f in (src / sub).glob("*") if (src / sub).is_dir() else []:
                (out / sub).mkdir(exist_ok=True)
                if not (out / sub / f.name).exists():
                    shutil.copyfile(f, out / sub / f.name)
    todo = []
    for t in tasks:
        res = out / "results" / f"{t['instance_id']}.json"
        if res.exists() and json.loads(res.read_text()).get("status") == "ok":
            continue
        todo.append(t)
    return todo


def run_all(
    args,
    out: Path,
    tasks: list[dict],
    todo: list[dict],
    prepare=None,
    finish_row=None,
    extra_meta: dict | None = None,
) -> int:
    """Run `todo` (a subset of `tasks`) through run_task behind one relay; returns the number of tasks whose
    latest result is not ok. `prepare(task)` gives (prompt_text, extra_prep, env); the default renders the
    problem statement with no extra prep. `finish_row(task, row)` may annotate a result before it is written."""
    prepare = prepare or (lambda t: (render(t["problem_statement"]), None, None))
    ensure_network()
    omp_sha = hashlib.sha256(args.omp.read_bytes()).hexdigest()
    version = sh([str(args.omp), "--version"]).stdout.strip()
    (out / "run.json").write_text(
        json.dumps(
            {
                "arm": args.arm,
                "serve_model": args.serve_model,
                "omp_version": version,
                "omp_sha256": omp_sha,
                "omp_model": MODEL,
                "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                "prompt_template": PROMPT,
                "max_time": args.max_time,
                "max_steps": args.max_steps,
                "concurrency": args.concurrency,
                "cpus_per_task": args.cpus,
                "memory_per_task": args.memory,
                "tasks": len(tasks),
                "todo": len(todo),
                "started": utc(),
                "argv": sys.argv,
                **(extra_meta or {}),
            },
            indent=1,
        )
        + "\n"
    )
    print(
        f"{args.arm}: {len(todo)}/{len(tasks)} tasks to run, omp {version} sha {omp_sha[:12]}",
        flush=True,
    )

    api_key = None
    if getattr(args, "api_key_env", None):
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise SystemExit(f"missing env var for --api-key-env: {args.api_key_env}")
    extra_body = (
        json.loads(args.extra_body) if getattr(args, "extra_body", None) else None
    )
    if extra_body is not None and not isinstance(extra_body, dict):
        raise SystemExit("--extra-body must decode to a JSON object")

    capture_dir = (out / "contexts") if args.capture_context else None
    relay = Relay(
        args.upstream,
        args.serve_model,
        GATEWAY,
        0,
        out / "relay.jsonl",
        capture_dir=capture_dir,
        api_key=api_key,
        extra_body=extra_body,
        max_requests=args.max_steps,
    )
    state = {"done": len(tasks) - len(todo), "running": 0}
    stop = threading.Event()
    up_host = urlsplit(args.upstream).hostname
    scrape_vllm = up_host in {"127.0.0.1", "localhost", "::1"}
    threading.Thread(
        target=sample_loop,
        args=(out, stop, state),
        kwargs={"scrape_vllm": scrape_vllm},
        daemon=True,
    ).start()
    lock = threading.Lock()

    def work(task: dict) -> None:
        with lock:
            state["running"] += 1
        prompt_text, extra_prep, env = prepare(task)
        row = run_task(task, args, relay.port, out, prompt_text, extra_prep, env)
        row["model_requests"] = relay.step_counts.get(task["instance_id"], 0)
        row["step_limited"] = bool(args.max_steps) and row["model_requests"] > args.max_steps
        if finish_row:
            finish_row(task, row)
        with lock:
            state["running"] -= 1
            state["done"] += 1
        (out / "results" / f"{task['instance_id']}.json").write_text(
            json.dumps(row, indent=1) + "\n"
        )
        if args.mirror and row["status"] == "ok":
            mirror(out, args.mirror / args.arm, task["instance_id"])
        print(
            f"[{state['done']}/{len(tasks)}] {task['instance_id']} {row['status']} wall={row.get('wall_s')} turns={row.get('turns')} "
            f"patch={row.get('patch_bytes')} timeout={row.get('timed_out')} {row.get('error', '')}",
            flush=True,
        )

    try:
        with cf.ThreadPoolExecutor(args.concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        stop.set()
        relay.close()
    if args.mirror:
        dest = args.mirror / args.arm / "logs"
        dest.mkdir(parents=True, exist_ok=True)
        stamp = utc().replace(":", "")
        for name in ("relay.jsonl", "load.jsonl", "run.json"):
            if (out / name).exists():
                shutil.copyfile(
                    out / name,
                    dest / f"{name.split('.')[0]}.{stamp}.{name.split('.')[1]}",
                )
    errors = 0
    for t in tasks:
        res = out / "results" / f"{t['instance_id']}.json"
        if not res.exists() or json.loads(res.read_text())["status"] != "ok":
            errors += 1
    print(f"{args.arm}: finished, {errors} task(s) with harness errors", flush=True)
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_args(ap)
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/swe/tasks-100.json")
    ap.add_argument(
        "--instances",
        type=Path,
        default=ROOT / "data/swe/instances-100.jsonl",
        help="SWE-bench rows (problem statements)",
    )
    args = ap.parse_args()

    out = args.out / args.arm
    tasks = json.loads(args.tasks.read_text())["tasks"]
    statements = {
        r["instance_id"]: r["problem_statement"]
        for r in map(json.loads, args.instances.read_text().splitlines())
    }
    for t in tasks:
        t["problem_statement"] = statements[t["instance_id"]]
    if args.only:
        tasks = [t for t in tasks if t["instance_id"] in set(args.only)]
    todo = pending(args, out, tasks)
    return 1 if run_all(args, out, tasks, todo) else 0


if __name__ == "__main__":
    sys.exit(main())
