"""Repeat pinned repair tasks under stock OMP, with exact request context captured."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit

from eval.run import drive_omp, load_events, metrics
from tools.capture_prompts import make_handler

from .isolation import launcher
from .pool import (
    DEFAULT_POOL,
    REPORTER,
    child_env,
    dump_json,
    git,
    materialize,
    read_jsonl,
    score,
)

DEFAULT_MODEL = "local-qwen4/qwen4-35b-a3b"
DEFAULT_URL = "http://127.0.0.1:18090/v1"
STOCK_PROFILE = "qwen4-stock"
PROVIDER = """providers:
  local-qwen4:
    baseUrl: http://127.0.0.1:18090/v1
    api: openai-completions
    auth: none
    models:
      - id: qwen4-35b-a3b
        name: Qwen4 35B-A3B
        reasoning: true
        input: [text]
        contextWindow: 65536
        maxTokens: 16384
        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
"""
URL_LINE = re.compile(r"(?m)^(\s*baseUrl:\s*)[\w:/.-]+[ \t]*$")


def proxy(
    upstream: str, requests: Path, serve_model: str | None = None
) -> ThreadingHTTPServer:
    class Proxy(make_handler(requests, upstream.removesuffix("/v1"))):
        def _forward(self, raw):
            # OMP gets only the inference API, not arbitrary upstream endpoints.
            if (self.command, self.path) not in {
                ("GET", "/v1/models"),
                ("POST", "/v1/chat/completions"),
            }:
                self.send_error(404)
                return
            if raw and serve_model:
                # OMP keeps one model config for every arm; the relay picks the served adapter.
                body = json.loads(raw)
                body["model"] = serve_model
                raw = json.dumps(body).encode()
            try:
                return super()._forward(raw)
            except HTTPError as exc:
                self._send_json(
                    exc.code, {"error": exc.read(4096).decode(errors="replace")}
                )
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def model_config(profile: str, base_url: str | None) -> tuple[str, str]:
    if not re.fullmatch(r"[\w.-]+", profile) or profile in {".", ".."}:
        raise ValueError("--profile must name an OMP profile")
    path = Path.home() / ".omp/profiles" / profile / "agent/models.yml"
    config = (
        path.read_text() if path.is_file() or profile != STOCK_PROFILE else PROVIDER
    )
    urls = URL_LINE.findall(config)
    auth = re.findall(r"(?m)^\s*auth:\s*(\S+)", config)
    if len(urls) != 1 or auth != ["none"]:
        raise ValueError(
            "use a single unauthenticated OpenAI-compatible provider profile"
        )
    upstream = (
        base_url or URL_LINE.search(config).group(0).split("baseUrl:", 1)[1].strip()
    ).rstrip("/")
    parsed = urlsplit(upstream)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "--base-url must be an http(s) URL without user info, query or fragment"
        )
    if not parsed.path.endswith("/v1"):
        upstream += "/v1"
    return config, upstream


def captured_context(requests: Path, prompt: str) -> dict | None:
    context = None
    for path in sorted(requests.glob("req-*.json")):
        body = json.loads(path.read_bytes())
        messages = body.get("messages", [])
        user = next((m for m in messages if m["role"] == "user"), None)
        content = user["content"] if user else ""
        text = (
            content
            if isinstance(content, str)
            else "\n".join(p.get("text", "") for p in content)
        )
        if prompt not in text:
            continue
        candidate = {
            "system": [m for m in messages if m["role"] in {"system", "developer"}],
            "user": user,
            "tools": body.get("tools", []),
        }
        if context is None:
            context = candidate | {"mutated_context": False}
        elif any(context[k] != v for k, v in candidate.items()):
            context["mutated_context"] = True
    return context


def initialize(wd: Path, env: dict) -> None:
    git(wd, "init", "-q", "--template=", env=env)
    git(wd, "add", "--all", env=env)
    git(
        wd,
        "-c",
        "user.name=RFT",
        "-c",
        "user.email=rft@example.invalid",
        "commit",
        "-qm",
        "Import working tree",
        env=env,
    )


def episode(
    args,
    task: dict,
    spec: dict,
    rep: int,
    out: Path,
    config: str,
    upstream: str,
    omp: Path,
) -> dict:
    key = f"{task['id']}-{rep}"
    prompt = (
        task["prompt"] + "\n\nThe test dependencies are already installed. "
        "The workspace is offline, and Git history contains only the starting snapshot."
    )
    path = out / "events" / f"{key}.jsonl"
    stock_path = out / "context" / f"{key}.json"
    work_root = Path("/tmp/rft-work")
    work_root.mkdir(exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=f"{key}-", dir=work_root) as temp:
        work = Path(temp).resolve()
        wd = work / task["repo"]
        materialize(args.pool, task, wd)
        env = child_env(wd, args.python, spec)
        home = Path(env["HOME"])
        profile = home / ".omp/profiles" / STOCK_PROFILE / "agent"
        profile.mkdir(parents=True)
        env["PATH"] += os.pathsep + str(omp.parent)
        git_dir = Path("/Applications/Xcode.app/Contents/Developer/usr/bin")
        if (git_dir / "git").is_file():
            env["PATH"] = str(git_dir) + os.pathsep + env["PATH"]
        env.update({"PI_INTENT_TRACING": "0", "CI": "1", "GIT_CONFIG_NOSYSTEM": "1"})
        initialize(wd, env)
        # The agent's sandbox may contact the relay but cannot read its request capture.
        with tempfile.TemporaryDirectory(prefix="rft-http-") as trace_dir:
            requests = Path(trace_dir)
            server = proxy(upstream, requests, args.serve_model)
            try:
                port = server.server_port
                config_text = URL_LINE.sub(rf"\g<1>http://127.0.0.1:{port}/v1", config)
                (profile / "models.yml").write_text(config_text)
                run = drive_omp(
                    prompt,
                    wd,
                    path,
                    work / "sessions",
                    profile=STOCK_PROFILE,
                    model=args.model,
                    harness="full",
                    max_time=args.max_time,
                    thinking=args.thinking,
                    env=env,
                    kill_group=True,
                    launcher=launcher(work, omp, args.python, port),
                )
            finally:
                server.shutdown()
                server.server_close()
            context = captured_context(requests, prompt)
        if context and context["tools"]:
            dump_json(stock_path, context)
        events = load_events(path)
        counts = metrics(events)
        if run["timed_out"] or (
            counts["last_stop"] == "aborted" and run["wall_s"] >= args.max_time
        ):
            detail = f"hit the {args.max_time}s time budget"
        else:
            detail = "OMP failed or did not capture a stock request"
        passed = False
        if (
            run["exit_code"] == 0
            and not run["timed_out"]
            and context
            and counts["turns"]
        ):
            passed, detail = score(
                wd,
                spec,
                spec,
                args.python,
                launcher(work, omp, args.python, reporter=REPORTER),
            )
        return {
            "task": task["id"],
            "repo": task["repo"],
            "split": task["split"],
            "rep": rep,
            "cwd": str(wd),
            "work": str(work),
            "events": str(path.relative_to(out)),
            "context": str(stock_path.relative_to(out))
            if stock_path.exists()
            else None,
            "model": args.model,
            "passed": passed,
            "detail": detail,
            **run,
            **counts,
        }


def read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    # A crash can leave only the last record incomplete. Keep every committed row.
    with path.open("r+b") as fh:
        rows = []
        while line := fh.readline():
            if not line.endswith(b"\n"):
                fh.truncate(fh.tell() - len(line))
                break
            rows.append(json.loads(line))
        return rows


def checked_tasks(pool: Path, split: str) -> tuple[list[dict], dict]:
    specs = json.loads((pool / "repos.json").read_bytes())
    all_tasks = {
        label: read_jsonl(pool / f"{label}.jsonl") for label in ("train", "heldout")
    }
    ids = set()
    for label, tasks in all_tasks.items():
        for task in tasks:
            spec = specs[task["repo"]]
            if (
                task["id"] in ids
                or spec["split"] != label
                or task["split"] != label
                or task["commit"] != spec["commit"]
            ):
                raise ValueError(f"pool split or identity mismatch: {task['id']}")
            ids.add(task["id"])
    return all_tasks[split], specs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--profile",
        default=STOCK_PROFILE,
        help="read only this profile's models.yml (no other settings)",
    )
    ap.add_argument(
        "--base-url", help=f"override profile's URL (stock default: {DEFAULT_URL})"
    )
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument(
        "--serve-model",
        help="model name the relay sends upstream, e.g. a vLLM LoRA adapter (default: OMP's)",
    )
    ap.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python from the pytest venv",
    )
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-time", type=int, default=300)
    ap.add_argument("--thinking", default="")
    ap.add_argument("--split", choices=("train", "heldout"), default="train")
    ap.add_argument("--limit", type=int, default=0, help="max tasks (0: no limit)")
    ap.add_argument("--tasks", help="comma-separated task ids")
    args = ap.parse_args()
    if min(args.n, args.workers, args.max_time) <= 0 or args.limit < 0:
        ap.error("invalid sample count, worker count, time limit, or task limit")
    args.pool = args.pool.resolve()
    args.python = (
        args.python.absolute()
    )  # Keep the venv symlink, so Python finds pyvenv.cfg.
    omp = shutil.which("omp")
    if not omp:
        ap.error("omp not on PATH")
    omp = Path(omp).absolute()
    config, upstream = model_config(args.profile, args.base_url)
    selected, specs = checked_tasks(args.pool, args.split)
    if args.tasks:
        ids = set(args.tasks.split(","))
        selected = [task for task in selected if task["id"] in ids]
        if len(selected) != len(ids):
            ap.error("unknown ids in --tasks for the selected split")
    selected = selected[: args.limit] if args.limit else selected
    if not selected:
        ap.error("no matching tasks")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "context").mkdir(exist_ok=True)
    with omp.open("rb") as executable:
        omp_digest = hashlib.file_digest(executable, "sha256").hexdigest()
    manifest = {
        "split": args.split,
        "model": args.model,
        "serve_model": args.serve_model,
        "thinking": args.thinking,
        "max_time": args.max_time,
        "base_url": upstream,
        "omp_version": subprocess.check_output([omp, "--version"], text=True).strip(),
        "omp_digest": omp_digest,
        "pool_digest": hashlib.sha256(
            (args.pool / f"{args.split}.jsonl").read_bytes()
        ).hexdigest(),
        "model_config_digest": hashlib.sha256(config.encode()).hexdigest(),
        "rollout_digest": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    run_json = out / "run.json"
    if run_json.exists() and json.loads(run_json.read_bytes()) != manifest:
        ap.error("output was created with a different pool, model, harness, or timeout")
    if not run_json.exists():
        dump_json(run_json, manifest)
    result_path = out / "rollouts.jsonl"
    done = {(row["task"], row["rep"]) for row in read_results(result_path)}
    jobs = [
        (task, rep)
        for rep in range(args.n)
        for task in selected
        if (task["id"], rep) not in done
    ]

    # Commit finished jobs immediately, even when an earlier episode is still running.
    def run(job):
        task, rep = job
        return episode(args, task, specs[task["repo"]], rep, out, config, upstream, omp)

    with ThreadPoolExecutor(args.workers) as workers, result_path.open("a") as fh:
        for future in as_completed(workers.submit(run, job) for job in jobs):
            row = future.result()
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"{'PASS' if row['passed'] else 'FAIL'} {row['task']} rep{row['rep']} {row['wall_s']}s "
                f"{row['output_tokens']} tokens, {row['tool_calls']} calls, {row['tool_errors']} errors: "
                f"{row['detail']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
