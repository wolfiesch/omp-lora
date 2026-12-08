#!/usr/bin/env python3
"""Capture the exact system prompts and tool schemas OMP sends to a model.

OMP session logs keep the system prompt but never the tool schemas, so this
sits between OMP and the model server and records every request body.

    tools/capture_prompts.py serve --upstream http://127.0.0.1:18090 --log DIR
        Pass-through logging proxy (point a profile's baseUrl at it).

    tools/capture_prompts.py capture --out data/prompts
        Self-contained capture: answers OMP itself with a scripted model that
        spawns one subagent of every available type, once with tool intents on
        and once off, then writes templated prompts to
        data/prompts/omp-<version>/<variant>/<agent>.json.

Capture flags mirror eval/run.py (no skills, rules, context files, extensions,
title; default built-in tools) and the provider/model ids of the qwen4-eval
profile, so the captured main prompt matches what the eval run sends.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()
EVAL_PROFILE = HOME / ".omp/profiles/qwen4-eval/agent"
USER_AGENTS = HOME / ".omp/agent/agents"
CAPTURE_PROFILE = "omp-lora-capture"
PROVIDER, MODEL = "local-qwen4", "qwen4-35b-a3b"
OMP_FLAGS = [
    "-p", "--mode", "json",
    "--no-skills", "--no-rules", "--no-context-files", "--no-extensions", "--no-title",
    "--approval-mode", "yolo",
]
CWD_TOKEN, DATE_TOKEN = "{{CWD}}", "{{DATE}}"
_ids = itertools.count(1)


# ---------------------------------------------------------------- scripted model

def tool_map(body: dict) -> dict:
    return {t["function"]["name"]: t["function"] for t in body.get("tools", []) if t.get("type") == "function"}


def available_agents(task_tool: dict) -> list[str]:
    params = task_tool.get("parameters", {})
    item = params.get("properties", {}).get("tasks", {}).get("items", {})
    enum = item.get("properties", {}).get("agent", {}).get("enum")
    if enum:
        return list(enum)
    section = task_tool.get("description", "").split("# Available Agents", 1)[-1]
    return re.findall(r"^- `([\w.-]+)`", section, re.MULTILINE)


def scripted_reply(body: dict) -> tuple[str | None, list[dict]]:
    """(text, tool_calls): the main agent spawns every agent type once; everyone else answers "done"."""
    tools = tool_map(body)
    called = any(m.get("role") == "tool" for m in body.get("messages", []))
    if "task" in tools and not called:
        agents = available_agents(tools["task"])
        props = tools["task"]["parameters"].get("properties", {})
        item_props = props.get("tasks", {}).get("items", {}).get("properties", {})
        tasks = []
        for agent in agents:
            t = {"agent": agent, "task": "Reply with the word done.", "name": "Cap" + re.sub(r"[^A-Za-z0-9]", "", agent.title())[:28]}
            if "solutionSpace" in item_props:
                t["solutionSpace"] = "none: reply done"
            if "effort" in item_props:
                t["effort"] = "lo"
            tasks.append(t)
        args = {"context": "Prompt capture run.", "tasks": tasks}
        if "i" in props:
            args["i"] = "Capturing prompts: spawn one of each agent"
        return None, [{"name": "task", "arguments": args}]
    return "done", []


def sse_chunks(text: str | None, calls: list[dict]):
    base = {"id": f"cap-{next(_ids)}", "object": "chat.completion.chunk", "created": int(time.time()), "model": MODEL}
    delta: dict = {"role": "assistant"}
    if text:
        delta["content"] = text
    if calls:
        delta["tool_calls"] = [
            {"index": i, "id": f"call_{next(_ids)}", "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
            for i, c in enumerate(calls)
        ]
    yield {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else "stop"}],
           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


# ---------------------------------------------------------------- proxy server

def make_handler(log_dir: Path, upstream: str | None):
    log_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _send_json(self, code: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if upstream:
                return self._forward(None)
            self._send_json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path.endswith("/chat/completions"):
                with lock:
                    n = len(list(log_dir.glob("req-*.json")))
                    (log_dir / f"req-{n:05d}.json").write_bytes(raw)
            if upstream:
                return self._forward(raw)
            body = json.loads(raw or b"{}")
            text, calls = scripted_reply(body)
            if not body.get("stream"):
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = [{"id": f"call_{next(_ids)}", "type": "function",
                                          "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in calls]
                return self._send_json(200, {"id": "cap", "object": "chat.completion", "model": MODEL,
                                             "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
                                             "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in sse_chunks(text, calls):
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def _forward(self, raw: bytes | None):
            req = urllib.request.Request(upstream.rstrip("/") + self.path, data=raw, method=self.command)
            for k in ("Content-Type", "Authorization", "Accept"):
                if self.headers.get(k):
                    req.add_header(k, self.headers[k])
            with urllib.request.urlopen(req, timeout=3600) as resp:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := resp.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            self.close_connection = True

    return Handler


def start_server(port: int, log_dir: Path, upstream: str | None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(log_dir, upstream))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ---------------------------------------------------------------- capture run

def setup_profile(port: int) -> Path:
    """Capture profile: eval's provider/model ids behind the proxy, plus the user's agent definitions."""
    agent_dir = HOME / ".omp/profiles" / CAPTURE_PROFILE / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    models = (EVAL_PROFILE / "models.yml").read_text()
    models = re.sub(r"baseUrl: \S+", f"baseUrl: http://127.0.0.1:{port}/v1", models)
    (agent_dir / "models.yml").write_text(models)
    agents = agent_dir / "agents"
    agents.mkdir(exist_ok=True)
    for f in USER_AGENTS.glob("*.md"):
        link = agents / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    return agent_dir


def omp_version() -> str:
    out = subprocess.run(["omp", "--version"], capture_output=True, text=True, check=True).stdout
    return out.strip().split("/")[-1]


def template(text: str, cwd: Path, date: str) -> str:
    for spelling in {str(cwd.resolve()), str(cwd)}:
        text = text.replace(spelling, CWD_TOKEN)
    return text.replace(date, DATE_TOKEN)


def capture(args):
    version = omp_version()
    out_root = Path(args.out) / f"omp-{version}"
    profile_dir = setup_profile(args.port)
    for variant, intent in (("intent", "1"), ("plain", "0")):
        work = Path(tempfile.mkdtemp(prefix="omp-lora-capture-"))
        log_dir, sess_dir, cwd = work / "requests", work / "sessions", work / "cwd"
        cwd.mkdir()
        server = start_server(args.port, log_dir, None)
        try:
            env = {**os.environ, "PI_INTENT_TRACING": intent}
            env.pop("OMP_PROFILE", None)
            cmd = ["omp", "--profile", CAPTURE_PROFILE, "--model", f"{PROVIDER}/{MODEL}", *OMP_FLAGS,
                   "--cwd", str(cwd), "--session-dir", str(sess_dir), "--max-time", "300",
                   "Spawn one subagent of every available type."]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600, check=False)
            if proc.returncode:
                print(proc.stderr[-2000:], file=sys.stderr)
        finally:
            server.shutdown()
            server.server_close()
        written = extract(log_dir, sess_dir, cwd, out_root / variant, version, intent == "1")
        print(f"{variant}: {len(list(log_dir.glob('req-*.json')))} requests -> {written}")
        if not args.keep:
            shutil.rmtree(work)
        else:
            print(f"  raw: {work}")
    print(f"profile: {profile_dir}")


def extract(log_dir: Path, sess_dir: Path, cwd: Path, out_dir: Path, version: str, intent: bool) -> list[str]:
    """Label each captured request with its agent type via the session_init records, then template it."""
    by_prompt: dict[str, str] = {}
    for f in sess_dir.rglob("*.jsonl"):
        with f.open() as fh:
            for line in itertools.islice(fh, 20):
                if '"session_init"' in line:
                    rec = json.loads(line)
                    by_prompt["\n\n".join(rec["systemPrompt"])] = rec.get("agent") or "main"
                    break
    out_dir.mkdir(parents=True, exist_ok=True)
    date = time.strftime("%Y-%m-%d")
    written = []
    for f in sorted(log_dir.glob("req-*.json")):
        body = json.loads(f.read_bytes())
        msgs = body.get("messages", [])
        system = "\n\n".join(m["content"] if isinstance(m["content"], str) else "".join(p.get("text", "") for p in m["content"])
                             for m in msgs if m.get("role") in ("system", "developer"))
        tools = tool_map(body)
        agent = by_prompt.get(system) or ("main" if "task" in tools else None)
        if agent is None or agent in written:  # aux calls (judges, summaries) carry no agent tools
            continue
        # OMP prepends the date/cwd reminder to the first user turn at request time; logs never store it.
        first_user = next(m for m in msgs if m.get("role") == "user")
        parts = first_user["content"] if isinstance(first_user["content"], list) else []
        prefix = parts[0].get("text", "") if len(parts) > 1 else ""
        rec = {
            "omp_version": version, "agent": agent, "intent_tracing": intent,
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "system": template(system, cwd, date),
            "user_prefix": template(prefix, cwd, date) if CWD_TOKEN in template(prefix, cwd, date) else None,
            "tools": json.loads(template(json.dumps(body.get("tools", [])), cwd, date)),
            "request_params": {k: v for k, v in body.items() if k not in ("messages", "tools")},
        }
        (out_dir / f"{agent}.json").write_text(json.dumps(rec, indent=1))
        written.append(agent)
    return sorted(written)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="pass-through logging proxy")
    s.add_argument("--upstream", required=True)
    s.add_argument("--port", type=int, default=18095)
    s.add_argument("--log", required=True)
    c = sub.add_parser("capture", help="scripted capture of every agent type")
    c.add_argument("--out", default=str(ROOT / "data/prompts"))
    c.add_argument("--port", type=int, default=18095)
    c.add_argument("--keep", action="store_true", help="keep raw requests and sessions")
    args = ap.parse_args()
    if args.cmd == "serve":
        server = start_server(args.port, Path(args.log), args.upstream)
        print(f"proxy :{args.port} -> {args.upstream}, logging to {args.log}", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            server.shutdown()
    else:
        capture(args)


if __name__ == "__main__":
    main()
