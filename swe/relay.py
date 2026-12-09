"""Relay between OMP in an offline container and the box's vLLM server.

OMP keeps one model config for every arm (the model id is part of its system prompt). The relay swaps in the
served model name (`qwen4-35b-a3b` for base, `lora`/an adapter name for LoRA arms), exposes only the inference
API, and logs per-request timing and token usage under the task key carried in the URL path:

    base_url http://<relay host>:<port>/t/<task key>/v1   ->   <upstream>/v1
"""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HOP = {"transfer-encoding", "connection", "content-length", "keep-alive"}
PATH = re.compile(r"^/t/([\w.-]+)(/v1/(?:models|chat/completions))$")
RETRY_STATUSES = {429, 502, 503, 504}
DEFAULT_RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0, 32.0)


def join_upstream_path(upstream_path: str, api_path: str) -> str:
    """Join an upstream base path (e.g. '' or '/api/v1') with '/v1/...' without duplicating '/v1'."""
    base = upstream_path.rstrip("/")
    if base.endswith("/v1") and api_path.startswith("/v1/"):
        return base + api_path[3:]
    return base + api_path


def parse_usage(tail: bytes) -> tuple[int | None, int | None, int | None]:
    """Extract (prompt_tokens, cached_tokens, completion_tokens) from trailing JSON or SSE chunks."""
    text = tail.decode("utf-8", errors="ignore")
    for raw_line in reversed(text.splitlines()):
        line = raw_line.strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]" or '"usage"' not in line:
            continue
        start = line.find("{")
        if start < 0:
            continue
        try:
            obj = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        usage = obj.get("usage") if isinstance(obj, dict) else None
        if isinstance(usage, dict):
            details = usage.get("prompt_tokens_details")
            cached = (
                details.get("cached_tokens")
                if isinstance(details, dict)
                else usage.get("cache_read_input_tokens")
            )
            return (
                usage.get("prompt_tokens"),
                cached,
                usage.get("completion_tokens"),
            )
    return None, None, None


def make_handler(
    upstream: str,
    serve_model: str,
    log_path: Path,
    capture_dir: Path | None = None,
    api_key: str | None = None,
    extra_body: dict | None = None,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
    max_requests: int = 0,
    step_counts: dict[str, int] | None = None,
):
    up = urlsplit(upstream)
    if up.scheme not in {"http", "https"} or not up.hostname:
        raise ValueError(f"unsupported upstream URL: {upstream}")
    up_port = up.port or (443 if up.scheme == "https" else 80)
    conn_cls = (
        http.client.HTTPSConnection
        if up.scheme == "https"
        else http.client.HTTPConnection
    )
    lock = threading.Lock()
    captured: dict[str, dict] = {}
    step_counts = {} if step_counts is None else step_counts
    if capture_dir is not None:
        capture_dir.mkdir(parents=True, exist_ok=True)

    def maybe_capture(key: str, body: dict) -> None:
        # OMP's tool-less side requests (the model probe, titles) carry no agent context.
        if capture_dir is None or not body.get("tools"):
            return
        messages = body.get("messages", [])
        user = next((m for m in messages if m.get("role") == "user"), None)
        candidate = {
            "system": [m for m in messages if m.get("role") in {"system", "developer"}],
            "user": user,
            "tools": body.get("tools", []),
        }
        with lock:
            ctx = captured.get(key)
            path = capture_dir / f"{key}.json"
            if ctx is None:
                ctx = candidate | {"mutated_context": False}
                captured[key] = ctx
                path.write_text(json.dumps(ctx, ensure_ascii=False) + "\n")
            elif (
                ctx["system"] != candidate["system"]
                and ctx["tools"] != candidate["tools"]
            ):
                return  # a side request (e.g. the background-job status widget), not the agent's context
            elif not ctx["mutated_context"] and any(
                ctx[k] != v for k, v in candidate.items()
            ):
                ctx["mutated_context"] = True
                # The first differing request, so a reader can tell what changed.
                ctx["mutation"] = {k: v for k, v in candidate.items() if ctx[k] != v}
                path.write_text(json.dumps(ctx, ensure_ascii=False) + "\n")

    def log(row: dict) -> None:
        with lock, log_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):  # request lines go to the jsonl log
            pass

        def _deny(self, code: int, msg: str) -> None:
            body = json.dumps({"error": msg}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _forward(self, raw: bytes | None) -> None:
            m = PATH.match(self.path)
            allowed = {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}
            if not m or (self.command, m.group(2)) not in allowed:
                return self._deny(404, "not found")
            key, api_path = m.groups()
            target_path = join_upstream_path(up.path, api_path)
            if raw:
                body = json.loads(raw)
                if api_path.endswith("chat/completions"):
                    maybe_capture(key, body)
                    if extra_body:
                        body = body | extra_body
                body["model"] = serve_model
                raw = json.dumps(body).encode()
            if max_requests and api_path.endswith("chat/completions"):
                with lock:
                    step_counts[key] = step_counts.get(key, 0) + 1
                    over = step_counts[key] > max_requests
                if over:
                    log({"ts": round(time.time(), 3), "key": key, "path": api_path, "status": 400, "denied": "step_limit"})
                    return self._deny(400, f"step limit reached: {max_requests} model requests for this task")
            t0 = time.monotonic()
            row = {
                "ts": round(time.time(), 3),
                "key": key,
                "path": api_path,
                "status": None,
                "ttfb_s": None,
                "dur_s": None,
                "prompt_tokens": None,
                "cached_tokens": None,
                "completion_tokens": None,
                "client_closed": False,
            }
            headers = {
                k: self.headers[k]
                for k in ("Content-Type", "Accept")
                if self.headers.get(k)
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            tail = b""
            max_attempts = max(1, len(retry_delays))
            headers_sent = False
            try:
                for attempt in range(max_attempts):
                    conn = conn_cls(up.hostname, up_port, timeout=1800)
                    try:
                        conn.request(self.command, target_path, body=raw, headers=headers)
                        resp = conn.getresponse()
                        if resp.status in RETRY_STATUSES and attempt < max_attempts - 1:
                            resp.read()
                            conn.close()
                            time.sleep(retry_delays[attempt])
                            continue
                        row["status"], row["ttfb_s"] = (
                            resp.status,
                            round(time.monotonic() - t0, 3),
                        )
                        self.send_response(resp.status)
                        for k, v in resp.getheaders():
                            if k.lower() not in HOP:
                                self.send_header(k, v)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True
                        while chunk := resp.read1(65536):
                            tail = (tail + chunk)[-16384:]
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        conn.close()
                        break
                    except (BrokenPipeError, ConnectionResetError):
                        conn.close()
                        if headers_sent:
                            raise
                        if attempt < max_attempts - 1:
                            time.sleep(retry_delays[attempt])
                            continue
                        raise
                    except OSError as exc:
                        conn.close()
                        if not headers_sent and attempt < max_attempts - 1:
                            time.sleep(retry_delays[attempt])
                            continue
                        raise exc
            except (BrokenPipeError, ConnectionResetError):
                row["client_closed"] = True
            except OSError as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:200]
                if not headers_sent:
                    try:
                        self._deny(502, "upstream unreachable")
                    except OSError:
                        pass
            finally:
                row["dur_s"] = round(time.monotonic() - t0, 3)
                pt, ct, cpt = parse_usage(tail)
                if pt is not None:
                    row["prompt_tokens"] = pt
                if ct is not None:
                    row["cached_tokens"] = ct
                if cpt is not None:
                    row["completion_tokens"] = cpt
                log(row)
            self.close_connection = True

        def do_GET(self):
            self._forward(None)

        def do_POST(self):
            self._forward(self.rfile.read(int(self.headers.get("Content-Length", 0))))

    return Handler


class Relay:
    """Threaded relay bound to `host`; `port=0` picks a free one. `max_requests` caps chat completions per task
    key (0 = no cap); `step_counts` holds the count per key, refused requests included."""

    def __init__(
        self,
        upstream: str,
        serve_model: str,
        host: str,
        port: int,
        log_path: Path,
        capture_dir: Path | None = None,
        api_key: str | None = None,
        extra_body: dict | None = None,
        retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
        max_requests: int = 0,
    ):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.step_counts: dict[str, int] = {}
        self.server = ThreadingHTTPServer(
            (host, port),
            make_handler(
                upstream,
                serve_model,
                log_path,
                capture_dir=capture_dir,
                api_key=api_key,
                extra_body=extra_body,
                retry_delays=retry_delays,
                max_requests=max_requests,
                step_counts=self.step_counts,
            ),
        )
        self.server.daemon_threads = True
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
