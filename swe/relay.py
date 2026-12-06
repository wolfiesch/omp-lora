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
USAGE = re.compile(rb'"usage"\s*:\s*(\{[^{}]*\})')
PATH = re.compile(r"^/t/([\w.-]+)(/v1/(?:models|chat/completions))$")


def make_handler(upstream: str, serve_model: str, log_path: Path):
    up = urlsplit(upstream)
    lock = threading.Lock()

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
            if raw:
                body = json.loads(raw)
                body["model"] = serve_model
                raw = json.dumps(body).encode()
            t0 = time.monotonic()
            row = {
                "ts": round(time.time(), 3),
                "key": key,
                "path": api_path,
                "status": None,
                "ttfb_s": None,
                "dur_s": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "client_closed": False,
            }
            tail = b""
            conn = http.client.HTTPConnection(up.hostname, up.port, timeout=1800)
            try:
                headers = {
                    k: self.headers[k]
                    for k in ("Content-Type", "Accept")
                    if self.headers.get(k)
                }
                conn.request(self.command, api_path, body=raw, headers=headers)
                resp = conn.getresponse()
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
                while chunk := resp.read1(65536):
                    tail = (tail + chunk)[-4096:]
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                row["client_closed"] = True
            except OSError as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:200]
                if row["status"] is None:
                    try:
                        self._deny(502, "upstream unreachable")
                    except OSError:
                        pass
            finally:
                conn.close()
                row["dur_s"] = round(time.monotonic() - t0, 3)
                if u := USAGE.findall(tail):
                    try:
                        usage = json.loads(u[-1])
                        row["prompt_tokens"], row["completion_tokens"] = (
                            usage.get("prompt_tokens"),
                            usage.get("completion_tokens"),
                        )
                    except json.JSONDecodeError:
                        pass
                log(row)
            self.close_connection = True

        def do_GET(self):
            self._forward(None)

        def do_POST(self):
            self._forward(self.rfile.read(int(self.headers.get("Content-Length", 0))))

    return Handler


class Relay:
    """Threaded relay bound to `host`; `port=0` picks a free one."""

    def __init__(
        self, upstream: str, serve_model: str, host: str, port: int, log_path: Path
    ):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.server = ThreadingHTTPServer(
            (host, port), make_handler(upstream, serve_model, log_path)
        )
        self.server.daemon_threads = True
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
