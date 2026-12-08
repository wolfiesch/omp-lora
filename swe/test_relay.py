"""Tests for upstream HTTPS/prefix/auth/retry/usage handling in swe/relay.py."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from swe.relay import Relay, join_upstream_path, parse_usage


def test_join_upstream_path():
    assert join_upstream_path("", "/v1/chat/completions") == "/v1/chat/completions"
    assert join_upstream_path("/v1", "/v1/chat/completions") == "/v1/chat/completions"
    assert join_upstream_path("/api/v1", "/v1/chat/completions") == "/api/v1/chat/completions"
    assert join_upstream_path("/api/v1/", "/v1/models") == "/api/v1/models"
    assert join_upstream_path("/custom", "/v1/models") == "/custom/v1/models"


def test_parse_usage_nested_sse_and_json():
    sse = (
        b'data: {"id":"1","choices":[{"delta":{"content":"ok"}}]}\n\n'
        b'data: {"id":"1","choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":45,"prompt_tokens_details":{"cached_tokens":900}}}\n\n'
        b"data: [DONE]\n\n"
    )
    assert parse_usage(sse) == (1200, 900, 45)
    assert parse_usage(b'{"usage":{"prompt_tokens":50,"completion_tokens":12}}') == (50, None, 12)


def test_relay_auth_extra_body_prefix_retry_and_capture(tmp_path: Path):
    seen_requests = []
    attempts = {"count": 0}

    class UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            attempts["count"] += 1
            seen_requests.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(raw),
                }
            )
            if attempts["count"] == 1:
                err = b'{"error":"rate limit"}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            sse = (
                b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":80}}}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    up = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    up.daemon_threads = True
    threading.Thread(target=up.serve_forever, daemon=True).start()

    log_path = tmp_path / "relay.jsonl"
    cap_dir = tmp_path / "contexts"
    relay = Relay(
        f"http://127.0.0.1:{up.server_port}/api/v1",
        "deepseek/deepseek-v3.2",
        "127.0.0.1",
        0,
        log_path,
        capture_dir=cap_dir,
        api_key="test-secret-token",
        extra_body={"reasoning": {"effort": "high"}},
        retry_delays=(0.01, 0.01),
    )
    try:
        payload = {
            "model": "local-qwen4/qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": "You are OMP."},
                {"role": "user", "content": "Fix bug"},
            ],
            "tools": [{"type": "function", "function": {"name": "read"}}],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{relay.port}/t/task-1/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            body = resp.read()
        assert b"hi" in body

        assert len(seen_requests) == 2
        assert seen_requests[1]["path"] == "/api/v1/chat/completions"
        assert seen_requests[1]["auth"] == "Bearer test-secret-token"
        assert seen_requests[1]["body"]["model"] == "deepseek/deepseek-v3.2"
        assert seen_requests[1]["body"]["reasoning"] == {"effort": "high"}

        # Captured context must preserve the original OMP payload without extra_body or API keys
        ctx = json.loads((cap_dir / "task-1.json").read_text())
        assert "reasoning" not in ctx
        assert "test-secret-token" not in (cap_dir / "task-1.json").read_text()

        # relay.jsonl must log parsed usage including cached_tokens and never log the API key
        log_text = log_path.read_text()
        assert "test-secret-token" not in log_text
        logged = json.loads(log_text.splitlines()[-1])
        assert logged["status"] == 200
        assert logged["prompt_tokens"] == 100
        assert logged["cached_tokens"] == 80
        assert logged["completion_tokens"] == 20
    finally:
        relay.close()
        up.shutdown()
        up.server_close()
