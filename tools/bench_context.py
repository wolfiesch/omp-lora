#!/usr/bin/env python3
"""Long-context decode and prefill on the Mac: llama.cpp (Q4_K_M) and oMLX (oQ4e-mtp), base vs v3 at scale 0.5
(alpha-baked adapter), MTP on, at 4k / 16k / 32k / 64k prompt tokens.

    python3 tools/bench_context.py llama omlx

Prompt: public source text (llama.cpp gguf-py/gguf/*.py, concatenated) cut to the target token count with llama.cpp's
tokenizer, then a question; greedy, 256 new tokens, ignore_eos, no prompt cache, 2 rounds per cell.
llama.cpp numbers come from the server's own timings; oMLX prefill is time to first streamed token and decode is
(tokens - 1) / (last - first token time). Results: data/mac-lora/results/context-<engine>.json (+ .server.log).
"""

import json
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BENCH = Path.home() / "tmp/qwen4-bench.mJepCp"
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "data/mac-lora"
SRC_DIR = Path(
    "/tmp/maclora/llama.cpp-b12973/gguf-py/gguf"
)  # ~80k+ tokens of public Python, no repetition
CTX = [4096, 16384, 32768, 65536]
N, ITERS = 256, 2
QUESTION = "\n\nWhich class in the code above handles the linear-attention projections, and how would you test it?"
LLAMA_ADAPTER = HERE / "gguf/lora-v3-merged-f16-s0.5.gguf"
OMLX_ADAPTER = ROOT / "data/runs/v3/ckpt-00959-s0.5"
OMLX_MODEL = "Qwen4-35B-A3B-oQ4e-mtp"
PROMPTS_FILE = HERE / "results/context-prompts.json"


def post(url, body, timeout=1800):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(proc, url, limit=900):
    t0 = time.monotonic()
    while proc.poll() is None and time.monotonic() - t0 < limit:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 1)
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"server not ready ({url}, exit {proc.poll()})")


def wrap(text):
    return f"<|im_start|>user\n{text}{QUESTION}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def build_prompts(base):
    """Cut the source to each target length (prompt tokens including the chat wrapper)."""
    text = "".join(
        f"# file: {p.name}\n{p.read_text()}\n" for p in sorted(SRC_DIR.glob("*.py"))
    )
    ids = post(base + "/tokenize", {"content": text})["tokens"]
    if len(ids) < CTX[-1]:
        raise SystemExit(f"source corpus has {len(ids)} tokens, fewer than {CTX[-1]}")
    overhead = len(post(base + "/tokenize", {"content": wrap("")})["tokens"])
    out = {}
    for c in CTX:
        text = post(base + "/detokenize", {"tokens": ids[: c - overhead]})["content"]
        out[str(c)] = wrap(text)
    PROMPTS_FILE.write_text(json.dumps(out))
    return out


def llama():
    port = free_port()
    args = [
        "-m",
        str(BENCH / "Qwen4-35B-A3B-Q4_K_M.gguf"),
        "-md",
        str(BENCH / "mtp-Qwen4-35B-A3B-Q4_K_M.gguf"),
        "-ngl",
        "99",
        "-ngld",
        "99",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        "1",
        "-c",
        str(CTX[-1] + 2048),
        "--no-cache-prompt",
        "--lora",
        str(LLAMA_ADAPTER),
    ]
    log = HERE / "results/context-llama.server.log"
    out = {
        "engine": "llama.cpp b12973 Q4_K_M + MTP draft",
        "command": "llama-server " + " ".join(args).replace(str(BENCH) + "/", ""),
    }
    with log.open("w") as lf:
        proc = subprocess.Popen(
            [str(BENCH / "llama-b12973/llama-server"), *args],
            cwd=BENCH,
            stdout=lf,
            stderr=lf,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            out["load_s"] = wait_ready(proc, base + "/health")
            prompts = build_prompts(base)
            runs = []
            for arm, scale in (("base", 0.0), ("v3s0.5", 1.0)):
                post(base + "/lora-adapters", [{"id": 0, "scale": scale}])
                post(
                    base + "/completion",
                    {
                        "prompt": prompts["4096"],
                        "n_predict": 16,
                        "temperature": 0,
                        "top_k": 1,
                        "cache_prompt": False,
                    },
                )
                for c in CTX:
                    for i in range(ITERS):
                        r = post(
                            base + "/completion",
                            {
                                "prompt": prompts[str(c)],
                                "n_predict": N,
                                "temperature": 0,
                                "top_k": 1,
                                "seed": 17,
                                "cache_prompt": False,
                                "ignore_eos": True,
                            },
                        )
                        t = r["timings"]
                        runs.append(
                            {
                                "arm": arm,
                                "ctx": c,
                                "iteration": i,
                                "prompt_n": t["prompt_n"],
                                "prefill_tps": t["prompt_per_second"],
                                "decode_tps": t["predicted_per_second"],
                                "predicted_n": t["predicted_n"],
                                "draft_n": t.get("draft_n"),
                                "draft_accepted": t.get("draft_n_accepted"),
                            }
                        )
                        print(json.dumps(runs[-1]), flush=True)
            out["runs"] = runs
        finally:
            proc.terminate()
            proc.wait(60)
    (HERE / "results/context-llama.json").write_text(json.dumps(out, indent=1))


def omlx():
    prompts = json.loads(PROMPTS_FILE.read_text())
    runs, out = [], {"engine": f"oMLX 0.8.5 {OMLX_MODEL}, mtp_enabled"}
    for arm in ("base", "v3s0.5"):
        home = Path(f"/tmp/maclora/omlx-home-context-{arm}")
        home.mkdir(parents=True, exist_ok=True)
        cfg = {"trust_remote_code": True, "mtp_enabled": True}
        if arm != "base":
            cfg["lora_adapter"] = str(OMLX_ADAPTER)
        (home / "model_settings.json").write_text(
            json.dumps({"version": 3, "models": {OMLX_MODEL: cfg}}, indent=2)
        )
        port = free_port()
        args = [
            "serve",
            "--model-dir",
            str(BENCH / "omlx-models"),
            "--base-path",
            str(home),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--headless",
            "--no-cache",
            "--log-level",
            "info",
            "--memory-guard-gb",
            "45",
        ]
        log = HERE / f"results/context-omlx-{arm}.server.log"
        with log.open("w") as lf:
            proc = subprocess.Popen(
                [str(BENCH / "venv-omlx/bin/omlx"), *args],
                cwd=BENCH,
                stdout=lf,
                stderr=lf,
            )
            try:
                base = f"http://127.0.0.1:{port}"
                wait_ready(proc, base + "/v1/models")
                post(
                    base + "/v1/completions",
                    {
                        "model": OMLX_MODEL,
                        "prompt": prompts["4096"],
                        "max_tokens": 16,
                        "temperature": 0,
                    },
                )
                for c in CTX:
                    for i in range(ITERS):
                        n_mtp = log.read_text().count("MTP[0]")
                        req = urllib.request.Request(
                            base + "/v1/completions",
                            data=json.dumps(
                                {
                                    "model": OMLX_MODEL,
                                    "prompt": prompts[str(c)],
                                    "max_tokens": N,
                                    "temperature": 0,
                                    "top_k": 1,
                                    "seed": 17,
                                    "stream": True,
                                    "stream_options": {"include_usage": True},
                                    "ignore_eos": True,
                                }
                            ).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        t0, times, usage = time.monotonic(), [], None
                        with urllib.request.urlopen(req, timeout=1800) as res:
                            for line in res:
                                if not line.startswith(b"data:"):
                                    continue
                                p = line[5:].strip()
                                if p == b"[DONE]":
                                    break
                                ev = json.loads(p)
                                if any(
                                    ch.get("text") for ch in ev.get("choices") or []
                                ):
                                    times.append(time.monotonic())
                                usage = ev.get("usage") or usage
                        time.sleep(0.5)
                        acc = re.findall(
                            r"MTP\[0\].*?accept=(\d+)/(\d+)", log.read_text()
                        )[n_mtp:]
                        gen = (usage or {}).get("completion_tokens", len(times))
                        pn = (usage or {}).get("prompt_tokens", c)
                        runs.append(
                            {
                                "arm": arm,
                                "ctx": c,
                                "iteration": i,
                                "prompt_n": pn,
                                "ttft_s": round(times[0] - t0, 2),
                                "prefill_tps": round(pn / (times[0] - t0), 1),
                                "decode_tps": round((gen - 1) / (times[-1] - times[0]), 1),
                                "predicted_n": gen,
                                "draft_n": sum(int(b) for _, b in acc) or None,
                                "draft_accepted": sum(int(a) for a, _ in acc) or None,
                            }
                        )
                        print(json.dumps(runs[-1]), flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    out["runs"] = runs
    (HERE / "results/context-omlx.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for engine in sys.argv[1:]:
        {"llama": llama, "omlx": omlx}[engine]()
