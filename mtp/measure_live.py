#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tiktoken>=0.9", "transformers==5.26.*", "xgrammar", "numpy"]
# ///
"""Live MTP draft acceptance / decode speed on held-out OMP agent prompts (llama.cpp or oMLX).

The offline metric (train.py) is teacher-forced on recorded sessions. This replays the same held-out
sessions through a real server: the prompt is the recorded context up to the start of an assistant turn, the
server decodes greedily (n_predict tokens, stops at EOS) and reports how many drafted tokens it accepted. The
base model's greedy output does not depend on the draft, so two drafts see identical prompts and (up to float
noise) generate identical text; only acceptance and speed differ.

  prepare   (uv run; needs the tokenizer)  data/mtp/seqs.jsonl -> data/mtp/live-prompts.json
  run llama (plain python3)                starts llama-server itself on a free port, replays, stops it
  run omlx  (plain python3)                starts `omlx serve` itself on a free port, replays, stops it
  compare   (plain python3)                paired comparison of two result files, cluster bootstrap over sessions

  uv run mtp/measure_live.py prepare --split test --limit 60
  python3 mtp/measure_live.py run llama --tag shipped --draft ~/tmp/qwen4-bench.mJepCp/mtp-Qwen4-35B-A3B-Q4_K_M.gguf  # the default
  python3 mtp/measure_live.py run llama --tag scrubbed --draft data/mtp/gguf/tuned-scrubbed/mtp-tuned-Q4_K_M.gguf
  python3 mtp/measure_live.py compare data/mtp/live/llama-shipped.json data/mtp/live/llama-scrubbed.json

Results: data/mtp/live/<engine>-<tag>.json (+ .server.log). Every server is a fresh process on a free port; the
integration owner's server (port 18090) is untouched, but both do not fit in memory at once: stop it first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = Path.home() / "tmp/qwen4-bench.mJepCp"
PROMPTS = ROOT / "data/mtp/live-prompts.json"
OUT = ROOT / "data/mtp/live"


# ---- prepare ---------------------------------------------------------------------------------------------


def prepare(a) -> None:
    sys.path.insert(0, str(ROOT / "mtp"))
    import data as mtpdata

    tok, _ = mtpdata.load_format().load()
    with open(a.seqs) as f:
        seqs = [r for r in map(json.loads, f) if r["split"] == a.split]
    seqs.sort(key=lambda s: (s["task"], s["id"]))
    want = max(1, a.limit // a.per_seq)
    step = max(1, len(seqs) // want)
    chosen = seqs[::step][:want]
    out = []
    for s in chosen:
        turn = s["turn"]
        starts: dict[int, list[int]] = {}
        for i, t in enumerate(turn):
            if t >= 0:
                st = starts.setdefault(t, [i, 0])
                st[1] += 1
        cand = [
            (t, i, n)
            for t, (i, n) in sorted(starts.items())
            if n >= a.min_gen and a.min_prompt <= i <= a.max_prompt
        ]
        if not cand:
            continue
        picks = {
            round(k * (len(cand) - 1) / max(a.per_seq - 1, 1)) for k in range(a.per_seq)
        }
        for k in sorted(picks):
            t, i, n = cand[k]
            ids = s["ids"][:i]
            out.append(
                {
                    "id": f"{s['id']}#t{t}",
                    "session": s["id"],
                    "task": s["task"],
                    "turn": t,
                    "gen_tokens": n,
                    "ids": ids,
                    "text": tok.decode(ids, skip_special_tokens=False),
                }
            )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    toks = [len(p["ids"]) for p in out]
    print(
        f"{len(out)} prompts from {len(chosen)} {a.split} sessions, "
        f"{len({p['task'] for p in out})} tasks; prompt tokens min/median/max "
        f"{min(toks)}/{int(statistics.median(toks))}/{max(toks)} -> {a.out}"
    )


# ---- run -------------------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(proc, url: str, deadline: float) -> None:
    t0 = time.monotonic()
    while True:
        if proc.poll() is not None:
            sys.exit(f"server exited {proc.returncode}; see its log")
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        if time.monotonic() - t0 > deadline:
            sys.exit(f"server not ready after {deadline:.0f}s")
        time.sleep(0.5)


def load_prompts(a) -> list[dict]:
    prompts = json.loads(a.prompts.read_text())
    return prompts[: a.limit] if a.limit else prompts


def stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_llama(a, prompts) -> tuple[dict, list[dict]]:
    port = free_port()
    ctx = max(len(p["ids"]) for p in prompts) + a.n_predict + 512
    args = [
        "-m", str(Path(a.model).expanduser().resolve()), "--host", "127.0.0.1", "--port", str(port), "-np", "1",
        "-c", str(ctx), "-ngl", "99",
    ]  # fmt: skip
    if a.mtp:
        args += [
            "-md", str(Path(a.draft).expanduser().resolve()), "-ngld", "99", "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(a.draft_n_max),
        ]  # fmt: skip
    log = a.out_dir / f"llama-{a.tag}.server.log"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"command": "llama-server " + " ".join(args), "draft": str(a.draft) if a.mtp else ""}
    reqs = []
    with log.open("w") as lf:
        proc = subprocess.Popen(
            [str(a.server), *args], cwd=Path(a.server).parent, stdout=lf, stderr=lf
        )
        try:
            base = f"http://127.0.0.1:{port}"
            wait_ready(proc, base + "/health", 900)
            body0 = {"temperature": 0, "top_k": 1, "seed": 17, "cache_prompt": True}
            post(
                base + "/completion",
                {"prompt": prompts[0]["ids"][:2048], "n_predict": 8, **body0},
            )
            for k, p in enumerate(prompts):
                r = post(
                    base + "/completion",
                    {"prompt": p["ids"], "n_predict": a.n_predict, **body0},
                )
                t = r["timings"]
                reqs.append(
                    {
                        "id": p["id"],
                        "session": p["session"],
                        "task": p["task"],
                        "prompt_tokens": len(p["ids"]),
                        "prompt_n": t["prompt_n"],
                        "n": t["predicted_n"],
                        "ms": t["predicted_ms"],
                        "drafted": t.get("draft_n", 0) or 0,
                        "accepted": t.get("draft_n_accepted", 0) or 0,
                        "text_sha": hashlib.sha256(r["content"].encode()).hexdigest()[
                            :16
                        ],
                        "head": r["content"][:120],
                    }
                )
                print(f"[{k + 1}/{len(prompts)}] {summ(reqs[-1:])}", flush=True)
        finally:
            stop(proc)
    return meta, reqs


def run_omlx(a, prompts) -> tuple[dict, list[dict]]:
    a.model_dir = Path(a.model_dir).expanduser().resolve()  # the server runs in another cwd
    model_id = a.model_name or next(
        p.name for p in sorted(a.model_dir.iterdir()) if p.is_dir()
    )
    home = Path(f"/tmp/mtp-omlx-home-{a.tag}")
    home.mkdir(parents=True, exist_ok=True)
    cfg = {"trust_remote_code": True, "mtp_enabled": a.mtp}
    (home / "model_settings.json").write_text(
        json.dumps({"version": 3, "models": {model_id: cfg}}, indent=2)
    )
    port = free_port()
    args = [
        "serve", "--model-dir", str(a.model_dir), "--base-path", str(home), "--host", "127.0.0.1",
        "--port", str(port), "--headless", "--no-cache", "--log-level", "info",
        "--memory-guard-gb", "45",
    ]  # fmt: skip
    a.out_dir.mkdir(parents=True, exist_ok=True)
    log = a.out_dir / f"omlx-{a.tag}.server.log"
    meta = {"command": "omlx " + " ".join(args), "model_settings": cfg}
    reqs = []
    with log.open("w") as lf:
        proc = subprocess.Popen([str(a.omlx), *args], cwd=BENCH, stdout=lf, stderr=lf)
        try:
            base = f"http://127.0.0.1:{port}"
            wait_ready(proc, base + "/v1/models", 600)

            def mtp_lines() -> list[tuple[int, int]]:
                found = re.findall(r"MTP\[\d+\].*?accept=(\d+)/(\d+)", log.read_text())
                return [(int(x), int(y)) for x, y in found]

            post(
                base + "/v1/completions",
                {
                    "model": model_id,
                    "prompt": prompts[0]["text"][:6000],
                    "max_tokens": 8,
                    "temperature": 0,
                    "top_k": 1,
                },
            )
            for k, p in enumerate(prompts):
                seen = len(mtp_lines())
                req = urllib.request.Request(
                    base + "/v1/completions",
                    json.dumps(
                        {
                            "model": model_id, "prompt": p["text"], "max_tokens": a.n_predict,
                            "temperature": 0, "top_k": 1, "seed": 17, "stream": True,
                            "stream_options": {"include_usage": True},
                        }
                    ).encode(),
                    {"Content-Type": "application/json"},
                )  # fmt: skip
                times, text, usage = [], [], None
                with urllib.request.urlopen(req, timeout=1800) as res:
                    for line in res:
                        if not line.startswith(b"data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == b"[DONE]":
                            break
                        ev = json.loads(raw)
                        for c in ev.get("choices") or []:
                            if c.get("text"):
                                times.append(time.monotonic())
                                text.append(c["text"])
                        usage = ev.get("usage") or usage
                n = usage["completion_tokens"]
                acc = drafted = 0
                for _ in range(
                    20
                ):  # the server logs the request's MTP line just after the stream ends
                    new = mtp_lines()[seen:]
                    if new or not a.mtp:
                        acc, drafted = sum(x for x, _ in new), sum(y for _, y in new)
                        break
                    time.sleep(0.25)
                content = "".join(text)
                reqs.append(
                    {
                        "id": p["id"], "session": p["session"], "task": p["task"],
                        "prompt_tokens": len(p["ids"]), "prompt_n": usage.get("prompt_tokens"),
                        "n": n - 1, "ms": (times[-1] - times[0]) * 1000,
                        "drafted": drafted, "accepted": acc,
                        "text_sha": hashlib.sha256(content.encode()).hexdigest()[:16],
                        "head": content[:120],
                    }
                )  # fmt: skip
                print(f"[{k + 1}/{len(prompts)}] {summ(reqs[-1:])}", flush=True)
        finally:
            stop(proc)
    return meta, reqs


def summ(reqs: list[dict]) -> str:
    n = sum(r["n"] for r in reqs)
    ms = sum(r["ms"] for r in reqs)
    d = sum(r["drafted"] for r in reqs)
    acc = sum(r["accepted"] for r in reqs)
    rate = f"{acc / d:.3f} ({acc}/{d})" if d else "n/a"
    return f"accept {rate}  decode {n / ms * 1000 if ms else 0:.1f} tok/s  ({n} tokens)"


def run(a) -> None:
    prompts = load_prompts(a)
    t0 = time.time()
    meta, reqs = (run_llama if a.engine == "llama" else run_omlx)(a, prompts)
    out = {
        "engine": a.engine,
        "tag": a.tag,
        "n_predict": a.n_predict,
        "prompts": str(a.prompts),
        "wall_s": round(time.time() - t0),
        **meta,
        "requests": reqs,
    }
    path = a.out_dir / f"{a.engine}-{a.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\n{a.engine}/{a.tag}: {summ(reqs)}\n-> {path}")


# ---- compare ---------------------------------------------------------------------------------------------


def pooled(reqs: list[dict]) -> tuple[float, float]:
    d = sum(r["drafted"] for r in reqs)
    ms = sum(r["ms"] for r in reqs)
    return (
        sum(r["accepted"] for r in reqs) / d if d else float("nan"),
        sum(r["n"] for r in reqs) / ms * 1000 if ms else float("nan"),
    )


def compare(a) -> None:
    A, B = (json.loads(Path(p).read_text()) for p in (a.a, a.b))
    ra = {r["id"]: r for r in A["requests"]}
    rb = {r["id"]: r for r in B["requests"]}
    ids = [i for i in ra if i in rb]
    same = sum(ra[i]["text_sha"] == rb[i]["text_sha"] for i in ids)
    sessions: dict[str, list[str]] = {}
    for i in ids:
        sessions.setdefault(ra[i]["session"], []).append(i)
    keys = list(sessions)
    print(
        f"{len(ids)} paired prompts, {len(keys)} sessions; identical greedy text {same}/{len(ids)}"
    )
    for name, X in (("A " + A["tag"], ra), ("B " + B["tag"], rb)):
        acc, tps = pooled([X[i] for i in ids])
        print(f"  {name:20s} accept {acc:.4f}  decode {tps:.2f} tok/s")

    def stat(sample: list[str]) -> tuple[float, float]:
        xa = [ra[i] for i in sample]
        xb = [rb[i] for i in sample]
        (aa, ta), (ab, tb) = pooled(xa), pooled(xb)
        return ab - aa, tb / ta - 1

    d_acc, d_tps = stat(ids)
    rng = random.Random(0)
    boots = []
    for _ in range(2000):
        pick = [i for k in rng.choices(keys, k=len(keys)) for i in sessions[k]]
        boots.append(stat(pick))
    for j, (label, val, pct) in enumerate(
        (("accept B-A", d_acc, False), ("decode tok/s B/A-1", d_tps, True))
    ):
        xs = sorted(b[j] for b in boots)
        lo, hi = xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs))]
        f = (lambda v: f"{v * 100:+.1f}%") if pct else (lambda v: f"{v:+.4f}")
        print(f"  {label:20s} {f(val)}  95% CI [{f(lo)}, {f(hi)}] (session bootstrap)")
    by_task: dict[str, list[str]] = {}
    for i in ids:
        by_task.setdefault(ra[i]["task"], []).append(i)
    print("  per task (accept A -> B):")
    for t, xs in sorted(by_task.items()):
        print(
            f"    {t:28s} n={len(xs):3d} {pooled([ra[i] for i in xs])[0]:.3f} -> {pooled([rb[i] for i in xs])[0]:.3f}"
        )


def cycles(a) -> None:
    """oMLX drafts adaptively (mostly depth 1), so accepted/drafted alone does not rank two heads: tokens per
    verify cycle does. The first MTP line of a log is the warm-up request and is skipped."""
    for log in a.logs:
        lines = re.findall(
            r"MTP\[\d+\] .*? tokens=(\d+) cycles=(\d+) .*?depth\[d1=(\d+)/(\d+),d2=(\d+)/(\d+),d3=(\d+)/(\d+)\]",
            log.read_text(),
        )[1:]
        v = [sum(int(x[i]) for x in lines) for i in range(8)]
        d = lambda i: f"{v[i]}/{v[i + 1]}={v[i] / v[i + 1]:.3f}" if v[i + 1] else "n/a"  # noqa: E731
        print(
            f"{log.name}: {len(lines)} requests, {v[0]} tokens in {v[1]} cycles = "
            f"{v[0] / v[1]:.3f} tok/cycle; accepted/drafted d1 {d(2)} d2 {d(4)} d3 {d(6)}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--seqs", type=Path, default=ROOT / "data/mtp/seqs.jsonl")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=60, help="prompts in total")
    p.add_argument(
        "--per-seq", type=int, default=2, help="assistant turns replayed per session"
    )
    p.add_argument(
        "--min-gen", type=int, default=64, help="recorded generated tokens a turn needs"
    )
    p.add_argument("--min-prompt", type=int, default=2000)
    p.add_argument("--max-prompt", type=int, default=40000)
    p.add_argument("--out", type=Path, default=PROMPTS)
    r = sub.add_parser("run")
    r.add_argument("engine", choices=["llama", "omlx"])
    r.add_argument("--tag", required=True)
    r.add_argument("--prompts", type=Path, default=PROMPTS)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--n-predict", type=int, default=192)
    r.add_argument("--out-dir", type=Path, default=OUT)
    r.add_argument(
        "--draft",
        type=Path,
        default=BENCH / "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
        help="llama: MTP draft GGUF",
    )
    r.add_argument(
        "--no-mtp",
        dest="mtp",
        action="store_false",
        help="speculative decoding off (baseline)",
    )
    r.add_argument("--draft-n-max", type=int, default=3)
    r.add_argument("--server", type=Path, default=BENCH / "llama-b12973/llama-server")
    r.add_argument("--model", type=Path, default=BENCH / "Qwen4-35B-A3B-Q4_K_M.gguf")
    r.add_argument("--omlx", type=Path, default=BENCH / "venv-omlx/bin/omlx")
    r.add_argument(
        "--model-dir",
        type=Path,
        default=BENCH / "omlx-models",
        help="oMLX model directory",
    )
    r.add_argument(
        "--model-name",
        help="model folder inside --model-dir (default: its only subdirectory)",
    )
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    y = sub.add_parser(
        "cycles", help="oMLX: tokens per MTP cycle and per-depth acceptance from server logs"
    )
    y.add_argument("logs", type=Path, nargs="+")
    a = ap.parse_args()
    {"prepare": prepare, "run": run, "compare": compare, "cycles": cycles}[a.cmd](a)


if __name__ == "__main__":
    main()
