#!/usr/bin/env python3
"""Mean NLL of the trained tokens of encoded windows, scored by a vLLM server.

Sends each window's input_ids as a token prompt with prompt_logprobs and averages -logprob over
the positions train/train.py trains (labels != -100). Run it on the base model and on a served
adapter: the adapter's value should match the trainer's eval_loss at that checkpoint, which shows
vLLM applies the LoRA the way PEFT trained it, and the base-to-adapter drop is the held-out gain.

    python3 eval/nll.py --server http://127.0.0.1:8000 --model qwen4-35b-a3b --windows 48
    python3 eval/nll.py --server http://127.0.0.1:8000 --model lora --windows 48
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def window_nll(server: str, model: str, row: dict) -> tuple[float, int]:
    body = {"model": model, "prompt": row["input_ids"], "max_tokens": 1, "temperature": 0,
            "prompt_logprobs": 0}
    req = urllib.request.Request(f"{server}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        lps = json.load(resp)["choices"][0]["prompt_logprobs"]
    total, n = 0.0, 0
    for i, (tok, lab) in enumerate(zip(row["input_ids"], row["labels"])):
        if lab == -100:
            continue
        total -= lps[i][str(tok)]["logprob"]
        n += 1
    return total, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--val", default="data/sft-v1/val.tokens.jsonl")
    ap.add_argument("--max-len", type=int, default=20480, help="the same filter train/train.py applies")
    ap.add_argument("--windows", type=int, default=48, help="first N kept windows: train.py's eval set")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = []
    with open(args.val) as f:
        for line in f:
            r = json.loads(line)
            if len(r["input_ids"]) <= args.max_len and any(x != -100 for x in r["labels"]):
                rows.append(r)
            if len(rows) == args.windows:
                break
    with ThreadPoolExecutor(args.workers) as pool:
        per = list(pool.map(lambda r: window_nll(args.server, args.model, r), rows))
    tokens = sum(n for _, n in per)
    print(json.dumps({"model": args.model, "windows": len(per), "trained_tokens": tokens,
                      "nll_token_mean": round(sum(t for t, _ in per) / tokens, 4),
                      "nll_window_mean": round(sum(t / n for t, n in per) / len(per), 4)}))


if __name__ == "__main__":
    main()
