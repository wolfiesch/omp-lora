#!/usr/bin/env python3
"""Check that a server renders replay requests to the same token ids training used.

For the first scored turns of --windows val windows, asks the server's /tokenize endpoint
(vLLM) for the ids of the request replay.py would send, and compares them with the Qwen4
tokenizer's own chat path with the generation prompt, which train/test_format.py pins to the
training encoding. A mismatch means the replay arm sees prompts the model was not trained on.

    python3 eval/render_parity.py --server http://127.0.0.1:8000 --tokenizer /models/Qwen4-35B-A3B
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from test_format import chat_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tokenizer", default=str(ROOT / "data/qwen4-tokenizer"))
    ap.add_argument("--val", default=str(ROOT / "data/sft-v1/val.jsonl"))
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--extra-body", default="{}", help="JSON merged into each /tokenize request, as replay.py --extra-body")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    bad = checked = 0
    with open(args.val) as f:
        for _, line in zip(range(args.windows), f):
            rec = json.loads(line)
            hist = [{k: v for k, v in m.items() if k != "weight"} for m in rec["messages"]]
            turns = [k for k, m in enumerate(rec["messages"]) if m.get("weight") == 1][:3]
            for k in turns:
                body = {"model": args.model, "messages": hist[:k], "tools": rec["tools"], "add_generation_prompt": True}
                body |= json.loads(args.extra_body)
                req = urllib.request.Request(f"{args.server}/tokenize", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    got = json.load(r)["tokens"]
                want = chat_ids(tok, hist[:k], rec["tools"], add_generation_prompt=True)
                checked += 1
                if got != want:
                    bad += 1
                    i = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                    print(f"MISMATCH {rec['meta']['id']} turn {k}: server {len(got)} vs reference {len(want)} tokens, first diff at {i}")
                    print(f"  server:    {tok.decode(got[max(i - 20, 0):i + 40])!r}")
                    print(f"  reference: {tok.decode(want[max(i - 20, 0):i + 40])!r}")
    print(f"{checked - bad}/{checked} requests render identically")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
