# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tiktoken>=0.9", "transformers==5.26.*", "xgrammar"]  # xgrammar: imported by tokenization_qwen4.py
# ///
"""SFT windows -> Qwen4 token ids and loss labels.

Renders each window with Qwen4's own chat encoder (`encoding_qwen4.py`), using the
thinking controls OMP sends to the local server (`enable_thinking: true`,
`preserve_thinking: true`), so training tokens match what the server renders.

Loss policy on top of the encoder's own trainable flags:
- only assistant turns with `weight == 1` are trained; every other token is context;
- the think block is masked by default: the teachers' reasoning is short provider
  summaries (or absent), so training on it would pull Qwen4 off its own reasoning.
  It stays in the input as context. Trained tokens are the turn's content, its
  tool calls and the closing `<|im_end|>`. `--train-thinking` also trains the
  reasoning text and its closing `</think>`, for data where the reasoning is
  Qwen4's own (rejection-sampled rollouts); the opening `<think>` stays part of
  the generation prompt either way.

Usage: uv run train/format.py data/sft-v1/train.jsonl -o data/sft-v1/train.tokens.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "data/qwen4-tokenizer"
IGNORE = -100
# What OMP sends to the local Qwen4 server (captured from an eval request).
THINKING = {"enable_thinking": True, "preserve_thinking": True}


def load(tokenizer_dir: Path = TOKENIZER_DIR):
    """(tokenizer, encoder) from the official Qwen4 tokenizer files."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    sys.path.insert(0, str(tokenizer_dir))
    from encoding_qwen4 import Qwen4ChatEncoder

    return tok, Qwen4ChatEncoder(tok)


def encode_window(
    enc, rec: dict, train_thinking: bool = False, think_tokens: list[int] | None = None
) -> tuple[list[int], list[int]]:
    """(input ids, labels) for one window; labels are IGNORE except trained tokens. When `think_tokens` is a
    list, the think-block token count of each trained (weight-1) turn is appended to it."""
    msgs = [{k: v for k, v in m.items() if k != "weight"} for m in rec["messages"]]
    trained = [
        m.get("weight") == 1 for m in rec["messages"] if m["role"] == "assistant"
    ]
    segs = enc.encode(msgs, rec["tools"], **THINKING)
    ids: list[int] = []
    labels: list[int] = []
    turn = -1
    for s in segs:
        if s.tag == "asst/role" and s.text.startswith("<|im_start|>"):
            turn += 1
        toks = enc.tok.tokenize_segment(s.text, allow_special=s.allow_special)
        # The encoder marks only assistant tokens trainable: content, tool calls (tc/*), think, <|im_end|>.
        keep = (
            s.trainable and (train_thinking or s.tag != "asst/think") and trained[turn]
        )
        if think_tokens is not None and s.tag == "asst/think" and trained[turn]:
            think_tokens.append(len(toks))
        ids.extend(toks)
        labels.extend(toks if keep else [IGNORE] * len(toks))
    if turn + 1 != len(trained):
        raise ValueError(
            f"rendered {turn + 1} assistant turns, window has {len(trained)}"
        )
    return ids, labels


def trim(ids: list[int], labels: list[int]) -> tuple[list[int], list[int]]:
    """Drop the untrained tail after the last trained token: it adds compute and no loss."""
    end = max(i for i, l in enumerate(labels) if l != IGNORE) + 1
    return ids[:end], labels[:end]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("windows", help="SFT windows JSONL from build_sft.py")
    ap.add_argument(
        "-o", "--out", required=True, help="output JSONL of {id, input_ids, labels}"
    )
    ap.add_argument(
        "--train-thinking",
        action="store_true",
        help="also train the think block of weight-1 turns (own-model reasoning); default masks it",
    )
    ap.add_argument(
        "--max-len",
        type=int,
        default=0,
        help="drop windows longer than this many tokens (0: keep all)",
    )
    ap.add_argument(
        "--max-think-tokens",
        type=int,
        default=0,
        help="drop windows with a trained turn whose think block exceeds this many tokens (0: keep all)",
    )
    args = ap.parse_args()

    _, enc = load()
    kept = dropped = dropped_think = trained_tokens = total = 0
    with open(args.windows) as fi, open(args.out, "w") as fo:
        for line in fi:
            rec = json.loads(line)
            think: list[int] = []
            ids, labels = trim(*encode_window(enc, rec, args.train_thinking, think))
            if args.max_len and len(ids) > args.max_len:
                dropped += 1
                continue
            if args.max_think_tokens and max(think, default=0) > args.max_think_tokens:
                dropped_think += 1
                continue
            kept += 1
            total += len(ids)
            trained_tokens += sum(l != IGNORE for l in labels)
            fo.write(
                json.dumps(
                    {"id": rec["meta"]["id"], "input_ids": ids, "labels": labels}
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "windows": kept,
                "dropped_too_long": dropped,
                "dropped_long_think": dropped_think,
                "tokens": total,
                "trained_tokens": trained_tokens,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
