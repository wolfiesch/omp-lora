# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tiktoken>=0.9", "transformers==5.26.*", "xgrammar"]  # xgrammar: imported by tokenization_qwen4.py
# ///
"""DPO preference pairs -> Qwen4 token ids and loss labels, ready for train/dpo.py.

Input is `dpo.jsonl` from rft/export.py: per task one passing rollout (`chosen`) and one failing
rollout (`rejected`) of the same prompt. Each side is rendered exactly as train/format.py renders
an RFT window with `--train-thinking`: system + user + the rollout's turns through Qwen4's own
chat encoder, assistant turns trained (their `<think>` blocks, tool calls and `<|im_end|>`), every
other token context. The sequence log-probability the DPO loss compares is the sum over the
trained tokens only.

Held-out repos (`--exclude-repos`) must not appear: the script aborts if a pair's task id names
one. Pairs are split into train/val by a hash of the task id so both rollouts of a task, and all
pairs of a task, land on the same side.

Usage: uv run train/dpo_pairs.py data/rft/public-rft/dpo.jsonl -o data/rft/dpo/pairs.tokens.jsonl \\
           --exclude-repos cachetools,natsort,semver --val-frac 0.1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from format import encode_window, load, trim


def side(enc, pair: dict, which: str) -> tuple[list[int], list[int]]:
    rec = {"messages": [*pair["prompt"], *pair[which]], "tools": pair["tools"]}
    return trim(*encode_window(enc, rec, train_thinking=True))


def is_val(task: str, val_frac: float) -> bool:
    return (
        int(hashlib.sha256(task.encode()).hexdigest(), 16) % 10_000 < val_frac * 10_000
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("pairs")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument(
        "--exclude-repos", default="", help="comma-separated repos that must not appear"
    )
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument(
        "--max-len",
        type=int,
        default=0,
        help="drop pairs where either side is longer (0: keep all)",
    )
    args = ap.parse_args()

    banned = {r for r in args.exclude_repos.split(",") if r}
    _, enc = load()
    kept = dropped = 0
    split = {"train": 0, "val": 0}
    with open(args.pairs) as fi, open(args.out, "w") as fo:
        for line in fi:
            pair = json.loads(line)
            repo = pair["task"].rsplit("-", 1)[0]
            if repo in banned:
                raise SystemExit(f"held-out repo in pairs: {pair['task']}")
            c_ids, c_lab = side(enc, pair, "chosen")
            r_ids, r_lab = side(enc, pair, "rejected")
            if args.max_len and max(len(c_ids), len(r_ids)) > args.max_len:
                dropped += 1
                continue
            part = "val" if is_val(pair["task"], args.val_frac) else "train"
            split[part] += 1
            kept += 1
            fo.write(
                json.dumps(
                    {
                        "id": f"{pair['task']}:c{pair['chosen_rep']}r{pair['rejected_rep']}",
                        "task": pair["task"],
                        "split": part,
                        "chosen_ids": c_ids,
                        "chosen_labels": c_lab,
                        "rejected_ids": r_ids,
                        "rejected_labels": r_lab,
                    }
                )
                + "\n"
            )
    print(json.dumps({"pairs": kept, "dropped_too_long": dropped, **split}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
