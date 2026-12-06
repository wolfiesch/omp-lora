#!/usr/bin/env python3
"""Cache the frozen trunk's hidden states for the MTP head (run once on the GPU box).

The MTP head reads the decoder stack's output before the trunk's final hyper-connection mixer ([8192] per position,
bf16). Training and evaluating the head then need no trunk: this script runs the trunk over every sequence in
`data/mtp/seqs.jsonl` once and writes

  h.bin         bf16 rows [N, 8192]: for each prefix key the shared prompt prefix once, then each sequence's suffix
  top1.bin      int32 [N]: the trunk's own argmax prediction at that position (predicts token position+1)
  index.jsonl   {"kind": "prefix", "pkey", "row", "n"} / {"kind": "seq", "id", "pkey", "row", "n", "prefix_len"}
  extract.json  throughput, prefix-reuse numerical drift, per-split trunk top-1 agreement on generated tokens

Usage (box):
  /work/venv-train/bin/python mtp/extract_h.py --out /work/mtp-h --model /models/Qwen4-35B-A3B
CPU smoke test: add --tiny (random tiny trunk; the numbers mean nothing).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def load_trunk(args, device):
    from transformers import Qwen4MoeForConditionalGeneration
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextNGramEmbedding,
    )

    if args.tiny:
        spec = importlib.util.spec_from_file_location(
            "omp_lora_train", ROOT / "train/train.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        model = mod.tiny_model().to(device)
    else:
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            args.model,
            revision=args.revision,
            dtype=torch.bfloat16,
            device_map={"": str(device)},
        )
        if (
            device.type == "cuda"
        ):  # the n-gram table is huge and only gathered: keep it in host memory
            for m in model.modules():
                if isinstance(m, Qwen4MoeTextNGramEmbedding):
                    m.ngram_embedding.to("cpu")
            torch.cuda.empty_cache()
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    return model.eval()


def digest(ids: list[int]) -> str:
    return hashlib.sha1(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()[:10]


@torch.no_grad()
def trunk_pass(model, ids: torch.Tensor, chunk: int = 2048):
    """(pre-mixer hidden [T, 8192] bf16, trunk argmax [T] int32) for one token sequence."""
    lm = model.model.language_model
    box: list[torch.Tensor] = []
    hook = lm.hyper_connection_mixer.register_forward_pre_hook(
        lambda _m, a: box.append(a[0])
    )
    try:
        last = model.model(input_ids=ids[None], use_cache=False)[0][0]
    finally:
        hook.remove()
    h = box[0][0].to(
        torch.bfloat16
    )  # no-op on the real bf16 trunk; --tiny trunk is fp32
    w = model.lm_head.weight
    top1 = torch.cat(
        [
            F.linear(last[i : i + chunk], w).argmax(-1)
            for i in range(0, last.shape[0], chunk)
        ]
    )
    return h, top1.to(torch.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=Path, default=ROOT / "data/mtp/seqs.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--revision", default="849378c8db0d4537b7c6731738147378729d8920")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument(
        "--limit", type=int, default=0, help="first N sequences per split (smoke tests)"
    )
    ap.add_argument(
        "--max-len",
        type=int,
        default=0,
        help="skip sequences longer than this (OOM guard)",
    )
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim = 256 if args.tiny else 8192  # hc_count * hidden_size
    row_bytes = dim * 2
    splits = args.splits.split(",")
    seqs = [json.loads(line) for line in args.seqs.read_text().splitlines()]
    seqs = [s for s in seqs if s["split"] in splits]
    if args.max_len:
        seqs = [s for s in seqs if len(s["ids"]) <= args.max_len]
    if args.limit:
        keep, seen = [], {}
        for s in seqs:
            if seen.get(s["split"], 0) < args.limit:
                keep.append(s)
                seen[s["split"]] = seen.get(s["split"], 0) + 1
        seqs = keep
    args.out.mkdir(parents=True, exist_ok=True)

    # resume: index.jsonl is appended after each sequence's rows are on disk
    index_path, h_path, t_path = (
        args.out / "index.jsonl",
        args.out / "h.bin",
        args.out / "top1.bin",
    )
    done: dict[str, dict] = {}
    prefixes: dict[str, dict] = {}
    rows = 0
    if index_path.exists():
        for line in index_path.read_text().splitlines():
            r = json.loads(line)
            rows = max(rows, r["row"] + r["n"])
            (
                prefixes.__setitem__(r["pkey"], r)
                if r["kind"] == "prefix"
                else done.__setitem__(r["id"], r)
            )
        with open(h_path, "r+b") as f:
            f.truncate(rows * row_bytes)
        with open(t_path, "r+b") as f:
            f.truncate(rows * 4)
    todo = [s for s in seqs if s["id"] not in done]
    print(
        f"{len(seqs)} sequences, {len(done)} done, {len(todo)} to go; device {device}",
        flush=True,
    )

    t0 = time.time()
    model = load_trunk(args, device)
    print(f"trunk loaded in {time.time() - t0:.0f}s", flush=True)

    prefix_h: dict[str, torch.Tensor] = {}
    if prefixes:  # reload stored prefix rows for the drift check
        mm = np.memmap(h_path, dtype=np.uint16, mode="r", shape=(rows, dim))
        for k, r in prefixes.items():
            prefix_h[k] = (
                torch.from_numpy(np.array(mm[r["row"] : r["row"] + r["n"]]))
                .view(torch.bfloat16)
                .to(device)
            )
    stats = {
        "tokens": 0,
        "seconds": 0.0,
        "prefix_drift_max": 0.0,
        "prefix_drift_rel": 0.0,
        "skipped": [],
        "agree": {},
    }
    fh, ft, fi = open(h_path, "ab"), open(t_path, "ab"), open(index_path, "a")  # noqa: SIM115

    def write(h: torch.Tensor, top1: torch.Tensor) -> None:
        fh.write(h.contiguous().view(torch.int16).cpu().numpy().tobytes())
        ft.write(top1.cpu().numpy().tobytes())

    for i, s in enumerate(todo):
        ids = s["ids"]
        L, P = len(ids), s["prefix_len"]
        pkey = f"{s['prefix_key']}@{digest(ids[:P])}"
        t1 = time.time()
        try:
            h, top1 = trunk_pass(model, torch.tensor(ids, device=device))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            stats["skipped"].append({"id": s["id"], "len": L})
            print(f"OOM at {L} tokens: skipped {s['id']}", flush=True)
            continue
        torch.cuda.synchronize() if device.type == "cuda" else None
        stats["seconds"] += time.time() - t1
        stats["tokens"] += L
        if pkey not in prefix_h:
            prefix_h[pkey] = h[:P].clone()
            write(h[:P], top1[:P])
            fi.write(
                json.dumps({"kind": "prefix", "pkey": pkey, "row": rows, "n": P}) + "\n"
            )
            rows += P
        else:
            d = (h[:P].float() - prefix_h[pkey].float()).abs()
            stats["prefix_drift_max"] = max(stats["prefix_drift_max"], float(d.max()))
            stats["prefix_drift_rel"] = max(
                stats["prefix_drift_rel"],
                float(d.mean() / prefix_h[pkey].float().abs().mean()),
            )
        write(h[P:], top1[P:])
        fi.write(
            json.dumps(
                {
                    "kind": "seq",
                    "id": s["id"],
                    "pkey": pkey,
                    "row": rows,
                    "n": L - P,
                    "prefix_len": P,
                }
            )
            + "\n"
        )
        rows += L - P
        for f in (fh, ft, fi):
            f.flush()
        # trunk top-1 vs the generated token: the ceiling for any draft head
        turn = torch.tensor(s["turn"], device=device)
        gen = turn[1:] >= 0
        hit = (top1[:-1] == torch.tensor(ids[1:], device=device)) & gen
        a = stats["agree"].setdefault(s["split"], [0, 0])
        a[0] += int(hit.sum())
        a[1] += int(gen.sum())
        if i % 10 == 0 or i == len(todo) - 1:
            rate = stats["tokens"] / max(stats["seconds"], 1e-9)
            print(
                f"[{i + 1}/{len(todo)}] {L} tok {time.time() - t1:.1f}s ({rate:.0f} tok/s) rows {rows}",
                flush=True,
            )

    stats["trunk_top1_agreement"] = {
        k: v[0] / max(v[1], 1) for k, v in stats["agree"].items()
    }
    (args.out / "extract.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "skipped"}, indent=1))
    print(f"skipped: {len(stats['skipped'])}")


if __name__ == "__main__":
    sys.exit(main())
