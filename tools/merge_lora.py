#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a sharded HF safetensors checkpoint without loading the full model.

Shards with no targeted tensors (e.g. the 41 GB PLE n-gram table and routed MoE experts) are hard-linked
unchanged, so Qwen4-35B-A3B merges in seconds and fits easily within 128 GB host RAM.

    python3 tools/merge_lora.py --base /models/Qwen4-35B-A3B --adapter /work/runs/v2/ckpt-00100 --out /work/merged-v2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

LORA_KEY = re.compile(r"^(?:base_model\.model\.)?(.+)\.lora_([AB])\.weight$")


def _resolve_device(choice: str):
    import torch

    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def _load_adapter(adapter_dir: Path, scale: float) -> dict[str, tuple]:
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("fan_in_fan_out"):
        raise SystemExit("merge_lora supports plain LoRA only (use_rslora/use_dora/fan_in_fan_out unsupported)")
    if cfg.get("modules_to_save"):
        raise SystemExit("merge_lora does not support modules_to_save")

    r_default = cfg["r"]
    alpha_default = cfg["lora_alpha"]
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}

    raw = load_file(str(adapter_dir / "adapter_model.safetensors"))
    grouped: dict[str, dict[str, object]] = {}
    for key, tensor in raw.items():
        m = LORA_KEY.fullmatch(key)
        if not m:
            raise SystemExit(f"unexpected adapter tensor key: {key}")
        target, side = m.groups()
        grouped.setdefault(target, {})[side] = tensor

    pairs = {}
    for target, sides in grouped.items():
        if set(sides) != {"A", "B"}:
            raise SystemExit(f"incomplete LoRA pair for {target}: {sorted(sides)}")
        r = rank_pattern.get(target, r_default)
        alpha = alpha_pattern.get(target, alpha_default)
        eff_scale = (float(alpha) / float(r)) * scale
        pairs[f"{target}.weight"] = (sides["A"], sides["B"], eff_scale)
    if not pairs:
        raise SystemExit(f"no LoRA weights found in {adapter_dir}")
    return pairs


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path, *, scale: float = 1.0, device: str = "auto", force: bool = False) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    t0 = time.monotonic()
    dev = _resolve_device(device)
    pairs = _load_adapter(adapter_dir, scale)

    if out_dir.exists():
        if not force:
            raise SystemExit(f"{out_dir} already exists (pass --force to overwrite)")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    index_path = base_dir / "model.safetensors.index.json"
    single_path = base_dir / "model.safetensors"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        weight_map = index["weight_map"]
        shards = sorted(set(weight_map.values()))
        missing = sorted(set(pairs) - set(weight_map))
        if missing:
            raise SystemExit(f"adapter target weights missing from base index: {missing[:5]}")
    elif single_path.exists():
        shards = ["model.safetensors"]
    else:
        raise SystemExit(f"no model.safetensors[.index.json] in {base_dir}")

    for item in base_dir.iterdir():
        if item.name.endswith(".safetensors") or item.is_dir():
            continue
        shutil.copy2(item, out_dir / item.name)

    applied: set[str] = set()
    shards_merged = 0
    shards_linked = 0
    delta_norms: list[float] = []

    for rel in shards:
        src = base_dir / rel
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with safe_open(str(src), framework="pt", device="cpu") as f:
            shard_keys = list(f.keys())
            metadata = f.metadata()
        hits = [k for k in shard_keys if k in pairs]
        if not hits:
            _link_or_copy(src, dst)
            shards_linked += 1
            continue

        tensors = load_file(str(src))
        for k in hits:
            a, b, eff_scale = pairs[k]
            w = tensors[k]
            expected_shape = (b.shape[0], a.shape[1])
            if tuple(w.shape) != expected_shape:
                raise SystemExit(f"shape mismatch for {k}: base {tuple(w.shape)} vs B@A {expected_shape}")
            delta = eff_scale * (b.to(dev, dtype=torch.float32) @ a.to(dev, dtype=torch.float32))
            delta_norms.append(float(delta.norm().item()))
            tensors[k] = (w.to(dev, dtype=torch.float32) + delta).to(w.dtype).cpu()
            applied.add(k)
        save_file(tensors, str(dst), metadata=metadata)
        shards_merged += 1

    unapplied = sorted(set(pairs) - applied)
    if unapplied:
        raise SystemExit(f"unused adapter target weights: {unapplied[:5]}")

    summary = {
        "base": str(base_dir),
        "adapter": str(adapter_dir),
        "out": str(out_dir),
        "scale": scale,
        "device": str(dev),
        "shards_merged": shards_merged,
        "shards_linked": shards_linked,
        "tensors_merged": len(applied),
        "mean_delta_l2": round(sum(delta_norms) / len(delta_norms), 4),
        "max_delta_l2": round(max(delta_norms), 4),
        "seconds": round(time.monotonic() - t0, 2),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    print(json.dumps(merge(args.base, args.adapter, args.out, scale=args.scale, device=args.device, force=args.force)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
