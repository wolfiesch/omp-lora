#!/usr/bin/env python3
"""Put a tuned MTP head into an oMLX / MLX model directory (CPU only, no model server).

  export_omlx.py check --mtp HEAD.safetensors --omlx MODEL_DIR
      Self-check of the mapping and quantizer: re-quantize the ORIGINAL bf16 head at the shipped bit widths and compare
      with the tensors shipped in MODEL_DIR. The mapping is right when every tensor's error against the bf16 source is
      of the order of its quantization error (a wrong layout or order shows up as ~100 %).
  export_omlx.py write --mtp TUNED.safetensors --omlx MODEL_DIR --out OUT_DIR
      OUT_DIR = MODEL_DIR with the head replaced: unchanged shards are APFS clones (no extra disk), the shards that
      hold `mtp.*` keys are rewritten with the tuned tensors under the same key names and shards, so the index and
      config stay valid. oQ4e refines weights with an imatrix; this writer uses plain `mx.quantize`, so the tensors
      the head was tuned on are rounded slightly differently from the shipped ones (see `check`).

  export_omlx.py fakequant (--mtp HEAD.safetensors | --shipped) --omlx MODEL_DIR --out HEAD_Q.safetensors
      HEAD quantized and dequantized again with the oMLX bit widths, saved under the HF names: `train.py eval --head
      HEAD_Q.safetensors` then scores the head as oMLX will run it (the quantization loss of the deployed head).

HEAD.safetensors uses the HF names (`mtp.layers.0.mlp.experts.gate_up_proj` fused, ...), as written by train.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)

DEFAULT_Q = {"bits": 4, "group_size": 64, "mode": "affine"}
EXPERTS = "mtp.layers.0.mlp.experts."
SWITCH = "mtp.layers.0.mlp.switch_mlp."


def omlx_keys(model: Path) -> tuple[dict, dict]:
    idx = json.loads((model / "model.safetensors.index.json").read_text())
    wm = {k: v for k, v in idx["weight_map"].items() if k.startswith("mtp.")}
    bases = {}
    for k, shard in wm.items():
        base, _, leaf = k.rpartition(".")
        bases.setdefault(base, {})[leaf] = shard
    return wm, bases


def quant_cfg(model: Path, base: str) -> dict:
    q = json.loads((model / "config.json").read_text())["quantization"]
    c = dict(DEFAULT_Q)
    c.update({k: v for k, v in q.items() if k in ("bits", "group_size", "mode")})
    c.update(q.get(base, {}))
    return c


def source(head: dict[str, mx.array], base: str):
    """bf16 source tensor for one oMLX base key (`mtp.x.y` of `mtp.x.y.weight`), HF layout."""
    if base.startswith(SWITCH):
        gu = head[EXPERTS + "gate_up_proj"]
        half = gu.shape[1] // 2
        return {
            "gate_proj": gu[:, :half],
            "up_proj": gu[:, half:],
            "down_proj": head[EXPERTS + "down_proj"],
        }[base[len(SWITCH) :]]
    return head[base + ".weight"]


def requantize(w: mx.array, cfg: dict):
    wq, s, b = mx.quantize(
        w, group_size=cfg["group_size"], bits=cfg["bits"], mode=cfg["mode"]
    )
    return wq, s, b


def dequant(wq, s, b, cfg: dict) -> mx.array:
    return mx.dequantize(
        wq, s, b, group_size=cfg["group_size"], bits=cfg["bits"], mode=cfg["mode"]
    ).astype(mx.float32)


def rel_err(a: mx.array, ref: mx.array) -> float:
    a, ref = a.astype(mx.float32), ref.astype(mx.float32)
    return float(mx.linalg.norm(a - ref) / mx.linalg.norm(ref))


def build(head: dict, model: Path, shipped: dict | None):
    """New mtp tensors keyed by oMLX name; per-tensor report rows when `shipped` (the shipped tensors) is given."""
    _, bases = omlx_keys(model)
    new, rows = {}, []
    for base, leaves in sorted(bases.items()):
        w = source(head, base)
        if "scales" not in leaves:
            new[base + ".weight"] = w
            if shipped is not None:
                ref = shipped[base + ".weight"]
                rows.append(
                    (base, "plain", 0.0, rel_err(w, ref), bool(mx.array_equal(w, ref)))
                )
            continue
        cfg = quant_cfg(model, base)
        wq, s, b = requantize(w, cfg)
        sd = shipped[base + ".scales"].dtype if shipped else w.dtype
        new[base + ".weight"], new[base + ".scales"], new[base + ".biases"] = (
            wq,
            s.astype(sd),
            b.astype(sd),
        )
        if shipped is not None:
            ref = dequant(
                shipped[base + ".weight"],
                shipped[base + ".scales"],
                shipped[base + ".biases"],
                cfg,
            )
            mine = dequant(wq, new[base + ".scales"], new[base + ".biases"], cfg)
            same = float(mx.mean((wq == shipped[base + ".weight"]).astype(mx.float32)))
            rows.append(
                (
                    f"{base} ({cfg['bits']}b g{cfg['group_size']})",
                    f"words equal {same:.3f}",
                    rel_err(mine, w),
                    rel_err(ref, w),
                    False,
                )
            )
        mx.eval(*[new[base + x] for x in (".weight", ".scales", ".biases")])
    return new, rows


def load_head(path: Path) -> dict[str, mx.array]:
    return mx.load(str(path))


def load_shipped(model: Path) -> dict[str, mx.array]:
    wm, _ = omlx_keys(model)
    out = {}
    for shard in sorted(set(wm.values())):
        d = mx.load(str(model / shard))
        out.update({k: v for k, v in d.items() if k.startswith("mtp.")})
    return out


def cmd_check(args) -> None:
    head = load_head(Path(args.mtp))
    model = Path(args.omlx)
    new, rows = build(head, model, load_shipped(model))
    print(f"{'tensor':<78} {'vs shipped':<22} {'mine err':>9} {'shipped err':>11}")
    worst = 0.0
    for name, note, mine, ship, equal in rows:
        worst = max(worst, mine)
        print(
            f"{name:<78} {('identical' if equal else note):<22} {mine:9.4f} {ship:11.4f}"
        )
    print(
        f"{len(rows)} tensors; worst re-quantization error vs bf16 source: {worst:.4f} "
        f"(shipped refine error is the last column; mine uses plain round-to-nearest)"
    )


def cmd_write(args) -> None:
    model, out = Path(args.omlx), Path(args.out)
    head = load_head(Path(args.mtp))
    new, _ = build(head, model, None)
    wm, _ = omlx_keys(model)
    out.mkdir(parents=True, exist_ok=True)
    touched = sorted(set(wm.values()))
    for f in sorted(model.iterdir()):
        if f.is_dir() or f.name in touched or (out / f.name).exists():
            continue
        if subprocess.run(["/bin/cp", "-c", str(f), str(out / f.name)]).returncode != 0:
            shutil.copy2(f, out / f.name)  # not APFS: a full copy
    for shard in touched:
        d = mx.load(str(model / shard))
        keep = {k: v for k, v in d.items() if not k.startswith("mtp.")}
        for k, shard_k in wm.items():
            if shard_k == shard:
                keep[k] = new[k]
        mx.save_safetensors(str(out / shard), keep, metadata={"format": "mlx"})
        print(f"{shard}: {len(keep)} tensors", flush=True)
    # read back: every new tensor is in the shard the index names and equals what was built
    for shard in touched:
        d = mx.load(str(out / shard))
        for k, shard_k in wm.items():
            if shard_k == shard:
                assert d[k].shape == new[k].shape and d[k].dtype == new[k].dtype, k
                assert bool(mx.array_equal(d[k], new[k])), k
    print(f"wrote {out}")


def cmd_fakequant(args) -> None:
    model = Path(args.omlx)
    if args.shipped:  # the head exactly as it ships in MODEL_DIR (the baseline of a tuned fakequant)
        new = load_shipped(model)
    else:
        new, _ = build(load_head(Path(args.mtp)), model, None)
    _, bases = omlx_keys(model)
    out, parts = {}, {}
    for base, leaves in bases.items():
        if "scales" not in leaves:
            w = new[base + ".weight"]
        else:
            cfg = quant_cfg(model, base)
            w = dequant(
                new[base + ".weight"], new[base + ".scales"], new[base + ".biases"], cfg
            ).astype(mx.bfloat16)
        if base.startswith(SWITCH):
            parts[base[len(SWITCH) :]] = w
        else:
            out[base + ".weight"] = w
    out[EXPERTS + "gate_up_proj"] = mx.concatenate(
        [parts["gate_proj"], parts["up_proj"]], axis=1
    )
    out[EXPERTS + "down_proj"] = parts["down_proj"]
    mx.save_safetensors(args.out, out, metadata={"format": "pt"})
    print(f"wrote {args.out} ({len(out)} tensors)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("check", cmd_check),
        ("write", cmd_write),
        ("fakequant", cmd_fakequant),
    ):
        p = sub.add_parser(name)
        p.add_argument(
            "--mtp",
            required=name != "fakequant",
            help="head safetensors, HF names",
        )
        p.add_argument("--omlx", required=True, help="the shipped oMLX model dir")
        if name != "check":
            p.add_argument("--out", required=True)
        if name == "fakequant":
            p.add_argument(
                "--shipped",
                action="store_true",
                help="dequantize the shipped head instead of quantizing --mtp",
            )
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
