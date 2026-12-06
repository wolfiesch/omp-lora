#!/usr/bin/env python3
"""Adapter file fix-ups for serving the PEFT LoRA outside the trainer.

    merge-qkv-gate IN.gguf OUT.gguf
        Rewrite a convert_lora_to_gguf.py output for Qwen4's base GGUF, which merges linear-attention
        in_proj_qkv and in_proj_z into one attn_qkv_gate weight ([qkv ; z] along the output dim). The
        LoRA converter emits attn_qkv and attn_gate separately, and llama.cpp rejects that file with
        "LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model". The merged update
        dW = [Bq Aq ; Bz Az] = blockdiag(Bq, Bz) @ [Aq ; Az] is a rank-2r LoRA; llama.cpp scales each
        tensor by alpha / rank (b.ne[0]), so B is doubled to keep the scale at alpha / r.

    bake-scale SRC DST --scale S
        Multiply the adapter's lora_alpha by S, so the adapter at scale 1 behaves as SRC at scale S in
        every engine (no --lora-scaled or per-engine scale setting). SRC is a PEFT directory
        (adapter_config.json; the weights are hard-linked) or a LoRA GGUF (adapter.lora.alpha).

GGUF commands need llama.cpp's gguf-py (`pip install gguf`).
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path


def _gguf_copy_kv(reader, writer, alpha_scale: float = 1.0) -> None:
    from gguf import GGUFValueType

    for name, f in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        t = f.types[0]
        if t == GGUFValueType.STRING:
            writer.add_string(name, bytes(f.parts[f.data[0]]).decode())
        elif t == GGUFValueType.FLOAT32:
            v = float(f.parts[f.data[0]][0])
            writer.add_float32(name, v * alpha_scale if name == "adapter.lora.alpha" else v)
        elif t == GGUFValueType.UINT32:
            writer.add_uint32(name, int(f.parts[f.data[0]][0]))
        elif t == GGUFValueType.BOOL:
            writer.add_bool(name, bool(f.parts[f.data[0]][0]))
        elif t == GGUFValueType.ARRAY and f.types[1] == GGUFValueType.STRING:
            writer.add_array(name, [bytes(f.parts[i]).decode() for i in f.data])
        else:
            raise SystemExit(f"unhandled KV {name} type {t}")


def _gguf_open(src: str, dst: str):
    from gguf import GGUFReader, GGUFWriter

    r = GGUFReader(src)
    arch_field = r.fields["general.architecture"]
    arch = bytes(arch_field.parts[arch_field.data[0]]).decode()
    return r, GGUFWriter(dst, arch)


def _gguf_finish(w) -> None:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def merge_qkv_gate(src: str, dst: str) -> None:
    import numpy as np

    r, w = _gguf_open(src, dst)
    _gguf_copy_kv(r, w)
    tens = {t.name: t for t in r.tensors}
    done: set[str] = set()
    n_merged = 0
    for name, t in tens.items():
        m = re.fullmatch(r"blk\.(\d+)\.attn_qkv\.weight\.lora_([ab])", name)
        if not m:
            continue
        bid, ab = m.groups()
        z = tens[f"blk.{bid}.attn_gate.weight.lora_{ab}"]
        if ab == "a":
            merged = np.concatenate([np.asarray(t.data), np.asarray(z.data)], axis=0)  # [2r, in]
        else:
            bq, bz = np.asarray(t.data), np.asarray(z.data)  # [out, r]
            rq, rz = bq.shape[1], bz.shape[1]
            merged = np.zeros((bq.shape[0] + bz.shape[0], rq + rz), dtype=bq.dtype)
            merged[: bq.shape[0], :rq] = bq
            merged[bq.shape[0] :, rq:] = bz
            merged = (merged.astype(np.float32) * 2.0).astype(bq.dtype)
        w.add_tensor(f"blk.{bid}.attn_qkv_gate.weight.lora_{ab}", merged)
        done.update({name, z.name})
        n_merged += ab == "a"
    for name, t in tens.items():
        if name not in done:
            w.add_tensor(name, np.asarray(t.data))
    _gguf_finish(w)
    print(f"merged {n_merged} qkv+gate pairs; wrote {dst}")


def bake_scale(src: str, dst: str, scale: float) -> None:
    if src.endswith(".gguf"):
        import numpy as np

        r, w = _gguf_open(src, dst)
        if "adapter.lora.alpha" not in r.fields:
            raise SystemExit(f"{src} has no adapter.lora.alpha")
        _gguf_copy_kv(r, w, alpha_scale=scale)
        for t in r.tensors:
            w.add_tensor(t.name, np.asarray(t.data))
        _gguf_finish(w)
        print(f"wrote {dst} with adapter.lora.alpha x {scale}")
        return
    s, d = Path(src), Path(dst)
    cfg = json.loads((s / "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise SystemExit("bake-scale handles plain LoRA only (use_rslora / use_dora set)")
    d.mkdir(parents=True, exist_ok=False)
    alpha = cfg["lora_alpha"] * scale
    cfg["lora_alpha"] = int(alpha) if float(alpha).is_integer() else alpha
    cfg["alpha_pattern"] = {k: v * scale for k, v in (cfg.get("alpha_pattern") or {}).items()}
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for f in s.iterdir():
        if f.name == "adapter_config.json" or not f.is_file():
            continue
        if f.suffix == ".safetensors":
            os.link(f, d / f.name)
        elif f.name == "README.md":
            shutil.copy2(f, d / f.name)
    print(f"wrote {dst}: lora_alpha {cfg['lora_alpha']} (r {cfg['r']}), weights hard-linked")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge-qkv-gate")
    m.add_argument("src")
    m.add_argument("dst")
    b = sub.add_parser("bake-scale")
    b.add_argument("src")
    b.add_argument("dst")
    b.add_argument("--scale", type=float, required=True)
    a = ap.parse_args()
    if a.cmd == "merge-qkv-gate":
        merge_qkv_gate(a.src, a.dst)
    else:
        bake_scale(a.src, a.dst, a.scale)


if __name__ == "__main__":
    main()
