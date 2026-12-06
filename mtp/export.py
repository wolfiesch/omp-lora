#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["torch>=2.8", "safetensors", "numpy"]
# ///
"""Export a (tuned) MTP head as a llama.cpp draft GGUF, with the original conversion pipeline.

The shipped draft (ggml-org/Qwen4-35B-A3B-GGUF `mtp-*.gguf`) is `convert_hf_to_gguf.py --mtp --outtype bf16`
on the full HF checkpoint, then `llama-quantize`. The converter only reads the `mtp.*` tensors plus
`embed_tokens` and `lm_head` (the draft GGUF carries copies of them as token_embd / output), so a tuned head is
exported by writing a mini HF directory (config + tokenizer from the real checkpoint, one model.safetensors with
the tuned `mtp.*` tensors and the untouched trunk embed/lm_head) and running the same converter on it.

  export.py skeleton                                  # tokenizer-compat/ + generation_config.json -> data/mtp/hf/skeleton
  export.py gguf --mtp best.safetensors --name tuned  # -> data/mtp/gguf/tuned/mtp-tuned-{BF16,Q8_0,Q4_K_M}.gguf
  export.py gguf --mtp data/mtp/hf/mtp.safetensors --name control   # the ORIGINAL head through the same pipeline
  export.py verify --ref ORIGINAL.gguf --cand NEW.gguf               # tensor names / shapes / quant types
  export.py tensors --ref REF.gguf --cand NEW.gguf                   # per-tensor numeric comparison (dequantised)
  export.py fingerprint X.gguf --out X.json; export.py compare-fingerprint --ref X.json --cand NEW.gguf

Needs a llama.cpp checkout at the build that serves the draft (conversion code lives in `conversion/qwen4exp.py`,
first present in b12973) and its `llama-quantize`; both default to the locations used for this project.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF = ROOT / "data/mtp/hf"
REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
DEFAULT_LLAMACPP = Path(
    os.environ.get("LLAMA_CPP_SRC", "/tmp/maclora/llama.cpp-b12973")
)
DEFAULT_QUANTIZE = Path(
    os.environ.get(
        "LLAMA_QUANTIZE",
        str(Path.home() / "tmp/qwen4-bench.mJepCp/llama-b12973/llama-quantize"),
    )
)
SKELETON_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/chat_template.jinja",
]
QUANTS = {"bf16": None, "q8_0": "Q8_0", "q4_k_m": "Q4_K_M", "f16": "F16"}


def skeleton(out: Path) -> None:
    for rel in SKELETON_FILES:
        dst = out / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{rel}"
        print(f"fetch {rel}")
        with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)


def hfdir(mtp: Path, out: Path, trunk_head: Path) -> None:
    """Mini HF checkpoint for the converter: skeleton files + model.safetensors(mtp.* + embed_tokens + lm_head)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    sk = HF / "skeleton"
    skeleton(sk)
    out.mkdir(parents=True, exist_ok=True)
    for rel in SKELETON_FILES:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sk / rel, out / rel)
    tensors = {}
    with safe_open(str(mtp), framework="pt") as f:
        for k in f.keys():
            if k.startswith("mtp."):
                tensors[k] = f.get_tensor(k)
    with safe_open(str(trunk_head), framework="pt") as f:
        tensors["model.language_model.embed_tokens.weight"] = f.get_tensor(
            "embed_tokens"
        )
        tensors["lm_head.weight"] = f.get_tensor("lm_head")
    if len(tensors) != 33:
        raise SystemExit(f"{mtp}: expected 31 mtp.* tensors, found {len(tensors) - 2}")
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})


def run(cmd: list[str], **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def gguf(a) -> None:
    out = a.out or ROOT / "data/mtp/gguf" / a.name
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work or out / "_hf")
    hfdir(a.mtp, work, a.trunk_head)
    bf16 = out / f"mtp-{a.name}-BF16.gguf"
    if not bf16.exists():
        run(
            [
                sys.executable,
                a.llama_cpp / "convert_hf_to_gguf.py",
                work,
                "--outtype",
                "bf16",
                "--mtp",
                "--outfile",
                bf16,
                "--model-name",
                "Qwen4-35B-A3B",
            ],
            env={**os.environ, "PYTHONPATH": str(a.llama_cpp / "gguf-py")},
        )
        # --mtp prefixes `mtp-` to a directory output only; with --outfile the name is as given
    for q in a.quants:
        if q == "bf16":
            continue
        dst = out / f"mtp-{a.name}-{QUANTS[q]}.gguf"
        if dst.exists():
            continue
        cmd = [a.quantize]
        if q == "q4_k_m":
            # The shipped Q4_K_M draft keeps the hyper-connection (hc_*) matrices in BF16 (the
            # shipped Q8_0 quantises them); b12973's llama-quantize would quantise them here.
            cmd += ["--tensor-type", "hc_=bf16"]
            if a.imatrix:
                cmd += ["--imatrix", a.imatrix]
        cmd += [bf16, dst, QUANTS[q]]
        run(cmd)
    if not a.keep_hf:
        shutil.rmtree(work, ignore_errors=True)
    print("done", out)


def verify(ref: Path, cand: Path, values: bool) -> int:
    cmd = [sys.executable, Path(__file__).with_name("gguf_diff.py"), ref, cand]
    if values:
        cmd.append("--values")
    return subprocess.run([str(c) for c in cmd]).returncode


def tensors(ref: Path, cand: Path) -> None:
    """Dequantised comparison of two GGUFs with the same tensor table: relative error per tensor."""
    import numpy as np
    from gguf import GGUFReader, dequantize

    r0, r1 = GGUFReader(str(ref)), GGUFReader(str(cand))
    t1 = {t.name: t for t in r1.tensors}
    worst = 0.0
    for t in r0.tensors:
        c = t1.get(t.name)
        if c is None:
            print(f"{t.name}: missing")
            continue
        same = (
            t.tensor_type == c.tensor_type
            and t.data.shape == c.data.shape
            and bool(np.array_equal(t.data, c.data))
        )
        if same:
            print(f"{t.name:44s} {t.tensor_type.name:6s} identical bytes")
            continue
        a = dequantize(t.data, t.tensor_type).astype(np.float64)
        b = dequantize(c.data, c.tensor_type).astype(np.float64)
        rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))
        worst = max(worst, rel)
        print(
            f"{t.name:44s} {t.tensor_type.name:6s}->{c.tensor_type.name:6s} rel err {rel:.5f}"
        )
    print(f"worst relative error {worst:.5f}")


def fingerprint(path: Path, out: Path) -> None:
    """Per-tensor type/shape/sha256 of a GGUF, so a multi-GB reference can be compared on another machine."""
    import hashlib

    from gguf import GGUFReader

    fp = {
        t.name: {
            "type": t.tensor_type.name,
            "shape": [int(x) for x in t.shape],
            "sha256": hashlib.sha256(t.data.tobytes()).hexdigest(),
        }
        for t in GGUFReader(str(path)).tensors
    }
    out.write_text(json.dumps(fp, indent=1, sort_keys=True))
    print(f"{len(fp)} tensors -> {out}")


def compare_fingerprint(ref: Path, cand: Path) -> int:
    import hashlib

    from gguf import GGUFReader

    fp = json.loads(ref.read_text())
    seen, bad = set(), 0
    for t in GGUFReader(str(cand)).tensors:
        seen.add(t.name)
        r = fp.get(t.name)
        if r is None:
            print(f"{t.name}: EXTRA")
            bad += 1
            continue
        h = hashlib.sha256(t.data.tobytes()).hexdigest()
        ok = (
            r["type"] == t.tensor_type.name
            and r["shape"] == [int(x) for x in t.shape]
            and r["sha256"] == h
        )
        print(
            f"{t.name:44s} {t.tensor_type.name:6s} {'identical bytes' if ok else 'DIFFERENT'}"
        )
        bad += not ok
    for n in sorted(set(fp) - seen):
        print(f"{n}: MISSING")
        bad += 1
    print(f"{bad} tensors differ")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("skeleton")
    g = sub.add_parser("gguf")
    g.add_argument(
        "--mtp",
        type=Path,
        required=True,
        help="safetensors with mtp.* keys (best.safetensors, or data/mtp/hf/mtp.safetensors for the original)",
    )
    g.add_argument("--trunk-head", type=Path, default=HF / "trunk_head.safetensors")
    g.add_argument("--name", required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--work", type=Path)
    g.add_argument("--keep-hf", action="store_true")
    g.add_argument(
        "--quants", default="bf16,q8_0,q4_k_m", type=lambda s: s.lower().split(",")
    )
    g.add_argument(
        "--imatrix",
        type=Path,
        help="llama-quantize --imatrix (Q4_K_M only), see README of the shipped draft",
    )
    g.add_argument("--llama-cpp", type=Path, default=DEFAULT_LLAMACPP)
    g.add_argument("--quantize", type=Path, default=DEFAULT_QUANTIZE)
    v = sub.add_parser("verify")
    v.add_argument("--ref", type=Path, required=True)
    v.add_argument("--cand", type=Path, required=True)
    v.add_argument("--values", action="store_true")
    t = sub.add_parser("tensors")
    t.add_argument("--ref", type=Path, required=True)
    t.add_argument("--cand", type=Path, required=True)
    f = sub.add_parser("fingerprint")
    f.add_argument("gguf", type=Path)
    f.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare-fingerprint")
    c.add_argument("--ref", type=Path, required=True, help="JSON from `fingerprint`")
    c.add_argument("--cand", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "fingerprint":
        fingerprint(a.gguf, a.out)
    elif a.cmd == "compare-fingerprint":
        sys.exit(compare_fingerprint(a.ref, a.cand))
    elif a.cmd == "skeleton":
        skeleton(HF / "skeleton")
    elif a.cmd == "gguf":
        gguf(a)
    elif a.cmd == "verify":
        sys.exit(verify(a.ref, a.cand, a.values))
    elif a.cmd == "tensors":
        tensors(a.ref, a.cand)


if __name__ == "__main__":
    main()
