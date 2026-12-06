#!/usr/bin/env python3
"""Structural comparison of two GGUF files: metadata keys and tensor names / shapes / quant types.

    python3 mtp/gguf_diff.py ORIGINAL.gguf CANDIDATE.gguf [--values]

Exit status 1 when the tensor tables differ (name, shape or quant type) or a metadata key is missing, added, or changed
(--values also compares the values of keys that are not expected to move: everything except the file-identity keys).
Needs gguf-py: `pip install gguf`, or PYTHONPATH=<llama.cpp>/gguf-py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# identity keys that legitimately differ between a conversion and the shipped file
VOLATILE = {
    "general.name",
    "general.basename",
    "general.size_label",
    "general.quantization_version",
    "general.file_type",
    "general.url",
    "general.source.url",
    "general.source.huggingface.repository",
    "general.base_model.0.name",
    "general.base_model.0.repo_url",
    "general.repo_url",
    "general.version",
    "general.finetune",
    "general.license",
    "general.license.link",
    "general.tags",
    "general.type",
    "general.dataset.count",
    "quantize.imatrix.file",
    "quantize.imatrix.dataset",
    "quantize.imatrix.entries_count",
    "quantize.imatrix.chunks_count",
}


def field_value(reader, f):
    from gguf import GGUFValueType

    if not f.types:
        return None
    t = f.types[0]
    if t == GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8", "replace")
    if t == GGUFValueType.ARRAY:
        et = f.types[-1]
        if et == GGUFValueType.STRING:
            return [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
        return [np.asarray(f.parts[i]).tolist()[0] for i in f.data]
    return np.asarray(f.parts[f.data[0]]).tolist()[0]


def load(path: Path):
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    meta = {k: field_value(r, f) for k, f in r.fields.items()}
    tensors = {
        t.name: (tuple(int(x) for x in t.shape), t.tensor_type.name, int(t.n_bytes))
        for t in r.tensors
    }
    return meta, tensors


def short(v, n=90):
    s = repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument(
        "--values", action="store_true", help="also compare metadata values"
    )
    a = ap.parse_args()
    m0, t0 = load(a.original)
    m1, t1 = load(a.candidate)
    bad = 0

    print(f"tensors: original {len(t0)}, candidate {len(t1)}")
    for n in sorted(set(t0) | set(t1)):
        if n not in t1:
            print(f"  MISSING in candidate: {n} {t0[n][:2]}")
            bad += 1
        elif n not in t0:
            print(f"  EXTRA in candidate:   {n} {t1[n][:2]}")
            bad += 1
        elif t0[n][:2] != t1[n][:2]:
            print(f"  DIFFERS {n}: original {t0[n][:2]} candidate {t1[n][:2]}")
            bad += 1
    b0 = sum(v[2] for v in t0.values())
    b1 = sum(v[2] for v in t1.values())
    print(f"tensor bytes: original {b0:,} candidate {b1:,} ({b1 / max(b0, 1):.4f}x)")

    print(f"metadata keys: original {len(m0)}, candidate {len(m1)}")
    for k in sorted(set(m0) | set(m1)):
        if k.startswith("GGUF."):
            continue
        if k not in m1:
            print(f"  MISSING in candidate: {k} = {short(m0[k])}")
            bad += 1
        elif k not in m0:
            print(f"  EXTRA in candidate:   {k} = {short(m1[k])}")
            bad += 1
        elif m0[k] != m1[k] and k not in VOLATILE and a.values:
            print(f"  VALUE {k}: original {short(m0[k])} candidate {short(m1[k])}")
            bad += 1
    print("IDENTICAL structure" if not bad else f"{bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
