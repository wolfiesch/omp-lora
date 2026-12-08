"""Tests for shard-by-shard LoRA merging in tools/merge_lora.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tools.merge_lora import merge


def _make_base_and_adapter(tmp_path: Path):
    base = tmp_path / "base"
    adapter = tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()

    w0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    w_untouched = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.bfloat16)

    save_file({"model.layers.0.self_attn.q_proj.weight": w0}, str(base / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file({"model.layers.0.ngram_table.weight": w_untouched}, str(base / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    (base / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 16},
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.ngram_table.weight": "model-00002-of-00002.safetensors",
                },
            }
        )
    )
    (base / "config.json").write_text('{"model_type": "qwen4_moe"}')

    a = torch.tensor([[1.0, 0.0]], dtype=torch.float32)  # [r=1, in=2]
    b = torch.tensor([[0.5], [1.5]], dtype=torch.float32)  # [out=2, r=1]
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2, "peft_type": "LORA"}))
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b,
        },
        str(adapter / "adapter_model.safetensors"),
    )
    return base, adapter, w0, a, b


def test_merge_scale_and_hardlink(tmp_path: Path):
    base, adapter, w0, a, b = _make_base_and_adapter(tmp_path)

    for scale in (1.0, 0.5):
        out = tmp_path / f"merged-{scale}"
        summary = merge(base, adapter, out, scale=scale, device="cpu")
        assert summary["shards_merged"] == 1
        assert summary["shards_linked"] == 1
        assert summary["tensors_merged"] == 1
        assert (out / "config.json").read_text() == '{"model_type": "qwen4_moe"}'

        # Untouched shard should share the exact inode via hard-link
        assert os.stat(base / "model-00002-of-00002.safetensors").st_ino == os.stat(out / "model-00002-of-00002.safetensors").st_ino

        merged_w = load_file(str(out / "model-00001-of-00002.safetensors"))["model.layers.0.self_attn.q_proj.weight"]
        expected = (w0.float() + (2.0 / 1.0) * scale * (b @ a)).to(torch.bfloat16)
        assert torch.equal(merged_w, expected)


def test_merge_rejects_unknown_target(tmp_path: Path):
    base, adapter, _, a, b = _make_base_and_adapter(tmp_path)
    save_file(
        {
            "base_model.model.model.layers.99.missing.lora_A.weight": a,
            "base_model.model.model.layers.99.missing.lora_B.weight": b,
        },
        str(adapter / "adapter_model.safetensors"),
    )
    with pytest.raises(SystemExit, match="missing from base index"):
        merge(base, adapter, tmp_path / "out", device="cpu")
