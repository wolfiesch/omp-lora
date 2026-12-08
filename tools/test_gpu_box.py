"""Tests for CPU-only (--gpus 0) vs GPU sandbox pricing and payload in tools/gpu_box.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import tools.gpu_box as gb


def test_rate_cpu_and_gpu():
    cpu_rate = gb.rate("UNSET_TYPE", 0, 16, 64, 300)
    assert cpu_rate > 0
    assert cpu_rate == round(16 * gb.CPU_USD + 64 * gb.MEM_USD + (300 - gb.DISK_FREE) * gb.DISK_USD, 4)
    gpu_rate = gb.rate("H200", 1, 16, 128, 400)
    assert gpu_rate > cpu_rate


def test_cmd_up_cpu_vs_gpu_payload(monkeypatch, tmp_path: Path):
    posted = []

    def fake_api(method: str, path: str, body=None):
        if method == "POST" and path == "/sandbox":
            posted.append(body)
            return {"id": "sb-1", "state": "started"}
        if method == "POST" and "/ssh-access" in path:
            return {"token": "tok-1"}
        raise AssertionError(f"unexpected api call: {method} {path}")

    monkeypatch.setattr(gb, "api", fake_api)
    monkeypatch.setattr(gb, "find", lambda _name: None)
    monkeypatch.setattr(gb, "volume_id", lambda: "vol-1")
    monkeypatch.setattr(gb, "RECEIPTS", tmp_path / "gpu")
    monkeypatch.setattr(gb, "SSH_DIR", tmp_path / "ssh")

    gb.cmd_up(
        argparse.Namespace(
            name="cpu-test",
            workload="rollout",
            gpu_type="H200",
            gpus=0,
            cpu=16,
            mem=64,
            disk=300,
            ttl_hours=2,
            wait_minutes=1,
            apt=["docker.io"],
        )
    )
    gb.cmd_up(
        argparse.Namespace(
            name="gpu-test",
            workload="train",
            gpu_type="H200",
            gpus=1,
            cpu=16,
            mem=128,
            disk=400,
            ttl_hours=2,
            wait_minutes=1,
            apt=[],
        )
    )

    cpu_body, gpu_body = posted
    assert "gpu" not in cpu_body and "gpuType" not in cpu_body and "spot" not in cpu_body
    assert gb.CPU_IMAGE in cpu_body["buildInfo"]["dockerfileContent"]
    assert "docker.io" in cpu_body["buildInfo"]["dockerfileContent"]

    assert gpu_body["gpu"] == 1
    assert gpu_body["gpuType"] == ["H200"]
    assert gpu_body["spot"] is True
    assert gb.IMAGE in gpu_body["buildInfo"]["dockerfileContent"]
