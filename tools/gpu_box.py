#!/usr/bin/env python3
"""Spot GPU sandboxes on Daytona for training and serving, billed to the startup credit.

    omp-env run DAYTONA_API_KEY -- python3 tools/gpu_box.py up train --mem 128 --ttl-hours 10
    omp-env run DAYTONA_API_KEY -- python3 tools/gpu_box.py ls
    ssh -F "$OMP_LORA_SSH_DIR/train.conf" omplora-train
    omp-env run DAYTONA_API_KEY -- python3 tools/gpu_box.py down train

Every box mounts the `omp-lora` volume at /vol. A GPU sandbox is deleted when it stops or is
preempted (spot, no warning), so anything worth keeping goes to /vol. Boxes are created with
autoStopInterval 0 (an idle box keeps running) and Daytona's ttlMinutes auto-destroy as the
spend backstop; `ttl` moves it. The ssh token lives only in $OMP_LORA_SSH_DIR/NAME.conf (0600).
Receipts (rate, TTL, maximum spend, teardown) go to data/gpu/NAME.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

API = os.environ.get("DAYTONA_API_URL", "https://app.daytona.io/api")
ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "data/gpu"
SSH_DIR = Path(os.environ.get("OMP_LORA_SSH_DIR") or Path.home() / ".ssh" / "omp-lora")
VOLUME = "omp-lora"
LABEL = "omp-lora"
# One GPU image for serve/train; lightweight Python image for --gpus 0 CPU rollout/grading boxes.
IMAGE = "vllm/vllm-openai:qwen4"
DOCKERFILE = f'FROM {IMAGE}\nRUN apt-get update && apt-get install -y --no-install-recommends rsync tmux git curl build-essential && rm -rf /var/lib/apt/lists/*\nENTRYPOINT []\nCMD ["sleep", "infinity"]\n'
CPU_IMAGE = "python:3.12-bookworm"
CPU_DOCKERFILE = f'FROM {CPU_IMAGE}\nRUN apt-get update && apt-get install -y --no-install-recommends rsync tmux git curl ca-certificates build-essential && rm -rf /var/lib/apt/lists/*\nENTRYPOINT []\nCMD ["sleep", "infinity"]\n'
# List prices, 2026-12-04: spot GPU per unit-hour (H200 observed in the Wallet), then the
# general sandbox rates per vCPU-hour, GiB-hour of memory, and GiB-hour of disk over 5 GiB.
GPU_SPOT_USD = {"H200": 2.87}
CPU_USD, MEM_USD, DISK_USD, DISK_FREE = 0.0504, 0.0162, 0.000108, 5


def api(method: str, path: str, body: dict | None = None) -> dict | list:
    key = os.environ.get("DAYTONA_API_KEY")
    if not key:
        raise SystemExit(
            "DAYTONA_API_KEY missing; run under: omp-env run DAYTONA_API_KEY -- ..."
        )
    req = urllib.request.Request(
        API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:500]
        raise SystemExit(
            f"daytona {method} {path.split('?')[0]}: HTTP {e.code} {msg}"
        ) from None
    return json.loads(raw) if raw.strip() else {}


def rate(gpu_type: str, gpus: int, cpu: int, mem: int, disk: int) -> float:
    gpu_usd = 0.0
    if gpus > 0:
        if gpu_type not in GPU_SPOT_USD:
            raise SystemExit(
                f"no spot rate recorded for {gpu_type}; add it to GPU_SPOT_USD first"
            )
        gpu_usd = gpus * GPU_SPOT_USD[gpu_type]
    usd = (
        gpu_usd
        + cpu * CPU_USD
        + mem * MEM_USD
        + max(disk - DISK_FREE, 0) * DISK_USD
    )
    return round(usd, 4)


def volume_id() -> str:
    for v in api("GET", "/volumes"):
        if v["name"] == VOLUME and v["state"] not in ("deleted", "deleting"):
            vol = v
            break
    else:
        vol = api("POST", "/volumes", {"name": VOLUME})
    for _ in range(60):
        if vol["state"] == "ready":
            return vol["id"]
        if vol["state"] in ("error", "deleted"):
            raise SystemExit(
                f"volume {VOLUME}: {vol['state']} {vol.get('errorReason', '')}"
            )
        time.sleep(2)
        vol = next(v for v in api("GET", "/volumes") if v["id"] == vol["id"])
    raise SystemExit(f"volume {VOLUME} not ready after 120 s")


def find(name: str) -> dict | None:
    try:
        sb = api("GET", f"/sandbox/omplora-{name}")
    except SystemExit as e:
        if "HTTP 404" in str(e):
            return None
        raise
    return None if sb.get("state") == "destroyed" else sb


def write_ssh(name: str, sb_id: str, minutes: int) -> Path:
    tok = api("POST", f"/sandbox/{sb_id}/ssh-access?expiresInMinutes={minutes}")[
        "token"
    ]
    SSH_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    conf = SSH_DIR / f"{name}.conf"
    fd = os.open(conf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(
            f"Host omplora-{name}\n  HostName ssh.app.daytona.io\n  User {tok}\n  PubkeyAuthentication no\n"
            f"  IdentityAgent none\n  UserKnownHostsFile {SSH_DIR}/known_hosts\n  StrictHostKeyChecking accept-new\n"
            f"  ConnectTimeout 15\n  ServerAliveInterval 30\n"
        )
    return conf


def receipt(name: str, **fields) -> None:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    path = RECEIPTS / f"{name}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(fields)
    path.write_text(json.dumps(data, indent=2) + "\n")


def cmd_up(a) -> None:
    if (sb := find(a.name)) is not None:
        raise SystemExit(
            f"omplora-{a.name} exists ({sb['state']}); use ssh or down first"
        )
    usd_h = rate(a.gpu_type, a.gpus, a.cpu, a.mem, a.disk)
    ttl_min = int(a.ttl_hours * 60)
    expires = datetime.now(timezone.utc) + timedelta(minutes=ttl_min)
    base_image = IMAGE if a.gpus else CPU_IMAGE
    dockerfile = DOCKERFILE if a.gpus else CPU_DOCKERFILE
    if a.apt:
        # Extra packages for one box (docker.io: Daytona starts dockerd itself when the image has it).
        extra = f"RUN apt-get update && apt-get install -y --no-install-recommends {' '.join(a.apt)} && rm -rf /var/lib/apt/lists/*\n"
        dockerfile = dockerfile.replace("ENTRYPOINT []", extra + "ENTRYPOINT []")
    body = {
        "name": f"omplora-{a.name}",
        "labels": {
            LABEL: "1",
            "role": a.name,
            "expires_at": expires.isoformat(timespec="seconds"),
        },
        "cpu": a.cpu,
        "memory": a.mem,
        "disk": a.disk,
        "autoStopInterval": 0,
        "autoDeleteInterval": 0,
        "ttlMinutes": ttl_min,
        "buildInfo": {"dockerfileContent": dockerfile},
        "volumes": [{"volumeId": volume_id(), "mountPath": "/vol"}],
    }
    if a.gpus:  # --gpus 0: a CPU-only box (Daytona refuses a GPU type without GPUs)
        body.update(gpu=a.gpus, gpuType=[a.gpu_type], spot=True)
    receipt(
        a.name,
        workload=a.workload,
        sandbox=body["name"],
        gpu=f"{a.gpus}x {a.gpu_type} spot" if a.gpus else "none (cpu)",
        cpu=a.cpu,
        mem_gb=a.mem,
        disk_gb=a.disk,
        image=base_image + (f" + apt {' '.join(a.apt)}" if a.apt else ""),
        usd_per_hour_est=usd_h,
        ttl_minutes=ttl_min,
        expires_at=body["labels"]["expires_at"],
        max_usd=round(usd_h * ttl_min / 60, 2),
        results="volume omp-lora:/vol",
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        teardown=f"python3 tools/gpu_box.py down {a.name} (Daytona ttl auto-destroy at expiry)",
        state="creating",
    )
    for attempt in range(1, 61):
        try:
            sb = api("POST", "/sandbox", body)
            break
        except SystemExit as e:
            # GPU placement answers 503 when busy; the create did not happen, so retrying cannot rent twice.
            if "HTTP 503" not in str(e) or attempt == 60:
                raise
            if (sb := find(a.name)) is not None:
                break
            print(
                f"  GPU placement busy (attempt {attempt}); retrying in 20 s",
                flush=True,
            )
            time.sleep(20)
    print(
        f"creating {body['name']} ({sb.get('state')}); ${usd_h}/h, max ${round(usd_h * ttl_min / 60, 2)} by {body['labels']['expires_at']}",
        flush=True,
    )
    deadline = time.time() + a.wait_minutes * 60
    while sb.get("state") != "started":
        if sb.get("state") in ("error", "build_failed", "destroyed"):
            receipt(a.name, state=sb.get("state"), error=sb.get("errorReason"))
            raise SystemExit(
                f"{body['name']}: {sb.get('state')} {sb.get('errorReason', '')}"
            )
        if time.time() > deadline:
            raise SystemExit(
                f"{body['name']} still {sb.get('state')} after {a.wait_minutes} min; it keeps building, rerun `ssh`"
            )
        time.sleep(10)
        sb = api("GET", f"/sandbox/{sb['id']}")
        print(f"  {sb.get('state')}", flush=True)
    conf = write_ssh(a.name, sb["id"], ttl_min + 30)
    receipt(
        a.name,
        id=sb["id"],
        state="started",
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    print(f"started {sb['id']}; ssh -F {conf} omplora-{a.name}")


def cmd_ssh(a) -> None:
    sb = find(a.name) or sys.exit(f"omplora-{a.name} not found")
    print(write_ssh(a.name, sb["id"], int(a.minutes)))


def cmd_ttl(a) -> None:
    sb = find(a.name) or sys.exit(f"omplora-{a.name} not found")
    ttl_min = int(a.hours * 60)
    api("POST", f"/sandbox/{sb['id']}/ttl/{ttl_min}")
    expires = (datetime.now(timezone.utc) + timedelta(minutes=ttl_min)).isoformat(
        timespec="seconds"
    )
    api(
        "PUT",
        f"/sandbox/{sb['id']}/labels",
        {"labels": sb.get("labels", {}) | {"expires_at": expires}},
    )
    receipt(a.name, ttl_minutes_from_extend=ttl_min, expires_at=expires)
    write_ssh(a.name, sb["id"], ttl_min + 30)
    print(f"omplora-{a.name} now expires {expires}")


def cmd_down(a) -> None:
    sb = find(a.name)
    if sb is None:
        print(f"omplora-{a.name} already gone")
    else:
        api("DELETE", f"/sandbox/{sb['id']}")
        print(f"deleted omplora-{a.name}")
    receipt(
        a.name,
        state="deleted",
        deleted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def cmd_ls(_a) -> None:
    labels = urllib.request.quote(json.dumps({LABEL: "1"}))
    for sb in api("GET", f"/sandbox?labels={labels}&limit=100").get("items", []):
        if sb.get("state") == "destroyed":
            continue
        print(
            f"{sb['name']}\t{sb.get('state')}\t{sb.get('gpu')}x{sb.get('gpuType')}\tcpu={sb.get('cpu')} mem={sb.get('memory')} "
            f"disk={sb.get('disk')}\tcreated={sb.get('createdAt')}\texpires={sb.get('labels', {}).get('expires_at')}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up")
    up.add_argument("name")
    up.add_argument("--workload", default="omp-lora")
    up.add_argument("--gpu-type", default="H200")
    up.add_argument("--gpus", type=int, default=1)
    up.add_argument("--cpu", type=int, default=16)
    up.add_argument("--mem", type=int, default=128)
    up.add_argument("--disk", type=int, default=400)
    up.add_argument("--ttl-hours", type=float, default=8)
    up.add_argument("--wait-minutes", type=float, default=30)
    up.add_argument(
        "--apt",
        nargs="+",
        default=[],
        metavar="PKG",
        help="extra apt packages baked into this box's image",
    )
    up.set_defaults(fn=cmd_up)
    s = sub.add_parser("ssh")
    s.add_argument("name")
    s.add_argument("--minutes", type=int, default=600)
    s.set_defaults(fn=cmd_ssh)
    t = sub.add_parser("ttl")
    t.add_argument("name")
    t.add_argument("hours", type=float)
    t.set_defaults(fn=cmd_ttl)
    d = sub.add_parser("down")
    d.add_argument("name")
    d.set_defaults(fn=cmd_down)
    sub.add_parser("ls").set_defaults(fn=cmd_ls)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
