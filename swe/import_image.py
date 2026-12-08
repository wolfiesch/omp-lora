#!/usr/bin/env python3
"""Install one SWE-bench instance image into the box's docker without chowning layer files.

Daytona's sandbox runs dockerd inside a user namespace with a 65536-id range. `docker pull` fails on images whose
layers hold files owned by a larger uid (Windows-built checkouts, uid 197609): "failed to Lchown ... invalid argument".
Here the image is exported as one flat tarball with `crane`, every entry's owner is rewritten to root, and the result
is `docker import`ed under the same tag the official harness expects, keeping the image config (ENV/WORKDIR/CMD).

Sources are tried in order: the official Docker Hub image, then Epoch AI's rebuild of the same instance on ghcr.io.
The source and manifest digest used are written to <state dir>/<instance_id>.json.

    python3 swe/import_image.py INSTANCE_ID BASE_COMMIT [--state /work/images]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

OWNER_KEYS = {"uid", "gid", "uname", "gname"}


def official(instance_id: str) -> str:
    return (
        "swebench/sweb.eval.x86_64."
        + instance_id.replace("__", "_1776_").lower()
        + ":latest"
    )


def sources(instance_id: str) -> list[str]:
    return [
        "docker.io/" + official(instance_id),
        "ghcr.io/epoch-research/swe-bench.eval.x86_64." + instance_id,
    ]


def retar() -> None:
    """stdin tar -> stdout tar with every entry owned by root:root."""
    src = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
    dst = tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT)
    for ti in src:
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.pax_headers = {
            k: v for k, v in ti.pax_headers.items() if k not in OWNER_KEYS
        }
        dst.addfile(ti, src.extractfile(ti) if ti.isreg() else None)
    dst.close()


def import_args(config: dict) -> list[str]:
    cfg = config.get("config", {})
    args: list[str] = []
    for env in cfg.get("Env") or []:
        key, _, value = env.partition("=")
        args += ["-c", f"ENV {key}={json.dumps(value)}"]
    if cfg.get("WorkingDir"):
        args += ["-c", f"WORKDIR {cfg['WorkingDir']}"]
    if cfg.get("Cmd"):
        args += ["-c", f"CMD {json.dumps(cfg['Cmd'])}"]
    if cfg.get("Entrypoint"):
        args += ["-c", f"ENTRYPOINT {json.dumps(cfg['Entrypoint'])}"]
    return args


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance_id")
    ap.add_argument("base_commit")
    ap.add_argument("--state", type=Path, default=Path("/work/images"))
    args = ap.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    tag = official(args.instance_id)
    errors = []
    for ref in sources(args.instance_id):
        t0 = time.monotonic()
        probe = run(["crane", "config", ref])
        if probe.returncode:
            errors.append(f"{ref}: {probe.stderr.strip()[-200:]}")
            continue
        digest = run(["crane", "digest", ref]).stdout.strip()
        export = subprocess.Popen(
            ["crane", "export", ref, "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        conv = subprocess.Popen(
            [sys.executable, __file__, "--retar"],
            stdin=export.stdout,
            stdout=subprocess.PIPE,
        )
        export.stdout.close()
        imp = subprocess.Popen(
            ["docker", "import", *import_args(json.loads(probe.stdout)), "-", tag],
            stdin=conv.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        conv.stdout.close()
        out, err = imp.communicate()
        export.wait()
        conv.wait()
        if imp.returncode or conv.returncode or export.returncode:
            errors.append(
                f"{ref}: export={export.returncode} retar={conv.returncode} import={imp.returncode} {err.strip()[-200:]}"
            )
            continue
        # /testbed sits at the task's base commit, possibly under the image build's own "SWE-bench" commit.
        check = run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                tag,
                "bash",
                "-c",
                "git config --global --add safe.directory /testbed && "
                f"git -C /testbed merge-base --is-ancestor {args.base_commit} HEAD",
            ]
        )
        if check.returncode:
            run(["docker", "rmi", tag])
            errors.append(
                f"{ref}: base_commit {args.base_commit} not in /testbed history: {check.stderr.strip()[-200:]}"
            )
            continue
        (args.state / f"{args.instance_id}.json").write_text(
            json.dumps(
                {
                    "instance_id": args.instance_id,
                    "tag": tag,
                    "source": ref,
                    "manifest_digest": digest,
                    "image_id": out.strip(),
                    "seconds": round(time.monotonic() - t0, 1),
                },
                indent=1,
            )
            + "\n"
        )
        print(f"imported {args.instance_id} from {ref}")
        return 0
    print(f"FAILED {args.instance_id}: " + " | ".join(errors), file=sys.stderr)
    return 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--retar"]:
        retar()
    else:
        sys.exit(main())
