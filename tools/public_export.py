#!/usr/bin/env python3
"""Export the repo to a fresh single-commit directory and scan every file for private markers.

    uv run tools/public_export.py /tmp/omp-lora-public-check

Default source is the git HEAD tree (`git archive`), so untracked files, gitignored
files (data/, privacy.local.json) and uncommitted edits never leave the checkout.
`--source worktree` instead exports everything git would commit now (tracked plus
untracked-but-not-ignored files) to check changes before committing them.

The export is a new repository with one commit under a neutral identity. Every
exported file (and path) is scanned with the privacy config's markers plus its
`public_markers` (AI-session and model references). Hits print as file:line and
the exit status is 1; nothing is pushed or published. `public_allow` entries in the
config exempt one marker in one file, with a reason.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from privacy_audit import (
    ROOT,
    compile_markers,
    iter_matches,
    load_config,
    resolve_markers,
)

SNIPPET = 150


def git(*args: str, cwd: Path = ROOT, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, check=True, **kw)


def export_head(dest: Path) -> None:
    proc = git("archive", "--format=tar", "HEAD", stdout=subprocess.PIPE)
    import io

    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        tar.extractall(dest, filter="data")


def export_worktree(dest: Path) -> None:
    out = git(
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        stdout=subprocess.PIPE,
    ).stdout
    for rel in filter(None, out.decode().split("\0")):
        src = ROOT / rel
        if not src.is_file() and not src.is_symlink():
            continue  # staged deletion
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel, follow_symlinks=False)


def commit_single(dest: Path) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "omp-lora",
        "GIT_AUTHOR_EMAIL": "omp-lora@users.noreply.github.com",
        "GIT_COMMITTER_NAME": "omp-lora",
        "GIT_COMMITTER_EMAIL": "omp-lora@users.noreply.github.com",
    }
    git("init", "-q", "-b", "main", cwd=dest)
    git("add", "-A", cwd=dest)
    git(
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--no-verify",
        "-m",
        "Initial commit",
        cwd=dest,
        env=env,
    )
    return git(
        "rev-parse", "--short", "HEAD", cwd=dest, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def scan_tree(
    dest: Path, compiled: dict[str, dict], allow: list[dict]
) -> tuple[list[dict], int, list[str]]:
    hits: list[dict] = []
    scanned = 0
    binary: list[str] = []
    for f in sorted(
        p
        for p in dest.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(dest).parts[:1]
    ):
        rel = f.relative_to(dest).as_posix()
        allowed = {
            m for a in allow if fnmatch.fnmatch(rel, a["path"]) for m in a["markers"]
        }
        # file names count too: session ids and private paths leak through paths
        texts = [(0, rel)]
        data = f.read_bytes()
        if b"\0" in data:
            binary.append(rel)
        else:
            texts += [
                (i, line)
                for i, line in enumerate(
                    data.decode("utf-8", errors="replace").splitlines(), 1
                )
            ]
            scanned += 1
        for lineno, line in texts:
            for name, c in compiled.items():
                if name in allowed or "*" in allowed:
                    continue
                for m in iter_matches(line, c):
                    lo = max(0, m.start() - SNIPPET // 3)
                    hits.append(
                        {
                            "file": rel,
                            "line": lineno,
                            "marker": name,
                            "match": m.group(0),
                            "context": line[lo : lo + SNIPPET].strip(),
                        }
                    )
    return hits, scanned, binary


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "dest",
        help="new directory; must not exist or be empty (a previous export can be replaced with --force)",
    )
    ap.add_argument("--source", choices=("head", "worktree"), default="head")
    ap.add_argument(
        "--config",
        help="privacy config (default privacy.local.json, then privacy.example.json)",
    )
    ap.add_argument("--json", help="write the hit list here")
    ap.add_argument(
        "--force",
        action="store_true",
        help="replace dest when it is a previous export (contains .git)",
    )
    args = ap.parse_args()

    dest = Path(args.dest).resolve()
    if dest.exists() and any(dest.iterdir()):
        if not (args.force and (dest / ".git").is_dir()):
            raise SystemExit(
                f"{dest} exists and is not empty (use --force only to replace a previous export)"
            )
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    dirty = git(
        "status",
        "--porcelain",
        "--untracked-files=no",
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()
    if args.source == "head" and dirty:
        print(
            f"note: {len(dirty.splitlines())} tracked file(s) have uncommitted edits; HEAD export ignores them",
            file=sys.stderr,
        )
    (export_head if args.source == "head" else export_worktree)(dest)
    sha = commit_single(dest)

    cfg, cfg_path = load_config(args.config)
    compiled = compile_markers(resolve_markers(cfg, ("public_markers",)))
    hits, scanned, binary = scan_tree(dest, compiled, cfg.get("public_allow") or [])
    files = sum(
        1
        for _ in git(
            "ls-files", cwd=dest, stdout=subprocess.PIPE, text=True
        ).stdout.splitlines()
    )
    print(
        f"exported {files} files ({args.source}) to {dest} as commit {sha}; scanned {scanned} text files, {len(binary)} binary skipped; config {cfg_path.name}"
    )
    for h in hits:
        print(
            f"{h['file']}:{h['line']}: [{h['marker']}] {h['match']!r} :: {h['context']}"
        )
    print(f"{len(hits)} hit(s) in {len({h['file'] for h in hits})} file(s)")
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "dest": str(dest),
                    "source": args.source,
                    "commit": sha,
                    "binary_skipped": binary,
                    "hits": hits,
                },
                indent=1,
            )
        )
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
