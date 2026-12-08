#!/usr/bin/env python3
"""Draw the SWE-smith training pool: permissively licensed repositories disjoint from SWE-bench Verified.

    uv run --with "swesmith[validate] @ git+https://github.com/SWE-bench/SWE-smith@9b74ac0" --with docker \\
        --with pyarrow python swe/smith_sample.py

Reads the public SWE-smith-py / -ts / -go parquet at pinned revisions (downloaded once to --cache) and writes
data/smith/tasks.json: per task the bug patch, FAIL_TO_PASS / PASS_TO_PASS, the FAIL_TO_PASS test files the agent
stage hides, and the test command, all from SWE-smith's own repository profiles. Go and TypeScript profiles map
test names to files by scanning a clone of SWE-smith's mirror repository (shallow clones in --mirrors).

Python draws multi-function and multi-file bugs (combine_file, combine_module, pr_mirror, lm_rewrite), Go the
LM-written bugs (lm_modify, lm_rewrite), TypeScript every procedural kind it has; within a repository the kinds
are taken round-robin from seeded shuffles. A task needs a problem statement, at least one FAIL_TO_PASS test, a
bug patch that touches no test path, and FAIL_TO_PASS files that exist in the repository.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swe.smith import PERMISSIVE, VERIFIED_NAMES, is_test_path, patch_files  # noqa: E402

SWESMITH_COMMIT = "9b74ac0"
DATASETS = {  # lang -> (dataset, revision, parquet files)
    "py": (
        "SWE-bench/SWE-smith-py",
        "77cab9055d42ab4a5c25c89a8f937096db13558e",
        [f"data/train-{i:05d}-of-00011.parquet" for i in range(11)],
    ),
    "ts": (
        "SWE-bench/SWE-smith-ts",
        "c243d86f112d01b8507d311af912668aa1d74449",
        ["data/train-00000-of-00001.parquet"],
    ),
    "go": (
        "SWE-bench/SWE-smith-go",
        "d2f6ecc2cf8ae1af00fc790801bbacfa2913e015",
        ["data/train-00000-of-00001.parquet"],
    ),
}
# Upstream repository -> (language, SPDX license from the GitHub API, tasks). One image per repository.
REPOS = {
    "conan-io/conan": ("py", "MIT", 18),
    "pygments/pygments": ("py", "BSD-2-Clause", 18),
    "cantools/cantools": ("py", "MIT", 18),
    "sqlfluff/sqlfluff": ("py", "MIT", 18),
    "oauthlib/oauthlib": ("py", "BSD-3-Clause", 18),
    "lepture/mistune": ("py", "BSD-3-Clause", 18),
    "iterative/dvc": ("py", "Apache-2.0", 18),
    "getmoto/moto": ("py", "Apache-2.0", 18),
    "encode/starlette": ("py", "BSD-3-Clause", 18),
    "python-openxml/python-docx": ("py", "MIT", 18),
    "stanfordnlp/dspy": ("py", "MIT", 18),
    "facebookresearch/hydra": ("py", "MIT", 18),
    "tobymao/sqlglot": ("py", "MIT", 18),
    "marshmallow-code/apispec": ("py", "MIT", 18),
    "react-hook-form/react-hook-form": ("ts", "MIT", 15),
    "fabricjs/fabric.js": ("ts", "MIT", 15),
    "trpc/trpc": ("ts", "MIT", 15),
    "ueberdosis/tiptap": ("ts", "MIT", 15),
    "go-chi/chi": ("go", "MIT", 10),
    "allegro/bigcache": ("go", "Apache-2.0", 10),
    "hypermodeinc/ristretto": ("go", "Apache-2.0", 10),
    "caarlos0/env": ("go", "MIT", 10),
    "hjson/hjson-go": ("go", "MIT", 10),
}
KINDS = {
    "py": {"combine_file", "combine_module", "pr_mirror", "lm_rewrite"},
    "go": {"lm_modify", "lm_rewrite"},
    "ts": None,  # every kind the dataset has
}
MAX_HIDDEN = 20  # FAIL_TO_PASS files the agent stage may hide; some pygments bugs fail 1400 example files


def check_repos() -> None:
    for repo, (_, lic, _) in REPOS.items():
        if repo.split("/")[1].lower() in VERIFIED_NAMES:
            raise SystemExit(f"{repo} is a SWE-bench Verified repository")
        if lic not in PERMISSIVE:
            raise SystemExit(f"{repo}: license {lic} is not on the permissive list")


def upstream(row: dict) -> str:
    """`swesmith/oauthlib__oauthlib.1fd52536` -> `oauthlib/oauthlib`."""
    name = row["repo"].split("/", 1)[1].rsplit(".", 1)[0]
    return name.replace("__", "/", 1)


def kind(row: dict) -> str:
    tail = row["instance_id"][len(row["repo"].split("/", 1)[1]) + 1 :]
    k = tail.rsplit("__", 1)[0]
    return "pr_mirror" if k.startswith("pr_") else k


def eligible(row: dict, lang: str) -> str | None:
    """Why a row cannot be a task, or None."""
    if not row["problem_statement"].strip():
        return "no_problem_statement"
    if not row["FAIL_TO_PASS"]:
        return "no_f2p"
    allowed = KINDS[lang]
    if allowed is not None and kind(row) not in allowed:
        return "kind"
    if any(
        is_test_path(p, lang)
        for f in patch_files(row["patch"])
        for p in (f["old"], f["new"])
        if p != "/dev/null"
    ):
        return "bug_touches_tests"
    return None


def draw(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Round-robin over kinds (sorted), each kind an id-sorted list shuffled by `rng`."""
    by_kind = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["instance_id"]):
        by_kind[kind(r)].append(r)
    queues = []
    for k in sorted(by_kind):
        pool = by_kind[k][:]
        rng.shuffle(pool)
        queues.append(pool)
    picked = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop(0))
    return picked


def fetch(cache: Path) -> dict[str, list[Path]]:
    out = {}
    for lang, (ds, rev, files) in DATASETS.items():
        out[lang] = []
        for f in files:
            dest = cache / ds.split("/")[1] / rev[:12] / Path(f).name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://huggingface.co/datasets/{ds}/resolve/{rev}/{f}"
                urllib.request.urlretrieve(url, dest.with_suffix(".part"))
                dest.with_suffix(".part").rename(dest)
            out[lang].append(dest)
    return out


def mirror_clone(rp, mirrors: Path) -> Path:
    dest = mirrors / rp.repo_name
    if not dest.exists():
        mirrors.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--depth",
                "1",
                f"https://github.com/{rp.mirror_name}",
                str(dest),
            ],
            check=True,
        )
    return dest


def f2p_names(rp, row: dict, lang: str) -> list[str]:
    """FAIL_TO_PASS test files as named by the dataset, before resolving them against the repository."""
    if lang == "ts":
        # Vitest reports per file, `<project> <path>` (`suite::Web src/a.test.tsx`, `|@trpc/tests| server/x.test.ts`);
        # SWE-smith's TypeScript profile has no file mapping of its own.
        return sorted({n.split()[-1] for n in row["FAIL_TO_PASS"]})
    probe = dict(row)
    if lang == "go":  # subtests live in their parent's file
        for col in ("FAIL_TO_PASS", "PASS_TO_PASS"):
            probe[col] = [t.split("/", 1)[0] for t in row[col]]
    return rp.get_test_files(probe)[0]


_FILES: dict[Path, list[str]] = {}


def resolve_files(names: list[str], clone: Path | None) -> list[str] | None:
    """Repository-relative FAIL_TO_PASS files; None when one cannot be found (exactly, or as a unique path
    suffix: vitest names are relative to their workspace package) in the clone."""
    if clone is None:
        return sorted(set(names))
    out = set()
    for f in names:
        if (clone / f).is_file():
            out.add(f)
            continue
        if clone not in _FILES:
            _FILES[clone] = [
                p.relative_to(clone).as_posix()
                for p in clone.rglob("*")
                if p.is_file()
                and ".git" not in p.parts
                and "node_modules" not in p.parts
            ]
        hits = [p for p in _FILES[clone] if p.endswith("/" + f)]
        if len(hits) != 1:
            return None
        out.add(hits[0])
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=ROOT / "data/smith/tasks.json")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/smith/cache")
    ap.add_argument("--mirrors", type=Path, default=ROOT / "data/smith/mirrors")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--quota-mult",
        type=float,
        default=1.0,
        help="multiply each repo task quota by this factor",
    )
    ap.add_argument(
        "--exclude-repos",
        nargs="*",
        default=[],
        help="skip these owner/repo names when sampling",
    )
    a = ap.parse_args()
    check_repos()
    excluded = set(a.exclude_repos)

    import pyarrow.parquet as pq
    from swesmith.profiles import registry

    paths = fetch(a.cache)
    rng = random.Random(a.seed)
    tasks, dropped = [], Counter()
    digests = {}
    for lang in ("py", "ts", "go"):
        digests[lang] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths[lang]
        }
        want = {
            r for r, (lg, _, _) in REPOS.items() if lg == lang and r not in excluded
        }
        by_repo = defaultdict(list)
        for p in paths[lang]:
            for row in pq.read_table(p).to_pylist():
                up = upstream(row)
                if up in want:
                    for col in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                        v = row[col]  # a list in some shards, its repr string in others
                        row[col] = (
                            list(v) if not isinstance(v, str) else ast.literal_eval(v)
                        )
                    by_repo[up].append(row)
        for repo in sorted(want):
            _, lic, base_quota = REPOS[repo]
            quota = max(1, round(base_quota * a.quota_mult))
            ok = []
            for row in by_repo[repo]:
                why = eligible(row, lang)
                if why:
                    dropped[why] += 1
                else:
                    ok.append(row)
            if not ok:
                raise SystemExit(f"{repo}: no eligible rows")
            images = {r["image_name"] for r in ok}
            if len(images) != 1:
                raise SystemExit(f"{repo}: expected one image, got {sorted(images)}")
            rp = registry.get_from_inst(ok[0])
            clone = None
            if lang in ("go", "ts"):
                clone = mirror_clone(rp, a.mirrors)
                rp.clone = lambda dest=None, _c=clone: (
                    str(_c),
                    False,
                )  # map test names offline
            picked = []
            for row in draw(ok, len(ok), rng):
                if len(picked) == quota:
                    break
                names = f2p_names(rp, row, lang)
                files = resolve_files(names, clone) if names else None
                if not files:
                    dropped["f2p_files_unresolved"] += 1
                    continue
                if len(files) > MAX_HIDDEN:
                    dropped["f2p_files_over_cap"] += 1
                    continue
                test_cmd, _ = rp.get_test_cmd(row)
                picked.append(
                    {
                        "instance_id": row["instance_id"],
                        "repo": repo,
                        "lang": lang,
                        "license": lic,
                        "kind": kind(row),
                        "difficulty": f"{lang}/{kind(row)}",
                        "image": f"{row['image_name']}:latest",
                        "test_cmd": test_cmd,
                        "f2p_files": files,
                        "FAIL_TO_PASS": row["FAIL_TO_PASS"],
                        "PASS_TO_PASS": row["PASS_TO_PASS"],
                        "patch": row["patch"],
                        "problem_statement": row["problem_statement"],
                    }
                )
            if len(picked) < quota:
                print(
                    f"warning: {repo} has {len(picked)}/{quota} eligible tasks",
                    file=sys.stderr,
                )
            tasks += picked
    tasks.sort(key=lambda t: (t["lang"], t["repo"], t["instance_id"]))
    meta = {
        "datasets": {
            lang: {"dataset": d, "revision": r, "parquet_sha256": digests[lang]}
            for lang, (d, r, _) in DATASETS.items()
        },
        "swesmith_commit": SWESMITH_COMMIT,
        "seed": a.seed,
        "n": len(tasks),
        "excluded_repositories": sorted(VERIFIED_NAMES),
        "method": __doc__.split("\n\n", 2)[2].strip(),
        "dropped_rows": dict(sorted(dropped.items())),
        "per_repo": dict(sorted(Counter(t["repo"] for t in tasks).items())),
        "per_kind": dict(sorted(Counter(t["difficulty"] for t in tasks).items())),
        "licenses": {r: lic for r, (_, lic, _) in sorted(REPOS.items())},
        "tasks": tasks,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: meta[k] for k in ("n", "per_repo", "per_kind", "dropped_rows")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
