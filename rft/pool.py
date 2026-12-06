"""Build and score reproducible bug-repair tasks in pinned public Python projects."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL = ROOT / "data/rft/pool"
SPECS = Path(__file__).with_name("repos.json")
REPORTER = Path(__file__).with_name("pytest_report.py")
SUITE_TIMEOUT = 30


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def child_env(wd: Path, python: Path, spec: dict) -> dict:
    # Don't forward home-level config, tokens, PIP settings, or pytest plugins.
    src = "src" if spec["source"].startswith("src/") else "."
    return {
        "PATH": os.pathsep.join((str(python.parent), os.defpath)),
        "HOME": str(wd.parent / "home"),
        "TMPDIR": str(wd.parent),
        "PYTHONPATH": str(wd / src),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONHASHSEED": "0",
        "HYPOTHESIS_STORAGE_DIRECTORY": str(wd.parent / "hypothesis"),
        "LC_ALL": "C",
    }


def suite(wd: Path, spec: dict, python: Path, launcher: tuple[str, ...] = ()) -> dict:
    with tempfile.TemporaryDirectory(prefix="rft-report-", dir=wd.parent) as temp:
        output = Path(temp) / "report.json"
        cmd = [
            *launcher,
            str(python),
            str(REPORTER),
            str(output),
            "-c",
            "pytest.ini",
            "-q",
            "--tb=short",
            "--color=no",
            "--maxfail=11",
            "-p",
            "no:cacheprovider",
            "-p",
            "pytest_timeout",
            "-p",
            "pytest_mock",
            "--timeout=10",
            *spec["tests"],
        ]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=wd,
                env=child_env(wd, python, spec),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=SUITE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return {
                "exit": None,
                "seconds": time.monotonic() - t0,
                "log": "suite timed out",
            }
        return {
            "exit": proc.returncode,
            "seconds": time.monotonic() - t0,
            "log": proc.stdout + proc.stderr,
            **(json.loads(output.read_bytes()) if output.exists() else {}),
        }


def coverage_key(result: dict) -> dict:
    return {"items": sorted(result["items"]), "outcomes": result["outcomes"]}


def accepted_mutant(result: dict, baseline: dict) -> bool:
    if (
        result["exit"] != 1
        or result.get("collection_errors")
        or not result.get("failed")
    ):
        return False
    if not 1 <= len(result["failed"]) <= 10 or "Timeout >" in result["log"]:
        return False
    actual = coverage_key(result)
    expected = baseline["outcomes"]
    return (
        actual["items"] == baseline["items"]
        and actual["outcomes"].keys() == expected.keys()
        and all(
            old == status or old == "passed" and status == "failed"
            for key, status in actual["outcomes"].items()
            for old in [expected[key]]
        )
    )


@dataclass(frozen=True)
class Mutation:
    kind: str
    start: int
    end: int
    old: str
    new: str
    function: str

    def apply(self, source: bytes) -> bytes:
        if source[self.start : self.end] != self.old.encode():
            raise ValueError("mutation does not match the pinned snapshot")
        return source[: self.start] + self.new.encode() + source[self.end :]


OPPOSITE = {
    ast.Lt: (b"<", "<="),
    ast.LtE: (b"<=", "<"),
    ast.Gt: (b">", ">="),
    ast.GtE: (b">=", ">"),
    ast.Eq: (b"==", "!="),
    ast.NotEq: (b"!=", "=="),
    ast.Add: (b"+", "-"),
    ast.Sub: (b"-", "+"),
    ast.Mult: (b"*", "//"),
    ast.FloorDiv: (b"//", "*"),
    ast.And: (b"and", "or"),
    ast.Or: (b"or", "and"),
}
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def mutations(source: bytes):
    offsets = [0]
    for ln in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(ln))
    tree = ast.parse(source)

    def span(node):
        return offsets[node.lineno - 1] + node.col_offset, offsets[
            node.end_lineno - 1
        ] + node.end_col_offset

    def text(node):
        start, end = span(node)
        return source[start:end].decode()

    def proposals(node):
        def replace(n, new, kind):
            return (*span(n), new, kind)

        def operator(left, right, op, kind):
            if type(op) in OPPOSITE:
                token, new = OPPOSITE[type(op)]
                lo, hi = span(left)[1], span(right)[0]
                match = re.fullmatch(
                    rb"[() \t\r\n]*(" + re.escape(token) + rb")[() \t\r\n]*",
                    source[lo:hi],
                )
                if match:
                    yield lo + match.start(1), lo + match.end(1), new, kind

        if isinstance(node, ast.Compare):
            for left, op, right in zip(
                [node.left, *node.comparators], node.ops, node.comparators
            ):
                yield from operator(left, right, op, "comparison")
        if isinstance(node, ast.BinOp):
            yield from operator(node.left, node.right, node.op, "arithmetic")
        if isinstance(node, ast.BoolOp):
            for left, right in zip(node.values, node.values[1:]):
                yield from operator(left, right, node.op, "boolean_operator")
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            yield replace(node.test, f"not ({text(node.test)})", "negate_condition")
        if isinstance(node, ast.If):
            yield span(node.body[0])[0], span(node.body[-1])[1], "pass", "remove_branch"
        if isinstance(node, ast.Return) and node.value is not None:
            yield replace(node, "pass", "remove_return")
        if isinstance(node, ast.Call) and len(node.args) >= 2:
            a, b = node.args[:2]
            if not isinstance(a, ast.Starred) and not isinstance(b, ast.Starred):
                start, end = span(a)
                next_start, next_end = span(b)
                between = source[end:next_start].decode()
                if re.fullmatch(r"\s*,\s*", between):
                    yield start, next_end, text(b) + between + text(a), "swap_arguments"
        if isinstance(node, (ast.Slice, ast.Subscript)) or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
        ):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.Constant) and type(child.value) is int:
                    for delta in (-1, 1):
                        yield replace(child, str(child.value + delta), "off_by_one")
        if isinstance(node, FUNCS):
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if isinstance(default, ast.Constant):
                    value = default.value
                    alternatives = {bool: not value, type(None): False, str: None}
                    if type(value) in alternatives:
                        yield replace(
                            default, repr(alternatives[type(value)]), "wrong_default"
                        )
                    elif type(value) is int:
                        yield replace(default, str(value + 1), "wrong_default")
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            yield replace(node, repr(not node.value), "flip_bool")

    def walk(node, function=None):
        if isinstance(node, FUNCS):
            function = f"{node.name}:{node.lineno}"
        if function:
            for start, end, new, kind in proposals(node):
                old = source[start:end].decode()
                if old != new:
                    yield Mutation(kind, start, end, old, new, function)
        for child in ast.iter_child_nodes(node):
            yield from walk(child, function)

    yield from walk(tree)


LOCAL_PATH = re.compile(
    r"""(?:(?:/private)?/tmp|/private/var/folders|/Users|/home)/[^\s'"`\])}>,;]+"""
)


def public_issue_text(text: str) -> str:
    return LOCAL_PATH.sub("<local-path>", text)


def issue(spec: dict, report: dict) -> str:
    names = sorted(report["failed"])
    apis = sorted(
        {
            part.removeprefix("test_").split("[")[0].replace("_", " ")
            for name in names
            if (part := name.rsplit("::", 1)[-1])
        }
    )
    details = [f"Behavior covered by: {', '.join(apis)}.", "", "Failing tests:"]
    for name in names:
        details.append(f"- `{public_issue_text(name)}`")
        for line in report["failed"][name]:
            clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
            clean = public_issue_text(clean)
            details.append(f"    {clean[:160]}")
    return (
        f"## {spec['name']}: regressions in the test suite\n\n"
        + "\n".join(details)
        + "\n\nFix the underlying library behavior, preserving the existing API. "
        "Do not change the tests or test configuration. Run `pytest -q` to verify the fix."
    )


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files_at(wd: Path, paths):
    for rel in paths:
        p = wd / rel
        if p.is_dir():
            yield from (f for f in p.rglob("*") if f.is_file())
        elif p.is_file():
            yield p


def protected_files(wd: Path, spec: dict) -> dict:
    protected = {
        "conftest.py",
        "pytest.ini",
        "setup.cfg",
        "tox.ini",
        "pyproject.toml",
        ".pytest.ini",
    }
    files = set(files_at(wd, [*spec["tests"], *spec.get("extras", ())]))
    files.update(p for p in wd.rglob("*") if p.name in protected and p.is_file())
    return {
        str(f.relative_to(wd)): file_hash(f) if not f.is_symlink() else "symlink"
        for f in sorted(files)
        if not {"__pycache__", ".git", ".pytest_cache"}.intersection(
            f.relative_to(wd).parts
        )
    }


def git(wd: Path, *args: str, **kwargs):
    return subprocess.run(
        ["git", "-C", str(wd), *args], check=True, capture_output=True, **kwargs
    )


def prepare(pool: Path, spec: dict) -> Path:
    clone, snapshot = (pool / folder / spec["name"] for folder in ("clones", "repos"))
    if not clone.exists():
        clone.mkdir(parents=True)
        git(clone, "init", "-q")
        git(clone, "fetch", "--depth=1", spec["url"], spec["commit"])
    members = [
        spec["source"],
        *[p for p in spec["tests"] if not p.startswith(spec["source"] + "/")],
        spec["license_file"],
        *spec.get("extras", ()),
    ]
    archive = git(clone, "archive", spec["commit"], "--", *members).stdout
    if not all((snapshot / rel).exists() for rel in (*members, "pytest.ini")):
        snapshot.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            tar.extractall(snapshot, filter="data")
        import_root = "src" if spec["source"].startswith("src/") else "."
        import_paths = " ".join((import_root, *spec.get("pythonpath", ())))
        options = (
            " -p no:cacheprovider -p pytest_timeout -p pytest_mock --timeout=10 "
            + " ".join(spec.get("opts", ()))
        )
        (snapshot / "pytest.ini").write_text(
            f"[pytest]\ntestpaths = {' '.join(spec['tests'])}\n"
            f"pythonpath = {import_paths}\naddopts ={options.rstrip()}\n"
        )
    return snapshot


def materialize(pool: Path, task: dict, wd: Path) -> None:
    shutil.copytree(pool / "repos" / task["repo"], wd)
    path = wd / task["path"]
    path.write_bytes(Mutation(**task["mutation"]).apply(path.read_bytes()))


def score(
    wd: Path, spec: dict, baseline: dict, python: Path, launcher: tuple[str, ...] = ()
) -> tuple[bool, str]:
    if protected_files(wd, spec) != baseline["protected"]:
        return False, "test files or configuration changed"
    result = suite(wd, spec, python, launcher)
    if result["exit"] != 0:
        return (
            False,
            f"suite exit={result['exit']}; failing={len(result.get('failed', {}))}",
        )
    if protected_files(wd, spec) != baseline["protected"]:
        return False, "test files or configuration changed during grading"
    if coverage_key(result) != baseline["coverage"]:
        return False, "test collection or outcomes changed"
    return True, f"{len(result['items'])} tests collected; outcomes match baseline"


def generate(
    pool: Path, spec: dict, count: int, python: Path, seed: int, attempts: int
) -> dict:
    snapshot = prepare(pool, spec)
    with tempfile.TemporaryDirectory(prefix="rft-pool-") as temp:
        wd = Path(temp) / spec["name"]
        shutil.copytree(snapshot, wd)
        clean = suite(wd, spec, python)
        if clean["exit"] != 0 or not clean.get("items"):
            raise RuntimeError(
                f"{spec['name']} baseline failed:\n{clean['log'][-3000:]}"
            )
        baseline = coverage_key(clean)
        protected = protected_files(wd, spec)
        candidates = []
        for path in sorted((wd / spec["source"]).rglob("*.py")):
            rel = str(path.relative_to(wd))
            if rel in protected or path.name == "conftest.py":
                continue
            source = path.read_bytes()
            candidates.extend((rel, m) for m in mutations(source))
        random.Random(f"{seed}:{spec['name']}").shuffle(candidates)
        seen, signatures = set(), set()
        function_count, times = Counter(), []
        tasks = []
        tried = 0
        for rel, mutation in candidates:
            if tried >= attempts or len(tasks) >= count:
                break
            function = rel, mutation.function
            if function_count[function] >= 2:
                continue
            path = wd / rel
            source = path.read_bytes()
            patched = mutation.apply(source)
            digest = hashlib.sha256(rel.encode() + b"\0" + patched).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            try:
                compile(patched, rel, "exec")
            except (SyntaxError, ValueError):
                continue
            path.write_bytes(patched)
            tried += 1
            try:
                result = suite(wd, spec, python)
                if not accepted_mutant(result, baseline):
                    continue
                signature = function, tuple(sorted(result["failed"]))
                if signature in signatures:
                    continue
                signatures.add(signature)
                function_count[function] += 1
                times.append(result["seconds"])
                tasks.append(
                    {
                        "id": f"{spec['name']}-{digest[:12]}",
                        "repo": spec["name"],
                        "split": spec["split"],
                        "commit": spec["commit"],
                        "path": rel,
                        "mutation": asdict(mutation),
                        "prompt": issue(spec, result),
                        "failing": sorted(
                            public_issue_text(name) for name in result["failed"]
                        ),
                    }
                )
            finally:
                path.write_bytes(source)
    result = {
        "spec": spec,
        "baseline": {"coverage": baseline, "protected": protected},
        "tasks": tasks,
        "attempted": tried,
        "baseline_seconds": round(clean["seconds"], 3),
        "median_mutant_seconds": round(statistics.median(times), 3) if times else None,
    }
    print(
        f"{spec['name']:15} {spec['split']:7} {len(tasks):3}/{count} accepted from {tried} "
        f"(baseline {clean['seconds']:.1f}s; median mutant {result['median_mutant_seconds']}s)",
        flush=True,
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_POOL)
    ap.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python from the pytest venv",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train-per-repo", type=int, default=37)
    ap.add_argument("--heldout-per-repo", type=int, default=20)
    ap.add_argument(
        "--attempts", type=int, default=300, help="candidate suite runs per repo"
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    pool = args.out.resolve()
    pool.mkdir(parents=True, exist_ok=True)
    specs = json.loads(SPECS.read_bytes())
    per_repo = {"train": args.train_per_repo, "heldout": args.heldout_per_repo}
    cache = pool / "shards"
    cache.mkdir(exist_ok=True)
    python = args.python.absolute()
    implementation = hashlib.sha256(
        Path(__file__).read_bytes() + REPORTER.read_bytes()
    ).hexdigest()

    def build(spec):
        count = min(
            per_repo[spec["split"]], spec.get("task_cap", per_repo[spec["split"]])
        )
        config = [spec, count, args.seed, args.attempts, implementation, str(python)]
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[
            :16
        ]
        path = cache / f"{spec['name']}-{key}.json"
        if path.is_file():
            return json.loads(path.read_bytes())
        row = generate(pool, spec, count, python, args.seed, args.attempts)
        temporary = path.with_suffix(".tmp")
        dump_json(temporary, row)
        temporary.replace(path)
        return row

    with ThreadPoolExecutor(args.workers) as workers:
        results = list(workers.map(build, specs))
    for split in per_repo:
        tasks = [t for row in results for t in row["tasks"] if t["split"] == split]
        write_jsonl(pool / f"{split}.jsonl", tasks)
        print(
            f"{split}: {len(tasks)}; {dict(Counter(t['mutation']['kind'] for t in tasks))}"
        )
    dump_json(
        pool / "repos.json",
        {row["spec"]["name"]: row["spec"] | row["baseline"] for row in results},
    )
    dump_json(
        pool / "stats.json",
        {
            row["spec"]["name"]: {
                k: v for k, v in row.items() if k not in {"baseline", "tasks"}
            }
            | {"accepted": len(row["tasks"])}
            for row in results
        },
    )


if __name__ == "__main__":
    main()
