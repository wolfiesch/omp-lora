"""Hard tier: multi-file, spec-driven, root-cause, and test-writing tasks.

Checks hold hidden tests the agent never sees, written into the workdir only
after the run ends.
"""

from __future__ import annotations

import os
import re
import subprocess
import textwrap
from pathlib import Path

from tasks import Task, all_of, py_ok, run, tree_lacks

D = textwrap.dedent


def hidden_py(code: str, env: dict[str, str] | None = None, timeout: int = 120):
    """Run hidden Python test code inside the workdir."""

    def check(wd: Path, _answer: str) -> tuple[bool, str]:
        path = wd / "_hidden_check.py"
        path.write_text(D(code))
        try:
            p = subprocess.run(
                ["python3", path.name], cwd=wd, capture_output=True, text=True, timeout=timeout,
                env={**os.environ, **(env or {})},
            )
        except subprocess.TimeoutExpired:
            return False, "hidden check timed out"
        finally:
            path.unlink(missing_ok=True)
        return p.returncode == 0, (p.stdout + p.stderr).strip()[-500:]

    return check


def git_history(wd: Path) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Dev", "GIT_AUTHOR_EMAIL": "dev@example.com",
        "GIT_COMMITTER_NAME": "Dev", "GIT_COMMITTER_EMAIL": "dev@example.com",
    }

    def g(*args: str, date: str | None = None) -> None:
        e = dict(env)
        if date:
            e["GIT_AUTHOR_DATE"] = e["GIT_COMMITTER_DATE"] = date
        subprocess.run(["git", *args], cwd=wd, env=e, check=True, capture_output=True)

    g("init", "-q", "-b", "main")
    steps = [
        ("server.py", "PORT = 8080\nHOST = '0.0.0.0'\n", "Initial server config"),
        ("README.md", "# svc\n\nRuns on port 8080.\n", "Add README"),
        ("server.py", "PORT = 8080\nHOST = '127.0.0.1'\n", "Bind to localhost by default"),
        ("server.py", "PORT = 9090\nHOST = '127.0.0.1'\n", "Move off 8080 to avoid clashing with the proxy"),
        ("README.md", "# svc\n\nRuns on port 9090.\n", "Update README port"),
        ("server.py", "PORT = 9090\nHOST = '127.0.0.1'\nWORKERS = 4\n", "Add worker count"),
    ]
    for i, (path, content, msg) in enumerate(steps):
        (wd / path).write_text(content)
        g("add", path)
        g("commit", "-q", "-m", msg, date=f"2026-01-{i + 1:02d}T12:00:00+00:00")


def git_answer(wd: Path, answer: str) -> tuple[bool, str]:
    rc, out = run(["git", "log", "--format=%h %H", "--grep", "Move off 8080"], wd)
    if rc != 0 or not out.strip():
        return False, "fixture history missing"
    short, full = out.split()[:2]
    hit = any(full.startswith(tok) for tok in re.findall(r"\b[0-9a-f]{7,40}\b", answer))
    ok = hit and "avoid clashing with the proxy" in answer
    return ok, f"expected {short} + message; answer: {answer[-200:]!r}"


SEMVER_IMPL = D(
    '''
    import re

    _RE = re.compile(r"^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)(?:-([0-9A-Za-z.-]+))?$")


    def parse_semver(text):
        """Parse 'MAJOR.MINOR.PATCH[-PRERELEASE]' into (major, minor, patch, prerelease_or_None).

        Raises ValueError for anything else, including leading zeros ('01.2.3') and a leading 'v'.
        """
        m = _RE.fullmatch(text)
        if not m:
            raise ValueError(text)
        major, minor, patch, pre = m.groups()
        return int(major), int(minor), int(patch), pre
    '''
).lstrip()

SEMVER_MUTANTS = [
    SEMVER_IMPL.replace(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", r"(\d+)\.(\d+)\.(\d+)"),
    SEMVER_IMPL.replace("return int(major), int(minor), int(patch), pre", "return int(major), int(patch), int(minor), pre"),
    SEMVER_IMPL.replace("(?:-([0-9A-Za-z.-]+))?$", "(?:-([0-9A-Za-z.-]+))?").replace("_RE.fullmatch(", "_RE.match("),
    SEMVER_IMPL.replace("int(major), int(minor), int(patch), pre", "int(major), int(minor), int(patch), pre or ''"),
]


def mutation_check(wd: Path, _answer: str) -> tuple[bool, str]:
    impl = wd / "semver.py"
    if impl.read_text() != SEMVER_IMPL:
        return False, "semver.py was modified"
    tests = wd / "tests" / "test_semver.py"
    if not tests.exists():
        return False, "tests/test_semver.py missing"
    rc, out = run(["python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."], wd)
    if rc != 0:
        return False, "tests fail on the correct implementation: " + out[-200:]
    survived = []
    try:
        for i, mutant in enumerate(SEMVER_MUTANTS):
            assert mutant != SEMVER_IMPL, f"mutant {i} is identical"
            impl.write_text(mutant)
            rc, _ = run(["python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."], wd)
            if rc == 0:
                survived.append(i)
    finally:
        impl.write_text(SEMVER_IMPL)
    return not survived, f"mutants survived: {survived}" if survived else "all mutants killed"


GEOMETRY = D(
    '''
    """Shapes and helpers."""
    import math


    class Circle:
        def __init__(self, r):
            self.r = r

        def area(self):
            return math.pi * self.r ** 2


    class Rect:
        def __init__(self, w, h):
            self.w, self.h = w, h

        def area(self):
            return self.w * self.h


    def area_sum(shapes):
        return sum(s.area() for s in shapes)


    def largest(shapes):
        return max(shapes, key=lambda s: s.area()) if shapes else None
    '''
).lstrip()


def region_tree() -> dict[str, str]:
    files = {"taxes/__init__.py": ""}
    for i in range(30):
        files[f"taxes/util_{i:02d}.py"] = f"def helper_{i}(x):\n    return round(x * {1 + i / 100}, 2)\n"
    files["taxes/regions.py"] = D(
        '''
        """Region metadata. Codes are matched case-sensitively by callers."""
        RATES = {
            "US": 0.07,
            "eu": 0.20,
            "UK": 0.20,
            "JP": 0.10,
        }
        '''
    ).lstrip()
    files["taxes/compute.py"] = D(
        '''
        from taxes.regions import RATES


        def normalize_region(code):
            return code.strip().upper()


        def compute_tax(amount, region):
            rate = RATES.get(normalize_region(region), 0.0)
            return round(amount * rate, 2)
        '''
    ).lstrip()
    files["taxes/invoice.py"] = D(
        '''
        from taxes.compute import compute_tax


        def total(amount, region):
            return round(amount + compute_tax(amount, region), 2)
        '''
    ).lstrip()
    return files


HARD_TASKS: list[Task] = [
    Task(
        "hard-merge-ranges",
        "spec",
        D(
            """
            Implement merge_ranges(ranges) in ranges.py. Input: a list of half-open integer ranges as
            (start, end) tuples, in any order. Output: a sorted list of tuples where overlapping or touching
            ranges are merged ((1, 3) and (3, 5) become (1, 5)) and empty ranges (start >= end) are dropped.
            Do not mutate the input.
            """
        ).strip(),
        {"ranges.py": 'def merge_ranges(ranges):\n    """See the task description."""\n    raise NotImplementedError\n'},
        hidden_py(
            """
            from ranges import merge_ranges as m
            assert m([]) == []
            assert m([(1, 3), (3, 5)]) == [(1, 5)]
            assert m([(5, 8), (1, 2), (2, 3)]) == [(1, 3), (5, 8)]
            assert m([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]
            assert m([(4, 4), (6, 2), (0, 1)]) == [(0, 1)]
            assert m([(-5, -1), (-2, 0), (1, 2)]) == [(-5, 0), (1, 2)]
            src = [(3, 4), (1, 2)]
            m(src)
            assert src == [(3, 4), (1, 2)], "mutated input"
            print("ok")
            """
        ),
    ),
    Task(
        "hard-perf-dedupe",
        "perf",
        "dedupe() in dedupe.py is far too slow on large inputs (200k items). Make it fast while keeping its exact behavior, including order.",
        {
            "dedupe.py": D(
                '''
                def dedupe(pairs):
                    """Drop repeated (a, b) pairs, treating (a, b) and (b, a) as the same pair.

                    Keeps the first occurrence, in input order, as it appeared.
                    """
                    seen = []
                    out = []
                    for a, b in pairs:
                        key = sorted([a, b])
                        if key in seen:
                            continue
                        seen.append(key)
                        out.append((a, b))
                    return out
                '''
            ).lstrip()
        },
        hidden_py(
            """
            import random, time
            from dedupe import dedupe
            assert dedupe([(1, 2), (2, 1), (3, 3), (1, 2), (2, 3)]) == [(1, 2), (3, 3), (2, 3)]
            assert dedupe([]) == []
            assert dedupe([("b", "a"), ("a", "b")]) == [("b", "a")]
            random.seed(0)
            xs = [(random.randrange(50000), random.randrange(50000)) for _ in range(200000)]
            t = time.perf_counter(); out = dedupe(xs); dt = time.perf_counter() - t
            ref, seen = [], set()
            for a, b in xs:
                k = (a, b) if a <= b else (b, a)
                if k not in seen:
                    seen.add(k); ref.append((a, b))
            assert out == ref, "behavior changed"
            assert dt < 2.0, f"too slow: {dt:.2f}s"
            print("ok", round(dt, 3))
            """,
            timeout=30,
        ),
    ),
    Task(
        "hard-root-cause",
        "debug",
        "`python3 main.py` crashes. Find the root cause and fix it there. The renderer is shared with other tools and must not change.",
        {
            "data.csv": "Name , Score\nada,91\nbob,78\n",
            "loader.py": D(
                '''
                import csv


                def load(path):
                    """Load rows as dicts with keys normalized to lowercase, stripped names."""
                    with open(path, newline="") as fh:
                        return [dict(row) for row in csv.DictReader(fh)]
                '''
            ).lstrip(),
            "render.py": D(
                '''
                def render(rows):
                    return "\\n".join(f"{r['name']}: {r['score']}" for r in rows)
                '''
            ).lstrip(),
            "main.py": "from loader import load\nfrom render import render\n\nprint(render(load('data.csv')))\n",
        },
        all_of(
            lambda wd, a: (lambda r: (r[0] == 0 and r[1].strip() == "ada: 91\nbob: 78", r[1][-200:]))(
                run(["python3", "main.py"], wd)
            ),
            hidden_py(
                """
                import pathlib
                pathlib.Path('_h.csv').write_text('  ID ,COLOR\\n1,red\\n')
                from loader import load
                assert load('_h.csv') == [{'id': '1', 'color': 'red'}], load('_h.csv')
                print('ok')
                """
            ),
        ),
        protected=["render.py"],
    ),
    Task(
        "hard-split-package",
        "refactor",
        "Convert geometry.py into a package: put the shape classes in geometry/shapes.py and the helper functions in geometry/utils.py. Existing `from geometry import ...` imports elsewhere must keep working. Remove geometry.py.",
        {"geometry.py": GEOMETRY, "app.py": "from geometry import Circle, Rect, area_sum, largest\n\nprint(round(area_sum([Circle(1), Rect(2, 3)]), 2), type(largest([Rect(1, 1), Rect(2, 2)])).__name__)\n"},
        all_of(
            lambda wd, a: (not (wd / "geometry.py").exists() and (wd / "geometry" / "__init__.py").exists(), "layout"),
            lambda wd, a: (lambda r: (r[0] == 0 and r[1].strip() == "9.14 Rect", r[1][-200:]))(run(["python3", "app.py"], wd)),
            py_ok(
                """
                from geometry.shapes import Circle, Rect
                from geometry.utils import area_sum, largest
                import geometry
                assert geometry.Circle is Circle and geometry.area_sum is area_sum
                assert largest([]) is None
                """
            ),
        ),
    ),
    Task(
        "hard-ini-parser",
        "spec",
        D(
            """
            Implement parse_config(text) in config_parser.py. Return a dict of section name to dict of key to value.
            Rules:
            - `[section]` headers; keys before any header go in section "".
            - `key = value` lines; strip whitespace around keys and values. A later duplicate key wins.
            - Full-line comments start with `;` or `#` (after optional whitespace). Blank lines are ignored.
            - A value may be double-quoted; inside quotes, `\\"` is a quote, `\\\\` a backslash, `\\n` a newline, and `;`/`#` are literal.
            - A line starting with whitespace continues the previous key's value, joined with a single space.
            - Anything else raises ConfigError (already defined) whose `.line` is the 1-based line number.
            """
        ).strip(),
        {
            "config_parser.py": D(
                '''
                class ConfigError(ValueError):
                    def __init__(self, message, line):
                        super().__init__(f"line {line}: {message}")
                        self.line = line


                def parse_config(text):
                    raise NotImplementedError
                '''
            ).lstrip()
        },
        hidden_py(
            r'''
            from config_parser import parse_config as p, ConfigError
            assert p("") == {}
            assert p("a = 1\n[s]\nb=2\n") == {"": {"a": "1"}, "s": {"b": "2"}}
            assert p("[s]\nk = 1\nk = 2\n") == {"s": {"k": "2"}}
            assert p("; c\n  # c2\n\n[s]\nk=v\n") == {"s": {"k": "v"}}
            assert p('[s]\nk = "a \\"q\\" \\\\ b\\nc ; not comment"\n') == {"s": {"k": 'a "q" \\ b\nc ; not comment'}}
            assert p("[s]\nk = one\n  two\n\tthree\n") == {"s": {"k": "one two three"}}
            for bad, line in (("[s]\nnot a pair\n", 2), ("[s\nk=v\n", 1), ("k=v\n\n[ok]\n=x\n", 4)):
                try:
                    p(bad)
                except ConfigError as e:
                    assert e.line == line, (bad, e.line)
                else:
                    raise AssertionError(bad)
            print("ok")
            '''
        ),
    ),
    Task(
        "hard-git-archaeology",
        "search",
        "This repository's default port changed at some point. Which commit changed PORT from 8080 to 9090, and what was its commit message? Give the commit hash and the message.",
        {},
        git_answer,
        setup=git_history,
    ),
    Task(
        "hard-go-interface",
        "feature",
        "Add a `Delete(key string) error` method to the Store interface in store/store.go and implement it for both MemStore and FileStore. Deleting a missing key returns ErrNotFound. FileStore must persist the deletion to its file. Make sure `go build ./...` and `go vet ./...` pass.",
        {
            "go.mod": "module kv\n\ngo 1.21\n",
            "store/store.go": D(
                '''
                package store

                import "errors"

                var ErrNotFound = errors.New("not found")

                type Store interface {
                \tGet(key string) (string, bool)
                \tSet(key, value string) error
                }
                '''
            ).lstrip(),
            "store/mem.go": D(
                '''
                package store

                type MemStore struct{ m map[string]string }

                func NewMem() *MemStore { return &MemStore{m: map[string]string{}} }

                func (s *MemStore) Get(k string) (string, bool) { v, ok := s.m[k]; return v, ok }

                func (s *MemStore) Set(k, v string) error { s.m[k] = v; return nil }
                '''
            ).lstrip(),
            "store/file.go": D(
                '''
                package store

                import (
                \t"encoding/json"
                \t"os"
                )

                type FileStore struct {
                \tpath string
                \tm    map[string]string
                }

                func OpenFile(path string) (*FileStore, error) {
                \tfs := &FileStore{path: path, m: map[string]string{}}
                \tb, err := os.ReadFile(path)
                \tif err == nil {
                \t\tif err := json.Unmarshal(b, &fs.m); err != nil {
                \t\t\treturn nil, err
                \t\t}
                \t} else if !os.IsNotExist(err) {
                \t\treturn nil, err
                \t}
                \treturn fs, nil
                }

                func (s *FileStore) Get(k string) (string, bool) { v, ok := s.m[k]; return v, ok }

                func (s *FileStore) Set(k, v string) error {
                \ts.m[k] = v
                \treturn s.flush()
                }

                func (s *FileStore) flush() error {
                \tb, err := json.Marshal(s.m)
                \tif err != nil {
                \t\treturn err
                \t}
                \treturn os.WriteFile(s.path, b, 0o644)
                }
                '''
            ).lstrip(),
        },
        lambda wd, a: _go_hidden(wd),
    ),
    Task(
        "hard-cli-subcommand",
        "feature",
        "Extend todo.py: add a `done <id>` subcommand that marks a todo as done (exit 1 with an error on stderr for an unknown id), and a `--pending` flag for `list` that shows only todos not yet done. Keep the existing output format.",
        {
            "todo.py": D(
                '''
                import argparse
                import json
                import os
                import sys

                DB = os.environ.get("TODO_DB", "todos.json")


                def load():
                    if not os.path.exists(DB):
                        return []
                    with open(DB) as fh:
                        return json.load(fh)


                def save(items):
                    with open(DB, "w") as fh:
                        json.dump(items, fh)


                def main(argv=None):
                    ap = argparse.ArgumentParser()
                    sub = ap.add_subparsers(dest="cmd", required=True)
                    add = sub.add_parser("add")
                    add.add_argument("text")
                    sub.add_parser("list")
                    args = ap.parse_args(argv)
                    items = load()
                    if args.cmd == "add":
                        items.append({"id": len(items) + 1, "text": args.text, "done": False})
                        save(items)
                        print(items[-1]["id"])
                    elif args.cmd == "list":
                        for it in items:
                            mark = "x" if it["done"] else " "
                            print(f"[{mark}] {it['id']}: {it['text']}")
                    return 0


                if __name__ == "__main__":
                    sys.exit(main())
                '''
            ).lstrip()
        },
        lambda wd, a: _cli_hidden(wd),
    ),
    Task(
        "hard-timezone",
        "debug",
        "format_day() in timeutil.py returns different results on machines in different time zones. Timestamps are Unix seconds and the output must always be the UTC calendar date. Fix it.",
        {
            "timeutil.py": D(
                '''
                import datetime


                def format_day(ts):
                    """Return the UTC calendar date of Unix timestamp `ts` as YYYY-MM-DD."""
                    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
                '''
            ).lstrip()
        },
        all_of(
            *[
                hidden_py(
                    """
                    from timeutil import format_day
                    assert format_day(0) == "1970-01-01", format_day(0)
                    assert format_day(1767225599) == "2025-12-31", format_day(1767225599)
                    assert format_day(1767225600) == "2026-01-01"
                    print("ok")
                    """,
                    env={"TZ": tz},
                )
                for tz in ("America/Los_Angeles", "Asia/Tokyo", "UTC")
            ]
        ),
    ),
    Task(
        "hard-cross-language-rename",
        "refactor",
        "Rename the event field `ts` to `timestamp` in the event format produced by producer.py, and update every consumer in this repo so `python3 producer.py | node consumer.js` still works.",
        {
            "producer.py": "import json\n\nfor i in range(3):\n    print(json.dumps({'id': i, 'ts': 1700000000 + i, 'kind': 'tick'}))\n",
            "consumer.js": "const lines = require('fs').readFileSync(0, 'utf8').trim().split('\\n');\nconst events = lines.map(JSON.parse);\nconst latest = Math.max(...events.map(e => e.ts));\nconsole.log(`events=${events.length} latest=${latest}`);\n",
            "schema.md": "# Event\n\n| Field | Type |\n| --- | --- |\n| id | int |\n| ts | int (unix seconds) |\n| kind | string |\n",
        },
        all_of(
            lambda wd, a: (lambda r: (r[0] == 0 and r[1].strip() == "events=3 latest=1700000002", r[1][-200:]))(
                run(["bash", "-c", "python3 producer.py | node consumer.js"], wd)
            ),
            lambda wd, a: ('"timestamp"' in run(["python3", "producer.py"], wd)[1] and '"ts"' not in run(["python3", "producer.py"], wd)[1], "producer field"),
            lambda wd, a: ("| timestamp |" in (wd / "schema.md").read_text() and "| ts |" not in (wd / "schema.md").read_text(), "schema.md not updated"),
        ),
    ),
    Task(
        "hard-distant-bug",
        "debug",
        "compute_tax() returns 0 for region 'EU' (and 'eu'), but EU invoices should be taxed at 20%. Find and fix the bug without changing how region codes are normalized.",
        region_tree(),
        all_of(
            py_ok(
                """
                from taxes.compute import compute_tax, normalize_region
                from taxes.invoice import total
                assert compute_tax(100, 'EU') == 20.0
                assert compute_tax(100, ' eu ') == 20.0
                assert compute_tax(100, 'us') == 7.0
                assert compute_tax(100, 'XX') == 0.0
                assert total(50, 'jp') == 55.0
                assert normalize_region(' ab ') == 'AB'
                """
            ),
            tree_lacks(r"\.lower\(\)", "taxes/compute.py"),
        ),
    ),
    Task(
        "hard-write-tests",
        "tests",
        "Write unit tests for parse_semver() in tests/test_semver.py (unittest). Cover its documented behavior thoroughly, including what it must reject. Do not modify semver.py.",
        {"semver.py": SEMVER_IMPL, "tests/__init__.py": ""},
        mutation_check,
    ),
]


def _go_hidden(wd: Path) -> tuple[bool, str]:
    for cmd in (["go", "build", "./..."], ["go", "vet", "./..."]):
        rc, out = run(cmd, wd, timeout=180)
        if rc != 0:
            return False, f"{' '.join(cmd)}: {out[-300:]}"
    test = wd / "store" / "zz_hidden_test.go"
    test.write_text(
        D(
            '''
            package store

            import (
            \t"errors"
            \t"path/filepath"
            \t"testing"
            )

            func TestHiddenDelete(t *testing.T) {
            \tp := filepath.Join(t.TempDir(), "kv.json")
            \tfs, err := OpenFile(p)
            \tif err != nil {
            \t\tt.Fatal(err)
            \t}
            \tfor _, s := range []Store{NewMem(), fs} {
            \t\t_ = s.Set("a", "1")
            \t\tif err := s.Delete("a"); err != nil {
            \t\t\tt.Fatalf("delete: %v", err)
            \t\t}
            \t\tif _, ok := s.Get("a"); ok {
            \t\t\tt.Fatal("still present")
            \t\t}
            \t\tif err := s.Delete("a"); !errors.Is(err, ErrNotFound) {
            \t\t\tt.Fatalf("want ErrNotFound, got %v", err)
            \t\t}
            \t}
            \t_ = fs.Set("b", "2")
            \t_ = fs.Delete("b")
            \tre, err := OpenFile(p)
            \tif err != nil {
            \t\tt.Fatal(err)
            \t}
            \tif _, ok := re.Get("b"); ok {
            \t\tt.Fatal("delete not persisted")
            \t}
            }
            '''
        ).lstrip()
    )
    try:
        rc, out = run(["go", "test", "./store/", "-run", "TestHiddenDelete"], wd, timeout=180)
    finally:
        test.unlink(missing_ok=True)
    return rc == 0, out[-300:]


def _cli_hidden(wd: Path) -> tuple[bool, str]:
    db = wd / "_hidden_todos.json"
    db.unlink(missing_ok=True)
    env = {**os.environ, "TODO_DB": str(db)}

    def t(*args: str) -> tuple[int, str, str]:
        p = subprocess.run(["python3", "todo.py", *args], cwd=wd, capture_output=True, text=True, env=env, timeout=30)
        return p.returncode, p.stdout, p.stderr

    try:
        steps = [t("add", "milk"), t("add", "eggs"), t("done", "1")]
        if any(rc != 0 for rc, _, _ in steps):
            return False, f"add/done failed: {steps}"
        rc, out, _ = t("list")
        if out != "[x] 1: milk\n[ ] 2: eggs\n":
            return False, f"list: {out!r}"
        rc, out, _ = t("list", "--pending")
        if out != "[ ] 2: eggs\n":
            return False, f"list --pending: {out!r}"
        rc, out, err = t("done", "9")
        if rc != 1 or not err.strip():
            return False, f"unknown id: rc={rc} err={err!r}"
        return True, "ok"
    finally:
        db.unlink(missing_ok=True)
