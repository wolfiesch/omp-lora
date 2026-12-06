"""OMP agentic eval tasks: fixture files, a prompt, and a deterministic check.

Each check receives the task working directory and the agent's final answer
text and returns (passed, detail). Checks run the code the agent changed, so a
task passes only when the behavior is right, not when the text looks right.
"""

from __future__ import annotations

import json
import re
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

Check = Callable[[Path, str], "tuple[bool, str]"]


@dataclass
class Task:
    name: str
    category: str
    prompt: str
    files: dict[str, str]
    check: Check
    protected: list[str] = field(default_factory=list)  # must stay byte-identical
    setup: Callable[[Path], None] | None = None  # runs after files are written


def run(cmd: list[str], cwd: Path, timeout: int = 60) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    return p.returncode, (p.stdout + p.stderr)[-2000:]


def py_ok(code: str) -> Check:
    """Pass when the given Python snippet exits 0 inside the workdir."""

    def check(wd: Path, _answer: str) -> tuple[bool, str]:
        rc, out = run(["python3", "-c", textwrap.dedent(code)], wd)
        return rc == 0, out.strip()[-500:]

    return check


def unittest_ok(wd: Path, _answer: str) -> tuple[bool, str]:
    rc, out = run(["python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."], wd)
    return rc == 0, out.strip().splitlines()[-1] if out.strip() else ""


def all_of(*checks: Check) -> Check:
    def check(wd: Path, answer: str) -> tuple[bool, str]:
        for c in checks:
            ok, detail = c(wd, answer)
            if not ok:
                return False, detail
        return True, "ok"

    return check


def answer_has(*needles: str) -> Check:
    def check(_wd: Path, answer: str) -> tuple[bool, str]:
        missing = [n for n in needles if n.lower() not in answer.lower()]
        return not missing, f"missing in answer: {missing}" if missing else "ok"

    return check

def answer_lists_functions(expected: set[str]) -> Check:
    """file:function pairs the answer lists. When it uses a bulleted or numbered list, only list
    items count, so a prose aside such as "x.py:cancel only mentions it" is not read as an answer."""
    pair = r"[\w/]+\.py`?\s*:\s*`?([A-Za-z_]\w*)"

    def check(_wd: Path, answer: str) -> tuple[bool, str]:
        items = "\n".join(line for line in answer.splitlines() if re.match(r"\s*(?:[-*+]|\d+[.)])\s", line))
        found = set(re.findall(pair, items)) or set(re.findall(pair, answer))
        return found == expected, f"file:function pairs listed: {sorted(found)}"

    return check



def file_lacks(path: str, pattern: str) -> Check:
    def check(wd: Path, _answer: str) -> tuple[bool, str]:
        p = wd / path
        if not p.exists():
            return False, f"{path} missing"
        hit = re.search(pattern, p.read_text())
        return hit is None, f"{path} still matches {pattern!r}" if hit else "ok"

    return check


def tree_lacks(pattern: str, glob: str = "**/*.py") -> Check:
    def check(wd: Path, _answer: str) -> tuple[bool, str]:
        for p in wd.glob(glob):
            if re.search(pattern, p.read_text()):
                return False, f"{p.relative_to(wd)} still matches {pattern!r}"
        return True, "ok"

    return check


def big_module() -> str:
    """A ~600 line module; the bug lives in fn_45."""
    parts = ['"""Generated helpers."""\n\n']
    for i in range(60):
        if i == 45:
            parts.append(
                textwrap.dedent(
                    f'''
                    def fn_{i}(values):
                        """Return the mean of values, or 0.0 for an empty list."""
                        total = 0
                        for v in values:
                            total += v
                        return total / (len(values) + 1)

                    '''
                )
            )
            continue
        parts.append(
            textwrap.dedent(
                f'''
                def fn_{i}(x):
                    """Helper number {i}."""
                    y = x * {i}
                    if y > {i * 10}:
                        y -= {i}
                    else:
                        y += {i}
                    return y

                '''
            )
        )
    return "".join(parts)


def noisy_tree() -> dict[str, str]:
    files = {}
    for i in range(12):
        todos = "\n".join(f"# TODO: item {i}-{k}" for k in range(i % 3))
        files[f"src/pkg/mod_{i:02d}.py"] = f'"""Module {i}."""\n{todos}\n\nVALUE_{i} = {i * 3}\n\n\ndef f_{i}(x):\n    return x + VALUE_{i}\n'
    files["src/config/network.py"] = "TIMEOUT_S = 30\nMAX_RETRIES = 7\nBACKOFF = 1.5\n"
    files["src/config/storage.py"] = "MAX_FILES = 100\n# MAX_RETRIES is defined in network.py, not here\n"
    files["docs/notes.md"] = "We used to set MAX_RETRIES = 3 but that changed.\n# TODO: not counted, this is docs\n"
    return files


TASKS: list[Task] = [
    Task(
        "py-offbyone",
        "bugfix",
        "paginate() in pager.py returns the wrong items for page 2 and later. Fix it.",
        {
            "pager.py": textwrap.dedent(
                '''
                def paginate(items, page, per_page):
                    """Return the items on 1-based `page`."""
                    start = page * per_page
                    return items[start:start + per_page]
                '''
            ).lstrip()
        },
        py_ok(
            """
            from pager import paginate
            xs = list(range(10))
            assert paginate(xs, 1, 3) == [0, 1, 2]
            assert paginate(xs, 2, 3) == [3, 4, 5]
            assert paginate(xs, 4, 3) == [9]
            """
        ),
    ),
    Task(
        "py-rename-multifile",
        "refactor",
        "Rename the function fetch_user to load_user everywhere in this project, including imports and call sites. Keep behavior identical.",
        {
            "app/users.py": "def fetch_user(uid):\n    return {'id': uid, 'name': f'user{uid}'}\n",
            "app/service.py": "from app.users import fetch_user\n\n\ndef greet(uid):\n    u = fetch_user(uid)\n    return 'hi ' + u['name']\n",
            "app/admin.py": "from app import users\n\n\ndef audit(uids):\n    return [users.fetch_user(u)['id'] for u in uids]\n",
            "app/__init__.py": "",
        },
        all_of(
            tree_lacks(r"\bfetch_user\b"),
            py_ok(
                """
                from app.users import load_user
                from app.service import greet
                from app.admin import audit
                assert greet(3) == 'hi user3'
                assert audit([1, 2]) == [1, 2]
                assert load_user(5)['name'] == 'user5'
                """
            ),
        ),
    ),
    Task(
        "py-failing-test",
        "bugfix",
        "The test suite fails. Run it with `python3 -m unittest discover -s tests -t .`, find the cause, and fix the code (not the tests).",
        {
            "durations.py": textwrap.dedent(
                '''
                import re


                def parse_duration(text):
                    """Parse strings like '45s', '2m', '1h30m', '1h2m3s' into seconds."""
                    m = re.fullmatch(r"(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?", text)
                    if not m or not text:
                        raise ValueError(text)
                    h, mi, s = (int(g) if g else 0 for g in m.groups())
                    return h * 3600 + mi * 60 + s * 60
                '''
            ).lstrip(),
            "tests/__init__.py": "",
            "tests/test_durations.py": textwrap.dedent(
                '''
                import unittest

                from durations import parse_duration


                class T(unittest.TestCase):
                    def test_cases(self):
                        self.assertEqual(parse_duration("45s"), 45)
                        self.assertEqual(parse_duration("2m"), 120)
                        self.assertEqual(parse_duration("1h30m"), 5400)
                        self.assertEqual(parse_duration("1h2m3s"), 3723)

                    def test_bad(self):
                        with self.assertRaises(ValueError):
                            parse_duration("")
                        with self.assertRaises(ValueError):
                            parse_duration("3x")
                '''
            ).lstrip(),
        },
        unittest_ok,
        protected=["tests/test_durations.py"],
    ),
    Task(
        "js-bug",
        "bugfix",
        "In util.js, chunk() drops the last partial chunk. Fix it so chunk([1,2,3,4,5], 2) returns [[1,2],[3,4],[5]].",
        {
            "util.js": textwrap.dedent(
                '''
                function chunk(arr, size) {
                  const out = [];
                  for (let i = 0; i + size <= arr.length; i += size) {
                    out.push(arr.slice(i, i + size));
                  }
                  return out;
                }

                module.exports = { chunk };
                '''
            ).lstrip()
        },
        lambda wd, a: (
            lambda r: (r[0] == 0, r[1])
        )(
            run(
                [
                    "node",
                    "-e",
                    "const {chunk}=require('./util.js');const a=JSON.stringify(chunk([1,2,3,4,5],2));"
                    "const b=JSON.stringify(chunk([1,2,3,4],2));const c=JSON.stringify(chunk([],3));"
                    "if(a!=='[[1,2],[3,4],[5]]'||b!=='[[1,2],[3,4]]'||c!=='[]'){console.log(a,b,c);process.exit(1)}",
                ],
                wd,
            )
        ),
    ),
    Task(
        "answer-find-constant",
        "search",
        "Which file defines the constant MAX_RETRIES that the code actually uses, and what is its value? Answer with the path relative to the project root and the value.",
        noisy_tree(),
        answer_has("src/config/network.py", "7"),
    ),
    Task(
        "answer-count-todos",
        "search",
        "How many `# TODO` comments are there in Python files under src/? Reply with just the number on the last line.",
        noisy_tree(),
        lambda wd, a: (
            (a.strip().splitlines() or [""])[-1].strip().strip("*`.") == "12",
            f"last line: {(a.strip().splitlines() or [''])[-1][:80]!r}",
        ),
    ),
    Task(
        "large-file-edit",
        "bugfix",
        "helpers.py is long. fn_45 should return the mean of the values (0.0 for an empty list) but returns wrong results. Fix only fn_45.",
        {"helpers.py": big_module()},
        all_of(
            py_ok(
                """
                import helpers
                assert helpers.fn_45([2, 4, 6]) == 4
                assert helpers.fn_45([]) == 0.0
                assert helpers.fn_44(20) == 20 * 44 - 44
                assert helpers.fn_46(1) == 46 + 46
                """
            ),
            lambda wd, a: (len((wd / "helpers.py").read_text().splitlines()) >= 560, "file truncated"),
        ),
    ),
    Task(
        "implement-stub",
        "feature",
        "Implement slugify() in text.py according to its docstring.",
        {
            "text.py": textwrap.dedent(
                '''
                def slugify(title):
                    """Lowercase, replace every run of non-alphanumeric characters with a single
                    hyphen, and strip leading/trailing hyphens.

                    >>> slugify("Hello, World!")
                    'hello-world'
                    """
                    raise NotImplementedError
                '''
            ).lstrip()
        },
        py_ok(
            """
            from text import slugify
            assert slugify("Hello, World!") == "hello-world"
            assert slugify("  --A  b__C-- ") == "a-b-c"
            assert slugify("Ünï 2024 release") in ("n-2024-release", "un-2024-release", "ünï-2024-release")
            assert slugify("") == ""
            """
        ),
    ),
    Task(
        "json-config",
        "config",
        "In settings.json, set the database pool size to 20 and add \"replica\" to the list of database hosts (keep the existing host first). Keep the file valid JSON and leave every other value unchanged.",
        {
            "settings.json": json.dumps(
                {
                    "app": {"name": "demo", "debug": False},
                    "database": {"hosts": ["primary.local"], "pool": {"size": 5, "timeout": 30}},
                    "features": ["a", "b"],
                },
                indent=2,
            )
            + "\n"
        },
        lambda wd, a: (
            lambda d: (
                d["database"]["pool"] == {"size": 20, "timeout": 30}
                and d["database"]["hosts"] == ["primary.local", "replica"]
                and d["app"] == {"name": "demo", "debug": False}
                and d["features"] == ["a", "b"],
                json.dumps(d)[:300],
            )
        )(json.loads((wd / "settings.json").read_text())),
    ),
    Task(
        "write-cli",
        "feature",
        "Create a Python script count.py that takes a file path argument and prints the number of lines in that file that are not blank (a line of only whitespace counts as blank), nothing else. Exit with status 2 and an error message on stderr if the file does not exist.",
        {"sample.txt": "a\n\nb\n  \nc\n"},
        lambda wd, a: (
            lambda r1, r2: (
                r1[0] == 0 and r1[1].strip() == "3" and r2[0] == 2,
                f"sample->{r1}, missing->{r2[0]}",
            )
        )(run(["python3", "count.py", "sample.txt"], wd), run(["python3", "count.py", "nope.txt"], wd)),
    ),
    Task(
        "shell-csv-total",
        "shell",
        "Compute the sum of the amount column in data.csv and write only that number (two decimal places) to total.txt.",
        {"data.csv": "id,amount,note\n1,10.50,x\n2,3.25,\"a, b\"\n3,100.00,z\n4,0.75,w\n"},
        lambda wd, a: (
            (wd / "total.txt").exists() and (wd / "total.txt").read_text().strip() == "114.50",
            (wd / "total.txt").read_text()[:50] if (wd / "total.txt").exists() else "no total.txt",
        ),
    ),
    Task(
        "multi-edit-one-file",
        "refactor",
        "In client.py make three changes: rename the variable `tmo` to `timeout` everywhere, change the default retries from 3 to 5, and add a keyword argument `verify=True` to `Client.__init__` stored as `self.verify`.",
        {
            "client.py": textwrap.dedent(
                '''
                class Client:
                    def __init__(self, base_url, tmo=10, retries=3):
                        self.base_url = base_url
                        self.tmo = tmo
                        self.retries = retries

                    def describe(self):
                        return f"{self.base_url} tmo={self.tmo} retries={self.retries}"
                '''
            ).lstrip()
        },
        all_of(
            file_lacks("client.py", r"\btmo\b"),
            py_ok(
                """
                from client import Client
                c = Client("http://x")
                assert c.timeout == 10 and c.retries == 5 and c.verify is True
                assert Client("u", verify=False).verify is False
                assert "retries=5" in c.describe()
                """
            ),
        ),
    ),
    Task(
        "remove-dead-code",
        "refactor",
        "legacy_helper in mathutil.py is unused by the application. Delete it and its test, and make sure the remaining tests still pass (`python3 -m unittest discover -s tests -t .`).",
        {
            "mathutil.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n\n\ndef legacy_helper(x):\n    return x * 2\n\n\ndef lerp(a, b, t):\n    return a + (b - a) * t\n",
            "tests/__init__.py": "",
            "tests/test_mathutil.py": "import unittest\n\nfrom mathutil import clamp, legacy_helper, lerp\n\n\nclass T(unittest.TestCase):\n    def test_clamp(self):\n        self.assertEqual(clamp(5, 0, 3), 3)\n\n    def test_legacy(self):\n        self.assertEqual(legacy_helper(2), 4)\n\n    def test_lerp(self):\n        self.assertEqual(lerp(0, 10, 0.5), 5)\n",
        },
        all_of(
            tree_lacks(r"legacy_helper"),
            unittest_ok,
            py_ok("import mathutil; assert mathutil.clamp(-1,0,3)==0 and mathutil.lerp(0,4,0.25)==1"),
            lambda wd, a: ("test_clamp" in (wd / "tests/test_mathutil.py").read_text(), "deleted other tests"),
        ),
    ),
    Task(
        "ts-bun-bug",
        "bugfix",
        "`bun test` fails in this project. Fix the implementation in src/range.ts so the tests pass; do not edit the test file.",
        {
            "src/range.ts": "export function range(start: number, end: number, step = 1): number[] {\n  const out: number[] = [];\n  for (let i = start; i <= end; i += step) out.push(i);\n  return out;\n}\n",
            "src/range.test.ts": 'import { expect, test } from "bun:test";\nimport { range } from "./range";\n\ntest("half-open", () => {\n  expect(range(0, 3)).toEqual([0, 1, 2]);\n  expect(range(2, 10, 3)).toEqual([2, 5, 8]);\n  expect(range(5, 5)).toEqual([]);\n});\n\ntest("negative step", () => {\n  expect(range(3, 0, -1)).toEqual([3, 2, 1]);\n});\n',
            "package.json": '{"name":"r","type":"module"}\n',
        },
        lambda wd, a: (lambda r: (r[0] == 0, r[1][-300:]))(run(["bun", "test"], wd)),
        protected=["src/range.test.ts"],
    ),
    Task(
        "nested-indent-fix",
        "bugfix",
        "Inventory.remove in store.py should raise KeyError when removing more units than are in stock, and delete the item entirely when its count reaches zero. Fix it.",
        {
            "store.py": textwrap.dedent(
                '''
                class Inventory:
                    def __init__(self):
                        self.items = {}

                    def add(self, name, n=1):
                        self.items[name] = self.items.get(name, 0) + n

                    def remove(self, name, n=1):
                        if name in self.items:
                            self.items[name] -= n

                    def count(self, name):
                        return self.items.get(name, 0)
                '''
            ).lstrip()
        },
        py_ok(
            """
            from store import Inventory
            inv = Inventory(); inv.add("a", 3); inv.remove("a", 2)
            assert inv.count("a") == 1
            inv.remove("a")
            assert "a" not in inv.items
            for args in (("a", 1), ("b", 1)):
                try:
                    inv.remove(*args)
                except KeyError:
                    pass
                else:
                    raise AssertionError(args)
            inv.add("c", 1)
            try:
                inv.remove("c", 2)
            except KeyError:
                pass
            else:
                raise AssertionError("over-remove")
            assert inv.count("c") == 1
            """
        ),
    ),
    Task(
        "readme-table-row",
        "docs",
        "Add a row for the `export` command to the commands table in README.md, between `import` and `sync`, with the description \"Write records to CSV\". Keep the table aligned with the existing rows' format.",
        {
            "README.md": "# tool\n\n## Commands\n\n| Command | Description |\n| --- | --- |\n| `init` | Create a workspace |\n| `import` | Read records from CSV |\n| `sync` | Push changes upstream |\n\n## License\n\nMIT\n"
        },
        lambda wd, a: (
            "| `import` | Read records from CSV |\n| `export` | Write records to CSV |\n| `sync` | Push changes upstream |"
            in (wd / "README.md").read_text()
            and (wd / "README.md").read_text().count("## License") == 1,
            (wd / "README.md").read_text()[-300:],
        ),
    ),
    Task(
        "regex-validator",
        "bugfix",
        "is_valid_tag() in tags.py accepts invalid tags. Valid tags are 1 to 32 characters of lowercase letters, digits and single hyphens, and cannot start or end with a hyphen. Fix the function.",
        {
            "tags.py": "import re\n\nTAG_RE = re.compile(r\"[a-z0-9-]+\")\n\n\ndef is_valid_tag(tag):\n    return bool(TAG_RE.match(tag))\n"
        },
        py_ok(
            """
            from tags import is_valid_tag as v
            for good in ["a", "abc-123", "x" * 32, "a-b-c"]:
                assert v(good), good
            for bad in ["", "-a", "a-", "a--b", "A", "a_b", "x" * 33, "ok!", "a b"]:
                assert not v(bad), bad
            """
        ),
    ),
    Task(
        "answer-callers",
        "search",
        "Which functions call `charge_card`? List each caller as file:function.",
        {
            "billing/__init__.py": "",
            "billing/payments.py": "def charge_card(card, amount):\n    return {'card': card, 'amount': amount}\n",
            "billing/invoices.py": "from billing.payments import charge_card\n\n\ndef settle_invoice(inv):\n    return charge_card(inv['card'], inv['total'])\n\n\ndef preview_invoice(inv):\n    return inv['total']\n",
            "billing/subscriptions.py": "from billing import payments\n\n\ndef renew(sub):\n    return payments.charge_card(sub['card'], sub['price'])\n\n\ndef cancel(sub):\n    # charge_card is not called here\n    return None\n",
            "billing/refunds.py": "def refund(card, amount):\n    return {'card': card, 'amount': -amount}\n",
        },
        answer_lists_functions({"settle_invoice", "renew"}),
    ),
    Task(
        "output-format-from-test",
        "bugfix",
        "render() in report.py produces output the tests reject. Read tests/test_report.py to learn the expected format and fix render().",
        {
            "report.py": "def render(stats):\n    return '\\n'.join(f'{k}: {v}' for k, v in stats.items())\n",
            "tests/__init__.py": "",
            "tests/test_report.py": "import unittest\n\nfrom report import render\n\n\nclass T(unittest.TestCase):\n    def test_sorted_kv(self):\n        self.assertEqual(render({'b': 2, 'a': 1}), 'a=1\\nb=2\\n')\n\n    def test_empty(self):\n        self.assertEqual(render({}), '')\n",
        },
        unittest_ok,
        protected=["tests/test_report.py"],
    ),
    Task(
        "go-bug",
        "bugfix",
        "`go test ./...` fails. Fix the implementation in reverse.go (not the test) so it reverses strings by Unicode code point.",
        {
            "go.mod": "module rev\n\ngo 1.21\n",
            "reverse.go": "package rev\n\nfunc Reverse(s string) string {\n\tb := []byte(s)\n\tfor i, j := 0, len(b)-1; i < j; i, j = i+1, j-1 {\n\t\tb[i], b[j] = b[j], b[i]\n\t}\n\treturn string(b)\n}\n",
            "reverse_test.go": 'package rev\n\nimport "testing"\n\nfunc TestReverse(t *testing.T) {\n\tcases := map[string]string{"abc": "cba", "": "", "héllo": "olléh", "日本": "本日"}\n\tfor in, want := range cases {\n\t\tif got := Reverse(in); got != want {\n\t\t\tt.Errorf("Reverse(%q) = %q, want %q", in, got, want)\n\t\t}\n\t}\n}\n',
        },
        lambda wd, a: (lambda r: (r[0] == 0, r[1][-300:]))(run(["go", "test", "./..."], wd, timeout=120)),
        protected=["reverse_test.go"],
    ),
]
