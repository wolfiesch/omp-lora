import ast
import sys
from pathlib import Path

from rft.pool import (
    accepted_mutant,
    coverage_key,
    issue,
    materialize,
    mutations,
    protected_files,
    score,
    suite,
)


def test_pinned_style_mutant(tmp_path):
    spec = {"name": "bounds", "source": "bounds", "tests": ["tests"]}
    source = "def includes(value):\n    return len('🍄') <= value\n".encode()
    pool = tmp_path / "pool"
    repo = pool / "repos" / spec["name"]
    (repo / "bounds").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pytest.ini").write_text("[pytest]\npythonpath = .\n")
    path = "bounds/__init__.py"
    (repo / path).write_bytes(source)
    (repo / "tests/test_bounds.py").write_text(
        "from bounds import includes\n\ndef test_edge():\n    assert includes(1)\n"
        "\ndef test_inside():\n    assert includes(2)\n"
    )
    python = Path(sys.executable)
    baseline = suite(repo, spec, python)
    assert baseline["exit"] == 0
    compare = next(m for m in mutations(source) if m.kind == "comparison")
    assert isinstance(
        ast.parse(compare.apply(source)).body[0].body[0].value.ops[0], ast.Lt
    )
    wd = tmp_path / "rollout"
    from dataclasses import asdict

    materialize(
        pool, {"repo": spec["name"], "mutation": asdict(compare), "path": path}, wd
    )
    result = suite(wd, spec, python)
    coverage = coverage_key(baseline)
    assert accepted_mutant(result, coverage)
    assert set(result["failed"]) == {"tests/test_bounds.py::test_edge"}
    manifest = {"coverage": coverage, "protected": protected_files(repo, spec)}
    assert not score(wd, spec, manifest, python)[0]
    (wd / path).write_bytes(source)
    assert score(wd, spec, manifest, python)[0]
    (wd / "tests/test_bounds.py").write_text("def test_edge():\n    assert True\n")
    assert score(wd, spec, manifest, python) == (
        False,
        "test files or configuration changed",
    )


def test_issue_keeps_assertions_but_not_host_paths():
    report = {
        "failed": {
            "tests/test_api.py::test_read[/home/example/tmp/input]": [
                "assert 'actual' == 'expected'",
                "raised at /Users/example/.local/share/python/lib/module.py:12",
                "log saved to /private/var/folders/a/b/run/error.txt",
            ]
        }
    }
    prompt = issue({"name": "example"}, report)
    assert "- `tests/test_api.py::test_read[<local-path>]`" in prompt
    assert "assert 'actual' == 'expected'" in prompt
    assert "raised at <local-path>" in prompt
    assert "log saved to <local-path>" in prompt
    assert all(root not in prompt for root in ("/home/", "/Users/", "/private/var/"))
