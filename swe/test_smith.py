"""Tests for the SWE-smith pool's container scripts and patch rules (swe/smith.py), run against local git repos."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from swe.smith import (
    APPLY_FAIL,
    END,
    START,
    eval_script,
    is_test_path,
    patch_files,
    prep_script,
    split_model_patch,
)
from swe.smith_score import ANSI, JEST_SUITE, norm

ORIGINAL = "def bump(x):\n    return x + 1\n"
BUGGY = "def bump(x):\n    return x - 1\n"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def bash(script: str) -> subprocess.CompletedProcess:
    """Like smith_score.Box.run: one stream, so the `set -x` trace and test output interleave as in a log."""
    return subprocess.run(
        ["bash", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )


def make_repo(root: Path) -> tuple[Path, str]:
    """A two-commit repo plus the SWE-smith-style bug patch against it."""
    repo = root / "orig"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    git(repo, "init", "-q")
    (repo / "src/a.py").write_text("def bump(x):\n    return x\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "first")
    (repo / "src/a.py").write_text(ORIGINAL)
    (repo / "tests/test_a.py").write_text(
        "from src.a import bump\n\ndef test_bump():\n    assert bump(1) == 2\n"
    )
    (repo / "tests/test_b.py").write_text("def test_other():\n    assert True\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "second")
    (repo / "src/a.py").write_text(BUGGY)
    bug = git(repo, "diff")
    git(repo, "checkout", "-q", "--", ".")
    return repo, bug


def task_for(bug: str, test_cmd: str = "cat src/a.py") -> dict:
    return {
        "instance_id": "org__demo.1a2b3c4d.combine_file__abc",
        "lang": "py",
        "patch": bug,
        "f2p_files": ["tests/test_a.py"],
        "test_cmd": test_cmd,
    }


def test_agent_stage_hides_fix_history_and_failing_tests(tmp_path: Path):
    repo, bug = make_repo(tmp_path)
    agent = tmp_path / "agent"
    shutil.copytree(repo, agent)
    baseline = tmp_path / "baseline"
    done = bash(prep_script(task_for(bug), workdir=str(agent), baseline=str(baseline)))
    assert done.returncode == 0, done.stdout
    assert "f2p_deleted=1 f2p_missing=0" in done.stdout
    assert (agent / "src/a.py").read_text() == BUGGY
    assert not (agent / "tests/test_a.py").exists()
    assert (agent / "tests/test_b.py").exists()
    assert git(agent, "rev-list", "--all").split() == [baseline.read_text().strip()]
    assert git(agent, "status", "--porcelain") == ""
    # No object left in the repository holds the fixed line: the agent cannot `git show` its way to the answer.
    objects = git(
        agent, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)"
    ).split()
    blobs = "".join(git(agent, "cat-file", "-p", o) for o in objects)
    assert "return x + 1" not in blobs
    assert "assert bump(1) == 2" not in blobs


def test_grade_stage_applies_source_fix_and_skips_test_files(tmp_path: Path):
    repo, bug = make_repo(tmp_path)
    task = task_for(bug)
    agent = tmp_path / "agent"
    shutil.copytree(repo, agent)
    baseline = tmp_path / "baseline"
    assert (
        bash(prep_script(task, workdir=str(agent), baseline=str(baseline))).returncode
        == 0
    )
    # The agent fixes the source, recreates the hidden test file its own way, and adds a new test.
    (agent / "src/a.py").write_text(ORIGINAL)
    (agent / "tests/test_a.py").write_text("def test_mine():\n    pass\n")
    (agent / "tests/test_new.py").write_text("def test_new():\n    pass\n")
    git(agent, "add", "-A")
    model = git(agent, "diff", "--cached", baseline.read_text().strip())
    split = split_model_patch(model, task)
    assert split["test_edits"] == []
    assert sorted(split["dropped_tests"]) == ["tests/test_a.py", "tests/test_new.py"]

    grade = tmp_path / "grade"
    shutil.copytree(repo, grade)
    out = bash(eval_script(task, split["patch"], workdir=str(grade)))
    log = out.stdout
    assert f"+ : '{START}'" in log and f"+ : '{END}'" in log
    body = log.split(f"+ : '{START}'")[1].split(f"+ : '{END}'")[0]
    assert "return x + 1" in body
    assert (grade / "tests/test_a.py").read_text().endswith("assert bump(1) == 2\n")

    gold = tmp_path / "gold"
    shutil.copytree(repo, gold)
    out = bash(eval_script(task, gold=True, workdir=str(gold)))
    assert "return x + 1" in out.stdout

    stale = tmp_path / "stale"
    shutil.copytree(repo, stale)
    out = bash(
        eval_script(task, split["patch"].replace("x - 1", "x * 7"), workdir=str(stale))
    )
    assert APPLY_FAIL in out.stdout and START not in out.stdout


def test_split_model_patch_flags_edits_to_existing_tests():
    task = {"lang": "py", "f2p_files": ["tests/test_hidden.py"]}
    patch = (
        "diff --git a/tests/test_b.py b/tests/test_b.py\n--- a/tests/test_b.py\n+++ b/tests/test_b.py\n"
        "@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/tests/conftest.py b/tests/conftest.py\ndeleted file mode 100644\n"
        "--- a/tests/conftest.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-z\n"
        "diff --git a/src/conftest_helper.py b/src/test_utils.py\nsimilarity index 100%\n"
        "rename from src/conftest_helper.py\nrename to src/test_utils.py\n"
        "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-a\n+b\n"
    )
    split = split_model_patch(patch, task)
    assert split["test_edits"] == [
        "tests/test_b.py",
        "tests/conftest.py",
        "src/conftest_helper.py",
    ]
    assert (
        split["patch"].startswith("diff --git a/src/a.py")
        and split["patch"].count("diff --git") == 1
    )


def test_patch_files_counts_hunks_so_sql_comment_removals_stay_inside():
    patch = (
        "--- a/q/one.sql\n+++ b/q/one.sql\n@@ -1,3 +1,2 @@\n select 1;\n--- a comment line\n"
        "--- another\n+++ b/not-a-header\n"
        "--- a/q/two.sql\n+++ b/q/two.sql\n@@ -1 +1 @@\n-a\n+b\n"
    )
    files = patch_files(patch)
    assert [(f["old"], f["new"]) for f in files] == [
        ("q/one.sql", "q/one.sql"),
        ("q/two.sql", "q/two.sql"),
    ]


def test_is_test_path_per_language():
    assert is_test_path("tests/unit/x.py", "py")
    assert is_test_path("pkg/conftest.py", "py")
    assert not is_test_path("pkg/contest.py", "py")
    assert is_test_path("mux_test.go", "go") and is_test_path("testdata/a.json", "go")
    assert not is_test_path("mux.go", "go")
    assert is_test_path("src/shapes/Image.spec.ts", "ts")
    assert is_test_path("src/__tests__/useWatch.tsx", "ts")
    assert not is_test_path("src/logic/getFieldValue.ts", "ts")


def test_test_names_drop_durations_and_colours_but_keep_ids():
    # vitest case lines and jest suite lines carry run-dependent timings; pytest/go ids must survive untouched
    assert (
        norm("tanstack query queries are invalidated  1140ms")
        == "tanstack query queries are invalidated"
    )
    assert (
        norm("Web src/__tests__/form.test.tsx (6.199 s)")
        == "Web src/__tests__/form.test.tsx"
    )
    assert norm("tests/test_x.py::test_a[5ms]") == "tests/test_x.py::test_a[5ms]"
    assert norm("TestTimeout/10s") == "TestTimeout/10s"
    assert (
        ANSI.sub(
            "", "\x1b[32m✓\x1b[39m a.spec.ts \x1b[2m(\x1b[22m1 test\x1b[2m)\x1b[22m"
        )
        == "✓ a.spec.ts (1 test)"
    )
    log = "PASS Web src/a.test.tsx (6.2 s)\n FAIL Web src/b.test.tsx\nPASSED x\nPASS\nok  pkg 0.1s\n"
    assert JEST_SUITE.findall(log) == [
        ("PASS", "Web src/a.test.tsx (6.2 s)"),
        ("FAIL", "Web src/b.test.tsx"),
    ]
