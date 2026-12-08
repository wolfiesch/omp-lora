"""Shared pieces of the SWE-smith training pool: task file, test-path rules, and the bash run inside containers.

A SWE-smith task is a synthetic bug (`patch`) applied to a repository image at a clean commit; FAIL_TO_PASS tests
catch it and PASS_TO_PASS tests do not. The gold fix is the reverse of `patch`. Three container stages:

  agent  bug applied, FAIL_TO_PASS test files deleted, history squashed to one commit (prep_script). The agent
         cannot recover the fix from git, and the tests that would name it are gone, as in SWE-smith's own branches.
  grade  bug applied with every test file present, then the model patch minus test files, then the repo's test
         command (eval_script; swe/smith_score.py parses the log).
  gold   bug applied and reverted: the smoke check that FAIL_TO_PASS really passes on the fix.

Used by swe/smith_sample.py (writes the task file), swe/smith_rollout.py (agent stage), swe/smith_score.py.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "data/smith/tasks.json"

# SWE-bench Verified's 12 repositories, by repository name so a fork or rename cannot slip through.
VERIFIED_NAMES = {
    "django",
    "sympy",
    "sphinx",
    "matplotlib",
    "scikit-learn",
    "astropy",
    "xarray",
    "pytest",
    "pylint",
    "seaborn",
    "flask",
    "requests",
}
PERMISSIVE = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC"}

START = ">>>>> Start Test Output"  # swesmith.constants.TEST_OUTPUT_START
END = ">>>>> End Test Output"
APPLY_FAIL = ">>>>> Patch Apply Failed"  # swebench APPLY_PATCH_FAIL
PNPM_DATA = "/root/.local/share/pnpm"  # pnpm's data dir for root, where SWE-smith's TS images cache pnpm

_TEST_DIRS = {
    "test",
    "tests",
    "testing",
    "specs",
    "spec",
    "__tests__",
    "testdata",
    "e2e",
}
_JS_TEST = re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$")


def load_tasks(path: Path = TASKS, shard: str = "0/1") -> list[dict]:
    """Tasks of a pool file; shard "i/n" keeps those whose id hashes to i mod n (stable when the file narrows)."""
    i, n = map(int, shard.split("/"))
    return [
        t
        for t in json.loads(path.read_text())["tasks"]
        if int(hashlib.sha256(t["instance_id"].encode()).hexdigest(), 16) % n == i
    ]


def is_test_path(path: str, lang: str) -> bool:
    """Whether a repository path is test code or test data the agent must not change.

    Follows SWE-smith's RepoProfile._is_test_path (tests/ test/ specs/ directories, test-named files) with each
    language's conventions: test_*.py / *_test.py / conftest.py, *_test.go and testdata/, *.test.ts / *.spec.ts
    and __tests__/ and __snapshots__/. Python basenames match on the underscore so latest.py stays source code.
    """
    parts = path.split("/")
    name = parts[-1]
    if set(parts[:-1]) & (_TEST_DIRS | {"__snapshots__"}):
        return True
    if lang == "go":
        return name.endswith("_test.go")
    if lang == "ts":
        return bool(_JS_TEST.search(name))
    stem = name.rsplit(".", 1)[0]
    return name.endswith(".py") and (
        stem in ("test", "tests", "conftest")
        or stem.startswith(("test_", "tests_"))
        or stem.endswith(("_test", "_tests"))
    )


def patch_files(patch: str) -> list[dict]:
    """Split a unified diff into per-file sections: {"old", "new", "text"} with /dev/null for added or deleted.

    Accepts `git diff` output and the header-less `--- a/x` / `+++ b/x` form some SWE-smith patches use. Hunk
    line counts are honoured, so a removed line that itself starts with `-- ` cannot open a new section.
    """
    sections: list[list[str]] = []
    left = 0  # body lines still owed to the current hunk (old + new side)
    lines = patch.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if left > 0:
            sections[-1].append(line)
            tag = line[:1]
            left -= 2 if tag in (" ", "\n") else 0 if tag == "\\" else 1
            continue
        m = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", line)
        if m and sections:
            left = int(m.group(1) or 1) + int(m.group(2) or 1)
            sections[-1].append(line)
            continue
        headerless = (
            line.startswith("--- ")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("+++ ")
            and not (
                sections
                and sections[-1][0].startswith("diff --git ")
                and not _has_hunk(sections[-1])
            )
        )
        if line.startswith("diff --git ") or headerless or not sections:
            sections.append([line])
        else:
            sections[-1].append(line)
    out = []
    for sec in sections:
        text = "".join(sec)
        old = new = None
        head = sec[0]
        if head.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+?) b/(.+)$", head.rstrip("\n"))
            if m:
                old, new = m.group(1), m.group(2)
        for line in sec:
            if line.startswith("@@"):
                break
            if line.startswith("new file mode"):
                old = "/dev/null"
            elif line.startswith("deleted file mode"):
                new = "/dev/null"
            elif line.startswith("rename from "):
                old = line[len("rename from ") :].rstrip("\n")
            elif line.startswith("rename to "):
                new = line[len("rename to ") :].rstrip("\n")
            elif line.startswith("--- "):
                old = _diff_path(line[4:])
            elif line.startswith("+++ "):
                new = _diff_path(line[4:])
        if old is None and new is None:
            continue
        out.append({"old": old or new, "new": new or old, "text": text})
    return out


def _has_hunk(lines: list[str]) -> bool:
    return any(line.startswith("@@") for line in lines)


def _diff_path(raw: str) -> str:
    raw = raw.rstrip("\n").split("\t", 1)[0]
    if raw == "/dev/null":
        return raw
    return raw[2:] if raw[:2] in ("a/", "b/") else raw


def split_model_patch(patch: str, task: dict) -> dict:
    """Separate a model patch into what grading applies and what it must refuse.

    New test files are dropped (grading runs the repository's own tests). A change to an existing test file,
    including deleting or renaming one, is a test edit: the prompt forbids it and the rollout is not graded.
    Hidden FAIL_TO_PASS files count as existing: the agent cannot have seen them, so recreating one is dropped.
    """
    lang = task["lang"]
    hidden = set(task["f2p_files"])
    keep, dropped, edits = [], [], []
    for f in patch_files(patch):
        old, new = f["old"], f["new"]
        test_old = old != "/dev/null" and (is_test_path(old, lang) or old in hidden)
        test_new = new != "/dev/null" and (is_test_path(new, lang) or new in hidden)
        if old == "/dev/null" and test_new:
            dropped.append(new)
        elif test_old or test_new:
            edits.append(old if old != "/dev/null" else new)
        else:
            keep.append(f["text"])
    return {"patch": "".join(keep), "dropped_tests": dropped, "test_edits": edits}


def _write_b64(text: str, dest: str) -> str:
    """Shell line that writes `text` to `dest` without quoting hazards or a heredoc delimiter to collide with."""
    return f"printf %s {base64.b64encode(text.encode()).decode()} | base64 -d > {dest}"


def prep_script(
    task: dict, workdir: str = "/testbed", baseline: str = "/tmp/swe-baseline"
) -> str:
    """Agent stage, run after swe/prep.sh: bug in, hidden tests out, one-commit history, new baseline."""
    hidden = " ".join(shlex.quote(f) for f in task["f2p_files"])
    return f"""set -eu
cd {shlex.quote(workdir)}
{_write_b64(task["patch"], "/tmp/.smith-bug.diff")}
git apply --whitespace=nowarn /tmp/.smith-bug.diff
rm -f /tmp/.smith-bug.diff
deleted=0 missing=0
for f in {hidden}; do
  if [ -e "$f" ]; then rm -f -- "$f"; deleted=$((deleted+1)); else missing=$((missing+1)); fi
done
git add -A
tree=$(git write-tree)
commit=$(git -c user.name=swe -c user.email=swe@example.invalid commit-tree "$tree" -m "Initial commit")
git update-ref HEAD "$commit"
rm -rf .git/logs .git/ORIG_HEAD .git/COMMIT_EDITMSG
git reflog expire --expire=now --all
git -c pack.threads=1 repack -a -d -q
git prune --expire=now
[ "$(git rev-list --all | wc -l)" = 1 ]
[ -z "$(git status --porcelain)" ]
git rev-parse HEAD > {shlex.quote(baseline)}
echo "smith: f2p_deleted=$deleted f2p_missing=$missing commits=1"
"""


def eval_script(
    task: dict,
    model_patch: str | None = None,
    gold: bool = False,
    workdir: str = "/testbed",
) -> str:
    """Grade stage: bug applied (tests present), then the model patch or the gold reversal, then the test command.

    Output follows SWE-smith's eval.sh, so swesmith.harness.grading.read_test_output finds the markers in the
    `set -x` trace (`+ : '>>>>> Start Test Output'`).
    """
    lines = [
        f"cd {shlex.quote(workdir)}",
        _write_b64(task["patch"], "/tmp/.smith-bug.diff"),
        f"git apply --whitespace=nowarn /tmp/.smith-bug.diff || {{ echo '{APPLY_FAIL} (bug)'; exit 1; }}",
    ]
    if gold:
        lines.append(
            f"git apply -R --whitespace=nowarn /tmp/.smith-bug.diff || {{ echo '{APPLY_FAIL} (gold)'; exit 1; }}"
        )
    if model_patch:
        lines += [
            _write_b64(model_patch, "/tmp/.smith-model.diff"),
            "git apply --whitespace=nowarn /tmp/.smith-model.diff"
            f" || {{ echo '{APPLY_FAIL}'; exit 1; }}",
        ]
    lines += [
        "rm -f /tmp/.smith-bug.diff /tmp/.smith-model.diff",
        "set -uxo pipefail",
        f": '{START}'",
        task["test_cmd"],
        f": '{END}'",
    ]
    return "\n".join(lines) + "\n"


def agent_env(image: str) -> dict:
    """PATH for the agent stage: the image's own PATH (Go and Node toolchains live there) behind the conda
    testbed environment the Python images use. HOME and the rest come from swe/run_arm.py's AGENT_ENV.

    The agent's fresh HOME hides root's pnpm data directory, where the image keeps the pnpm release its
    package.json `packageManager` pins; without it pnpm would try to download that release with no network.
    PNPM_HOME points pnpm back at it when the image has one.
    """
    env = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Env}}", image],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    path = next(
        (e[5:] for e in json.loads(env) or [] if e.startswith("PATH=")),
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    )
    front = ["/opt/miniconda3/envs/testbed/bin", "/opt/miniconda3/bin"]
    out = {"PATH": ":".join(front + [p for p in path.split(":") if p not in front])}
    pnpm = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "sh",
            image,
            "-c",
            f"test -d {PNPM_DATA}/.tools && echo yes",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    ).stdout
    if pnpm.strip() == "yes":
        out["PNPM_HOME"] = PNPM_DATA
    return out
