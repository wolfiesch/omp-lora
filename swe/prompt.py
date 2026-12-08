"""The one task prompt every arm gets: the issue text, where the repository is, and the no-test-edits rule.

No hints, no test names, no repository facts beyond the path. Do not edit without recording a new prompt digest
in the run manifests (run_arm.py writes the sha256 of PROMPT into each arm's run.json).
"""

PROMPT = """Resolve the following issue in the repository checked out at /testbed. Fix it by editing the repository's source code. Do not modify any tests.

<issue>
{problem_statement}
</issue>
"""


def render(problem_statement: str) -> str:
    return PROMPT.format(problem_statement=problem_statement.strip())
