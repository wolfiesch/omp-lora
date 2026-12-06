"""Subprocess entry point for the pinned pytest suites; writes a structured verdict."""

import json
import sys
from pathlib import Path

import pytest


class Report:
    def __init__(self):
        self.items = []
        self.outcomes = {}
        self.failed = {}
        self.collection_errors = 0

    def pytest_collection_finish(self, session):
        self.items = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        self.collection_errors += report.failed

    def pytest_runtest_logreport(self, report):
        node = report.nodeid
        if report.skipped or report.when == "call":
            self.outcomes.setdefault(node, report.outcome)
        if not report.failed:
            return
        self.outcomes[node] = "failed"
        # Do not publish application stack frames or their file/line locations.
        test_path = Path(node.split("::", 1)[0]).resolve()
        trace = getattr(report.longrepr, "reprtraceback", None)
        lines = []
        for entry in getattr(trace, "reprentries", []):
            frame = getattr(entry, "reprfileloc", None)
            if frame and Path(frame.path).resolve() == test_path:
                lines.extend(
                    line[4:] for line in entry.lines if line.startswith("E   ")
                )
        self.failed[node] = lines[:3]


if __name__ == "__main__":
    path, *args = sys.argv[1:]
    report = Report()
    code = pytest.main(args, plugins=[report])
    Path(path).write_text(json.dumps(vars(report)))
    sys.exit(int(code))
