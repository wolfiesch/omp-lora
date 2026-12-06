"""Exercise the policy used for OMP tools and the scorer, without a model server."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from rft.isolation import launcher


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS sandbox-exec policy")
def test_workspace_reads_do_not_extend_to_host(tmp_path):
    work = tmp_path.resolve() / "work"
    work.mkdir()
    (work / "allowed").write_text("fixture")
    private = work.parent / "private"
    private.write_text("not part of the workspace")
    (work / "link").symlink_to(private)
    python = Path(sys.executable)
    program = """
import os, subprocess, sys
from pathlib import Path
assert Path('allowed').read_text() == 'fixture'
for path in (sys.argv[1], 'link'):
    try:
        Path(path).read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError(f'outside read succeeded: {path}')
child = subprocess.Popen(['/bin/sleep', '10'])
try:
    child.terminate()
    assert child.wait() == -15
finally:
    if child.poll() is None:
        child.kill()
        child.wait()
try:
    os.kill(int(sys.argv[2]), 0)
except PermissionError:
    pass
else:
    raise AssertionError('host process signal was allowed')
"""
    subprocess.run(
        [
            *launcher(work, Path("/bin/sh"), python),
            python,
            "-c",
            program,
            private,
            str(os.getpid()),
        ],
        cwd=work,
        env={"PATH": os.defpath, "HOME": str(work)},
        timeout=5,
        check=True,
    )
