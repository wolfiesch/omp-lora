"""Exercise the policy used for OMP tools and the scorer, without a model server."""

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


linux_sandbox = pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or os.geteuid() != 0
    or not shutil.which("socat"),
    reason="Linux namespace sandbox (root, socat)",
)


class _Model(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"model")

    def log_message(self, *args):
        pass


@pytest.fixture
def model_servers():
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), _Model) for _ in range(2)]
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
    for thread in threads:
        thread.start()
    yield [s.server_port for s in servers]
    for server in servers:
        server.shutdown()
        server.server_close()


@linux_sandbox
def test_linux_files_network_and_privileges(tmp_path, model_servers):
    model, other = model_servers
    work = tmp_path.resolve() / "work"
    work.mkdir()
    (work / "allowed").write_text("fixture")
    private = work.parent / "private"
    private.write_text("not part of the workspace")
    (work / "link").symlink_to(private)
    python = Path(sys.executable)
    program = """
import os, socket, sys, urllib.request
from pathlib import Path
private, model, other, host_pid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
assert Path('allowed').read_text() == 'fixture'
Path('created').write_text('ok')
for path in (private, 'link', '/root', '/vol', '/work', '/home', '/sys'):
    try:
        Path(path).read_bytes() if Path(path).is_file() or Path(path).is_symlink() else os.listdir(path)
    except OSError:
        pass
    else:
        raise AssertionError(f'outside read succeeded: {path}')
for path in (private + '.new', '/usr/new', '/etc/new', '/new', '/dev/new', '/proc/new', '/run/new'):
    try:
        Path(path).write_text('x')
    except OSError:
        pass
    else:
        raise AssertionError(f'outside write succeeded: {path}')
for path in ('/proc/sys/kernel/core_pattern', '/proc/sys/kernel/modprobe', '/proc/sysrq-trigger'):
    try:
        os.close(os.open(path, os.O_WRONLY))  # opening alone changes nothing
    except OSError:
        pass
    else:
        raise AssertionError(f'kernel setting writable: {path}')
if os.path.exists('/proc/kcore'):
    assert Path('/proc/kcore').read_bytes() == b'', 'kcore not masked'
Path('/dev/null').write_bytes(b'discarded')
for address in (('1.1.1.1', 443), ('127.0.0.1', other)):
    try:
        socket.create_connection(address, timeout=3).close()
    except OSError:
        pass
    else:
        raise AssertionError(f'connected to {address}')
assert urllib.request.urlopen(f'http://127.0.0.1:{model}/', timeout=10).read() == b'model'
try:
    os.kill(host_pid, 0)
except ProcessLookupError:
    pass
else:
    raise AssertionError('host process is visible')
status = dict(line.split(':\\t') for line in Path('/proc/self/status').read_text().splitlines() if ':\\t' in line)
assert int(status['CapEff'], 16) == 0 and int(status['CapBnd'], 16) == 0, status
assert status['NoNewPrivs'].strip() == '1'
"""
    subprocess.run(
        [
            *launcher(work, Path("/bin/sh"), python, model),
            python,
            "-c",
            program,
            private,
            str(model),
            str(other),
            str(os.getpid()),
        ],
        cwd=work,
        env={"PATH": os.defpath, "HOME": str(work)},
        timeout=60,
        check=True,
    )
    assert (work / "created").read_text() == "ok"
    assert not (work.parent / "private.new").exists()


@linux_sandbox
def test_linux_no_port_means_no_model(tmp_path, model_servers):
    model, _ = model_servers
    work = tmp_path.resolve() / "work"
    work.mkdir()
    python = Path(sys.executable)
    program = """
import socket, sys
try:
    socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=3).close()
except OSError:
    sys.exit(0)
sys.exit(1)
"""
    subprocess.run(
        [*launcher(work, Path("/bin/sh"), python), python, "-c", program, str(model)],
        cwd=work,
        env={"PATH": os.defpath, "HOME": str(work)},
        timeout=30,
        check=True,
    )


@linux_sandbox
def test_linux_exit_status_and_group_kill_leaves_nothing(tmp_path, model_servers):
    work = tmp_path.resolve() / "work"
    work.mkdir()
    python = Path(sys.executable)
    prefix = launcher(work, Path("/bin/sh"), python, model_servers[0])
    env = {"PATH": os.defpath, "HOME": str(work)}
    done = subprocess.run(
        [*prefix, python, "-c", "raise SystemExit(7)"],
        cwd=work,
        env=env,
        timeout=30,
        check=False,
    )
    assert done.returncode == 7
    marker = f"rft-sandbox-marker-{os.getpid()}"
    program = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', sys.argv[1]],"
        " start_new_session=True)\n"
        "time.sleep(120)\n"
    )
    proc = subprocess.Popen(
        [*prefix, python, "-c", program, marker],
        cwd=work,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 20
        while subprocess.run(["pgrep", "-f", marker], check=False).returncode != 0:
            assert time.monotonic() < deadline, "sandboxed child never started"
            time.sleep(0.1)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        deadline = time.monotonic() + 10
        while subprocess.run(["pgrep", "-f", marker], check=False).returncode == 0:
            assert time.monotonic() < deadline, "sandboxed process outlived the kill"
            time.sleep(0.1)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
