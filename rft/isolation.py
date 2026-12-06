"""Run model-generated tool commands without exposing the host user's files or network."""

import ctypes
import fcntl
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def launcher(
    work: Path,
    omp: Path,
    python: Path,
    port: int | None = None,
    reporter: Path | None = None,
) -> tuple[str, ...]:
    if sys.platform.startswith("linux"):
        return _linux_launcher(work, omp, python, port, reporter)
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        raise RuntimeError(
            "rollouts require macOS sandbox-exec; no unsandboxed fallback"
        )
    pyroot = Path(
        subprocess.check_output(
            [python, "-c", "import sys; print(sys.base_prefix)"], text=True
        ).strip()
    )
    roots = [
        "/System/Library",
        "/usr/bin",
        "/usr/sbin",
        "/usr/lib",
        "/usr/share",
        "/bin",
        "/sbin",
        "/Library/Developer/CommandLineTools",
        "/private/etc",
        "/dev",
        str(work),
        str(python.parent.parent.resolve()),
        str(pyroot.resolve()),
        "/private/var/db/timezone",
        "/Applications/Xcode.app/Contents/Developer/usr",
    ]
    # Bun opens the root at startup. This literal does not allow its descendants.
    read = [
        '(literal "/")',
        f"(literal {json.dumps(str(omp.resolve()))})",
        *(f"(subpath {json.dumps(p)})" for p in roots),
    ]
    if reporter is not None:
        read.append(f"(literal {json.dumps(str(reporter))})")
    rules = [
        "(version 1)",
        "(deny default)",
        "(allow process-exec process-fork sysctl-read)",
        "(allow signal (target same-sandbox))",
        "(allow file-read-metadata)",
        f"(allow file-read-data {' '.join(read)})",
        f'(allow file-write* (subpath {json.dumps(str(work))}) (literal "/dev/null"))',
        '(allow mach-lookup (global-name "com.apple.system.logger") (global-name "com.apple.logd"))',
    ]
    if port is not None:
        rules.append(f'(allow network-outbound (remote ip "localhost:{port}"))')
    return "/usr/bin/sandbox-exec", "-p", "\n".join(rules)


# Linux: a fresh mount, pid, network, ipc and uts namespace per command, entered by
# the wrapper below. The new root is an empty read-only tmpfs holding read-only binds
# of the system directories, the Python and OMP files, and the task directory
# (writable). Nothing else of the host exists in it: no /root, /vol, /work, /tmp,
# other homes, or host processes. All capabilities are dropped and no_new_privs is set
# before the command starts. The command keeps uid 0, and procfs lets uid 0 write its
# kernel-global files (sysctls such as kernel.core_pattern, sysrq-trigger) without any
# capability, so those are bind-mounted read-only and the kernel-memory and keyring views
# are masked, as container runtimes do. The network namespace has only loopback; the
# model port is reached through a unix socket the wrapper forwards to the host's
# 127.0.0.1:port. Needs root (CAP_SYS_ADMIN) and socat (for a port); there is no
# unsandboxed fallback.

_LINUX_ETC = (
    "passwd",
    "group",
    "nsswitch.conf",
    "hosts",
    "ld.so.cache",
    "ld.so.conf",
    "ld.so.conf.d",
    "localtime",
    "alternatives",
)
_LINUX_TOP_LINKS = ("bin", "sbin", "lib", "lib32", "lib64", "libx32")
_RELAY_DIR = "/run/rft-relay"
_PROC_READ_ONLY = ("bus", "fs", "irq", "sys", "sysrq-trigger")
_PROC_MASKED = (
    "acpi",
    "asound",
    "kcore",
    "keys",
    "latency_stats",
    "sched_debug",
    "scsi",
    "timer_list",
    "timer_stats",
)

_CLONE_NEWNS = 0x00020000
_CLONE_NEWUTS = 0x04000000
_CLONE_NEWIPC = 0x08000000
_CLONE_NEWPID = 0x20000000
_CLONE_NEWNET = 0x40000000
_MS_RDONLY, _MS_NOSUID, _MS_NODEV, _MS_NOEXEC = 1, 2, 4, 8
_MS_REMOUNT, _MS_BIND, _MS_REC, _MS_PRIVATE = 32, 4096, 16384, 1 << 18
_MNT_DETACH = 2


def _linux_launcher(
    work: Path,
    omp: Path,
    python: Path,
    port: int | None,
    reporter: Path | None,
) -> tuple[str, ...]:
    if os.geteuid() != 0:
        raise RuntimeError(
            "rollouts on Linux need root to build the sandbox; no unsandboxed fallback"
        )
    if port is not None and not shutil.which("socat"):
        raise RuntimeError("rollouts on Linux need socat to reach the model port")
    pyroot = Path(
        subprocess.check_output(
            [python, "-c", "import sys; print(sys.base_prefix)"], text=True
        ).strip()
    )
    read = [
        "/usr",
        *(f"/etc/{name}" for name in _LINUX_ETC),
        str(python.parent.parent.resolve()),
        str(pyroot.resolve()),
        str(omp.resolve()),
    ]
    if reporter is not None:
        read.append(str(reporter.resolve()))
    links = {}
    for name in _LINUX_TOP_LINKS:
        top = Path("/", name)
        if top.is_symlink():
            links[str(top)] = os.readlink(top)
        elif top.is_dir():
            read.append(str(top))
    spec = {
        "work": str(work.resolve()),
        "read": [p for p in read if os.path.lexists(p)],
        "links": links,
        "port": port,
    }
    path = Path(__file__).resolve()
    return sys.executable, "-I", str(path), json.dumps(spec), "--"


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mount.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_ulong, ctypes.c_char_p]
    libc.umount2.argtypes = [ctypes.c_char_p, ctypes.c_int]
    libc.unshare.argtypes = [ctypes.c_int]
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    libc.syscall.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_char_p]
    return libc


def _check(result: int, what: str) -> None:
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"{what}: {os.strerror(code)}")


def _mount(libc, source, target, fstype, flags, data=None) -> None:
    def encode(value):
        return None if value is None else os.fsencode(value)

    result = libc.mount(
        encode(source), encode(target), encode(fstype), flags, encode(data)
    )
    _check(result, f"mount {source or fstype} on {target}")


def _bind(libc, source: str, target: str, *, read_only: bool) -> None:
    if os.path.isdir(source):
        os.makedirs(target, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        open(target, "ab").close()
    _mount(libc, source, target, None, _MS_BIND)
    if read_only:
        kept = os.statvfs(source).f_flag & (_MS_NOSUID | _MS_NODEV | _MS_NOEXEC)
        flags = _MS_REMOUNT | _MS_BIND | _MS_RDONLY | kept
        _mount(libc, None, target, None, flags)


def _harden_proc(libc, proc: str) -> None:
    locked = _MS_NOSUID | _MS_NODEV | _MS_NOEXEC
    for name in _PROC_READ_ONLY:
        path = f"{proc}/{name}"
        if os.path.exists(path):
            # Not recursive, so no writable submount of the source survives under it.
            _mount(libc, path, path, None, _MS_BIND)
            _mount(libc, None, path, None, _MS_REMOUNT | _MS_BIND | _MS_RDONLY | locked)
    for name in _PROC_MASKED:
        path = f"{proc}/{name}"
        if os.path.isdir(path):
            _mount(
                libc, "tmpfs", path, "tmpfs", _MS_RDONLY | locked, "mode=555,size=4k"
            )
        elif os.path.exists(path):
            _mount(libc, "/dev/null", path, None, _MS_BIND)


def _loopback_up() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        request = struct.pack("16sH14x", b"lo", 0)
        flags = struct.unpack("16sH14x", fcntl.ioctl(sock, 0x8913, request))[1]
        fcntl.ioctl(sock, 0x8914, struct.pack("16sH14x", b"lo", flags | 1))


def _drop_privileges(libc) -> None:
    last = int(Path("/proc/sys/kernel/cap_last_cap").read_text())
    for cap in range(last + 1):
        _check(libc.prctl(24, cap, 0, 0, 0), f"drop capability {cap}")  # CAPBSET_DROP
    header = ctypes.create_string_buffer(struct.pack("Ii", 0x20080522, 0))
    data = ctypes.create_string_buffer(24)
    number = {"x86_64": 126, "aarch64": 91}[os.uname().machine]
    _check(libc.syscall(number, header, data), "capset")
    _check(libc.prctl(38, 1, 0, 0, 0), "no_new_privs")


def _build_root(libc, spec: dict, root: str, relay: str | None) -> None:
    _mount(libc, None, "/", None, _MS_REC | _MS_PRIVATE)
    _mount(libc, "tmpfs", root, "tmpfs", _MS_NOSUID | _MS_NODEV, "mode=755,size=1m")
    taken: list[str] = []
    for source in sorted(spec["read"], key=len):
        if any(source == t or source.startswith(t + "/") for t in taken):
            continue
        taken.append(source)
        _bind(libc, source, root + source, read_only=True)
    for name, target in spec["links"].items():
        os.makedirs(os.path.dirname(root + name), exist_ok=True)
        os.symlink(target, root + name)
    _bind(libc, spec["work"], root + spec["work"], read_only=False)
    if relay is not None:
        _bind(libc, relay, root + _RELAY_DIR, read_only=True)
    os.mkdir(root + "/proc")
    # Before pivot_root: the kernel only allows a proc mount while an existing one is visible.
    _mount(libc, "proc", root + "/proc", "proc", _MS_NOSUID | _MS_NODEV | _MS_NOEXEC)
    _harden_proc(libc, root + "/proc")
    os.mkdir(root + "/dev")
    # Not sticky: opening a device with O_CREAT in a sticky world-writable dir is denied.
    _mount(
        libc,
        "tmpfs",
        root + "/dev",
        "tmpfs",
        _MS_NOSUID | _MS_NOEXEC,
        "mode=755,size=64k",
    )
    for name in ("null", "zero", "full", "random", "urandom", "tty"):
        if os.path.exists(f"/dev/{name}"):
            _bind(libc, f"/dev/{name}", f"{root}/dev/{name}", read_only=False)
    os.symlink("/proc/self/fd", root + "/dev/fd")
    for number, name in enumerate(("stdin", "stdout", "stderr")):
        os.symlink(f"/proc/self/fd/{number}", f"{root}/dev/{name}")
    _mount(libc, None, root + "/dev", None, _MS_REMOUNT | _MS_RDONLY | _MS_NOSUID)
    os.chdir(root)
    os.mkdir("old")
    _check(libc.syscall(155, b".", b"old"), "pivot_root")  # pivot_root(2)
    os.chdir("/")
    _check(libc.umount2(b"/old", _MNT_DETACH), "umount old root")
    os.rmdir("/old")
    _mount(libc, None, "/", None, _MS_REMOUNT | _MS_BIND | _MS_RDONLY | _MS_NOSUID)


def _listening(port: int) -> bool:
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        if fields[3] == "0A" and fields[1] == f"0100007F:{port:04X}":
            return True
    return False


def _sandbox_init(spec: dict, tmp: str, cwd: str, command: list[str]) -> None:
    """Runs as pid 1 of the new pid namespace."""
    libc = _libc()
    libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PDEATHSIG: die with the wrapper
    _check(
        libc.unshare(_CLONE_NEWNS | _CLONE_NEWNET | _CLONE_NEWIPC | _CLONE_NEWUTS),
        "unshare",
    )
    _loopback_up()
    relay = f"{tmp}/relay" if spec["port"] is not None else None
    _build_root(libc, spec, f"{tmp}/root", relay)
    _drop_privileges(libc)
    pids = set()
    if spec["port"] is not None:
        forward = subprocess.Popen(
            [
                "socat",
                f"TCP-LISTEN:{spec['port']},bind=127.0.0.1,reuseaddr,fork",
                f"UNIX-CONNECT:{_RELAY_DIR}/relay.sock",
            ],
            stdin=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 5
        while not _listening(spec["port"]):
            if forward.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("model port forwarder did not start")
            time.sleep(0.01)
        pids.add(forward.pid)
    main = os.fork()
    if main == 0:
        try:
            os.closerange(3, 1 << 16)
            os.chdir(cwd)
            os.execvp(command[0], command)
        except OSError as error:
            print(f"cannot run {command[0]}: {error}", file=sys.stderr)
            os._exit(127)

    def stop(*_):
        os.kill(main, signal.SIGKILL)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        pid, status = os.waitpid(-1, 0)
        if pid == main:
            os._exit(os.waitstatus_to_exitcode(status) % 256)


def _linux_main(spec: dict, command: list[str]) -> int:
    libc = _libc()
    cwd = os.getcwd()
    tmp = tempfile.mkdtemp(prefix="rft-sandbox-")
    os.mkdir(f"{tmp}/root")
    os.mkdir(f"{tmp}/relay")
    forwarder = None
    try:
        if spec["port"] is not None:
            sock = f"{tmp}/relay/relay.sock"
            forwarder = subprocess.Popen(
                [
                    "socat",
                    f"UNIX-LISTEN:{sock},fork,mode=0600",
                    f"TCP:127.0.0.1:{spec['port']}",
                ],
                stdin=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 5
            while not os.path.exists(sock):
                if forwarder.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("model port relay did not start")
                time.sleep(0.01)
        _check(libc.unshare(_CLONE_NEWPID), "unshare pid namespace")
        init = os.fork()
        if init == 0:
            try:
                _sandbox_init(spec, tmp, cwd, command)
            except Exception as error:  # noqa: BLE001 - report any failure, never exec unsandboxed
                print(f"sandbox setup failed: {error}", file=sys.stderr)
                os._exit(126)

        def stop(*_):
            os.kill(init, signal.SIGKILL)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        _, status = os.waitpid(init, 0)
        code = os.waitstatus_to_exitcode(status)
        return code if code >= 0 else 128 - code
    finally:
        if forwarder is not None:
            forwarder.kill()
            forwarder.wait()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(_linux_main(json.loads(sys.argv[1]), sys.argv[3:]))
