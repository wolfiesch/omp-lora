"""Run model-generated tool commands without exposing the host user's files or network."""

import json
import subprocess
import sys
from pathlib import Path


def launcher(
    work: Path,
    omp: Path,
    python: Path,
    port: int | None = None,
    reporter: Path | None = None,
) -> tuple[str, ...]:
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
