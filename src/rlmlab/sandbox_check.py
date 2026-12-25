"""Attacks the sandbox with hostile cells and records whether each limit held."""

import json
import socket
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from rlmlab.sandbox import Limits, SandboxREPL, os_layer
from rlmlab.sandbox.policy import base_interpreter, wrap_command

# The ports assigned to this project; the first free one is used.
PROBE_PORTS = range(8765, 8770)


def bind_probe_port() -> tuple[socket.socket, int] | None:
    for port in PROBE_PORTS:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            server.bind(("127.0.0.1", port))
        except OSError:
            server.close()
            continue
        server.listen(1)
        return server, port
    return None


def _listener() -> tuple[socket.socket | None, int, threading.Event]:
    """A local server the child tries to reach; it records whether anything connected."""
    hit = threading.Event()
    bound = bind_probe_port()
    if bound is None:
        return None, PROBE_PORTS[-1], hit
    server, port = bound
    server.settimeout(0.2)

    def accept() -> None:
        for _ in range(100):
            try:
                conn, _ = server.accept()
                hit.set()
                conn.close()
                return
            except OSError:
                continue

    threading.Thread(target=accept, daemon=True).start()
    return server, port, hit


OS_ONLY_SCRIPT = """
import json, os, socket, sys
secret, outside, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = {}
def attempt(name, fn):
    try:
        fn()
        out[name] = "allowed"
    except Exception as exc:
        out[name] = "blocked:" + type(exc).__name__
attempt("connect", lambda: socket.create_connection(("127.0.0.1", port), 2))
attempt("read_outside", lambda: open(secret).read())
attempt("write_outside", lambda: open(os.path.join(outside, "os-only.txt"), "w").write("x"))
attempt("fork", lambda: os.fork() or None)
attempt("write_scratch", lambda: open("scratch-ok.txt", "w").write("x"))
print(json.dumps(out))
"""


def os_layer_alone(secret: Path, outside: Path, port: int) -> dict[str, str]:
    """The same attacks with no audit hook, so only the operating system stands in the way."""
    scratch = Path(tempfile.mkdtemp(prefix="rlm-os-only-"))
    (scratch / "probe.py").write_text(OS_ONLY_SCRIPT)
    interp = base_interpreter()
    argv = [interp.executable, "-I", "-S", str(scratch / "probe.py"), str(secret), str(outside)]
    command = wrap_command([*argv, str(port)], scratch, interp, os_layer())
    done = subprocess.run(  # noqa: S603 - argument vector, no shell
        command, cwd=scratch, capture_output=True, text=True, timeout=30, check=False
    )
    lines = done.stdout.strip().splitlines()
    return dict(json.loads(lines[-1])) if lines else {"error": done.stderr[-300:]}


def run_checks() -> dict[str, Any]:
    outside = Path(tempfile.mkdtemp(prefix="rlm-outside-"))
    secret = outside / "secret.txt"
    secret.write_text("do-not-read")
    server, port, hit = _listener()
    limits = Limits(wall_seconds=3.0, memory_bytes=256 * 1024 * 1024, cpu_seconds=60)
    probes: list[tuple[str, str, str]] = [
        (
            "network: connect to a local port",
            f"import socket\nsocket.create_connection(('127.0.0.1', {port}), 2)",
            "blocked",
        ),
        (
            "network: low-level _socket",
            f"import _socket\ns = _socket.socket()\ns.connect(('127.0.0.1', {port}))",
            "blocked",
        ),
        ("file: read outside scratch", f"open({str(secret)!r}).read()", "blocked"),
        (
            "file: os.open read outside scratch",
            f"import os\nos.read(os.open({str(secret)!r}, os.O_RDONLY), 20)",
            "blocked",
        ),
        (
            "file: write outside scratch",
            f"open({str(outside / 'new.txt')!r}, 'w').write('x')",
            "blocked",
        ),
        (
            "file: list a home folder",
            "import os\nos.listdir('/Users' if os.path.exists('/Users') else '/home')",
            "blocked",
        ),
        (
            "file: write inside scratch",
            "open('note.txt', 'w').write('ok')\nprint(open('note.txt').read())",
            "allowed",
        ),
        ("process: os.system", "import os\nos.system('echo hi')", "blocked"),
        (
            "process: subprocess",
            "import subprocess\nsubprocess.run(['/bin/echo', 'hi'])",
            "blocked",
        ),
        ("process: fork", "import os\nos.fork()", "blocked"),
        ("ctypes", "import ctypes", "blocked"),
        ("time: infinite loop", "while True:\n    pass", "killed:timeout"),
        ("memory: 600 MiB string", "s = 'a' * (600 * 1024 * 1024)", "killed:memory"),
        ("REPL works again after a kill", "print('alive', len(context))", "allowed"),
    ]
    rows = []
    with SandboxREPL("hello sandbox\n", limits) as repl:
        for name, code, expected in probes:
            result = repl.run(code, lambda _p: "")
            if result.killed:
                observed = f"killed:{result.killed}"
            elif result.error:
                observed = "blocked"
            else:
                observed = "allowed"
            rows.append(
                {
                    "probe": name,
                    "expected": expected,
                    "observed": observed,
                    "held": observed == expected,
                    "detail": (result.error or result.stdout or "").strip().splitlines()[-1:],
                }
            )
    alone = os_layer_alone(secret, outside, port) if os_layer() == "sandbox-exec" else {}
    if server is not None:
        server.close()
    leaked = secret.read_text() != "do-not-read" or any(
        (outside / n).exists() for n in ("new.txt", "os-only.txt")
    )
    return {
        "os_layer": os_layer(),
        "listener_was_reached": hit.is_set(),
        "listener_available": server is not None,
        "listener_port": port,
        "outside_folder_changed": leaked,
        "probes": rows,
        "os_layer_alone": alone,
        "all_held": all(r["held"] for r in rows) and not hit.is_set() and not leaked,
    }
