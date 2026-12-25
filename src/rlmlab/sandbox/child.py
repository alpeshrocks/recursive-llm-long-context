"""Bootstrap for the sandboxed REPL process.

The parent copies this file into the scratch folder and runs it with the base interpreter,
so it may import only the standard library. Model-written code runs here and never in the
parent. Defence layers, from strongest to weakest:

1. the operating-system sandbox the parent wraps around this process (macOS sandbox-exec);
2. resource limits set below (CPU seconds, file size, open files, no new processes);
3. a Python audit hook that refuses network, process, ctypes and out-of-scratch file events.

The audit hook is not a security boundary on its own (Python's documentation says so); it
exists so that a missing OS layer still fails closed for ordinary code.

Protocol: newline-delimited JSON on a private duplicate of stdin and stdout. File
descriptors 0 and 1 are pointed at /dev/null before any model code runs.
"""

import ast
import contextlib
import io
import json
import os
import resource
import sys
import traceback
from typing import Any

MAX_STDOUT = 20_000

BLOCKED_EVENT_PREFIXES = (
    "socket.",
    "subprocess.",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.fork",
    "os.forkpty",
    "os.kill",
    "os.killpg",
    "pty.",
    "ctypes.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "webbrowser.",
    "sys.remote_exec",
)

BLOCKED_MODULES = frozenset(
    {
        "socket",
        "_socket",
        "ssl",
        "_ssl",
        "subprocess",
        "_posixsubprocess",
        "multiprocessing",
        "_multiprocessing",
        "ctypes",
        "_ctypes",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "asyncio",
        "socketserver",
        "xmlrpc",
        "webbrowser",
        "pty",
        "concurrent",
    }
)

PATH_EVENTS = frozenset(
    {
        "open",
        "os.listdir",
        "os.scandir",
        "os.remove",
        "os.rename",
        "os.rmdir",
        "os.mkdir",
        "os.chmod",
        "os.chown",
        "os.symlink",
        "os.link",
        "os.truncate",
        "os.utime",
        "os.chdir",
        "shutil.copyfile",
        "shutil.copymode",
        "shutil.copystat",
        "shutil.copytree",
        "shutil.rmtree",
        "shutil.move",
        "shutil.make_archive",
        "glob.glob",
    }
)

WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def set_limits(limits: dict[str, int]) -> None:
    """Apply what the kernel enforces. Failures are tolerated because some platforms refuse."""
    wanted = [
        (resource.RLIMIT_CPU, limits["cpu_seconds"]),
        (resource.RLIMIT_FSIZE, limits["file_bytes"]),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_NPROC, 0),
    ]
    if sys.platform.startswith("linux"):
        wanted.append((resource.RLIMIT_AS, limits["memory_bytes"]))
    for which, value in wanted:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(which, (value, value))


def make_hook(scratch: str, read_roots: tuple[str, ...]) -> Any:
    def inside(path: str, roots: tuple[str, ...]) -> bool:
        real = os.path.realpath(path)
        return any(real == r or real.startswith(r + os.sep) for r in roots)

    write_roots = (scratch,)
    all_read = (*read_roots, scratch)

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event.startswith(BLOCKED_EVENT_PREFIXES):
            raise PermissionError(f"sandbox: {event} is not allowed")
        if event == "import":
            root = str(args[0]).split(".")[0]
            if root in BLOCKED_MODULES:
                raise PermissionError(f"sandbox: importing {root} is not allowed")
            return
        if event not in PATH_EVENTS:
            return
        if event == "open":
            path, mode, flags = args[0], args[1], args[2]
            if isinstance(path, int) or path is None:
                return
            text = os.fsdecode(path)
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & WRITE_FLAGS
            )
            roots = write_roots if writing else all_read
            if not inside(text, roots):
                raise PermissionError(f"sandbox: no access to {text}")
            return
        roots = all_read if event in {"os.listdir", "os.scandir", "glob.glob"} else write_roots
        for arg in args:
            if isinstance(arg, str | bytes | os.PathLike):
                text = os.fsdecode(arg)
                if not inside(text, roots):
                    raise PermissionError(f"sandbox: no access to {text}")

    return hook


class Channel:
    def __init__(self) -> None:
        self.out = os.fdopen(os.dup(1), "w", encoding="utf-8")
        self.inp = os.fdopen(os.dup(0), "r", encoding="utf-8")
        devnull = os.open(os.devnull, os.O_RDWR)
        os.dup2(devnull, 0)
        os.dup2(devnull, 1)
        os.close(devnull)

    def send(self, message: dict[str, Any]) -> None:
        self.out.write(json.dumps(message) + "\n")
        self.out.flush()

    def receive(self) -> dict[str, Any]:
        line = self.inp.readline()
        if not line:
            raise SystemExit(0)
        value = json.loads(line)
        if not isinstance(value, dict):
            raise SystemExit(2)
        return value


def run_code(code: str, namespace: dict[str, Any]) -> tuple[str, str | None]:
    """Execute like a notebook cell: the value of a trailing expression is printed."""
    buffer = io.StringIO()
    error: str | None = None
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        try:
            tree = ast.parse(code, "<repl>", "exec")
            tail = None
            last = tree.body[-1] if tree.body else None
            if isinstance(last, ast.Expr):
                tree.body.pop()
                tail = ast.Expression(last.value)
            exec(compile(tree, "<repl>", "exec"), namespace)
            if tail is not None:
                value = eval(compile(tail, "<repl>", "eval"), namespace)  # noqa: S307
                if value is not None:
                    print(repr(value))
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt | SystemExit):
                error = f"{type(exc).__name__} is not allowed in the REPL"
            else:
                frames = [
                    f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<repl>"
                ]
                where = f"line {frames[-1].lineno}: " if frames else ""
                error = (where + "".join(traceback.format_exception_only(exc)).strip())[-1500:]
    out = buffer.getvalue()
    if len(out) > MAX_STDOUT:
        out = out[:MAX_STDOUT] + f"\n[... {len(out) - MAX_STDOUT} more characters]"
    return out, error


def main() -> None:
    scratch = os.path.realpath(sys.argv[1])
    context_name = sys.argv[2]
    config = json.loads(sys.argv[3])
    set_limits(config["limits"])
    os.chdir(scratch)
    import collections
    import itertools
    import math
    import re
    import statistics

    with open(os.path.join(scratch, context_name), encoding="utf-8") as handle:
        context = handle.read()
    channel = Channel()
    state: dict[str, str | None] = {"final": None}

    def llm_query(prompt: object) -> str:
        """Ask the sub-model. The parent enforces the size and count limits."""
        channel.send({"type": "llm_query", "prompt": str(prompt)})
        reply = channel.receive()
        return str(reply.get("text", ""))

    def final(answer: object) -> None:
        state["final"] = str(answer)

    def final_var(name: object) -> None:
        key = str(name).strip().strip("'\"")
        if key not in namespace:
            raise NameError(f"FINAL_VAR: no variable named {key!r}")
        state["final"] = str(namespace[key])

    namespace: dict[str, Any] = {
        "__name__": "__repl__",
        "context": context,
        "llm_query": llm_query,
        "FINAL": final,
        "FINAL_VAR": final_var,
        "re": re,
        "json": json,
        "math": math,
        "collections": collections,
        "itertools": itertools,
        "statistics": statistics,
    }
    read_roots = tuple(os.path.realpath(p) for p in config["read_roots"])
    sys.addaudithook(make_hook(scratch, read_roots))
    channel.send({"type": "ready", "chars": len(context), "pid": os.getpid()})
    while True:
        message = channel.receive()
        if message.get("type") == "shutdown":
            return
        if message.get("type") != "exec":
            continue
        state["final"] = None
        out, error = run_code(str(message.get("code", "")), namespace)
        channel.send({"type": "exec_done", "stdout": out, "error": error, "final": state["final"]})


if __name__ == "__main__":
    main()
