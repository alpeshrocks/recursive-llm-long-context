"""Builds the command line that starts the REPL process inside an operating-system sandbox."""

import os
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from functools import cache
from pathlib import Path

SANDBOX_EXEC = "/usr/bin/sandbox-exec"


@dataclass(frozen=True)
class Limits:
    """Per-session limits. Wall time is per code cell and excludes time spent in sub-calls."""

    wall_seconds: float = 20.0
    cpu_seconds: int = 120
    memory_bytes: int = 512 * 1024 * 1024
    file_bytes: int = 64 * 1024 * 1024


@dataclass(frozen=True)
class Interpreter:
    executable: str
    prefix: str
    stdlib: str


def base_interpreter() -> Interpreter:
    """The real CPython binary behind the virtual environment, so the sandbox can name it."""
    executable = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    prefix = os.path.realpath(sys.base_prefix)
    stdlib = os.path.realpath(sysconfig.get_paths()["stdlib"])
    return Interpreter(executable, prefix, stdlib)


def _quote(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def seatbelt_profile(scratch: Path, interp: Interpreter) -> str:
    """Deny by default; allow reading the interpreter and system libraries, writing scratch only.

    Network, process creation and every other file are denied by omission.
    """
    s = _quote(os.path.realpath(scratch))
    reads = " ".join(
        [
            '(subpath "/usr/lib")',
            '(subpath "/System")',
            '(subpath "/private/var/db/dyld")',
            '(subpath "/private/preboot")',
            f"(subpath {_quote(interp.prefix)})",
            f"(subpath {s})",
            '(literal "/dev/null")',
            '(literal "/dev/urandom")',
            '(literal "/dev/random")',
            '(literal "/")',
        ]
    )
    return (
        "(version 1)\n(deny default)\n"
        f"(allow process-exec (literal {_quote(interp.executable)}))\n"
        "(allow file-read-metadata)\n(allow sysctl-read)\n"
        f"(allow file-read* {reads})\n"
        f'(allow file-write* (subpath {s}) (literal "/dev/null"))\n'
    )


@cache
def _unshare_works() -> bool:
    tool = shutil.which("unshare")
    if tool is None:
        return False
    try:
        probe = subprocess.run(  # noqa: S603 - fixed argument vector
            [tool, "--user", "--map-root-user", "--net", "true"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def os_layer() -> str:
    """Name of the operating-system layer available here, or "none"."""
    if sys.platform == "darwin" and Path(SANDBOX_EXEC).exists():
        return "sandbox-exec"
    if sys.platform.startswith("linux") and _unshare_works():
        return "unshare-net"
    return "none"


def wrap_command(argv: list[str], scratch: Path, interp: Interpreter, layer: str) -> list[str]:
    if layer == "sandbox-exec":
        return [SANDBOX_EXEC, "-p", seatbelt_profile(scratch, interp), *argv]
    if layer == "unshare-net":
        tool = shutil.which("unshare") or "unshare"
        return [tool, "--user", "--map-root-user", "--net", "--", *argv]
    return argv
