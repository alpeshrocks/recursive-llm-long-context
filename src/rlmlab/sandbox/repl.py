"""Parent side of the sandboxed REPL: starts the child, relays sub-calls, enforces limits."""

import contextlib
import json
import logging
import os
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from types import TracebackType
from typing import Any

import psutil

from rlmlab.sandbox.policy import Limits, base_interpreter, os_layer, wrap_command

log = logging.getLogger(__name__)

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
CONTEXT_NAME = "context.txt"


class SandboxError(RuntimeError):
    """The child could not be started or broke the protocol."""


@dataclass
class ExecResult:
    stdout: str = ""
    error: str | None = None
    final: str | None = None
    killed: str | None = None
    subcalls: int = 0
    code_seconds: float = 0.0
    peak_rss: int = 0


@dataclass
class _Child:
    proc: subprocess.Popen[bytes]
    selector: selectors.DefaultSelector
    buffer: bytearray = field(default_factory=bytearray)
    pid: int = 0


class SandboxREPL:
    """One persistent Python process per question. Variables survive between cells."""

    def __init__(
        self,
        context: str,
        limits: Limits | None = None,
        require_os_layer: bool = False,
        workdir: Path | None = None,
    ) -> None:
        self.limits = limits or Limits()
        self.layer = os_layer()
        if require_os_layer and self.layer == "none":
            raise SandboxError("no operating-system sandbox is available on this machine")
        base = workdir or Path(tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        self.scratch = Path(os.path.realpath(tempfile.mkdtemp(prefix="rlm-", dir=base)))
        (self.scratch / CONTEXT_NAME).write_text(context, encoding="utf-8")
        child_source = resources.files("rlmlab.sandbox").joinpath("child.py").read_text("utf-8")
        (self.scratch / "child.py").write_text(child_source, encoding="utf-8")
        self.restarts = 0
        self._child: _Child | None = None

    def __enter__(self) -> "SandboxREPL":
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def child_pid(self) -> int:
        return self._child.pid if self._child else 0

    def start(self) -> None:
        interp = base_interpreter()
        config = {
            "limits": {
                "cpu_seconds": self.limits.cpu_seconds,
                "file_bytes": self.limits.file_bytes,
                "memory_bytes": self.limits.memory_bytes,
            },
            "read_roots": [interp.prefix, interp.stdlib],
        }
        argv = [
            interp.executable,
            "-I",
            "-S",
            "-B",
            str(self.scratch / "child.py"),
            str(self.scratch),
            CONTEXT_NAME,
            json.dumps(config),
        ]
        command = wrap_command(argv, self.scratch, interp, self.layer)
        with (self.scratch / "child.err").open("ab") as err:
            proc = subprocess.Popen(  # noqa: S603 - argument vector, no shell
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                cwd=self.scratch,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                start_new_session=True,
            )
        selector = selectors.DefaultSelector()
        assert proc.stdout is not None
        selector.register(proc.stdout, selectors.EVENT_READ)
        self._child = _Child(proc, selector)
        ready = self._read_message(time.monotonic() + 30.0, watch_memory=False)
        if ready is None or ready.get("type") != "ready":
            detail = (self.scratch / "child.err").read_text(errors="replace")[-800:]
            self._kill()
            raise SandboxError(f"REPL process did not start: {detail}")
        self._child.pid = int(ready.get("pid", proc.pid))

    def run(self, code: str, on_llm_query: Callable[[str], str]) -> ExecResult:
        """Run one cell. Sub-calls are answered by the parent while the cell's clock is paused."""
        if self._child is None:
            self.start()
        result = ExecResult()
        self._send({"type": "exec", "code": code})
        budget = self.limits.wall_seconds
        while True:
            started = time.monotonic()
            message = self._read_message(started + budget, watch_memory=True, result=result)
            budget -= time.monotonic() - started
            result.code_seconds = self.limits.wall_seconds - budget
            if message is None:
                return self._after_kill(result)
            kind = message.get("type")
            if kind == "llm_query":
                result.subcalls += 1
                text = on_llm_query(str(message.get("prompt", "")))
                self._send({"type": "llm_result", "text": text})
                continue
            if kind == "exec_done":
                result.stdout = str(message.get("stdout") or "")
                error = message.get("error")
                result.error = str(error) if error else None
                final = message.get("final")
                result.final = str(final) if final is not None else None
                return result
            log.warning("ignoring unexpected message from REPL: %s", str(kind)[:40])

    def close(self) -> None:
        if self._child is not None:
            try:
                self._send({"type": "shutdown"})
                self._child.proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired, SandboxError):
                pass
            self._kill()
        shutil.rmtree(self.scratch, ignore_errors=True)

    def _after_kill(self, result: ExecResult) -> ExecResult:
        reason = result.killed or "crash"
        result.killed = reason
        messages = {
            "timeout": f"TimeoutError: the cell ran longer than {self.limits.wall_seconds:.0f} s",
            "memory": f"MemoryError: the REPL used more than {self.limits.memory_bytes >> 20} MiB",
            "crash": "the REPL process exited unexpectedly",
        }
        result.error = messages[reason] + "; the REPL was restarted and all variables were lost."
        self._kill()
        self.restarts += 1
        self.start()
        return result

    def _send(self, message: dict[str, Any]) -> None:
        if self._child is None or self._child.proc.stdin is None:
            raise SandboxError("REPL is not running")
        try:
            self._child.proc.stdin.write((json.dumps(message) + "\n").encode())
            self._child.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise SandboxError("REPL process closed its input") from exc

    def _read_message(
        self, deadline: float, watch_memory: bool, result: ExecResult | None = None
    ) -> dict[str, Any] | None:
        """Return the next message, or None after killing the child for a limit or crash."""
        child = self._child
        if child is None or child.proc.stdout is None:
            raise SandboxError("REPL is not running")
        fd = child.proc.stdout.fileno()
        while True:
            newline = child.buffer.find(b"\n")
            if newline >= 0:
                line = bytes(child.buffer[:newline])
                del child.buffer[: newline + 1]
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    if watch_memory and result is not None:
                        rss = self._rss()
                        result.peak_rss = max(result.peak_rss, rss)
                        if rss > self.limits.memory_bytes:
                            result.killed = "memory"
                            return None
                    return value
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if result is not None:
                    result.killed = "timeout"
                return None
            if watch_memory and result is not None:
                rss = self._rss()
                result.peak_rss = max(result.peak_rss, rss)
                if rss > self.limits.memory_bytes:
                    result.killed = "memory"
                    return None
            if child.selector.select(timeout=min(remaining, 0.05)):
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    return None
                child.buffer.extend(chunk)
                if len(child.buffer) > MAX_MESSAGE_BYTES:
                    if result is not None:
                        result.killed = "memory"
                    return None

    def _rss(self) -> int:
        if self._child is None:
            return 0
        try:
            return int(psutil.Process(self._child.proc.pid).memory_info().rss)
        except psutil.Error:
            return 0

    def _kill(self) -> None:
        child = self._child
        if child is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(child.proc.pid, signal.SIGKILL)
        child.proc.wait()
        child.selector.close()
        for stream in (child.proc.stdin, child.proc.stdout):
            if stream is not None:
                stream.close()
        self._child = None
