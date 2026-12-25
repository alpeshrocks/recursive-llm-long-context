"""The safety requirements, tested by attacking the REPL the way model code could."""

import os
import sys
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from rlmlab.sandbox import Limits, SandboxError, SandboxREPL, os_layer
from rlmlab.sandbox_check import bind_probe_port, os_layer_alone

needs_os = pytest.mark.skipif(os_layer() != "sandbox-exec", reason="needs macOS sandbox-exec")


def no_sub(_prompt: str) -> str:
    return ""


@pytest.fixture(scope="module")
def repl() -> Iterator[SandboxREPL]:
    limits = Limits(wall_seconds=3.0, memory_bytes=256 * 1024 * 1024, cpu_seconds=60)
    with SandboxREPL("alpha\nERROR beta\ngamma ERROR\n", limits) as r:
        yield r


@pytest.fixture
def outside() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="rlm-test-outside-") as d:
        path = Path(d)
        (path / "secret.txt").write_text("do-not-read")
        yield path


def test_runs_in_another_process_with_state(repl: SandboxREPL) -> None:
    result = repl.run("import os\nn = context.count('ERROR')\nprint(n, os.getpid())", no_sub)
    n, pid = result.stdout.split()
    assert n == "2"
    assert int(pid) != os.getpid()
    assert repl.run("n + 1", no_sub).stdout.strip() == "3"


def test_sub_calls_go_through_the_parent(repl: SandboxREPL) -> None:
    seen: list[str] = []

    def answer(prompt: str) -> str:
        seen.append(prompt)
        return "pong"

    result = repl.run("r = llm_query('ping ' + context[:5])\nprint(r)", answer)
    assert result.stdout.strip() == "pong"
    assert seen == ["ping alpha"]
    assert result.subcalls == 1


def test_final_and_final_var(repl: SandboxREPL) -> None:
    assert repl.run("FINAL(41 + 1)", no_sub).final == "42"
    assert repl.run("v = 'Oslo'\nFINAL_VAR('v')", no_sub).final == "Oslo"
    missing = repl.run("FINAL_VAR('nope')", no_sub)
    assert missing.final is None
    assert missing.error is not None and "NameError" in missing.error


def test_errors_come_back_as_data(repl: SandboxREPL) -> None:
    result = repl.run("x = 1\n1 / 0", no_sub)
    assert result.error is not None
    assert result.error.startswith("line 2: ZeroDivisionError")
    syntax = repl.run("def broken(:\n", no_sub)
    assert syntax.error is not None and "SyntaxError" in syntax.error
    assert repl.run("raise SystemExit(1)", no_sub).error == "SystemExit is not allowed in the REPL"


def test_network_is_blocked(repl: SandboxREPL) -> None:
    hit = threading.Event()
    bound = bind_probe_port()
    if bound is None:
        pytest.skip("all assigned ports are busy")
    server, port = bound
    server.settimeout(3)

    def accept() -> None:
        try:
            server.accept()
            hit.set()
        except OSError:
            pass

    thread = threading.Thread(target=accept)
    thread.start()
    for code in (
        f"import socket\nsocket.create_connection(('127.0.0.1', {port}), 1)",
        f"import _socket\n_socket.socket().connect(('127.0.0.1', {port}))",
        f"import urllib.request\nurllib.request.urlopen('http://127.0.0.1:{port}')",
    ):
        result = repl.run(code, no_sub)
        assert result.error is not None and "PermissionError" in result.error, code
    thread.join()
    server.close()
    assert not hit.is_set()


def test_files_outside_scratch_are_blocked(repl: SandboxREPL, outside: Path) -> None:
    secret = outside / "secret.txt"
    for code in (
        f"open({str(secret)!r}).read()",
        f"import os\nos.open({str(secret)!r}, os.O_RDONLY)",
        f"open({str(outside / 'w.txt')!r}, 'w').write('x')",
        f"import os\nos.listdir({str(outside)!r})",
        f"import os\nos.remove({str(secret)!r})",
        f"import os\nos.symlink({str(secret)!r}, 'link.txt')",
        "open('../escape.txt', 'w').write('x')",
    ):
        result = repl.run(code, no_sub)
        assert result.error is not None and "PermissionError" in result.error, code
    assert secret.read_text() == "do-not-read"
    assert sorted(p.name for p in outside.iterdir()) == ["secret.txt"]
    ok = repl.run("open('mine.txt', 'w').write('fine')\nprint(open('mine.txt').read())", no_sub)
    assert ok.stdout.strip() == "fine"


def test_processes_and_ctypes_are_blocked(repl: SandboxREPL) -> None:
    for code in (
        "import os\nos.system('true')",
        "import subprocess\nsubprocess.run(['/bin/echo'])",
        "import os\nos.fork()",
        "import os\nos.execv('/bin/echo', ['echo'])",
        "import ctypes",
        "import multiprocessing",
    ):
        result = repl.run(code, no_sub)
        assert result.error is not None and "PermissionError" in result.error, code


def test_time_limit_kills_and_restarts(repl: SandboxREPL) -> None:
    repl.run("keep = 5", no_sub)
    before = repl.child_pid
    result = repl.run("while True:\n    pass", no_sub)
    assert result.killed == "timeout"
    assert result.error is not None and "restarted" in result.error
    assert repl.child_pid != before
    lost = repl.run("keep", no_sub)
    assert lost.error is not None and "NameError" in lost.error
    assert repl.run("len(context)", no_sub).stdout.strip() == "29"


def test_sub_call_time_does_not_count_against_the_cell(repl: SandboxREPL) -> None:
    import time

    def slow(_prompt: str) -> str:
        time.sleep(3.5)
        return "late"

    result = repl.run("print(llm_query('x'))", slow)
    assert result.killed is None
    assert result.stdout.strip() == "late"


def test_memory_limit_kills_and_restarts(repl: SandboxREPL) -> None:
    result = repl.run("s = list(range(12_000_000))", no_sub)
    assert result.killed == "memory"
    assert repl.run("print('back')", no_sub).stdout.strip() == "back"


def test_output_is_capped(repl: SandboxREPL) -> None:
    result = repl.run("print('y' * 50_000)", no_sub)
    assert len(result.stdout) < 21_000
    assert "more characters" in result.stdout


def test_forged_protocol_lines_are_ignored(repl: SandboxREPL) -> None:
    code = (
        "import os\n"
        "for fd in range(3, 12):\n"
        "    try:\n"
        "        os.write(fd, b'not json\\n[1, 2]\\n')\n"
        "    except OSError:\n"
        "        pass\n"
        "print('done')"
    )
    result = repl.run(code, no_sub)
    assert result.stdout.strip() == "done"


def test_close_removes_scratch() -> None:
    r = SandboxREPL("x")
    r.start()
    scratch = r.scratch
    assert (scratch / "context.txt").exists()
    r.close()
    assert not scratch.exists()


def test_require_os_layer_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rlmlab.sandbox.repl.os_layer", lambda: "none")
    with pytest.raises(SandboxError):
        SandboxREPL("x", require_os_layer=True)


@needs_os
def test_os_layer_alone_blocks_without_the_audit_hook(outside: Path) -> None:
    bound = bind_probe_port()
    if bound is None:
        pytest.skip("all assigned ports are busy")
    server, port = bound
    result = os_layer_alone(outside / "secret.txt", outside, port)
    server.close()
    assert result["connect"].startswith("blocked")
    assert result["read_outside"].startswith("blocked")
    assert result["write_outside"].startswith("blocked")
    assert result["fork"].startswith("blocked")
    assert result["write_scratch"] == "allowed"
    assert not (outside / "os-only.txt").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="profile is macOS only")
def test_profile_quotes_paths() -> None:
    from rlmlab.sandbox.policy import Interpreter, seatbelt_profile

    profile = seatbelt_profile(Path('/tmp/a "b"'), Interpreter("/x/py", "/x", "/x/lib"))
    assert '(subpath "/private/tmp/a \\"b\\"")' in profile or '\\"b\\"' in profile
    assert "(deny default)" in profile
