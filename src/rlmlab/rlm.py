"""The recursive language model loop: the root model sees only metadata and REPL output."""

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from rlmlab.llm import NUM_CTX, ChatModel, Ledger, Message, estimate_tokens
from rlmlab.sandbox import Limits, SandboxREPL

SUB_MAX_CHARS = 9000
SYSTEM = f"""You answer a question about a very long text. The text is NOT shown to you. It is \
stored in a Python variable named `context` (a str) inside a Python REPL. You work by writing code.

Each reply must contain exactly one code block:
```python
# your code
```
The code runs in the REPL and you see what it prints (long output is cut). Variables persist \
between turns. The standard library is available, including re.

Also available in the REPL:
- llm_query(prompt) -> str: asks a small language model. It reads at most {SUB_MAX_CHARS} \
characters, so pass it a slice of `context` plus your instruction. You may call it at most \
{{max_subcalls}} times in total.
- FINAL(answer): call this when you know the answer. It ends the task.

Rules:
- Never print the whole context. Print short slices, counts or matches.
- Prefer exact code (re.findall, str.count, loops over context.splitlines()) to search and count.
- If the answer is not in the text, call FINAL("NOT FOUND").
- The final answer is just the value, with no explanation."""

CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
FINAL_TEXT_RE = re.compile(r"^\s*FINAL\((.*)\)\s*$", re.M)
FINAL_VAR_TEXT_RE = re.compile(r"^\s*FINAL_VAR\((.*)\)\s*$", re.M)


@dataclass(frozen=True)
class RLMConfig:
    max_turns: int = 6
    max_subcalls: int = 8
    root_tokens: int = 320
    sub_tokens: int = 160
    output_chars: int = 800
    preview_chars: int = 400
    question_seconds: float = 300.0
    limits: Limits = field(default_factory=Limits)


@dataclass
class RLMRun:
    answer: str | None = None
    turns: int = 0
    code_errors: int = 0
    format_errors: int = 0
    timeouts: int = 0
    memory_kills: int = 0
    crashes: int = 0
    subcalls: int = 0
    subcall_refused_size: int = 0
    subcall_refused_cap: int = 0
    root_overflow: bool = False
    time_stop: bool = False
    depth: int = 0
    stop: str = ""
    sandbox_layer: str = ""
    transcript: list[dict[str, Any]] = field(default_factory=list)

    def counters(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("transcript")
        return data


def extract_code(reply: str) -> str | None:
    blocks = CODE_RE.findall(reply)
    return blocks[0] if blocks else None


def text_final(reply: str) -> tuple[str, str] | None:
    """FINAL(...) or FINAL_VAR(...) written outside a code block."""
    outside = CODE_RE.sub("", reply)
    if m := FINAL_VAR_TEXT_RE.search(outside):
        return ("var", m.group(1).strip().strip("'\""))
    if m := FINAL_TEXT_RE.search(outside):
        return ("value", m.group(1).strip().strip("'\""))
    return None


def first_message(question: str, context: str, preview_chars: int) -> str:
    lines = context.count("\n") + 1
    return (
        f"Question: {question}\n\n`context` has {len(context):,} characters and {lines:,} lines. "
        f"Its first {preview_chars} characters are:\n{context[:preview_chars]}"
    )


def _fit(messages: list[Message], reserve: int) -> bool:
    """Drop the oldest REPL outputs until the conversation fits the window."""
    budget = NUM_CTX - reserve
    for m in messages[2:]:
        if estimate_tokens(messages) <= budget:
            return True
        if m["role"] == "user" and not m["content"].startswith("[earlier output removed"):
            m["content"] = "[earlier output removed to save space]"
    return estimate_tokens(messages) <= budget


def run_rlm(
    root: ChatModel,
    sub: ChatModel,
    context: str,
    question: str,
    ledger: Ledger,
    config: RLMConfig | None = None,
    require_os_layer: bool = True,
) -> RLMRun:
    cfg = config or RLMConfig()
    run = RLMRun()
    started = time.monotonic()
    system = SYSTEM.replace("{max_subcalls}", str(cfg.max_subcalls))
    messages: list[Message] = [
        {"role": "system", "content": system},
        {"role": "user", "content": first_message(question, context, cfg.preview_chars)},
    ]

    def on_llm_query(prompt: str) -> str:
        if len(prompt) > SUB_MAX_CHARS:
            run.subcall_refused_size += 1
            event = {"event": "subcall_refused", "reason": "size", "chars": len(prompt)}
            run.transcript.append(event)
            return (
                f"ERROR: the prompt has {len(prompt)} characters; llm_query accepts at most "
                f"{SUB_MAX_CHARS}. Pass a smaller slice."
            )
        if run.subcalls >= cfg.max_subcalls:
            run.subcall_refused_cap += 1
            run.transcript.append({"event": "subcall_refused", "reason": "cap"})
            return f"ERROR: llm_query limit reached ({cfg.max_subcalls} calls). Use code instead."
        run.subcalls += 1
        run.depth = 1
        sub_messages: list[Message] = [
            {"role": "system", "content": "Answer using only the text given. Be brief."},
            {"role": "user", "content": prompt},
        ]
        text = ledger.call(sub, "sub", sub_messages, cfg.sub_tokens)
        run.transcript.append({"event": "subcall", "prompt_head": prompt[:300], "reply": text})
        return text

    with SandboxREPL(context, cfg.limits, require_os_layer=require_os_layer) as repl:
        run.sandbox_layer = repl.layer
        for turn in range(cfg.max_turns):
            if time.monotonic() - started > cfg.question_seconds:
                run.time_stop, run.stop = True, "time_limit"
                break
            if turn == cfg.max_turns - 1:
                messages[-1]["content"] += "\n\nThis is your last turn: call FINAL(answer) now."
            if not _fit(messages, cfg.root_tokens + 64):
                run.root_overflow, run.stop = True, "root_overflow"
                break
            reply = ledger.call(root, "root", messages, cfg.root_tokens)
            run.turns += 1
            messages.append({"role": "assistant", "content": reply})
            run.transcript.append({"event": "root", "turn": turn + 1, "reply": reply})
            code = extract_code(reply)
            if code is None:
                final = text_final(reply)
                if final and final[0] == "value":
                    run.answer, run.stop = final[1], "final_text"
                    break
                if final and final[0] == "var":
                    code = f"FINAL_VAR({final[1]!r})"
                else:
                    run.format_errors += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": "Reply with one ```python code block, or call "
                            "FINAL(answer) inside one.",
                        }
                    )
                    continue
            result = repl.run(code, on_llm_query)
            run.timeouts += result.killed == "timeout"
            run.memory_kills += result.killed == "memory"
            run.crashes += result.killed == "crash"
            run.code_errors += result.error is not None
            run.transcript.append(
                {
                    "event": "exec",
                    "stdout": result.stdout[:2000],
                    "error": result.error,
                    "killed": result.killed,
                    "final": result.final,
                    "code_seconds": round(result.code_seconds, 3),
                }
            )
            if result.final is not None:
                run.answer, run.stop = result.final, "final_code"
                break
            if result.final is None and (final := text_final(reply)) and final[0] == "value":
                run.answer, run.stop = final[1], "final_text"
                break
            out = result.stdout
            if len(out) > cfg.output_chars:
                out = out[: cfg.output_chars] + f"\n[... cut, {len(result.stdout)} characters]"
            parts = [f"Output:\n{out}" if out.strip() else "Output: (nothing printed)"]
            if result.error:
                parts.append(f"Error:\n{result.error}")
            parts.append(f"(llm_query calls used: {run.subcalls} of {cfg.max_subcalls})")
            messages.append({"role": "user", "content": "\n".join(parts)})
        else:
            run.stop = "turn_limit"
    if not run.stop:
        run.stop = "turn_limit"
    return run
