"""Measures characters per token for each kind of line, for both models."""

import os
import re
from typing import Any

from rlmlab.llm import CHARS_PER_TOKEN, ChatModel, Message
from rlmlab.testset import haystack

SAMPLE_CHARS = 2400


def samples() -> dict[str, str]:
    lines = haystack("dev").text.splitlines()
    kinds = {
        "log": [x for x in lines if re.match(r"^\d{4}-", x)],
        "record": [x for x in lines if x.startswith("RECORD")],
        "memo": [x for x in lines if x.startswith("MEMO")],
    }
    out = {}
    for kind, rows in kinds.items():
        text = ""
        for row in rows:
            if len(text) + len(row) + 1 > SAMPLE_CHARS:
                break
            text += row + "\n"
        out[kind] = text
    return out


def _tokens(model: ChatModel, text: str) -> tuple[int, float, int]:
    messages: list[Message] = [{"role": "user", "content": text}]
    reply = model.chat(messages, 1)
    return reply.prompt_tokens, reply.seconds, reply.completion_tokens


def calibrate(models: list[ChatModel]) -> dict[str, Any]:
    """Characters divided by all prompt tokens, chat template included. That is a lower
    bound on the true ratio whether or not Ollama reused a cached template prefix, so a
    payload sized with it cannot overflow the window."""
    result: dict[str, Any] = {
        "planning_chars_per_token": CHARS_PER_TOKEN,
        "load_avg_1m_start": round(os.getloadavg()[0], 2),
        "machine_shared": True,
        "models": {},
    }
    texts = samples()
    for model in models:
        entry: dict[str, Any] = {"kinds": {}}
        for kind, text in texts.items():
            tokens, seconds, _ = _tokens(model, text)
            entry["kinds"][kind] = {
                "chars": len(text),
                "prompt_tokens": tokens,
                "chars_per_token": round(len(text) / max(1, tokens), 3),
                "prompt_tokens_per_second": round(tokens / seconds, 1) if seconds else None,
            }
        ratios = [v["chars_per_token"] for v in entry["kinds"].values()]
        entry["min_chars_per_token"] = min(ratios)
        entry["fits_planning_constant"] = min(ratios) >= CHARS_PER_TOKEN
        result["models"][model.name] = entry
    result["load_avg_1m_end"] = round(os.getloadavg()[0], 2)
    return result
