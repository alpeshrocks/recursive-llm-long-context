"""Model clients. Every call is recorded so cost is counted in calls and tokens, not seconds."""

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import httpx

# Every model call in this project, root or sub-call or baseline, gets the same window.
NUM_CTX = 4096
# Planning constant for fitting text into the window. The measured ratio for this text is
# in results/calibration.json and must stay above it, so payloads never overflow.
CHARS_PER_TOKEN = 2.5

Message = dict[str, str]


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    done_reason: str = ""


@dataclass
class CallRecord:
    model: str
    role: str
    prompt_chars: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    done_reason: str


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[Message], max_tokens: int) -> Reply: ...


@dataclass
class Ledger:
    """All calls made while answering one question."""

    calls: list[CallRecord] = field(default_factory=list)

    def call(self, model: ChatModel, role: str, messages: list[Message], max_tokens: int) -> str:
        reply = model.chat(messages, max_tokens)
        self.calls.append(
            CallRecord(
                model=model.name,
                role=role,
                prompt_chars=sum(len(m["content"]) for m in messages),
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                seconds=round(reply.seconds, 3),
                done_reason=reply.done_reason,
            )
        )
        return reply.text

    def summary(self) -> dict[str, Any]:
        by_role: dict[str, int] = {}
        for c in self.calls:
            by_role[c.role] = by_role.get(c.role, 0) + 1
        return {
            "calls": len(self.calls),
            "calls_by_role": by_role,
            "prompt_chars": sum(c.prompt_chars for c in self.calls),
            "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
            "completion_tokens": sum(c.completion_tokens for c in self.calls),
            "model_seconds": round(sum(c.seconds for c in self.calls), 2),
        }

    def records(self) -> list[dict[str, Any]]:
        return [asdict(c) for c in self.calls]


def estimate_tokens(messages: list[Message]) -> int:
    return int(sum(len(m["content"]) + 12 for m in messages) / CHARS_PER_TOKEN)


class OllamaModel:
    """Greedy decoding at a fixed seed and a fixed 4,096-token window."""

    def __init__(
        self,
        name: str,
        host: str = "http://127.0.0.1:11434",
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = name
        self._client = httpx.Client(base_url=host, timeout=timeout, transport=transport)

    def chat(self, messages: list[Message], max_tokens: int) -> Reply:
        started = time.monotonic()
        response = self._client.post(
            "/api/chat",
            json={
                "model": self.name,
                "messages": messages,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "num_ctx": NUM_CTX,
                    "num_predict": max_tokens,
                    "temperature": 0,
                    "seed": 0,
                },
            },
        )
        response.raise_for_status()
        body = response.json()
        return Reply(
            text=str(body.get("message", {}).get("content", "")),
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            seconds=time.monotonic() - started,
            done_reason=str(body.get("done_reason", "")),
        )

    def available(self) -> bool:
        try:
            tags = self._client.get("/api/tags", timeout=5).json()
        except (httpx.HTTPError, ValueError):
            return False
        return any(m.get("name") == self.name for m in tags.get("models", []))
