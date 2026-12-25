"""Simple methods that could embarrass the recursive one."""

import re
from collections.abc import Callable, Iterable

from rlmlab.bm25 import BM25, chunk_lines
from rlmlab.llm import CHARS_PER_TOKEN, NUM_CTX, ChatModel, Ledger, Message

ANSWER_SYSTEM = (
    "You answer questions about a text. Use only the text. If the text does not contain the "
    "answer, reply NOT FOUND. Reply with the answer only."
)
MAP_SYSTEM = "You read one part of a long input. Use only this part."
ANSWER_TOKENS = 48
MAP_TOKENS = 64
# Room left for instructions, the question and the reply inside the window.
PAYLOAD_CHARS = int((NUM_CTX - 400) * CHARS_PER_TOKEN)
BM25_CHUNK_CHARS = 750
BM25_TOP_K = 6
MAP_CHUNK_CHARS = PAYLOAD_CHARS
REDUCE_NOTES_CHARS = PAYLOAD_CHARS


def _ask(model: ChatModel, ledger: Ledger, role: str, user: str, system: str, tokens: int) -> str:
    messages: list[Message] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return ledger.call(model, role, messages, tokens).strip()


def truncation(model: ChatModel, text: str, question: str, ledger: Ledger) -> str:
    """Keep the start of the input that fits the window. The text comes first so that
    questions about the same input share a cached prefix."""
    prefix = text[:PAYLOAD_CHARS]
    user = f"Text (the first part of a longer input):\n{prefix}\n\nQuestion: {question}"
    return _ask(model, ledger, "answer", user, ANSWER_SYSTEM, ANSWER_TOKENS)


class Retriever:
    """BM25 over line-aligned chunks. Built once per input and reused across questions."""

    def __init__(self, text: str) -> None:
        self.chunks = chunk_lines(text, BM25_CHUNK_CHARS)
        self.index = BM25(self.chunks)

    def passages(self, question: str) -> list[str]:
        return [self.chunks[i] for i in self.index.top(question, BM25_TOP_K)]


def bm25(model: ChatModel, retriever: Retriever, question: str, ledger: Ledger) -> str:
    joined = "\n---\n".join(retriever.passages(question))
    user = (
        "Text (the passages most related to the question, from a longer input):\n"
        f"{joined}\n\nQuestion: {question}"
    )
    return _ask(model, ledger, "answer", user, ANSWER_SYSTEM, ANSWER_TOKENS)


def map_prompt(index: int, total: int, chunk: str, question: str) -> str:
    return (
        f"Part {index + 1} of {total}:\n{chunk}\n\nQuestion: {question}\n"
        "If this part contains information that helps answer the question, state it briefly "
        "(for a count or a total, give the count or total within this part only). "
        "If it contains nothing relevant, reply NONE."
    )


def is_none(note: str) -> bool:
    return bool(re.match(r"^\W*none\b", note.strip(), re.I))


def map_chunks(text: str) -> list[str]:
    return chunk_lines(text, MAP_CHUNK_CHARS)


def map_one(model: ChatModel, chunks: list[str], i: int, question: str, ledger: Ledger) -> str:
    return _ask(
        model,
        ledger,
        "map",
        map_prompt(i, len(chunks), chunks[i], question),
        MAP_SYSTEM,
        MAP_TOKENS,
    )


def reduce_notes(model: ChatModel, notes: Iterable[str], question: str, ledger: Ledger) -> str:
    kept = [f"- part {i + 1}: {n}" for i, n in enumerate(notes) if not is_none(n)]
    body = "\n".join(kept)[:REDUCE_NOTES_CHARS] or "(no part had relevant information)"
    user = (
        f"Notes from each part of a long input, in order:\n{body}\n\nQuestion: {question}\n"
        "Combine the notes. When the question asks for a count or a total, add up the values "
        "from all parts."
    )
    return _ask(model, ledger, "reduce", user, ANSWER_SYSTEM, ANSWER_TOKENS)


def map_reduce(
    mapper: ChatModel,
    reducer: ChatModel,
    text: str,
    question: str,
    ledger: Ledger,
    cached: Callable[[int], str | None] | None = None,
) -> tuple[str, list[str]]:
    """Map every chunk, then reduce. `cached` lets a resumed run reuse earlier map notes."""
    chunks = map_chunks(text)
    notes = []
    for i in range(len(chunks)):
        note = cached(i) if cached else None
        notes.append(note if note is not None else map_one(mapper, chunks, i, question, ledger))
    return reduce_notes(reducer, notes, question, ledger), notes
