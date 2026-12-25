"""The frozen test set: three inputs of growing size and a separate development input."""

import json
from functools import cache
from pathlib import Path
from typing import Any

from rlmlab.haystack import Haystack, generate
from rlmlab.tasks import Question, build_questions

# name: (seed, target characters). Token sizes are measured, see results/calibration.json.
HAYSTACKS: dict[str, tuple[int, int]] = {
    "dev": (909, 150_000),
    "h050k": (101, 150_000),
    "h250k": (202, 750_000),
    "h1m": (303, 3_000_000),
}
TEST = ("h050k", "h250k", "h1m")
DEV = ("dev",)
KIND_ORDER = ("fact", "aggregate", "multihop", "absent")


@cache
def haystack(name: str) -> Haystack:
    seed, chars = HAYSTACKS[name]
    return generate(name, seed, chars)


def questions(names: tuple[str, ...]) -> list[Question]:
    """Interleaved so that any prefix of the list covers kinds and sizes evenly:
    first variant of every kind on every input, then the second variants."""
    per = {n: build_questions(haystack(n), HAYSTACKS[n][0] + 1) for n in names}
    ordered: list[Question] = []
    for round_ in range(2):
        for n in names:
            for kind in KIND_ORDER:
                ordered.append([q for q in per[n] if q.kind == kind][round_])
    return ordered


def describe(names: tuple[str, ...]) -> dict[str, Any]:
    return {
        "haystacks": {
            n: {
                "seed": HAYSTACKS[n][0],
                "chars": len(haystack(n).text),
                "lines": haystack(n).text.count("\n"),
                "sha256": haystack(n).sha256,
            }
            for n in names
        },
        "questions": [q.model_dump() for q in questions(names)],
    }


def write(path: Path, names: tuple[str, ...]) -> dict[str, Any]:
    data = describe(names)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return data
