"""Turns a free-text answer into correct or one of four kinds of wrong."""

import re
from dataclasses import dataclass

from rlmlab.haystack import CITIES, STATUSES
from rlmlab.tasks import Question

NOT_FOUND_RE = re.compile(
    r"not[\s_-]*found|not (present|mentioned|available|included|listed|in the (text|input|context|"
    r"document|data))|no (such|record|information|mention|matching|entry|data)|"
    r"does(n't| not) (exist|appear|contain|mention|include)|"
    r"(cannot|can't|could not|couldn't|unable to) (be )?(find|found|locate|determine)|"
    r"\bunknown\b|^\s*none\.?\s*$",
    re.I,
)
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Grade:
    correct: bool
    outcome: str  # correct | wrong | said_not_found | hallucinated | no_answer


def says_not_found(answer: str) -> bool:
    return bool(NOT_FOUND_RE.search(answer))


def _numbers(answer: str) -> list[float]:
    out = []
    for token in NUMBER_RE.findall(answer):
        try:
            out.append(float(token.replace(",", "")))
        except ValueError:
            continue
    return out


def _matches(question: Question, answer: str) -> bool:
    gold = question.gold
    if question.answer_type == "int":
        nums = _numbers(answer)
        return bool(nums) and nums[0] == float(gold)
    if question.answer_type == "money":
        nums = _numbers(answer)
        return bool(nums) and abs(nums[0] - float(gold)) < 0.006
    if question.answer_type == "code":
        codes = re.findall(r"(?<!\d)\d{4}(?!\d)", answer)
        return bool(codes) and codes[0] == gold
    vocabulary = CITIES if gold in CITIES else tuple(s for s, _ in STATUSES)
    found = {w for w in vocabulary if re.search(rf"\b{re.escape(w)}\b", answer, re.I)}
    return found == {gold}


def grade(question: Question, answer: str | None) -> Grade:
    text = (answer or "").strip()
    if not text:
        return Grade(False, "no_answer")
    if question.answer_type == "absent":
        if says_not_found(text):
            return Grade(True, "correct")
        return Grade(False, "hallucinated")
    if _matches(question, text):
        return Grade(True, "correct")
    if says_not_found(text):
        return Grade(False, "said_not_found")
    return Grade(False, "wrong")
