import json
import re
from pathlib import Path

import pytest

from rlmlab import reference, testset
from rlmlab.grading import grade, says_not_found
from rlmlab.haystack import generate
from rlmlab.tasks import NOT_FOUND, Question, build_questions

ROOT = Path(__file__).resolve().parents[1]


def test_generation_is_deterministic_and_sized() -> None:
    a = generate("x", 5, 40_000)
    b = generate("x", 5, 40_000)
    assert a.text == b.text
    assert 40_000 <= len(a.text) < 40_400
    assert generate("x", 6, 40_000).text != a.text


def test_ids_are_unique_and_rendered() -> None:
    h = generate("x", 11, 60_000)
    for cid, c in h.customers.items():
        assert h.text.count(f"RECORD customer id={cid} ") == 1
        assert f'name="{c.name}"' in h.text
    for oid in h.orders:
        assert h.text.count(f"RECORD order id={oid} ") == 1
    for vid, code in h.vaults.items():
        assert h.text.count(f"vault {vid} is {code}.") == 1
    assert len({c.name for c in h.customers.values()}) == len(h.customers)


def test_log_counts_match_text() -> None:
    h = generate("x", 12, 50_000)
    for (svc, level), n in h.log_counts.items():
        assert len(re.findall(rf"svc={svc} level={level}\b", h.text)) == n


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_reference_recovers_every_gold_label(seed: int) -> None:
    h = generate("p", seed, 45_000)
    for q in build_questions(h, seed):
        assert reference.answer(q.text, h.text) == q.gold, q.qid


def test_absent_ids_occur_nowhere() -> None:
    h = generate("x", 3, 45_000)
    for q in build_questions(h, 9):
        if q.kind == "absent":
            ident = re.search(r"(?:vault|customer) (\S+?)[ ?]", q.text)
            assert ident is not None
            assert ident.group(1) not in h.text


def test_questions_are_interleaved_for_partial_runs() -> None:
    qs = testset.questions(("dev",))
    assert [q.kind for q in qs[:4]] == ["fact", "aggregate", "multihop", "absent"]
    assert len({q.qid for q in qs}) == 8


def test_frozen_testset_matches_generator() -> None:
    """The committed test set must be exactly what the seeds produce."""
    frozen = json.loads((ROOT / "results" / "testset.json").read_text())
    assert frozen == testset.describe(testset.TEST)


def _q(gold: str, atype: str) -> Question:
    return Question(
        qid="t", haystack="h", kind="fact", variant="v", text="?", gold=gold, answer_type=atype
    )


@pytest.mark.parametrize(
    ("gold", "atype", "answer", "outcome"),
    [
        ("Lisbon", "text", "Lisbon", "correct"),
        ("Lisbon", "text", "The customer lives in lisbon.", "correct"),
        ("Lisbon", "text", "Lisbon or Oslo", "wrong"),
        ("Lisbon", "text", "Oslo", "wrong"),
        ("Lisbon", "text", "NOT FOUND", "said_not_found"),
        ("SHIPPED", "text", "shipped", "correct"),
        ("1234", "code", "The code is 1234.", "correct"),
        ("1234", "code", "12345", "wrong"),
        ("17", "int", "17", "correct"),
        ("1532", "int", "1,532 lines", "correct"),
        ("17", "int", "There are 18", "wrong"),
        ("120.50", "money", "$120.5", "correct"),
        ("120.50", "money", "120.56", "wrong"),
        (NOT_FOUND, "absent", "NOT FOUND", "correct"),
        (NOT_FOUND, "absent", "The text does not mention that vault.", "correct"),
        (NOT_FOUND, "absent", "4821", "hallucinated"),
        ("17", "int", "", "no_answer"),
        ("17", "int", None, "no_answer"),
    ],
)
def test_grading(gold: str, atype: str, answer: str | None, outcome: str) -> None:
    assert grade(_q(gold, atype), answer).outcome == outcome


def test_not_found_phrases() -> None:
    assert says_not_found("not_found")
    assert says_not_found("None")
    assert not says_not_found("Lisbon")
    assert not says_not_found("Noneson")
