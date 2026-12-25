import pytest

from rlmlab import baselines
from rlmlab.bm25 import BM25, chunk_lines, tokenize
from rlmlab.haystack import generate
from rlmlab.llm import NUM_CTX, Ledger
from rlmlab.scripted import ScriptedModel
from rlmlab.stats import mcnemar_exact, wilson
from rlmlab.tasks import build_questions


@pytest.mark.parametrize("size", [1, 7, 50, 300])
def test_chunks_respect_size_and_keep_lines(size: int) -> None:
    text = "\n".join(f"line {i} " + "x" * (i % 37) for i in range(200))
    chunks = chunk_lines(text, size)
    assert all(len(c) <= size for c in chunks)
    if size >= 50:
        assert "\n".join(chunks) == text


def test_tokenize_keeps_ids_whole() -> None:
    assert tokenize("Customer C-48213 at WH-07") == [
        "customer",
        "c-48213",
        "c",
        "48213",
        "at",
        "wh-07",
        "wh",
        "07",
    ]


def test_bm25_ranks_the_exact_id_first() -> None:
    docs = ["alpha beta", "record C-11111 city Oslo", "record C-22222 city Perth", "gamma"]
    index = BM25(docs)
    assert index.top("Where does customer C-22222 live?", 1) == [2]
    assert index.top("x", 2) == [0, 1]


def test_wilson_known_values() -> None:
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_mcnemar() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert mcnemar_exact(3, 3) == 1.0


def test_truncation_payload_fits_window() -> None:
    assert baselines.PAYLOAD_CHARS / 2.5 + 400 <= NUM_CTX


def test_baselines_with_the_scripted_reader() -> None:
    h = generate("b", 21, 80_000)
    qs = {q.variant: q for q in build_questions(h, 3)}
    model = ScriptedModel()
    ledger = Ledger()
    count = qs["error_count"]
    answer, notes = baselines.map_reduce(model, model, h.text, count.text, ledger)
    assert answer == count.gold
    assert len(notes) == len(baselines.map_chunks(h.text))
    assert ledger.summary()["calls_by_role"] == {"map": len(notes), "reduce": 1}
    retriever = baselines.Retriever(h.text)
    assert baselines.bm25(model, retriever, qs["city"].text, Ledger()) == qs["city"].gold
    # Truncation only sees the start, so a total over the whole input comes out short.
    assert baselines.truncation(model, h.text, count.text, Ledger()) != count.gold


def test_map_reduce_reuses_cached_notes() -> None:
    h = generate("b", 22, 30_000)
    q = build_questions(h, 1)[0]
    model = ScriptedModel()
    ledger = Ledger()
    answer, _ = baselines.map_reduce(model, model, h.text, q.text, ledger, cached=lambda i: "NONE")
    assert ledger.summary()["calls_by_role"] == {"reduce": 1}
    assert answer == "NOT FOUND"
    assert baselines.is_none(" none.") and not baselines.is_none("Nonesuch 4")
