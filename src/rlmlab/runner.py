"""Resumable evaluation: one raw row per question, appended as soon as it is known."""

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rlmlab import baselines, reference
from rlmlab.grading import grade
from rlmlab.llm import CallRecord, ChatModel, Ledger
from rlmlab.rlm import RLMConfig, run_rlm
from rlmlab.tasks import Question
from rlmlab.testset import haystack

log = logging.getLogger(__name__)
METHODS = ("reference", "truncation", "bm25", "mapreduce", "rlm")


@dataclass(frozen=True)
class RunSpec:
    method: str
    root: ChatModel
    sub: ChatModel

    @property
    def slug(self) -> str:
        short = self.sub.name.split(":")[0]
        if self.method == "rlm":
            return f"rlm-sub-{short}"
        if self.method == "mapreduce":
            return f"mapreduce-map-{short}"
        return self.method


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


def _row(spec: RunSpec, q: Question, answer: str | None, ledger: Ledger) -> dict[str, Any]:
    g = grade(q, answer)
    return {
        "qid": q.qid,
        "method": spec.slug,
        "haystack": q.haystack,
        "kind": q.kind,
        "variant": q.variant,
        "gold": q.gold,
        "answer": answer,
        "correct": g.correct,
        "outcome": g.outcome,
        "root_model": spec.root.name if spec.method != "reference" else None,
        "sub_model": spec.sub.name if spec.method in {"rlm", "mapreduce"} else None,
        "load_avg_1m": round(os.getloadavg()[0], 2),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **ledger.summary(),
    }


class Runner:
    def __init__(self, spec: RunSpec, out_dir: Path, budget_seconds: float) -> None:
        self.spec = spec
        self.out_dir = out_dir
        self.raw = out_dir / "raw" / f"{spec.slug}.jsonl"
        self.deadline = time.monotonic() + budget_seconds
        self.require_os_layer = spec.root.name != "scripted"

    def out_of_time(self) -> bool:
        return time.monotonic() > self.deadline

    def run(self, qs: list[Question]) -> bool:
        """Answer every question not yet in the raw file. True when all are done."""
        done = {r["qid"] for r in read_rows(self.raw)}
        todo = [q for q in qs if q.qid not in done]
        if self.spec.method == "mapreduce":
            return self._mapreduce(todo)
        retrievers: dict[str, baselines.Retriever] = {}
        # Truncation shares a cached prefix per input, so group its questions by input.
        if self.spec.method == "truncation":
            todo.sort(key=lambda q: q.haystack)
        for q in todo:
            if self.out_of_time():
                return False
            text = haystack(q.haystack).text
            ledger = Ledger()
            extra: dict[str, Any] = {}
            if self.spec.method == "reference":
                answer: str | None = reference.answer(q.text, text)
            elif self.spec.method == "truncation":
                answer = baselines.truncation(self.spec.root, text, q.text, ledger)
            elif self.spec.method == "bm25":
                if q.haystack not in retrievers:
                    retrievers[q.haystack] = baselines.Retriever(text)
                answer = baselines.bm25(self.spec.root, retrievers[q.haystack], q.text, ledger)
            else:
                answer, extra = self._rlm(q, text, ledger)
            row = _row(self.spec, q, answer, ledger) | extra
            _append(self.raw, row)
            log.info(
                "%s %s correct=%s calls=%s", self.spec.slug, q.qid, row["correct"], row["calls"]
            )
        return True

    def _rlm(self, q: Question, text: str, ledger: Ledger) -> tuple[str | None, dict[str, Any]]:
        run = run_rlm(
            self.spec.root,
            self.spec.sub,
            text,
            q.text,
            ledger,
            RLMConfig(),
            require_os_layer=self.require_os_layer,
        )
        rel = Path("transcripts") / self.spec.slug / f"{q.qid}.json"
        path = self.out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"question": q.model_dump(), "events": run.transcript, "calls": ledger.records()},
                indent=1,
            )
            + "\n"
        )
        return run.answer, {"rlm": run.counters(), "transcript": str(rel)}

    def _mapreduce(self, todo: list[Question]) -> bool:
        """Chunk-major order: every question meets a chunk while its prefix is still cached."""
        maps_path = self.raw.with_suffix(".maps.jsonl")
        notes: dict[tuple[str, int], dict[str, Any]] = {
            (r["qid"], r["chunk"]): r for r in read_rows(maps_path)
        }
        for name in sorted({q.haystack for q in todo}):
            group = [q for q in todo if q.haystack == name]
            chunks = baselines.map_chunks(haystack(name).text)
            for i in range(len(chunks)):
                for q in group:
                    if (q.qid, i) in notes:
                        continue
                    if self.out_of_time():
                        return False
                    ledger = Ledger()
                    note = baselines.map_one(self.spec.sub, chunks, i, q.text, ledger)
                    row = {"qid": q.qid, "chunk": i, "note": note, "call": ledger.records()[0]}
                    _append(maps_path, row)
                    notes[(q.qid, i)] = row
            for q in group:
                if self.out_of_time():
                    return False
                ledger = Ledger()
                for i in range(len(chunks)):
                    ledger.calls.append(CallRecord(**notes[(q.qid, i)]["call"]))
                q_notes = [str(notes[(q.qid, i)]["note"]) for i in range(len(chunks))]
                answer = baselines.reduce_notes(self.spec.root, q_notes, q.text, ledger)
                kept = sum(not baselines.is_none(n) for n in q_notes)
                row = _row(self.spec, q, answer, ledger) | {
                    "chunks": len(chunks),
                    "notes_kept": kept,
                }
                _append(self.raw, row)
        return True


def make_models(backend: str, root: str, sub: str) -> tuple[ChatModel, ChatModel]:
    if backend == "scripted":
        from rlmlab.scripted import ScriptedModel

        return ScriptedModel(), ScriptedModel()
    from rlmlab.llm import OllamaModel

    return OllamaModel(root), OllamaModel(sub)
