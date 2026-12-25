"""Builds results/RESULTS.md and the README results block from the raw rows alone."""

import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from rlmlab.runner import read_rows
from rlmlab.stats import mcnemar_exact, wilson

KINDS = ("fact", "aggregate", "multihop", "absent")
ORDER = (
    "reference",
    "truncation",
    "bm25",
    "mapreduce-map-llama3.2",
    "rlm-sub-llama3.2",
    "rlm-sub-qwen2.5-coder",
)
LABELS = {
    "reference": "Python script per task kind (upper reference, no model)",
    "truncation": "Truncation to the window",
    "bm25": "BM25 top-6 chunks",
    "mapreduce-map-llama3.2": "Map-reduce (llama3.2 map, qwen reduce)",
    "rlm-sub-llama3.2": "RLM (qwen root, llama3.2 sub-calls)",
    "rlm-sub-qwen2.5-coder": "RLM (qwen root, qwen sub-calls)",
}
START, END = "<!-- results:start -->", "<!-- results:end -->"


def load(results: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    testset = json.loads((results / "testset.json").read_text())
    rows: dict[str, list[dict[str, Any]]] = {}
    for path in sorted((results / "raw").glob("*.jsonl")):
        if path.name.endswith(".maps.jsonl"):
            continue
        rows[path.stem] = read_rows(path)
    return testset["questions"], rows


def _pct(k: int, n: int) -> str:
    if n == 0:
        return "not yet run"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def _cell(k: int, n: int) -> str:
    return f"{k}/{n}" if n else "-"


def failure_class(row: dict[str, Any]) -> str:
    """A coarse class read from counters; the README adds what reading transcripts showed."""
    if row["correct"]:
        return "correct"
    r = row.get("rlm") or {}
    if r:
        if r.get("stop") in {"turn_limit", "time_limit", "root_overflow"} and not row["answer"]:
            return f"no answer ({r['stop'].replace('_', ' ')})"
        if r.get("subcall_refused_cap") or r.get("timeouts") or r.get("memory_kills"):
            return "runaway (sub-call cap, time or memory kill)"
    if row["outcome"] == "hallucinated":
        return "gave a value for an absent fact"
    if row["outcome"] == "said_not_found":
        return "said not found, but the answer is there"
    if row["outcome"] == "no_answer":
        return "no answer"
    return "wrong value"


def _methods(rows: dict[str, list[dict[str, Any]]]) -> list[str]:
    known = [m for m in ORDER if m in rows]
    return known + sorted(m for m in rows if m not in ORDER)


def build(results: Path) -> str:
    questions, rows = load(results)
    total = len(questions)
    kinds_of = {q["qid"]: q["kind"] for q in questions}
    lines = [
        f"Test set: {total} questions over 3 synthetic inputs. Window: 4,096 tokens for every "
        "model call. Models: qwen2.5-coder 7B and llama3.2 3B through Ollama, greedy decoding. "
        "Accuracy cells are k/n = % [95% Wilson interval]. Rows with n below the test-set size "
        "are partial runs.",
        "",
        "| Method | Accuracy (all) | Calls / question | Prompt tokens evaluated / q | "
        "Generated tokens / q |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m in _methods(rows):
        rs = [r for r in rows[m] if r["qid"] in kinds_of]
        k = sum(r["correct"] for r in rs)
        calls = f"{mean(r['calls'] for r in rs):.1f}" if rs else "-"
        pt = f"{mean(r['prompt_tokens'] for r in rs):,.0f}" if rs else "-"
        gt = f"{mean(r['completion_tokens'] for r in rs):,.0f}" if rs else "-"
        lines.append(f"| {LABELS.get(m, m)} | {_pct(k, len(rs))} | {calls} | {pt} | {gt} |")
    lines += ["", "Accuracy by task kind (correct / run):", ""]
    lines.append("| Method | " + " | ".join(KINDS) + " |")
    lines.append("| --- |" + " --- |" * len(KINDS))
    for m in _methods(rows):
        cells = []
        for kind in KINDS:
            rs = [r for r in rows[m] if kinds_of.get(r["qid"]) == kind]
            cells.append(_cell(sum(r["correct"] for r in rs), len(rs)))
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + " |")
    sizes = sorted(
        {q["haystack"] for q in questions},
        key=lambda h: ("h050k", "h250k", "h1m").index(h) if h in ("h050k", "h250k", "h1m") else 9,
    )
    lines += ["", "Accuracy by input (correct / run):", ""]
    lines.append("| Method | " + " | ".join(sizes) + " |")
    lines.append("| --- |" + " --- |" * len(sizes))
    for m in _methods(rows):
        cells = []
        for h in sizes:
            rs = [r for r in rows[m] if r["haystack"] == h and r["qid"] in kinds_of]
            cells.append(_cell(sum(r["correct"] for r in rs), len(rs)))
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + " |")
    lines += _paired(rows, kinds_of)
    lines += _rlm_section(rows, kinds_of)
    lines += _failures(rows, kinds_of)
    return "\n".join(lines) + "\n"


def _paired(rows: dict[str, list[dict[str, Any]]], kinds_of: dict[str, str]) -> list[str]:
    rlms = [m for m in _methods(rows) if m.startswith("rlm")]
    others = [m for m in _methods(rows) if not m.startswith("rlm")]
    out = ["", "Paired comparison on the questions both methods ran (exact McNemar test):", ""]
    out.append("| RLM run | Other method | Shared | Both right | Only RLM | Only other | p |")
    out.append("| --- | --- | --- | --- | --- | --- | --- |")
    for a in rlms:
        ra = {r["qid"]: r["correct"] for r in rows[a] if r["qid"] in kinds_of}
        for b in others + [x for x in rlms if x != a]:
            rb = {r["qid"]: r["correct"] for r in rows[b] if r["qid"] in kinds_of}
            shared = sorted(set(ra) & set(rb))
            if not shared:
                continue
            both = sum(ra[q] and rb[q] for q in shared)
            only_a = sum(ra[q] and not rb[q] for q in shared)
            only_b = sum(rb[q] and not ra[q] for q in shared)
            p = mcnemar_exact(only_a, only_b)
            out.append(f"| {a} | {b} | {len(shared)} | {both} | {only_a} | {only_b} | {p:.3f} |")
    return out


def _rlm_section(rows: dict[str, list[dict[str, Any]]], kinds_of: dict[str, str]) -> list[str]:
    out = ["", "RLM behaviour (counts over questions run):", ""]
    out.append(
        "| Run | n | Root turns (mean) | Used sub-calls | Sub-calls (mean) | Depth reached | "
        "Cells with code errors | Code errors (total) | Time kills | Memory kills | "
        "Sub-call cap hit | Oversized sub-call refused | No final answer |"
    )
    out.append("| --- |" + " --- |" * 12)
    for m in _methods(rows):
        rs = [r for r in rows[m] if r.get("rlm") and r["qid"] in kinds_of]
        if not rs:
            continue
        c = [r["rlm"] for r in rs]
        out.append(
            f"| {m} | {len(rs)} | {mean(x['turns'] for x in c):.1f} | "
            f"{sum(x['subcalls'] > 0 for x in c)} | {mean(x['subcalls'] for x in c):.1f} | "
            f"max {max(x['depth'] for x in c)} | {sum(x['code_errors'] > 0 for x in c)} | "
            f"{sum(x['code_errors'] for x in c)} | {sum(x['timeouts'] for x in c)} | "
            f"{sum(x['memory_kills'] for x in c)} | "
            f"{sum(x['subcall_refused_cap'] > 0 for x in c)} | "
            f"{sum(x['subcall_refused_size'] for x in c)} | "
            f"{sum(r['answer'] is None for r in rs)} |"
        )
    return out


def _failures(rows: dict[str, list[dict[str, Any]]], kinds_of: dict[str, str]) -> list[str]:
    out = ["", "Failure classes (all wrong answers, by method):", ""]
    for m in _methods(rows):
        counts: dict[str, int] = {}
        for r in rows[m]:
            if r["qid"] in kinds_of and not r["correct"]:
                key = failure_class(r)
                counts[key] = counts.get(key, 0) + 1
        if counts:
            parts = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1]))
            out.append(f"- {LABELS.get(m, m)}: {parts}")
    return out


def update_readme(readme: Path, block: str) -> bool:
    text = readme.read_text()
    if START not in text or END not in text:
        return False
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    readme.write_text(pattern.sub(lambda _m: f"{START}\n{block}{END}", text))
    return True
