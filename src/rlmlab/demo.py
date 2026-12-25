"""Offline demo: every method on a small input with the scripted model. No Ollama needed."""

from rlmlab import baselines, reference
from rlmlab.grading import grade
from rlmlab.haystack import generate
from rlmlab.llm import Ledger
from rlmlab.rlm import run_rlm
from rlmlab.scripted import ScriptedModel
from rlmlab.tasks import build_questions


def run_demo(chars: int = 60_000, seed: int = 7) -> str:
    h = generate("demo", seed, chars)
    qs = build_questions(h, seed + 1)
    model = ScriptedModel()
    retriever = baselines.Retriever(h.text)
    methods = ("reference", "truncation", "bm25", "mapreduce", "rlm")
    score = dict.fromkeys(methods, 0)
    calls = dict.fromkeys(methods, 0)
    lines = [
        f"Input: {len(h.text):,} characters, {h.text.count(chr(10)):,} lines (seed {seed}).",
        "Model: scripted stand-in (reads perfectly what it is shown). Not a language model.",
        "",
        f"{'question':<16}{'gold':<12}" + "".join(f"{m:<12}" for m in methods),
    ]
    example = None
    for q in qs:
        answers: dict[str, str | None] = {}
        for m in methods:
            ledger = Ledger()
            if m == "reference":
                answers[m] = reference.answer(q.text, h.text)
            elif m == "truncation":
                answers[m] = baselines.truncation(model, h.text, q.text, ledger)
            elif m == "bm25":
                answers[m] = baselines.bm25(model, retriever, q.text, ledger)
            elif m == "mapreduce":
                answers[m], _ = baselines.map_reduce(model, model, h.text, q.text, ledger)
            else:
                run = run_rlm(model, model, h.text, q.text, ledger, require_os_layer=False)
                answers[m] = run.answer
                if example is None and run.subcalls:
                    example = (q.text, run)
            score[m] += grade(q, answers[m]).correct
            calls[m] += len(ledger.calls)
        row = f"{q.variant:<16}{q.gold:<12}"
        for m in methods:
            mark = "ok" if grade(q, answers[m]).correct else "x"
            row += f"{(str(answers[m])[:8] + ' ' + mark):<12}"
        lines.append(row)
    lines.append("")
    lines.append(f"{'correct':<28}" + "".join(f"{score[m]}/{len(qs):<10}" for m in methods))
    lines.append(f"{'model calls':<28}" + "".join(f"{calls[m]:<12}" for m in methods))
    if example:
        question, run = example
        lines += ["", f"RLM transcript for: {question}", f"sandbox layer: {run.sandbox_layer}"]
        for event in run.transcript:
            if event["event"] == "root":
                lines.append(f"[root turn {event['turn']}]\n{event['reply']}")
            elif event["event"] == "subcall":
                lines.append(f"[sub-call] -> {event['reply']!r}")
            elif event["event"] == "exec":
                lines.append(f"[repl] stdout={event['stdout'].strip()!r} final={event['final']!r}")
    return "\n".join(lines)
