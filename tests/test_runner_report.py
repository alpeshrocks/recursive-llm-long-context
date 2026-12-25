import json
import shutil
from pathlib import Path

import pytest

from rlmlab import cli, report, testset
from rlmlab.runner import Runner, RunSpec, read_rows
from rlmlab.scripted import ScriptedModel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def results(tmp_path: Path) -> Path:
    out = tmp_path / "results"
    out.mkdir()
    shutil.copy(ROOT / "results" / "testset.json", out / "testset.json")
    return out


def _spec(method: str) -> RunSpec:
    return RunSpec(method, ScriptedModel(), ScriptedModel())


def test_runner_is_resumable(results: Path) -> None:
    qs = testset.questions(("h050k",))
    runner = Runner(_spec("bm25"), results, budget_seconds=600)
    assert runner.run(qs[:3])
    assert runner.run(qs)
    rows = read_rows(results / "raw" / "bm25.jsonl")
    assert [r["qid"] for r in rows] == [q.qid for q in qs[:3]] + [q.qid for q in qs[3:]]
    assert all(r["root_model"] == "scripted" and "load_avg_1m" in r for r in rows)


def test_runner_stops_at_budget(results: Path) -> None:
    qs = testset.questions(("h050k",))
    assert not Runner(_spec("truncation"), results, budget_seconds=-1).run(qs)
    assert read_rows(results / "raw" / "truncation.jsonl") == []


def test_mapreduce_resumes_from_map_notes(results: Path) -> None:
    qs = testset.questions(("h050k",))[:2]
    spec = _spec("mapreduce")
    assert spec.slug == "mapreduce-map-scripted"
    runner = Runner(spec, results, budget_seconds=600)
    assert runner.run(qs)
    maps = read_rows(results / "raw" / "mapreduce-map-scripted.maps.jsonl")
    rows = read_rows(results / "raw" / "mapreduce-map-scripted.jsonl")
    assert len(maps) == 2 * rows[0]["chunks"]
    assert rows[0]["calls"] == rows[0]["chunks"] + 1


def test_rlm_rows_have_transcripts(results: Path) -> None:
    qs = testset.questions(("h050k",))[:2]
    Runner(_spec("rlm"), results, budget_seconds=600).run(qs)
    rows = read_rows(results / "raw" / "rlm-sub-scripted.jsonl")
    assert all(r["correct"] for r in rows)
    transcript = json.loads((results / rows[0]["transcript"]).read_text())
    assert transcript["events"][0]["event"] == "root"
    assert rows[0]["rlm"]["sandbox_layer"]


def _write_rows(results: Path, method: str, n: int) -> None:
    qs = json.loads((results / "testset.json").read_text())["questions"][:n]
    path = results / "raw" / f"{method}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as f:
        for i, q in enumerate(qs):
            row = {
                "qid": q["qid"],
                "haystack": q["haystack"],
                "correct": i % 2 == 0,
                "outcome": "correct" if i % 2 == 0 else "wrong",
                "answer": "x",
                "calls": 2,
                "prompt_tokens": 100,
                "completion_tokens": 10,
            }
            if method.startswith("rlm"):
                row["rlm"] = {
                    "turns": 2,
                    "subcalls": 1,
                    "depth": 1,
                    "code_errors": 1,
                    "timeouts": 0,
                    "memory_kills": 0,
                    "subcall_refused_cap": 0,
                    "subcall_refused_size": 0,
                    "stop": "final_code",
                }
            f.write(json.dumps(row) + "\n")


def test_report_partial_and_complete(results: Path) -> None:
    _write_rows(results, "truncation", 24)
    _write_rows(results, "rlm-sub-llama3.2", 5)
    _write_rows(results, "bm25", 0)
    block = report.build(results)
    assert "12/24 = 50%" in block
    assert "3/5 = 60%" in block
    assert "not yet run" in block
    assert "| rlm-sub-llama3.2 | truncation | 5 |" in block
    assert "wrong value: 2" in block


def test_readme_block_is_replaced(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.START}\nold\n{report.END}\nafter\n")
    assert report.update_readme(readme, "new table\n")
    assert readme.read_text() == f"intro\n{report.START}\nnew table\n{report.END}\nafter\n"
    plain = tmp_path / "PLAIN.md"
    plain.write_text("nothing")
    assert not report.update_readme(plain, "x")


def test_failure_classes() -> None:
    base = {"correct": False, "answer": None, "outcome": "no_answer"}
    assert report.failure_class(base | {"rlm": {"stop": "turn_limit"}}) == "no answer (turn limit)"
    capped = base | {"answer": "3", "outcome": "wrong", "rlm": {"subcall_refused_cap": 2}}
    assert report.failure_class(capped).startswith("runaway")
    assert report.failure_class(base | {"answer": "4", "outcome": "hallucinated"}).startswith(
        "gave a value"
    )
    assert report.failure_class({"correct": True}) == "correct"


def test_cli_scripted_run_and_report(results: Path, tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"{report.START}\n{report.END}\n")
    args = ["--results", str(results), "run", "--method", "rlm", "--backend", "scripted"]
    assert cli.main([*args, "--haystacks", "h050k", "--limit", "2"]) == 0
    assert cli.main(["--results", str(results), "report", "--readme", str(readme)]) == 0
    assert "2/2 = 100%" in readme.read_text()
    assert (results / "RESULTS.md").exists()


def test_demo_runs_offline() -> None:
    from rlmlab.demo import run_demo

    text = run_demo(chars=30_000)
    assert "8/8" in text  # the reference
    assert "Not a language model" in text
