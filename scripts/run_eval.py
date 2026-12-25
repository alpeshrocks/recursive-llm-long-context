"""Runs every model job through the shared heavy-lane queue, in short resumable chunks.

Each chunk is one `rlmlab run` call with a time budget well under the queue's 8-minute
limit. A chunk that stops at its budget exits with code 3 and the next chunk resumes from
the raw rows already on disk. Without the queue script the commands run directly.

usage: uv run python scripts/run_eval.py [--steps truncation,bm25,...] [--max-chunks N]
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT.parent / "build-queue" / "heavy.py"
STEPS: dict[str, list[str]] = {
    "calibrate": ["calibrate"],
    "truncation": ["run", "--method", "truncation"],
    "bm25": ["run", "--method", "bm25"],
    "rlm-llama": ["run", "--method", "rlm", "--sub", "llama3.2:latest"],
    "mapreduce": [
        "run",
        "--method",
        "mapreduce",
        "--sub",
        "llama3.2:latest",
        "--haystacks",
        "h050k",
    ],
    "rlm-qwen": ["run", "--method", "rlm", "--sub", "qwen2.5-coder:latest"],
}


def chunk(args: list[str], budget: float) -> int:
    command = ["uv", "run", "rlmlab", *args]
    if args[0] == "run":
        command += ["--budget-minutes", str(budget)]
    if QUEUE.exists():
        command = [
            sys.executable,
            str(QUEUE),
            "--name",
            ROOT.name,
            "--max-minutes",
            "8",
            "--",
            *command,
        ]
    print("+", " ".join(command[-12:]), flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", default=",".join(STEPS))
    parser.add_argument("--max-chunks", type=int, default=20)
    parser.add_argument("--budget-minutes", type=float, default=5.5)
    args = parser.parse_args()
    chunks = 0
    for name in args.steps.split(","):
        if name == "calibrate" and (ROOT / "results" / "calibration.json").exists():
            continue
        while True:
            if chunks >= args.max_chunks:
                print("stopped: chunk limit reached; rerun to resume", flush=True)
                return 3
            chunks += 1
            code = chunk(STEPS[name], args.budget_minutes)
            if code == 0:
                break
            if code != 3:
                print(f"step {name} failed with exit code {code}", flush=True)
                return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
