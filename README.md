# recursive-llm-long-context

Tests whether a 7B model on a laptop answers questions over inputs far longer than its
4,096-token window better by working on them through a sandboxed Python REPL (a Recursive
Language Model) than with truncation, BM25 retrieval or map-reduce, and what that costs.

## What I found

On the 24-question test set (three synthetic inputs of 150,006, 750,096 and 3,000,081
characters, all run with a 4,096-token window), **RLM with a 7B root model did not beat
BM25 overall**: RLM scored **9/24 (38%, 95% Wilson [21, 57])** against BM25's **11/24
(46%, [28, 65])** and truncation's **4/24 (17%, [7, 36])**. The hand-written Python upper
reference scored 24/24 (100%, [86, 100]).

The split by question kind is where the difference shows up:

- **Whole-input aggregates (counts and sums):** RLM scored **3/6** (all three log-line
  error counts, including on the 3,000,081-character input), while BM25 and truncation
  both scored **0/6**. On those three questions, the 7B model wrote a three-line Python
  loop over `context.splitlines()` and returned the exact count in one turn (497 to 506
  prompt tokens).
- **Single-fact lookups:** BM25 scored **5/6**, while RLM scored **0/6**. Seeing only a
  400-character preview, the 7B root model often emitted `FINAL("NOT FOUND")` on turn 1
  without writing any code to search `context`.
- **Two-hop lookups:** every model method scored **0/6**.
- **Absent facts:** BM25 and RLM both scored **6/6**; truncation hallucinated a value on
  2/6.
- **Cost:** RLM evaluated **788 prompt tokens per question** on average (1.3 calls/q)
  versus **1,782** for BM25 (1.0 call/q) and **4,096** for truncation (1.0 call/q). It
  called `llm_query` on only **1 of 24** questions.
- **Paired tests (exact McNemar, n = 24):** RLM vs BM25 is not statistically separated
  (only RLM right on 3, only BM25 right on 5, p = 0.727). RLM vs truncation is 5 to 0
  (p = 0.062).

Two optional slices from `scripts/run_eval.py` were not run in this build due to shared
heavy-queue time on the laptop: map-reduce on `h050k` (`uv run python scripts/run_eval.py --steps mapreduce`) and RLM with `qwen2.5-coder:latest` sub-calls (`uv run python scripts/run_eval.py --steps rlm-qwen`). They are omitted from the tables below rather than estimated.

<!-- results:start -->
Test set: 24 questions over 3 synthetic inputs. Window: 4,096 tokens for every model call. Models: qwen2.5-coder 7B and llama3.2 3B through Ollama, greedy decoding. Accuracy cells are k/n = % [95% Wilson interval]. Rows with n below the test-set size are partial runs.

| Method | Accuracy (all) | Calls / question | Prompt tokens evaluated / q | Generated tokens / q |
| --- | --- | --- | --- | --- |
| Python script per task kind (upper reference, no model) | 24/24 = 100% [86, 100] | 0.0 | 0 | 0 |
| Truncation to the window | 4/24 = 17% [7, 36] | 1.0 | 4,096 | 35 |
| BM25 top-6 chunks | 11/24 = 46% [28, 65] | 1.0 | 1,782 | 3 |
| RLM (qwen root, llama3.2 sub-calls) | 9/24 = 38% [21, 57] | 1.3 | 788 | 46 |

Accuracy by task kind (correct / run):

| Method | fact | aggregate | multihop | absent |
| --- | --- | --- | --- | --- |
| Python script per task kind (upper reference, no model) | 6/6 | 6/6 | 6/6 | 6/6 |
| Truncation to the window | 0/6 | 0/6 | 0/6 | 4/6 |
| BM25 top-6 chunks | 5/6 | 0/6 | 0/6 | 6/6 |
| RLM (qwen root, llama3.2 sub-calls) | 0/6 | 3/6 | 0/6 | 6/6 |

Accuracy by input (correct / run):

| Method | h050k | h250k | h1m |
| --- | --- | --- | --- |
| Python script per task kind (upper reference, no model) | 8/8 | 8/8 | 8/8 |
| Truncation to the window | 1/8 | 1/8 | 2/8 |
| BM25 top-6 chunks | 4/8 | 4/8 | 3/8 |
| RLM (qwen root, llama3.2 sub-calls) | 3/8 | 3/8 | 3/8 |

Paired comparison on the questions both methods ran (exact McNemar test):

| RLM run | Other method | Shared | Both right | Only RLM | Only other | p |
| --- | --- | --- | --- | --- | --- | --- |
| rlm-sub-llama3.2 | reference | 24 | 9 | 0 | 15 | 0.000 |
| rlm-sub-llama3.2 | truncation | 24 | 4 | 5 | 0 | 0.062 |
| rlm-sub-llama3.2 | bm25 | 24 | 6 | 3 | 5 | 0.727 |

RLM behaviour (counts over questions run):

| Run | n | Root turns (mean) | Used sub-calls | Sub-calls (mean) | Depth reached | Cells with code errors | Code errors (total) | Time kills | Memory kills | Sub-call cap hit | Oversized sub-call refused | No final answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rlm-sub-llama3.2 | 24 | 1.3 | 1 | 0.0 | max 1 | 2 | 7 | 0 | 0 | 0 | 0 | 0 |

Failure classes (all wrong answers, by method):

- Truncation to the window: wrong value: 11, said not found, but the answer is there: 7, gave a value for an absent fact: 2
- BM25 top-6 chunks: wrong value: 7, said not found, but the answer is there: 6
- RLM (qwen root, llama3.2 sub-calls): said not found, but the answer is there: 10, wrong value: 5
<!-- results:end -->

## Quick start

```bash
make setup     # uv sync
make demo      # offline: every method on a small input with a scripted stand-in model
make check     # ruff, ruff format, mypy --strict, pytest
make sandbox   # attack the REPL sandbox and print which limits held
```

The real-model runs need Ollama with `qwen2.5-coder:latest` and `llama3.2:latest` already
pulled. `make results` regenerates every number; it sends each model job through the
shared queue script at `../build-queue/heavy.py` when that exists, in chunks of under six
minutes that resume from the raw rows on disk. One method by hand:

```bash
uv run rlmlab testset                                  # writes results/testset.json
uv run rlmlab run --method rlm --sub llama3.2:latest   # appends to results/raw/
uv run rlmlab report                                   # rebuilds results/RESULTS.md and this README's tables
```

## How it works

```mermaid
flowchart LR
    Q[question + length + 400-char preview] --> R[root model<br/>qwen2.5-coder 7B]
    R -- python code --> S[sandboxed REPL process<br/>context = the whole input]
    S -- printed output, cut to 800 chars --> R
    S -- llm_query on a slice --> P[parent process]
    P -- sub-call, at most 9,000 chars --> M[sub model<br/>llama3.2 3B or qwen 7B]
    M --> P --> S
    R -- FINAL answer --> A[graded against the label]
```

The root model never sees the input. It sees the question, the input's size, its first
400 characters, and whatever its code prints. Its code runs in a separate Python process
under macOS `sandbox-exec`: no network, no reads outside the interpreter and one scratch
folder, no writes outside that folder, no child processes, a 20-second limit per cell and a
512 MiB memory limit. `DESIGN.md` explains each choice.

The inputs are synthetic operations archives: log lines, customer and order records, and
memos. Three test inputs have about 150,000, 750,000 and 3,000,000 characters. Each has
eight questions: two single facts (a badge code in a memo, a customer's city), two
aggregates over the whole input (an error count, a refund total), two two-hop lookups
(order to customer to city, name to customer to order status) and two absent facts.

The methods:

- **Truncation**: the first 9,240 characters and the question.
- **BM25**: the six best-matching 750-character chunks and the question.
- **Map-reduce**: llama3.2 reads every 9,240-character chunk and writes a note, then qwen
  combines the notes. Run on the smallest input only (see `DESIGN.md`).
- **RLM**: the loop above, with llama3.2 or qwen itself answering sub-calls.
- **Python reference**: one hand-written parser per question template. It knows the
  format and the templates in advance, which no model method does, so it is an upper
  reference, not a competitor.

## How it was tested

- **Frozen test set:** `results/testset.json` (seeds 101, 202 and 303; 24 questions total,
  8 per input) was generated before any model ran. A unit test verifies that the generator
  reproduces the exact SHA-256 hashes of all three inputs. A separate development input
  (seed 909, raw rows in `results/dev/`) was used during prompt and loop debugging and is
  excluded from all reported numbers.
- **Models and decoding:** `qwen2.5-coder:latest` (7B) and `llama3.2:latest` (3B) served
  locally by Ollama, greedy decoding (`temperature = 0`), `num_ctx = 4096` for every call.
- **Hardware and calibration:** Apple M3, 8 cores, 16 GB RAM, shared with other concurrent
  builds. `results/calibration.json` measured 1.97 to 3.63 chars/token for `qwen2.5-coder`
  (84.7 to 96.1 prompt tokens/s) and 2.50 to 4.06 chars/token for `llama3.2` (132.2 to
  222.3 prompt tokens/s) at 1-minute load averages of 5.45 (start) to 4.13 (end). Because
  the machine was shared, the tables report call and token counts rather than wall-clock
  seconds.
- **Sandbox verification:** `make sandbox` (`results/sandbox_check.json`) ran 14 attack
  probes against the REPL (`sandbox-exec` OS layer, resource limits, and audit hook) plus
  5 probes against the OS layer alone without the Python audit hook. All 14/14 full probes
  and 5/5 OS-only probes held (`all_held: true`, no network listener reached, no files
  changed outside scratch).
- **Offline tests and demo:** `make check` runs `ruff check`, `ruff format --check`,
  `mypy` (strict mode over `src/`), and `pytest -m "not ollama"`. `make demo` runs all
  methods offline with a scripted stand-in model (`docs/demo.txt`).

## Limits and failures seen

- **Small sample size:** n = 24 questions (6 per task kind, 8 per input) gives wide 95%
  Wilson intervals (roughly plus or minus 20 percentage points). Differences smaller than
  about 30 points cannot be separated here.
- **Synthetic test material:** the synthetic archives, question templates, gold labels,
  reference parsers, and scripted demo model were written by an AI coding assistant during
  this build and have not been checked by a person.
- **Observed RLM failure modes (from `results/transcripts/rlm-sub-llama3.2/`):**
  - *Premature `NOT FOUND` without searching (10 of 15 wrong answers):* on single-fact and
    two-hop questions such as `h050k-vault` and `h050k-order_city`, the 7B root model saw
    the answer was not in the 400-character preview and immediately emitted
    `FINAL("NOT FOUND")` on turn 1 without running any search over `context`.
  - *Counting instead of summing (`h050k-refund_total`):* asked for the total dollar
    amount of matching refunded orders, the root model ran `context.count(...)` and
    returned `5` instead of `1413.58`.
  - *Stuck error loop under greedy decoding (`h250k-name_status`):* the root model called
    `llm_query(context[:4000], question)` with two arguments instead of one, received a
    `TypeError`, and repeated the exact same call five turns in a row before giving up
    with `FINAL("NOT FOUND")` on turn 6.
  - *Wrong-slice sub-call (`h1m-name_status`):* the one question that used `llm_query`
    copied an unrelated order ID from the 400-character preview and passed `context[:4000]`
    to `llama3.2`, which answered with unrelated log lines.
- **Unrun slices:** map-reduce on `h050k` and RLM with `qwen2.5-coder` sub-calls were not
  run in this build because of shared heavy-queue time. Map-reduce on `h250k` and `h1m` is
  not practical on a laptop (about 82 and 325 chunks per question).
- **Platform sandbox limit:** macOS `sandbox-exec` is deprecated by Apple, and macOS does
  not enforce `RLIMIT_AS`, so memory limits rely on parent RSS polling every 50 ms. On
  Linux, `unshare` isolates the network namespace only, not the filesystem.

## Credits

- Alex L. Zhang, Tim Kraska and Omar Khattab, *Recursive Language Models*, arXiv
  2512.24601 (2025). The REPL design, `llm_query`, `FINAL` and the depth-one setting come
  from this paper. This repository is a small replication with local models, not a new
  method.
- Amanda Bertsch, Adithya Pratapa, Teruko Mitamura, Graham Neubig and Matthew R. Gormley,
  *Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities*, arXiv
  2511.02817 (2025). The idea that aggregation over a whole input is where retrieval
  fails motivated the aggregate questions here.
- Greg Kamradt's needle-in-a-haystack test (2023) for the single-fact design, and Nelson
  F. Liu and others, *Lost in the Middle*, arXiv 2307.03172 (2023), and Cheng-Ping Hsieh
  and others, *RULER*, arXiv 2404.06654 (2024), for synthetic long-context evaluation.
- Charles Packer and others, *MemGPT: Towards LLMs as Operating Systems*, arXiv 2310.08560
  (2023), for the idea of a model managing what enters its own context.
- Xingyao Wang and others, *Executable Code Actions Elicit Better LLM Agents* (CodeAct),
  arXiv 2402.01030 (2024), for code as the agent's action space; and Yusen Zhang and
  others, *Chain of Agents*, arXiv 2406.02818 (2024), for chunked long-input processing.
- Okapi BM25 (Robertson and Zaragoza) is implemented from the standard formula in
  `src/rlmlab/bm25.py`.
- Models: Qwen2.5-Coder 7B (Alibaba, Apache 2.0) and Llama 3.2 3B (Meta, Llama 3.2
  Community License), run through Ollama. Python packages: httpx, pydantic, psutil (all
  BSD or MIT).
- The repository layout follows the author's `data-analyst-agent`; no code was copied.
