# Design

## The question

Recursive Language Models (Zhang, Kraska and Khattab, arXiv 2512.24601) keep a long input
out of the model's prompt. The input is a variable in a Python REPL. The root model writes
code to peek at it, search it, slice it and count over it, and it can call a language model
on pieces it chooses. The paper shows this working with frontier models. This repository
asks whether it still works when the root model is a 7B coder model on a laptop, whether it
beats the simple methods a laptop user would reach for first, what it costs in calls and
tokens, and how it fails.

## What was built

- `haystack.py` renders a synthetic operations archive: log lines, customer and order
  records, and memos, some of which carry a vault badge code. Every answer is known by
  construction.
- `tasks.py` builds eight questions per input: two each of single fact, aggregate over the
  whole input, two-hop lookup, and a fact that is absent.
- `reference.py` is the plain-Python upper reference: one hand-written parser per question
  template. It reads only the text, so it also proves the labels can be recovered from it.
- `baselines.py` has truncation, BM25 and map-reduce.
- `rlm.py` is the RLM loop. `sandbox/` runs the model's code.
- `runner.py` appends one raw row per question as soon as it is known, and resumes from
  them. `report.py` builds every table from those rows.

## Choices, and why they differ from the suggested design

**One window for every call.** Every model call, root, sub-call or baseline, runs with
`num_ctx = 4096`. The test inputs are about 150,000, 750,000 and 3,000,000 characters; their
token counts come from `results/calibration.json`. A fixed, small window makes "far longer
than the context window" literal and keeps calls cheap enough for the budget.

**The budget shaped the experiment.** The whole evaluation had 40 minutes in the shared
heavy lane on an 8-core M3 that other builds were using at the same time (load averages
above 10 were normal). A first probe measured about 140 prompt tokens per second for
qwen2.5-coder 7B and about 300 for llama3.2 3B under that load. That rules out some
designs:

- Map-reduce over a 1,000,000-token input needs about 330 map calls per question, which is
  hours of model time per question here. Map-reduce runs only on the smallest input. Its
  cost on the larger inputs follows from the chunk count, which the code computes, and is
  stated as a count, not measured as accuracy.
- The comparison of sub-call models (llama3.2 versus qwen itself) runs after everything
  else and only as far as the budget allows. The report shows how many questions it covers.
- BM25 gets the six best 750-character chunks (about 1,500 to 1,800 tokens), not a full
  window. A full window per question would have doubled its cost. Six chunks is a common
  retrieval setting and leaves room for both hops of a two-hop question.

**Prompt caching is used where it is free.** Ollama reuses the evaluated prefix of the
previous prompt. Truncation puts the text before the question, and its questions are
grouped by input, so the text is evaluated once per input. Map-reduce runs chunk-major:
every question meets a chunk while its prefix is still cached. Answers do not change; the
token columns report what Ollama actually evaluated, and prompt characters sent are kept
in the raw rows as the uncached size.

**What the root model sees.** The question, the length of `context` in characters and
lines, and its first 400 characters. The paper gives the root model the input's length and
type; the short preview saves one turn of peeking per question, which mattered for the
budget. It shows only the start of the input, the same text truncation sees first.

**Limits on the loop.** At most 6 root turns, 320 generated tokens per root turn, 8
sub-calls per question, 9,000 characters per sub-call prompt and 160 generated tokens per
sub-call. An oversized or over-budget sub-call is not sent: `llm_query` returns an error
string the model must act on, and the run counts it. The paper reports small models making
thousands of sub-calls; the cap turns that into a counted event instead of a stalled job.
Recursion depth is one, as in the paper's experiments: sub-calls are plain model calls.

**How answers are graded.** Numbers compare the first number in the answer. Codes compare
the first four-digit number. Cities and statuses must name the gold value and no other
value of the same kind, so hedged lists are wrong. For absent facts, any "not found"
phrasing is correct and any concrete value is a hallucination. A present fact answered
with "not found" is counted separately from a wrong value.

**The test set was frozen first.** `results/testset.json` was written from fixed seeds
before any model ran, and a test checks that the generator still produces it exactly. A
separate development input (seed 909) was used to debug prompts and the loop; its rows are
in `results/dev/` and are not part of any reported accuracy.

## The sandbox

Model-written code never runs in the evaluating process. Each question gets its own Python
process, started with the real interpreter binary in isolated mode, inside a fresh scratch
folder that holds only the input and the bootstrap script. Three layers stand between that
code and the machine:

1. **Operating-system sandbox.** On macOS the process runs under `sandbox-exec` with a
   deny-by-default profile: reading is allowed only for the interpreter, system libraries
   and the scratch folder; writing only in the scratch folder; network and process
   creation are denied by omission. `results/sandbox_check.json` records the same attacks
   run with no Python-level hook at all, so this layer is tested on its own. On Linux the
   code can use `unshare` for a private network namespace, but no file isolation is built
   there; real-model runs refuse to start without an operating-system layer.
2. **Resource limits.** Wall time per cell (20 s, not counting time spent waiting for a
   sub-call), CPU seconds per session, file size, open files and no child processes. macOS
   does not enforce `RLIMIT_AS` or `RLIMIT_DATA` (checked during the build), so the parent
   polls the child's resident memory every 50 ms and kills it above 512 MiB. A killed REPL
   is restarted with the input reloaded, and the model is told its variables are gone.
3. **An audit hook** inside the child refuses socket, subprocess, ctypes and
   out-of-scratch file events. Python's documentation says audit hooks are not a security
   boundary; this layer exists so a missing OS layer still fails closed for ordinary code.

Sub-calls travel over a private pipe: the child asks, the parent calls the model and
answers. The child has no network. Model code could write forged protocol lines; the
parent parses every line as untrusted JSON and ignores anything unexpected, and the worst
a forgery can do is spoil that question's own run.

Alternatives considered: Docker (not available to every build on this Mac and slow to
start per question), WebAssembly Python such as Pyodide (strong isolation but a large
download and a slow start), RestrictedPython or `exec` with trimmed builtins (runs in the
evaluating process, which the brief forbids and which has a long history of escapes).
`sandbox-exec` is deprecated by Apple but still works on this macOS release; if it stops
working, the REPL refuses real-model runs rather than running unconfined.

## Alternatives considered for the experiment

- **Real long-context benchmarks** (OOLONG, BABILong, RULER, LongBench). They would make
  results comparable with the literature, but they need downloads, and their labels are
  not known by construction. Synthetic inputs let every label be checked by a script.
- **Letting the root model see a chunk of the input directly.** That is closer to a
  retrieval agent than to an RLM, and it would blur the comparison with truncation.
- **Deeper recursion** (sub-calls that are themselves RLMs). The paper leaves it to future
  work, and the budget here could not have afforded it.
- **An embedding retriever.** BM25 needs no model download and is very strong when the
  question names an exact identifier, which most of these questions do. That makes it a
  harder baseline, not an easier one.

## What would change with more time

- Run every method on every input, both sub-call models on all questions, and three or
  more seeds per input. The intervals in the README are wide because n is small.
- Add question kinds that code cannot solve directly (semantic labels, as in OOLONG), where
  sub-calls should matter more than regular expressions do here.
- Give the root model a larger window than the sub-calls, as the paper's setup implies, and
  measure how much of the result is the root's window and how much is the REPL.
- Tune the root prompt on the development input only, with a held-out test set, and report
  the before and after.
