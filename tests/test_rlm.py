import json

import httpx
import pytest

from rlmlab.haystack import generate
from rlmlab.llm import NUM_CTX, Ledger, Message, OllamaModel, Reply, estimate_tokens
from rlmlab.rlm import SUB_MAX_CHARS, RLMConfig, _fit, extract_code, run_rlm, text_final
from rlmlab.sandbox import Limits
from rlmlab.scripted import ScriptedModel
from rlmlab.tasks import build_questions


class Canned:
    """Replays fixed replies so each loop path can be forced."""

    def __init__(self, replies: list[str], name: str = "canned") -> None:
        self.replies = list(replies)
        self.name = name
        self.seen: list[list[Message]] = []

    def chat(self, messages: list[Message], max_tokens: int) -> Reply:
        self.seen.append([dict(m) for m in messages])
        text = self.replies.pop(0) if self.replies else "```python\nprint('idle')\n```"
        return Reply(text, prompt_tokens=10, completion_tokens=5, done_reason="stop")


def code(body: str) -> str:
    return f"Plan.\n```python\n{body}\n```"


FAST = RLMConfig(max_turns=4, limits=Limits(wall_seconds=2.0, cpu_seconds=30))


def test_extract_code_and_text_final() -> None:
    assert extract_code("a\n```python\nx = 1\n```\nb") == "x = 1\n"
    assert extract_code("```\ny\n```") == "y\n"
    assert extract_code("no code") is None
    assert text_final("The answer:\nFINAL(Oslo)") == ("value", "Oslo")
    assert text_final("FINAL_VAR(ans)") == ("var", "ans")
    assert text_final("```python\nFINAL(x)\n```") is None


def test_fit_drops_oldest_outputs_first() -> None:
    big = "z" * 4000
    messages: list[Message] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": big},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": big},
        {"role": "assistant", "content": "c"},
        {"role": "user", "content": big},
    ]
    assert estimate_tokens(messages) > NUM_CTX - 400
    assert _fit(messages, 400)
    assert messages[3]["content"].startswith("[earlier output removed")
    assert messages[7]["content"] == big


def test_scripted_rlm_answers_every_kind() -> None:
    h = generate("r", 31, 50_000)
    model = ScriptedModel()
    for q in build_questions(h, 4):
        run = run_rlm(model, model, h.text, q.text, Ledger(), FAST, require_os_layer=False)
        assert run.answer == q.gold, q.qid
        assert run.stop == "final_code"


def test_root_never_sees_the_input() -> None:
    context = "SECRET-LINE-" * 2000
    root = Canned([code("print(len(context))"), code("FINAL('done')")])
    run_rlm(root, root, context, "q?", Ledger(), FAST, require_os_layer=False)
    for messages in root.seen:
        assert sum(m["content"].count("SECRET-LINE-") for m in messages) <= 400 // 12 + 1


def test_code_errors_are_fed_back_and_counted() -> None:
    root = Canned([code("1/0"), code("FINAL('ok')")])
    run = run_rlm(root, root, "ctx", "q?", Ledger(), FAST, require_os_layer=False)
    assert run.code_errors == 1
    assert run.answer == "ok"
    assert "ZeroDivisionError" in root.seen[1][-1]["content"]


def test_missing_code_block_is_a_format_error() -> None:
    root = Canned(["I think it is Oslo.", "FINAL(Oslo)"])
    run = run_rlm(root, root, "ctx", "q?", Ledger(), FAST, require_os_layer=False)
    assert run.format_errors == 1
    assert run.answer == "Oslo"
    assert run.stop == "final_text"


def test_final_var_outside_code() -> None:
    root = Canned([code("ans = 'Perth'"), "FINAL_VAR(ans)"])
    run = run_rlm(root, root, "ctx", "q?", Ledger(), FAST, require_os_layer=False)
    assert run.answer == "Perth"


def test_turn_limit_without_answer() -> None:
    root = Canned([code("print(1)")] * 4)
    run = run_rlm(root, root, "ctx", "q?", Ledger(), FAST, require_os_layer=False)
    assert run.answer is None
    assert run.stop == "turn_limit"
    assert run.turns == 4
    assert "last turn" in root.seen[-1][-1]["content"]


def test_runaway_sub_calls_are_capped() -> None:
    root = Canned([code("rs = [llm_query('hi') for _ in range(20)]\nprint(rs[-1])")])
    sub = Canned(["sub"] * 20, name="sub")
    ledger = Ledger()
    cfg = RLMConfig(max_turns=1, max_subcalls=3, limits=FAST.limits)
    run = run_rlm(root, sub, "ctx", "q?", ledger, cfg, require_os_layer=False)
    assert run.subcalls == 3
    assert run.subcall_refused_cap == 17
    assert ledger.summary()["calls_by_role"] == {"root": 1, "sub": 3}
    assert run.depth == 1


def test_oversized_sub_call_is_refused_without_a_model_call() -> None:
    root = Canned([code("print(llm_query(context))"), code("FINAL('x')")])
    sub = Canned([], name="sub")
    run = run_rlm(
        root, sub, "y" * (SUB_MAX_CHARS + 1), "q?", Ledger(), FAST, require_os_layer=False
    )
    assert run.subcall_refused_size == 1
    assert sub.seen == []
    assert "accepts at most" in root.seen[1][-1]["content"]


def test_infinite_loop_is_counted_as_a_timeout() -> None:
    root = Canned([code("while True:\n    pass"), code("FINAL('after')")])
    run = run_rlm(root, root, "ctx", "q?", Ledger(), FAST, require_os_layer=False)
    assert run.timeouts == 1
    assert run.answer == "after"


def test_ollama_client_sends_fixed_window() -> None:
    sent: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        body = {
            "message": {"content": "hi"},
            "prompt_eval_count": 12,
            "eval_count": 3,
            "done_reason": "stop",
        }
        return httpx.Response(200, json=body)

    model = OllamaModel("m", transport=httpx.MockTransport(handler))
    ledger = Ledger()
    assert ledger.call(model, "root", [{"role": "user", "content": "hello"}], 7) == "hi"
    options = sent[0]["options"]
    assert isinstance(options, dict)
    assert options["num_ctx"] == NUM_CTX
    assert options["num_predict"] == 7
    assert options["temperature"] == 0
    summary = ledger.summary()
    assert (summary["prompt_tokens"], summary["completion_tokens"], summary["calls"]) == (12, 3, 1)


@pytest.mark.ollama
def test_real_model_smoke() -> None:
    model = OllamaModel("llama3.2:latest")
    if not model.available():
        pytest.skip("Ollama or llama3.2 is not available")
    reply = model.chat([{"role": "user", "content": "Reply with the word ok."}], 4)
    assert reply.completion_tokens > 0
