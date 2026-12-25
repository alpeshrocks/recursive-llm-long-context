"""A deterministic stand-in model for the offline demo and the tests.

It reads perfectly whatever text it is given and nothing else, so it shows what each method
can see, and it exercises every code path (sandbox, sub-calls, caching of map notes) without
a language model. Results produced with it say nothing about real models and are labelled so.
"""

import re

from rlmlab import reference
from rlmlab.baselines import ANSWER_SYSTEM, MAP_SYSTEM
from rlmlab.llm import Message, Reply
from rlmlab.tasks import NOT_FOUND

ROOT_MARK = "stored in a Python variable named `context`"
SUB_SYSTEM = "Answer using only the text given. Be brief."

_CODE = {
    "vault": """i = context.find("vault {a} is")
if i < 0:
    ans = "NOT FOUND"
else:
    ans = llm_query("What is the badge code? " + context[max(0, i - 200):i + 200])
print(ans)""",
    "city": """m = re.search(r'RECORD customer id={a} name="[^"]*" city=(\\w+)', context)
ans = m.group(1) if m else "NOT FOUND"
print(ans)""",
    "count": """ans = len(re.findall(r"svc={a} level={b}\\b", context))
print(ans)""",
    "total": """vals = re.findall(r"amount=(\\d+\\.\\d\\d) status={a} warehouse={b}\\n", context)
ans = "%.2f" % sum(float(v) for v in vals)
print(len(vals), ans)""",
    "order_city": """o = re.search(r"RECORD order id={a} customer=(C-\\d+)", context)
m = o and re.search(r'RECORD customer id=' + o.group(1) + r' name="[^"]*" city=(\\w+)', context)
ans = m.group(1) if m else "NOT FOUND"
print(ans)""",
    "name_status": """c = re.search(r'RECORD customer id=(C-\\d+) name="{a}"', context)
s = c and re.findall(r"customer=" + c.group(1) + r" .* status=(\\w+)", context)
ans = s[0] if s else "NOT FOUND"
print(ans)""",
}


def root_code(question: str) -> str:
    patterns = [
        ("vault", r"vault ([A-Z]-\d{3})"),
        ("order_city", r"placed order (O-\d{6})"),
        ("city", r"customer (C-\d{5}) live"),
        ("count", r"svc=(\w+) and level=(\w+)"),
        ("total", r"status=(\w+) and warehouse=(WH-\d{2})"),
        ("name_status", r"customer named (.+?) placed"),
    ]
    for key, pattern in patterns:
        if m := re.search(pattern, question):
            groups = m.groups()
            first = groups[0] if key == "vault" else re.escape(groups[0])
            return _CODE[key].format(a=first, b=groups[1] if len(groups) > 1 else "")
    return 'print(context[:200])\nans = "NOT FOUND"'


def _split(content: str) -> tuple[str, str]:
    body, _, rest = content.rpartition("\n\nQuestion: ")
    return body, rest.split("\n")[0]


def _reduce(notes: str, question: str) -> str:
    values = [line.split(": ", 1)[1] for line in notes.splitlines() if line.startswith("- part")]
    values = [v for v in values if v != NOT_FOUND]
    if re.search(r"How many|total amount", question):
        total = sum(float(re.findall(r"[\d.]+", v)[0]) for v in values if re.findall(r"\d", v))
        return str(int(total)) if "How many" in question else f"{total:.2f}"
    return values[0] if values else NOT_FOUND


class ScriptedModel:
    def __init__(self, name: str = "scripted") -> None:
        self.name = name

    def chat(self, messages: list[Message], max_tokens: int) -> Reply:
        system = messages[0]["content"]
        user = messages[1]["content"]
        if ROOT_MARK in system:
            return Reply(self._root(messages), done_reason="stop")
        if system == SUB_SYSTEM:
            m = re.search(r"badge code for vault \S+ is (\d{4})", user)
            return Reply(m.group(1) if m else NOT_FOUND, done_reason="stop")
        if system == MAP_SYSTEM:
            chunk, question = _split(user)
            value = reference.answer(question, chunk)
            empty = value in {NOT_FOUND, "0", "0.00"}
            return Reply("NONE" if empty else value, done_reason="stop")
        if system == ANSWER_SYSTEM:
            body, question = _split(user)
            if body.startswith("Notes from each part"):
                return Reply(_reduce(body, question), done_reason="stop")
            return Reply(reference.answer(question, body), done_reason="stop")
        return Reply(NOT_FOUND, done_reason="stop")

    def _root(self, messages: list[Message]) -> str:
        turns = sum(m["role"] == "assistant" for m in messages)
        question = messages[1]["content"].split("\n")[0].removeprefix("Question: ")
        if turns == 0:
            return (
                "I will search the context with code.\n```python\n" + root_code(question) + "\n```"
            )
        return "```python\nFINAL(ans)\n```"
