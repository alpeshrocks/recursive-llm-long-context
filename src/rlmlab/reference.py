"""The plain-Python upper reference: one hand-written parser per question template.

It knows the text format and the question templates in advance, which no model method does.
It reads only the question text and the haystack text, never the generator's facts, so it
also checks that the gold labels can be recovered from the text alone.
"""

import re

from rlmlab.tasks import NOT_FOUND


def _city_of(cid: str, text: str) -> str | None:
    m = re.search(rf'^RECORD customer id={re.escape(cid)} name="[^"]*" city=(\w+)', text, re.M)
    return m.group(1) if m else None


def answer(question: str, text: str) -> str:
    """Answer one templated question, or NOT FOUND."""
    if m := re.search(r"badge code for vault ([A-Z]-\d{3})\?", question):
        hit = re.search(rf"badge code for vault {re.escape(m.group(1))} is (\d{{4}})\.", text)
        return hit.group(1) if hit else NOT_FOUND
    if m := re.search(r"customer who placed order (O-\d{6})", question):
        order = re.search(rf"^RECORD order id={m.group(1)} customer=(C-\d{{5}})", text, re.M)
        city = _city_of(order.group(1), text) if order else None
        return city or NOT_FOUND
    if m := re.search(r"does customer (C-\d{5}) live", question):
        return _city_of(m.group(1), text) or NOT_FOUND
    if m := re.search(r"svc=(\w+) and level=(\w+)", question):
        pattern = rf"^\S+ host=\S+ svc={m.group(1)} level={m.group(2)}\b"
        return str(len(re.findall(pattern, text, re.M)))
    if m := re.search(r"status=(\w+) and warehouse=(WH-\d{2})", question):
        pattern = (
            rf"^RECORD order .* amount=(\d+)\.(\d\d) status={m.group(1)} warehouse={m.group(2)}$"
        )
        cents = sum(int(a) * 100 + int(b) for a, b in re.findall(pattern, text, re.M))
        return f"{cents // 100}.{cents % 100:02d}"
    if m := re.search(r"customer named (.+?) placed exactly one order", question):
        cust = re.search(
            rf'^RECORD customer id=(C-\d{{5}}) name="{re.escape(m.group(1))}"', text, re.M
        )
        if not cust:
            return NOT_FOUND
        statuses = re.findall(
            rf"^RECORD order id=\S+ customer={cust.group(1)} .* status=(\w+)", text, re.M
        )
        return statuses[0] if len(statuses) == 1 else NOT_FOUND
    return NOT_FOUND
