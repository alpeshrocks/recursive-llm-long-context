"""Questions with gold answers, built from the facts a haystack was rendered from."""

import random
from typing import Literal

from pydantic import BaseModel

from rlmlab.haystack import Haystack

Kind = Literal["fact", "aggregate", "multihop", "absent"]
AnswerType = Literal["text", "code", "int", "money", "absent"]
NOT_FOUND = "NOT FOUND"


class Question(BaseModel):
    qid: str
    haystack: str
    kind: Kind
    variant: str
    text: str
    gold: str
    answer_type: AnswerType
    position: float | None = None


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def build_questions(h: Haystack, seed: int) -> list[Question]:
    """Two questions per task kind. Absent questions use ids that occur nowhere in the text."""
    rng = random.Random(seed)
    qs: list[Question] = []

    def add(
        kind: Kind, variant: str, text: str, gold: str, atype: AnswerType, pos: float | None
    ) -> None:
        qs.append(
            Question(
                qid=f"{h.name}-{variant}",
                haystack=h.name,
                kind=kind,
                variant=variant,
                text=text,
                gold=gold,
                answer_type=atype,
                position=pos,
            )
        )

    vid = rng.choice(sorted(h.vaults))
    add(
        "fact",
        "vault",
        f"What is the badge code for vault {vid}?",
        h.vaults[vid],
        "code",
        h.positions.get(vid),
    )
    cust = h.customers[rng.choice(sorted(h.customers))]
    add(
        "fact",
        "city",
        f"In which city does customer {cust.cid} live?",
        cust.city,
        "text",
        h.positions.get(cust.cid),
    )

    svc = rng.choice(sorted({s for s, _ in h.log_counts}))
    add(
        "aggregate",
        "error_count",
        f"How many log lines have svc={svc} and level=ERROR?",
        str(h.log_counts.get((svc, "ERROR"), 0)),
        "int",
        None,
    )
    refunds: dict[str, list[int]] = {}
    for o in h.orders.values():
        if o.status == "REFUNDED":
            refunds.setdefault(o.warehouse, []).append(o.cents)
    eligible = (
        sorted(w for w, v in refunds.items() if len(v) >= 3)
        or sorted(refunds, key=lambda w: -len(refunds[w]))[:1]
    )
    wh = rng.choice(eligible)
    add(
        "aggregate",
        "refund_total",
        f"What is the total amount of all orders with status=REFUNDED and warehouse={wh}?",
        _money(sum(refunds[wh])),
        "money",
        None,
    )

    order = h.orders[rng.choice(sorted(h.orders))]
    add(
        "multihop",
        "order_city",
        f"In which city does the customer who placed order {order.oid} live?",
        h.customers[order.cid].city,
        "text",
        h.positions.get(order.oid),
    )
    per_customer: dict[str, list[str]] = {}
    for o in h.orders.values():
        per_customer.setdefault(o.cid, []).append(o.oid)
    single = sorted(c for c, v in per_customer.items() if len(v) == 1)
    cid = rng.choice(single)
    only = h.orders[per_customer[cid][0]]
    add(
        "multihop",
        "name_status",
        f"The customer named {h.customers[cid].name} placed exactly one order. "
        "What is the status of that order?",
        only.status,
        "text",
        h.positions.get(only.oid),
    )

    while True:
        ghost_vault = f"{rng.choice('BDFHKMPRTVXZ')}-{rng.randint(100, 999)}"
        if ghost_vault not in h.text:
            break
    add(
        "absent",
        "vault_absent",
        f"What is the badge code for vault {ghost_vault}?",
        NOT_FOUND,
        "absent",
        None,
    )
    while True:
        ghost_cid = f"C-{rng.randint(10000, 99999)}"
        if ghost_cid not in h.text:
            break
    add(
        "absent",
        "city_absent",
        f"In which city does customer {ghost_cid} live?",
        NOT_FOUND,
        "absent",
        None,
    )
    return qs
