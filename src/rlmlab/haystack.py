"""Synthetic long inputs with answers known by construction.

A haystack is an operations archive: server log lines, customer and order records, and short
memos. Some memos carry a vault badge code, which is the needle for the single-fact task.
Everything comes from one seeded random generator, so the same seed gives the same text.
"""

import hashlib
import random
from dataclasses import dataclass, field

SERVICES = ("auth", "billing", "search", "cart", "payments", "inventory", "email", "gateway")
LEVELS = (("INFO", 70), ("WARN", 18), ("ERROR", 10), ("DEBUG", 2))
CITIES = (
    "Lisbon",
    "Oslo",
    "Nairobi",
    "Osaka",
    "Quito",
    "Tallinn",
    "Perth",
    "Calgary",
    "Accra",
    "Porto",
    "Leeds",
    "Hanoi",
)
TIERS = ("bronze", "silver", "gold", "platinum")
STATUSES = (("SHIPPED", 62), ("PENDING", 18), ("REFUNDED", 10), ("CANCELLED", 10))
WAREHOUSES = tuple(f"WH-{i:02d}" for i in range(1, 13))
FIRST = [
    "Mara",
    "Ivo",
    "Tess",
    "Rafe",
    "Lune",
    "Odo",
    "Kira",
    "Bram",
    "Nell",
    "Tavi",
    "Juno",
    "Pell",
    "Sira",
    "Dov",
    "Wren",
    "Cato",
    "Esme",
    "Fen",
    "Gil",
    "Hana",
    "Ilse",
    "Jory",
    "Kael",
    "Lio",
    "Mika",
    "Nico",
    "Orla",
    "Pia",
    "Quin",
    "Rhea",
    "Saul",
    "Tomo",
    "Uma",
    "Vik",
    "Wynn",
    "Yara",
    "Zeke",
    "Abel",
    "Bea",
    "Cyd",
    "Dara",
    "Eli",
    "Fay",
    "Gus",
    "Hal",
    "Ida",
    "Jax",
    "Kit",
    "Lev",
    "Moe",
    "Nia",
    "Otto",
    "Pax",
    "Ruby",
    "Sol",
    "Tia",
    "Ugo",
    "Val",
    "Wes",
    "Zia",
]
SYLLABLES = [
    "qu",
    "el",
    "ar",
    "ven",
    "dor",
    "mo",
    "ris",
    "tal",
    "ka",
    "ne",
    "bro",
    "sil",
    "fen",
    "ash",
    "lo",
    "mir",
    "tor",
    "ga",
    "ul",
    "pe",
]
MESSAGES = (
    "request completed",
    "cache miss on key lookup",
    "retrying upstream call",
    "connection pool exhausted",
    "payment gateway timeout",
    "slow query detected",
    "token refreshed",
    "rate limit applied",
    "health check passed",
    "queue depth above threshold",
    "worker restarted",
    "invalid session cookie",
)
MEMO_SENTENCES = (
    "The facilities team replaced the air filters on floor {n}.",
    "Night shift reported a flickering light near dock {n}.",
    "The quarterly fire drill is scheduled for week {n}.",
    "Parking spaces in row {n} are reserved for visitors this month.",
    "The vending machine on level {n} now accepts contactless payment.",
    "A courier left {n} unlabeled boxes at reception.",
    "Badge readers on the east stairwell were serviced on day {n}.",
    "The kitchen will be closed for cleaning after shift {n}.",
)


@dataclass(frozen=True)
class Customer:
    cid: str
    name: str
    city: str
    tier: str


@dataclass(frozen=True)
class Order:
    oid: str
    cid: str
    cents: int
    status: str
    warehouse: str


@dataclass
class Haystack:
    """The text plus the structured facts it was rendered from."""

    name: str
    seed: int
    text: str
    customers: dict[str, Customer] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)
    vaults: dict[str, str] = field(default_factory=dict)
    log_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    positions: dict[str, float] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def _weighted(rng: random.Random, table: tuple[tuple[str, int], ...]) -> str:
    return rng.choices([v for v, _ in table], weights=[w for _, w in table])[0]


def _surname(rng: random.Random) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()


def generate(name: str, seed: int, target_chars: int) -> Haystack:
    """Render about `target_chars` characters. Shares by size: logs 65%, records 25%, memos 10%."""
    rng = random.Random(seed)
    n_customers = max(40, target_chars // 1300)
    n_orders = max(80, target_chars // 500)
    n_memos = max(20, target_chars // 3400)
    n_vaults = max(8, n_memos // 4)

    customers: dict[str, Customer] = {}
    names: set[str] = set()
    while len(customers) < n_customers:
        cid = f"C-{rng.randint(10000, 99999)}"
        person = f"{rng.choice(FIRST)} {_surname(rng)}"
        if cid in customers or person in names:
            continue
        names.add(person)
        customers[cid] = Customer(cid, person, rng.choice(CITIES), rng.choice(TIERS))
    cids = list(customers)
    orders: dict[str, Order] = {}
    while len(orders) < n_orders:
        oid = f"O-{rng.randint(100000, 999999)}"
        if oid in orders:
            continue
        orders[oid] = Order(
            oid,
            rng.choice(cids),
            rng.randint(1000, 99999),
            _weighted(rng, STATUSES),
            rng.choice(WAREHOUSES),
        )
    vaults: dict[str, str] = {}
    while len(vaults) < n_vaults:
        vid = f"{rng.choice('BDFHKMPRTVXZ')}-{rng.randint(100, 999)}"
        vaults.setdefault(vid, f"{rng.randint(1000, 9999)}")

    blocks: list[tuple[str, str]] = []
    for c in customers.values():
        blocks.append(
            (
                c.cid,
                f'RECORD customer id={c.cid} name="{c.name}" city={c.city} tier={c.tier}',
            )
        )
    for o in orders.values():
        blocks.append(
            (
                o.oid,
                f"RECORD order id={o.oid} customer={o.cid} "
                f"amount={o.cents // 100}.{o.cents % 100:02d} "
                f"status={o.status} warehouse={o.warehouse}",
            )
        )
    vault_items = list(vaults.items())
    for i in range(n_memos):
        sentences = [
            rng.choice(MEMO_SENTENCES).format(n=rng.randint(2, 40))
            for _ in range(rng.randint(3, 5))
        ]
        key = ""
        if i < len(vault_items):
            vid, code = vault_items[i]
            sentences.insert(
                rng.randint(0, len(sentences)),
                f"For the record, the badge code for vault {vid} is {code}.",
            )
            key = vid
        blocks.append((key, f"MEMO {1000 + i}: " + " ".join(sentences)))

    record_chars = sum(len(b) + 1 for _, b in blocks)
    log_counts: dict[tuple[str, str], int] = {}
    log_lines: list[str] = []
    used = record_chars
    second = 0
    while used < target_chars:
        second += rng.randint(1, 9)
        svc = rng.choice(SERVICES)
        level = _weighted(rng, LEVELS)
        code = f" code=E{rng.randint(100, 599)}" if level == "ERROR" else ""
        stamp = f"2026-03-{1 + second // 86400 % 28:02d}T{second // 3600 % 24:02d}:"
        stamp += f"{second // 60 % 60:02d}:{second % 60:02d}Z"
        line = (
            f"{stamp} host=web-{rng.randint(1, 40):02d} svc={svc} level={level}{code}"
            f' msg="{rng.choice(MESSAGES)}" req={rng.getrandbits(32):08x}'
        )
        log_lines.append(line)
        log_counts[(svc, level)] = log_counts.get((svc, level), 0) + 1
        used += len(line) + 1

    # Records and memos go at random positions between log lines, keeping log order.
    slots = sorted(rng.randint(0, len(log_lines)) for _ in blocks)
    rng.shuffle(blocks)
    out: list[str] = []
    keyed_lines: dict[str, int] = {}
    b = 0
    for li in range(len(log_lines) + 1):
        while b < len(blocks) and slots[b] == li:
            key, block = blocks[b]
            if key:
                keyed_lines[key] = len(out)
            out.append(block)
            b += 1
        if li < len(log_lines):
            out.append(log_lines[li])
    total = max(1, len(out) - 1)
    positions = {k: round(v / total, 4) for k, v in keyed_lines.items()}
    return Haystack(
        name=name,
        seed=seed,
        text="\n".join(out) + "\n",
        customers=customers,
        orders=orders,
        vaults=vaults,
        log_counts=log_counts,
        positions=positions,
    )
