"""Plan independent per-model ports and aligned Intel tensor groups."""

from dataclasses import dataclass

from catalog import select, verify_entry


@dataclass(frozen=True)
class Route:
    model: str
    cards: int
    tp: int
    port: int

    @property
    def dp(self):
        return self.cards // self.tp

    @classmethod
    def parse(cls, spec):
        try:
            name, cards, tp, port = spec.split(":")
            return cls(name, int(cards), int(tp), int(port))
        except ValueError as e:
            raise ValueError("Use --route MODEL:CARDS:TP:PORT") from e


def validate(routes):
    if not routes or sum(r.cards for r in routes) > 8:
        raise ValueError("One node supports a total of 1..8 HPUs")
    ports = set()
    names = set()
    for r in routes:
        if r.cards < 1 or r.tp not in (1, 2, 4, 8) or r.cards % r.tp:
            raise ValueError(
                "Choose 1, 2, 4 or 8 tensor ranks per replica dividing the route's cards"
            )
        if not 1024 <= r.port <= 65535 or r.port in ports:
            raise ValueError("Each route needs a unique unprivileged port")
        row = select(r.model)
        verify_entry(row)
        if row["repo"] in names:
            raise ValueError("Combine identical checkpoints in one route")
        c = row["config"]
        heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
        if heads % r.tp or (kv % r.tp and r.tp % kv):
            raise ValueError("Head counts cannot be partitioned at this width")
        ports.add(r.port)
        names.add(row["repo"])


def assign(routes, available):
    """Largest width first so singletons cannot fragment the legal TP pairs."""
    validate(routes)
    free = set(available)
    if any(type(i) is not int or i not in range(8) for i in free):
        raise ValueError("Unexpected module ID")
    result = {}
    for r in sorted(routes, key=lambda x: -x.tp):
        groups = []
        for _ in range(r.dp):
            for start in range(0, 8, r.tp):
                group = tuple(range(start, start + r.tp))
                if free.issuperset(group):
                    free.difference_update(group)
                    groups.append(group)
                    break
            else:
                raise ValueError(f"No free aligned group of {r.tp} modules for {r.model}")
        result[r.port] = groups
    return result
