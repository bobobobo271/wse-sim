"""Atomic finite code/data allocations and per-card code-transfer slots.

Only dependency-ready requests enter admission. A blocked request owns none of
its requested resources, including when it spans disjoint physical core groups.
"""

from collections import defaultdict


class ReservationPools:
    def __init__(self, limits, partitions):
        self.limits = limits
        self.partitions = partitions
        self.live = {}
        self.used = defaultdict(int)
        self.peak = defaultdict(int)
        self.waiters = defaultdict(list)

    def claims(self, op):
        card = op.get("card", 0)
        claims = op.get("allocation_claims")
        if claims is None:
            width = op.get("cores", 1)
            minimum = (op.get("bytes", 0) + width - 1) // width
            amount = op.get("reservation_bytes_per_core", minimum)
            if amount < minimum:
                raise ValueError("reservation smaller than its requested bytes")
            claims = [
                {
                    "pool": "staging",
                    "core": op.get("core", 0),
                    "cores": width,
                    "bytes_per_core": amount,
                }
            ]
        if not claims:
            raise ValueError("empty allocation claims")
        requested = defaultdict(int)
        for claim in claims:
            pool = claim["pool"]
            core, width = claim["core"], claim["cores"]
            transfer_slot = pool == "code_transfer"
            amount = claim["slots"] if transfer_slot else claim["bytes_per_core"]
            if (
                pool not in self.limits
                or type(amount) is not int
                or amount <= 0
                or type(core) is not int
                or type(width) is not int
                or core < 0
                or width <= 0
                or core + width > 136
                or (
                    transfer_slot
                    and (core != 0 or width != 1 or "bytes_per_core" in claim)
                )
            ):
                raise ValueError("invalid allocation claim")
            for representative in self.partitions[card, core, width]:
                requested[pool, card, representative] += amount
        if any(amount > self.limits[key[0]] for key, amount in requested.items()):
            raise ValueError("program allocation exceeds per-core pool capacity")
        return dict(requested)

    def acquire(self, op, index, tick):
        token = (op.get("card", 0), op["buffer_id"])
        if token in self.live:
            raise ValueError("duplicate live allocation")
        requested = self.claims(op)
        blocked = next(
            (
                key
                for key, amount in requested.items()
                if self.used[key] + amount > self.limits[key[0]]
            ),
            None,
        )
        if blocked is not None:
            self.waiters[blocked].append(index)
            return False
        self.live[token] = requested, tick
        for key, amount in requested.items():
            self.used[key] += amount
            self.peak[key] = max(self.peak[key], self.used[key])
        return True

    def release(self, op):
        token = (op.get("card", 0), op["buffer_id"])
        if token not in self.live:
            raise ValueError("allocation release without acquisition")
        requested, begin = self.live.pop(token)
        wake = []
        for key, amount in requested.items():
            self.used[key] -= amount
            wake.extend(self.waiters.pop(key, ()))
        return begin, wake

    def peaks(self, pool):
        return {
            f"{card}.{core}": amount
            for (name, card, core), amount in self.peak.items()
            if name == pool
        }
