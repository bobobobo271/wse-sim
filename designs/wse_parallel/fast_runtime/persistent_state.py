"""Finite workspace ownership and completion-gated 4-byte visibility.

This ledger tracks valid versions, not numerical tensor values. It adds no
modeled delay; all acceptance/completion times come from memory service events.
"""

from collections import defaultdict


class PersistentState:
    def __init__(self, capacity, workspace_bases):
        self.capacity = capacity
        self.workspace_bases = workspace_bases
        self.regions = {}
        self.words = {}
        self.readers = defaultdict(set)
        self.writers = {}
        self.active = {}
        self.committed_words = 0
        self.read_words = 0

    def acquire(self, op):
        layout = op["persistent_layout"]
        card, core = op.get("card", 0), op.get("core", 0)
        offset, size, base = (
            layout[k] for k in ("workspace_offset", "bytes", "address")
        )
        claim = [
            {"pool": "workspace", "core": core, "cores": 1, "bytes_per_core": size}
        ]
        token = card, op["buffer_id"]
        if (
            token in self.regions
            or op.get("cores", 1) != 1
            or op.get("allocation_claims") != claim
            or any(type(x) is not int for x in (offset, size, base))
            or offset < 0
            or size <= 0
            or base < 0
            or any(x % 4 for x in (offset, size, base))
            or offset + size > self.capacity
            or self.workspace_bases.get(f"{card}.{core}") != base - offset
        ):
            raise ValueError("invalid persistent workspace lease")
        for (other_card, _), region in self.regions.items():
            if other_card == card and region["core"] == core:
                if base - offset != region["address"] - region["workspace_offset"]:
                    raise ValueError("same core has inconsistent workspace base")
                if max(base, region["address"]) < min(
                    base + size, region["address"] + region["bytes"]
                ):
                    raise ValueError("persistent workspace address overlap")
        self.regions[token] = {**layout, "core": core}

    def release(self, op):
        token = op.get("card", 0), op["buffer_id"]
        if token not in self.regions:
            return
        if any(k[:2] == token for k in self.writers) or any(
            k[:2] == token and v for k, v in self.readers.items()
        ):
            raise ValueError("persistent workspace released with in-flight accesses")
        del self.regions[token]
        self.words = {k: v for k, v in self.words.items() if k[:2] != token}
        self.readers = defaultdict(
            set, {k: v for k, v in self.readers.items() if k[:2] != token}
        )

    def begin(self, op):
        ident = op["id"]
        if ident in self.active:
            raise ValueError("persistent access admitted twice")
        pending, used = [], set()
        for access in op["persistent_accesses"]:
            token = op.get("card", 0), access["buffer_id"]
            region = self.regions.get(token)
            offset, size, address, version = (
                access[k] for k in ("offset", "bytes", "address", "version")
            )
            mode = access["mode"]
            if (
                region is None
                or region["core"] != op.get("core", 0)
                or op.get("cores", 1) != 1
                or any(type(x) is not int for x in (offset, size, address, version))
                or mode not in ("read", "write")
                or offset < 0
                or size <= 0
                or version < 0
                or offset % 4
                or size % 4
                or offset + size > region["bytes"]
                or address != region["address"] + offset
            ):
                raise ValueError("invalid persistent access range, version or owner")
            for word in range(offset // 4, (offset + size) // 4):
                key = (*token, word)
                if (
                    key in used
                    or key in self.writers
                    or (mode == "write" and self.readers.get(key))
                ):
                    raise ValueError("overlapping persistent in-flight accesses")
                if mode == "read" and self.words.get(key) != version:
                    raise ValueError(
                        "persistent read observed missing or stale version"
                    )
                if mode == "write" and key in self.words and version <= self.words[key]:
                    raise ValueError("duplicate or regressing persistent write version")
                used.add(key)
                pending.append((key, mode, version))
        if not pending:
            raise ValueError("empty persistent access")
        if op["kind"] != "sram" or len(pending) * 4 > op["bytes"]:
            raise ValueError("persistent access exceeds SRAM service bytes")
        # Validation above is atomic: an invalid later field leaves no claims.
        for key, mode, _ in pending:
            if mode == "read":
                self.readers[key].add(ident)
            else:
                self.writers[key] = ident
        self.active[ident] = pending

    def complete(self, op):
        ident = op["id"]
        if ident not in self.active:
            raise ValueError("persistent completion without admission")
        for key, mode, version in self.active.pop(ident):
            if mode == "read":
                self.readers[key].remove(ident)
                if not self.readers[key]:
                    del self.readers[key]
                self.read_words += 1
            else:
                if self.writers.pop(key) != ident:
                    raise ValueError("persistent completion identity differs")
                self.words[key] = version
                self.committed_words += 1

    def drained(self):
        return not (
            self.regions or self.active or self.readers or self.writers or self.words
        )
