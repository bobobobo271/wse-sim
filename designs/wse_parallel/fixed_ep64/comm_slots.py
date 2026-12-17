"""Finite per-endpoint slots inside the existing communication allocation.

Submission is single threaded. Repeated acquisition before commit aliases the
same endpoint lease (local Engram request/response). A later completion extends
that lease until the receiver has drained the data. No early visibility.
"""
from contextlib import contextmanager


class CommSlots:
    def __init__(self, count, capacity):
        if count < 1 or capacity // count < 4096:
            raise ValueError('invalid communication slot count')
        self.count=count
        self.stride=(capacity//count//4096)*4096 if count>1 else capacity
        self.pool={};self.selected={};self.pending=set()
        self.acquires=0;self.max_bytes=0
        self.restricted_cores = ()
        self.release_cache = {}

    @contextmanager
    def reserve_first_half(self, cores):
        """Keep the first half available for later reservations on these cores."""
        assert not self.restricted_cores and not self.pending and self.count >= 2
        self.release_cache.clear()
        self.restricted_cores = cores
        try:
            yield
            assert not self.pending
        finally:
            self.release_cache.clear()
            self.restricted_cores = ()

    def usable_slots(self, key):
        start = self.count//2 if self.restricted_cores and key[1] in self.restricted_cores else 0
        return range(start,self.count)

    def get(self,key):
        slots = self.pool.get(key)
        if slots is None:
            slots = self.pool[key] = [None]*self.count
        if key not in self.pending:
            # First unused slot wins. Otherwise keep the lowest index on ties.
            best = None
            for i in self.usable_slots(key):
                if slots[i] is None:
                    chosen = i
                    break
                if best is None or slots[i].end < best:
                    best,chosen = slots[i].end,i
            self.selected[key] = chosen
            self.pending.add(key)
        self.acquires+=1
        return slots[self.selected[key]]

    def next_release_tick(self,key):
        slots = self.pool.get(key)
        if slots is None:
            return 0
        best = None
        for i in self.usable_slots(key):
            entry = slots[i]
            if entry is None:
                return 0
            if best is None or entry.end < best:
                best = entry.end
        return best

    def __setitem__(self,key,value):
        if key not in self.selected:raise AssertionError('release without acquisition')
        slot=self.selected[key];old=self.pool[key][slot]
        if old is not None and value.end<old.end:raise AssertionError('lease release moved backwards')
        self.pool[key][slot]=value;self.pending.discard(key)
        self.release_cache.pop(key,None)
    def check(self,nbytes):
        if not 0<=nbytes<=self.stride:raise AssertionError('communication slot overflow')
        self.max_bytes=max(self.max_bytes,nbytes)
    def summary(self):
        if self.pending:raise AssertionError('uncommitted communication lease')
        return dict(slots=self.count,slot_stride_bytes=self.stride,
                    allocated_bytes_per_core=self.count*self.stride,
                    max_message_bytes=self.max_bytes,acquisitions=self.acquires,
                    endpoint_count=len(self.pool),release_policy='conservative route completion and consumer drain')
