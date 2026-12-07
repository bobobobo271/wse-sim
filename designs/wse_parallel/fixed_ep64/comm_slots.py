"""Finite per-endpoint slots inside the existing communication allocation.

Submission is single threaded. Repeated acquisition before commit aliases the
same endpoint lease (local Engram request/response). A later completion extends
that lease until the receiver has drained the data. No early visibility.
"""
class CommSlots:
    def __init__(self, count, capacity):
        if count < 1 or capacity // count < 4096:
            raise ValueError('invalid communication slot count')
        self.count=count
        self.stride=(capacity//count//4096)*4096 if count>1 else capacity
        self.pool={};self.selected={};self.pending=set()
        self.acquires=0;self.max_bytes=0
    def get(self,key):
        slots=self.pool.setdefault(key,[None]*self.count)
        if key not in self.pending:
            self.selected[key]=min(range(self.count),key=lambda i: (-1 if slots[i] is None else slots[i].end,i))
            self.pending.add(key)
        self.acquires+=1
        return slots[self.selected[key]]

    def next_release_tick(self,key):
        slots = self.pool.get(key)
        if slots is None:
            return 0
        return min(0 if slot is None else slot.end for slot in slots)
    def __setitem__(self,key,value):
        if key not in self.selected:raise AssertionError('release without acquisition')
        slot=self.selected[key];old=self.pool[key][slot]
        if old is not None and value.end<old.end:raise AssertionError('lease release moved backwards')
        self.pool[key][slot]=value;self.pending.discard(key)
    def check(self,nbytes):
        if not 0<=nbytes<=self.stride:raise AssertionError('communication slot overflow')
        self.max_bytes=max(self.max_bytes,nbytes)
    def summary(self):
        if self.pending:raise AssertionError('uncommitted communication lease')
        return dict(slots=self.count,slot_stride_bytes=self.stride,
                    allocated_bytes_per_core=self.count*self.stride,
                    max_message_bytes=self.max_bytes,acquisitions=self.acquires,
                    endpoint_count=len(self.pool),release_policy='conservative route completion and consumer drain')
