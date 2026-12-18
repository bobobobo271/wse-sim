"""Non-preemptive interval backfilling. Time is integer 1/66 ns ticks.

Only free gaps before each resource's last reservation are retained. A caller
may discard history below a proven dependency frontier. Existing reservations
never move: this is deterministic list scheduling, not chronological arbitration.
"""
from bisect import bisect_right
from collections import defaultdict


class Reservations:
    def __init__(self, tails):
        self.tails = tails
        self.gaps = defaultdict(list)
        self.floor = 0
        self.insertions = 0
        self.inserted_ticks = 0
        self.reservations = 0
        self.max_gaps_per_resource = 0
        self.searches = 0

    def first_fit(self, key, earliest, duration, end_at=None):
        if earliest < self.floor:
            raise ValueError(f'{key}: release {earliest} precedes retired history {self.floor}')
        tail = self.tails[key]
        if earliest >= tail:
            return earliest
        self.searches += 1
        gaps = self.gaps[key]
        i = max(0, bisect_right(gaps, (earliest, float('inf'))) - 1)
        for j in range(i, len(gaps)):
            lo, hi = gaps[j]
            start = max(earliest, lo)
            if start >= hi:
                continue
            end = end_at(start) if end_at else start + duration
            if end <= hi:
                return start
        return max(earliest, tail)

    def reserve(self, key, start, end):
        if start < self.floor or end <= start:
            raise ValueError(f'invalid reservation {key}: {start}..{end}, floor={self.floor}')
        tail = self.tails[key]
        gaps = self.gaps[key]
        if start >= tail:
            lo = max(tail, self.floor)
            if start > lo:
                gaps.append((lo, start))
            self.tails[key] = end
        else:
            i = bisect_right(gaps, (start, float('inf'))) - 1
            if i < 0 or not (gaps[i][0] <= start < end <= gaps[i][1]):
                raise ValueError(f'overlapping reservation {key}: {start}..{end}')
            lo, hi = gaps[i]
            gaps[i:i+1] = ([(lo, start)] if lo < start else []) + ([(end, hi)] if end < hi else [])
            self.insertions += 1
            self.inserted_ticks += end-start
        self.reservations += 1
        self.max_gaps_per_resource = max(self.max_gaps_per_resource, len(gaps))

    def prune(self, frontier):
        if frontier < self.floor:
            raise ValueError('dependency frontier moved backwards')
        self.floor = frontier
        for key, gaps in self.gaps.items():
            i = bisect_right(gaps, (frontier, float('inf')))
            if i and gaps[i-1][1] > frontier:
                i -= 1
            if i:
                del gaps[:i]
            if gaps and gaps[0][0] < frontier:
                gaps[0] = (frontier, gaps[0][1])

    def summary(self):
        return dict(reservations=self.reservations, backfilled_reservations=self.insertions,
                    backfilled_resource_ticks=self.inserted_ticks, searches=self.searches,
                    max_gaps_per_resource=self.max_gaps_per_resource,
                    retained_gaps=sum(map(len,self.gaps.values())), history_frontier=self.floor)
