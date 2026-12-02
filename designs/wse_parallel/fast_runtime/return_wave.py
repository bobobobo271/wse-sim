"""Propagate short, isolated same-class unicast trains through a receive tree."""

from collections import Counter, defaultdict
from functools import lru_cache
from typing import NamedTuple

from .fabric import route

ROUTER_RETURN_MODEL = "wse-short-return-wave-v1"


class ReturnWave(NamedTuple):
    last_visible_cycle: int
    intervals: int
    credit_upper_bound: int


def serve(arrivals, offered, gate):
    """Serve merged unit-rate runs at Calendar openings, counting in intervals.

    Each arrival run is half-open. A sender may offer its entire message at
    once because its first directed link already limits it to one flit per
    cycle. The aggregate output is work-conserving regardless of tie order.
    """
    transitions = Counter()
    for begin, end in arrivals:
        transitions[begin] += 1
        transitions[end] -= 1
    bounds = sorted(transitions.keys() | offered.keys())
    if not bounds:
        return [], 0
    runs = []
    pending = rate = peak = 0
    tick, boundary = bounds[0], 0
    while boundary < len(bounds) or pending:
        if boundary < len(bounds) and tick == bounds[boundary]:
            rate += transitions[tick]
            pending += offered[tick]
            boundary += 1
        until = bounds[boundary] if boundary < len(bounds) else tick + pending
        if not (rate or pending):
            tick = until
            continue
        length = until - tick
        enabled = True
        if gate:
            period, offset, span = gate
            phase = tick % period
            enabled = offset <= phase < offset + span
            following = offset
            if enabled:
                following = offset + span
            elif phase >= offset:
                following = period + offset
            length = min(length, following - phase)
        available = pending + length * rate
        sent = min(length, available) if enabled else 0
        if sent:
            if runs and runs[-1][1] == tick:
                runs[-1] = runs[-1][0], tick + sent
            else:
                runs.append((tick, tick + sent))
        # At either end of a constant-rate window, include arrivals at
        # the current cycle before forwarding/ejection releases credit.
        peak = max(peak, pending + rate, available - sent + int(sent == length))
        pending = available - sent
        tick += length
    return runs, peak


def isolated_return_wave(packets, destination, gate, depth, local=1, interdie=8):
    """Return the atomic receive milestone or None outside proved applicability.

    Packets are (source router, flits, release cycle). Only one packet may be
    outstanding per source. Callers must establish isolation from other
    traffic for the lifetime of this wave. Visibility is for the entire
    receive wave. Individual arrival and retirement orders are not inferred.
    """
    if (
        not 1 <= len(packets) <= 8
        or not 0 <= destination < 1280
        or min(local, interdie) < 1
        or len({source for source, _, _ in packets}) != len(packets)
        or any(
            source == destination
            or source // 160 != destination // 160
            or not 0 < flits <= min(depth, 8)
            or tick < 0
            for source, flits, tick in packets
        )
    ):
        return None
    first = min(tick for _, _, tick in packets)
    # Whole Calendar periods and whole-card offsets preserve the comb
    # routes and gate state. Cache only isolated geometry, never live timing.
    origin = first if gate is None else first // gate[0] * gate[0]
    card_start = destination // 160 * 160
    normalized = tuple(
        sorted(
            (source - card_start, flits, tick - origin)
            for source, flits, tick in packets
        )
    )
    wave = _solve(normalized, destination - card_start, gate, depth, local, interdie)
    if wave is None:
        return None
    return ReturnWave(
        wave.last_visible_cycle + origin, wave.intervals, wave.credit_upper_bound
    )


@lru_cache(maxsize=512)
def _solve(packets, destination, gate, depth, local, interdie):
    parents, children = {}, defaultdict(list)
    offers = defaultdict(Counter)
    for source, flits, tick in packets:
        offers[source][tick] += flits
        for begin, end in route(source, destination):
            if begin not in parents:
                parents[begin] = end
                children[end].append(begin)
            elif parents[begin] != end:
                return None
    intervals = credit = 0

    def traverse(node):
        nonlocal intervals, credit
        incoming = [(child, traverse(child)) for child in children[node]]
        runs, queue_upper = serve(
            [run for _, segments in incoming for run in segments],
            offers[node],
            gate if node in parents else None,
        )
        for child, segments in incoming:
            flight = local if child // 40 == node // 40 else interdie
            cycles = flight + 1
            if gate:
                periods, remainder = divmod(cycles, gate[0])
                in_flight = periods * gate[2] + min(remainder, gate[2])
            else:
                in_flight = cycles
            credit = max(
                credit,
                min(
                    sum(end - start for start, end in segments), in_flight + queue_upper
                ),
            )
        intervals += len(runs)
        if node == destination:
            return runs
        flight = local if node // 40 == parents[node] // 40 else interdie
        return [(begin + flight, end + flight) for begin, end in runs]

    output = traverse(destination)
    if credit > depth:
        return None
    if sum(end - begin for begin, end in output) != sum(n for _, n, _ in packets):
        raise ValueError("isolated return wave lost data")
    return ReturnWave(output[-1][1] - 1, intervals, credit)
