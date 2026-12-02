"""Audit native SU credits and competing arrivals from observed gateway grants."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from fast_accuracy import native_output, route, save, sha


def audit(source, observed):
    header, *rows = source.read_text().splitlines()
    depth, opened, count = map(int, header.split())
    if opened or len(rows) != count:
        raise ValueError("expected a closed Calendar and the declared flow count")
    jobs = {}
    for row in rows:
        i, src, n, release, cls, targets, dst = map(int, row.split())
        if cls or targets != 1 or i in jobs:
            raise ValueError("expected unique PGAS unicasts")
        jobs[i] = src, dst, (n + 51) // 52, release

    grants = {}
    general = []
    for seq, line in enumerate(observed.read_text().splitlines()):
        tag, *words = line.split()
        if tag != "su_grant":
            general.append(line)
            continue
        i, node, port, flit, t, _ = map(int, words)
        key = i, node, flit
        if key in grants or t % 16 < 12:
            raise ValueError("duplicate gateway grant or closed PGAS slot")
        grants[key] = (t, seq, port)

    counters, paths, arrivals, retired = native_output(
        "\n".join(general), link_windows=True
    )
    ledger = defaultdict(list)
    offered = defaultdict(list)
    windows = {}
    for line in general:
        tag, *words = line.split()
        if tag == "link_window":
            i, node, port, first, last, wire = map(int, words)
            if port in (6, 7):
                windows[i, node, port] = first, last, wire
    for i, (source_router, target, flits, release) in jobs.items():
        edges = route(source_router, target)
        if (
            set(edges) != paths[i]
            or not release * 33 <= arrivals[i][target] <= retired[i]
        ):
            raise ValueError("route or flow milestone changed")
        for pos, (node, nxt) in enumerate(edges):
            if node // 160 == nxt // 160:
                continue
            if pos == 0 or pos + 1 == len(edges) or node % 160 != 39 or nxt % 160 != 39:
                raise ValueError("gateway-only or non-core endpoint")
            prev = edges[pos - 1][0]
            transit = prev // 160 != node // 160
            link = node, nxt
            times = []
            for f in range(flits):
                t, seq, port = grants[i, node, f]
                prior = grants[i, prev, f][0]
                taken, order, _ = grants[i, nxt, f]
                expected_port = 6 if nxt > node else 7
                flight_in = 200 if transit else 1
                if prior + flight_in > t or t + 200 > taken or port != expected_port:
                    raise ValueError("gateway propagation or port mapping differs")
                ledger[link].append((t, seq, 1))
                ledger[link].append((taken, order, -1))
                offered[link].append((prior + flight_in, t, seq, transit, (i, f)))
                times.append(t)
            if windows.pop((i, node, expected_port)) != (
                min(times),
                max(times),
                flits * 64,
            ):
                raise ValueError("gateway grant bytes do not match the link window")
    if windows:
        raise ValueError("missing grant observations for a directed SU link")

    by_link = {}
    for link, records in sorted(ledger.items()):
        busy = peak = 0
        sent = Counter()
        for t, _, change in sorted(records):
            busy += change
            peak = max(peak, busy)
            if not 0 <= busy <= depth:
                raise ValueError("SU receive credit occupancy out of range")
            if change > 0:
                sent[t] += 1
        if busy or max(sent.values()) > 7:
            raise ValueError("SU did not drain or exceeded raw lanes per cycle")
        # Consider only inputs present before the grant cycle for the opposing
        # stream. A same-tick arrival might commit after the observed grant.
        input_ready = sorted(
            (a, transit, packet) for a, _, _, transit, packet in offered[link]
        )
        waiting = {False: set(), True: set()}
        used = set()
        contested = Counter()
        cursor = 0
        for _, t, _, transit, packet in sorted(offered[link], key=lambda row: row[1:3]):
            while cursor < len(input_ready) and input_ready[cursor][0] < t:
                _, ingress, ready = input_ready[cursor]
                if ready not in used:
                    waiting[ingress].add(ready)
                cursor += 1
            if waiting[not transit]:
                contested["transit" if transit else "local"] += 1
            waiting[transit].discard(packet)
            used.add(packet)
        by_link[f"{link[0]}>{link[1]}"] = {
            "grant_flits": sum(sent.values()),
            "peak_held_credits": peak,
            "peak_flits_per_cycle": max(sent.values()),
            "grants_with_opposite_stream_waiting": dict(contested),
        }

    return {
        "input_sha256": sha(source),
        "native_observation_sha256": sha(observed),
        "native_counters": counters,
        "flow_count": count,
        "directed_su_links": by_link,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--native-output", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    save(args.output, audit(args.input, args.native_output))


if __name__ == "__main__":
    main()
