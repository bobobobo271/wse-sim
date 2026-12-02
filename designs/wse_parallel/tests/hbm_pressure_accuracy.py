"""Holdouts for the decode window with eight HBM returns and two gather waves."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter

from fast_accuracy import compare, native, route, save, sha
from fast_runtime.engine import simulate
from fast_runtime.fabric import HBM_RETURN_MODEL


def variants(frozen):
    header, *rows = frozen.read_text().splitlines()
    depth, opened, _ = map(int, header.split())
    returns, gather = [], []
    for i, row in enumerate(rows):
        flow, src, size, release, cls, count, dst = map(int, row.split())
        if flow != i or cls or count != 1:
            raise ValueError("expected contiguous PGAS unicast flows")
        (returns if i < 8 else gather).append((i, src, dst, size, release))
    start = returns[0][-1]
    small_wave, wide_wave = sorted({row[-1] for row in gather})
    if len(gather) != 135 or not all(row[4] == start for row in returns):
        raise ValueError("unexpected frozen window")
    original_size = returns[0][3]
    for name, size, phase, return_count, local in (
        ("hbm32k", 32768, 0, 8, True),
        ("hbm32k_phase1", 32768, 1, 8, True),
        ("hbm32k_phase8", 32768, 8, 8, True),
        ("hbm64k", 65536, 0, 8, True),
        ("hbm256k", 262144, 0, 8, True),
        ("hbm32k_owner_banks_only", 32768, 0, 2, True),
        ("hbm32k_no_local_gather", 32768, 0, 8, False),
        ("gather_only", 32768, 0, 0, True),
    ):
        controllers = [
            (i, src, dst, size, t) for i, src, dst, _, t in returns[:return_count]
        ]

        # Scale the intervening service demand while retaining release phase.
        scaled = {}
        for t in (small_wave, wide_wave):
            periods = round((t - start) * size / (16 * original_size))
            scaled[t] = (
                start + 16 * periods + (t - start) % 16 + phase * (t == wide_wave)
            )

        cohorts = {
            label: [
                (i, src, dst, n, scaled[t])
                for i, src, dst, n, t in gather
                if t == ready and (local or src // 40 != dst // 40)
            ]
            for label, ready in (
                ("early_gather", small_wave),
                ("wide_gather", wide_wave),
            )
        }
        yield name, depth, bool(opened), controllers, cohorts


def metrics(rows):
    errors = [abs(r["arrival"]["signed_relative_error"]) for r in rows]
    distinct = reversed_pairs = ties = 0
    for a, b in combinations(rows, 2):
        a, b = a["arrival"], b["arrival"]
        native_delta = a["reference_ticks"] - b["reference_ticks"]
        candidate_delta = a["candidate_ticks"] - b["candidate_ticks"]
        if native_delta:
            distinct += 1
            reversed_pairs += native_delta * candidate_delta < 0
            ties += candidate_delta == 0
    return {
        "flows": len(rows),
        "flows_under_ten_percent": sum(e < 0.10 for e in errors),
        "median_absolute_relative_error": median(errors),
        "max_absolute_relative_error": max(errors),
        "tail_from_release": compare(
            max(r["arrival"]["candidate_ticks"] for r in rows),
            max(r["arrival"]["reference_ticks"] for r in rows),
        ),
        "distinct_native_order_pairs": distinct,
        "reversed_order_pairs": reversed_pairs,
        "candidate_ties": ties,
    }


def check(binary, dest, name, depth, opened, controllers, cohorts):
    groups = {"hbm": controllers, **cohorts}
    jobs = sorted((row, label) for label, rows in groups.items() for row in rows)
    flows = [(src, [dst], size, release, 0) for (_, src, dst, size, release), _ in jobs]
    start = perf_counter()
    ref, paths, visible, retired, source, raw = native(
        binary, depth, opened, flows, True
    )
    native_seconds = perf_counter() - start
    (dest / f"{name}.stdin").write_text(source)
    (dest / f"{name}.stdout").write_text(raw)
    ops = [
        {
            "id": i,
            "name": "hbm.read_data" if label == "hbm" else "engram.wkv.gather_rows",
            "kind": "noc",
            "card": src // 160,
            "src": src,
            "dst": dst,
            "bytes": n,
            "release_tick": t * 33,
            "deps": [],
        }
        for i, ((_, src, dst, n, t), label) in enumerate(jobs)
    ]
    start = perf_counter()
    stats, events = simulate(
        {
            "hardware": {
                "topology": {
                    "credits_per_directed_link": depth,
                    "open_calendar": opened,
                }
            },
            "operations": ops,
            "hbm_return_merge_model": HBM_RETURN_MODEL,
        },
        trace_level="detail",
    )
    candidate_seconds = perf_counter() - start
    traffic = stats["traffic"]
    if (
        not stats["drained"]
        or len(events) != len(flows)
        or (
            traffic["network_payload_bytes"],
            traffic["received_payload_bytes"],
            traffic["network_edge_wire_bytes"],
        )
        != (ref["injected"], ref["received"], ref["wire"])
    ):
        raise ValueError("incomplete execution or bytes mismatch")
    scores = {label: [] for label in groups}
    for i, event in sorted((row["id"], row) for row in events):
        (original_id, src, dst, _, t), label = jobs[i]
        release = t * 33
        ready, done = event["destination_ticks"][str(dst)], visible[i][dst]
        if paths[i] != set(route(src, dst)) or not (
            release <= ready <= event["src_retire_tick"]
            and release <= done <= retired[i]
        ):
            raise ValueError("route or milestone contract changed")
        scores[label].append(
            {
                "flow": i,
                "frozen_flow": original_id,
                "src": src,
                "dst": dst,
                "release_cycle": t,
                "arrival": compare(ready - release, done - release),
                "retirement": compare(
                    event["src_retire_tick"] - release, retired[i] - release
                ),
            }
        )
    placement = {}
    for row in scores["wide_gather"]:
        group = "same_die" if row["src"] // 40 == row["dst"] // 40 else "cross_die"
        placement.setdefault(group, []).append(row)
    return {
        "native": ref,
        "native_subprocess_seconds": native_seconds,
        "candidate_seconds": candidate_seconds,
        "routes_bytes_and_causality_passed": True,
        "cohorts": {label: metrics(rows) for label, rows in scores.items() if rows},
        "wide_gather_by_placement": {
            group: metrics(rows) for group, rows in sorted(placement.items())
        },
        "flows": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "native_sha256": sha(args.native),
        "frozen_input_sha256": sha(args.frozen),
        "production_model": HBM_RETURN_MODEL,
        "cases": {},
    }
    for name, depth, opened, controllers, cohorts in variants(args.frozen):
        result = check(
            args.native, args.output, name, depth, opened, controllers, cohorts
        )
        report["cases"][name] = result
        save(args.output / "summary.json", report)
        tail = result["cohorts"]["wide_gather"]["tail_from_release"]
        print(name, f"wide-tail error {tail['signed_relative_error']:+.2%}", flush=True)


if __name__ == "__main__":
    main()
