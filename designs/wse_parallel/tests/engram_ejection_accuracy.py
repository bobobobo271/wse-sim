"""Check production Engram joins against native receiver pressure windows."""

import argparse
from pathlib import Path
from time import perf_counter

from fast_accuracy import compare, native, native_output, save, sha
from fast_runtime.engine import simulate
from fast_runtime.fabric import ENGRAM_EJECTION_MODEL, HBM_RETURN_MODEL, route


def parse(path):
    header, *rows = path.read_text().splitlines()
    depth, opened, count = map(int, header.split())
    flows = []
    for i, row in enumerate(rows):
        flow, src, size, release, cls, *destinations = map(int, row.split())
        n, *dst = destinations
        if flow != i or cls != 0 or n != 1 or len(dst) != 1:
            raise ValueError("expected one PGAS destination for each flow")
        flows.append((src, dst, size, release, cls))
    if len(flows) != count:
        raise ValueError("flow count differs from the frozen window")
    return depth, bool(opened), flows


def check(depth, opened, flows, reference):
    native_summary, paths, arrived, retired = reference
    ops, gather = [], []
    for i, (src, dsts, size, release, _) in enumerate(flows):
        name = "hbm.read_data" if src % 40 in (36, 37) else "engram.wkv.gather_rows"
        (dst,) = dsts
        if (
            paths[i] != set(route(src, dst))
            or not release * 33 <= arrived[i][dst] <= retired[i]
        ):
            raise ValueError("invalid native route or completion")
        if name == "engram.wkv.gather_rows":
            gather.append(i)
        ops.append(
            {
                "id": i,
                "kind": "noc",
                "name": name,
                "src": src,
                "dst": dst,
                "bytes": size,
                "release_tick": release * 33,
                "deps": [],
            }
        )
    writes = []
    for i in gather:
        writes.append(len(ops))
        # Only score the network gate. A one-cycle stand-in keeps local SRAM
        # movement out of the native fabric time being compared.
        ops.append(
            {
                "id": len(ops),
                "kind": "barrier",
                "name": "engram.wkv.gather_write",
                "deps": [i],
            }
        )
    join = len(ops)
    ops.append(
        {
            "id": join,
            "kind": "sram",
            "name": "engram.wkv.gather_read",
            "bytes": 64,
            "deps": writes,
        }
    )
    plan = {
        "operations": ops,
        "hardware": {
            "topology": {"credits_per_directed_link": depth, "open_calendar": opened}
        },
        "hbm_return_merge_model": HBM_RETURN_MODEL,
    }
    anchor = max(flows[i][3] for i in gather) * 33
    native_tail = max(arrived[i][flows[i][1][0]] for i in gather) - anchor
    result = {}
    flow_signature = None
    for label, setting in (("control", None), ("receiver", ENGRAM_EJECTION_MODEL)):
        start = perf_counter()
        summary, events = simulate(
            {**plan, "engram_gather_ejection_model": setting}, trace_level="detail"
        )
        elapsed = perf_counter() - start
        if not summary["drained"] or tuple(
            summary["traffic"][key]
            for key in (
                "network_payload_bytes",
                "received_payload_bytes",
                "network_edge_wire_bytes",
            )
        ) != tuple(native_summary[key] for key in ("injected", "received", "wire")):
            raise ValueError("flow accounting changed")
        by_id = {row["id"]: row for row in events}
        terminal = by_id[join]
        if any(terminal["start_tick"] < by_id[i]["end_tick"] for i in writes):
            raise ValueError("consumer ran ahead of a shard")
        flow_events = {i: by_id[i] for i in range(len(flows))}
        if flow_signature is None:
            flow_signature = flow_events
        elif flow_events != flow_signature:
            raise ValueError("receiver policy changed individual flow events")
        result[label] = {
            "tail": compare(terminal["start_tick"] - anchor, native_tail),
            "host_seconds": elapsed,
            "drain_floor_tick": terminal.get("receiver_ejection_floor_tick"),
        }
    return {
        "hbm_flows": len(flows) - len(gather),
        "gather_flows": len(gather),
        "native": native_summary,
        "traffic_and_dependencies_passed": True,
        **result,
    }


def holdouts(seed):
    depth, opened, flows = parse(seed)
    start, end = min(t for src, _, _, t, _ in flows if src % 40 not in (36, 37)), max(
        t for _, _, _, t, _ in flows
    )
    for name, size, offset, interleave in (
        ("fresh_48k_staggered", 49152, 19, False),
        ("fresh_asymmetric_banks", 98304, 11, False),
        ("fresh_32k_interwave", 32768, 0, True),
    ):
        rows = []
        for src, dst, length, tick, cls in flows:
            if src % 40 in (36, 37):
                length = (
                    size // 2
                    if name == "fresh_asymmetric_banks" and src % 40 == 37
                    else size
                )
                if interleave:
                    tick = (start + end) // 2
            elif tick == end:
                tick += offset
            rows.append((src, dst, length, tick, cls))
        yield name, depth, opened, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--seed-window", type=Path)
    parser.add_argument("--archive", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = {}
    for path in args.archive:
        depth, opened, flows = parse(path)
        raw = path.with_suffix(".stdout")
        cases[path.stem] = {
            "native_input_sha256": sha(path),
            "native_output_sha256": sha(raw),
            **check(depth, opened, flows, native_output(raw.read_text(), True)),
        }
    for name, depth, opened, flows in (
        holdouts(args.seed_window) if args.seed_window else ()
    ):
        *ref, stdin, stdout = native(args.native, depth, opened, flows, True)
        (args.output / f"{name}.stdin").write_text(stdin)
        (args.output / f"{name}.stdout").write_text(stdout)
        cases[name] = {"fresh_native": True, **check(depth, opened, flows, ref)}
    for name, result in cases.items():
        print(
            name,
            *(
                f"{result[k]['tail']['signed_relative_error']:+.2%}"
                for k in ("control", "receiver")
            ),
            flush=True,
        )
    maximum = max(
        abs(row["receiver"]["tail"]["signed_relative_error"]) for row in cases.values()
    )
    save(
        args.output / "score.json",
        {
            "cases": cases,
            "native_binary_sha256": sha(args.native),
            "max_absolute_group_tail_error": maximum,
            "all_group_tails_under_ten_percent": maximum < 0.1,
        },
    )


if __name__ == "__main__":
    main()
