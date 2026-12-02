"""Validate the D512 attention SRAM ledger and closed per-head timing."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

from extend_core_accuracy import checked_summary, intervals
from fast_runtime.attention import (
    local_service,
    phases,
    profile_supported,
    profile_workspace,
    tail_cube_cycles,
)
from fast_runtime.costs import SSM_MODEL
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from packed_sram_service import read


def operation_phase(name):
    if name == "query_fp32":
        return "q_cast", None
    if name == "input_fp32":
        return "kv_cast", None
    match = re.fullmatch(r"attention_block(\d+)_(.+)", name)
    if match is None:
        return "finish", None
    block, suffix = match.groups()
    phase = {
        "kv": "scores",
        "keys": "scores",
        "dot": "scores",
        "pv": "values",
        "old_output": "accumulate",
        "running_output": "accumulate",
    }.get(suffix, "update")
    return phase, 64 * int(block)


def native_rows(case, bundle=None):
    bundle = bundle or case / "bundle"
    reference = checked_summary(case, 1)
    graph = read(bundle / "workload.json")
    tensors = {t["tensor_id"]: t for t in graph["tensors"]}
    rows, dim = tensors["input"]["shape"]
    if (
        not profile_supported(dim, rows)
        or tensors["query"]["shape"] != [1, dim]
        or reference["wire_bytes"]
        or (case / "execution.core0.output.bin").read_bytes()
        != (bundle / "core0/expected.bin").read_bytes()
    ):
        raise ValueError("expected validated local single-head D512 input")
    allocations = {t["address"]: t["bytes"] for t in tensors.values() if t["bytes"]}
    workspace = sum((n + 255) // 256 * 256 for n in allocations.values())
    if workspace > profile_workspace(rows):
        raise ValueError("attention fixture exceeds its modeled allocation bound")
    ops = graph["operations"]
    keys = {v["op_index"]: operation_phase(v["output"]) for v in ops}
    releases, ends, live = {}, {}, {}
    demand = defaultdict(Counter)
    service_ticks = Counter()
    with (case / "execution.events.jsonl").open("rb") as stream:
        for raw in stream:
            if not raw.startswith(
                (b'{"kind":"op_', b'{"kind":"request"', b'{"kind":"sram_complete"')
            ):
                continue
            row = json.loads(raw)
            index = row["op_index"]
            if index not in keys:
                continue
            kind, tick = row["kind"], row["tick"]
            if row["src_id"] != 0 or row["resource_router"] != 0:
                raise ValueError("local attention used a different SRAM port")
            if kind == "op_release":
                if index in releases:
                    raise ValueError("native attention released an operation twice")
                releases[index] = tick
            elif kind == "op_complete":
                if index in ends:
                    raise ValueError("native attention completed an operation twice")
                ends[index] = tick
            else:
                identity = row["txn_id"]
                entry = (index, row["address"], row["bytes"], row["is_read"])
                if kind == "request":
                    if identity in live:
                        raise ValueError("duplicate SRAM request identity")
                    live[identity] = entry
                else:
                    if live.pop(identity) != entry:
                        raise ValueError(
                            "native SRAM completion changed address or direction"
                        )
                    demand[keys[index]][row["bytes"], row["is_read"]] += 1
                    service_ticks[keys[index]] += tick - row["start_tick"]
    if live or keys.keys() != releases.keys() or keys.keys() != ends.keys():
        raise ValueError("incomplete raw attention transactions")
    clips = defaultdict(int)
    prior = 0
    for i in sorted(keys):
        if not 0 <= prior <= releases[i] <= ends[i]:
            raise ValueError("local attention release order is invalid")
        clips[keys[i]] += ends[i] - prior
        prior = ends[i]
    return {
        "rows": rows,
        "dim": dim,
        "workspace_bytes": workspace,
        "native": reference,
        "native_window_ticks": prior,
        "phases": clips,
        "requests": demand,
        "service_ticks": service_ticks,
        "manifest_sha256": sha(bundle / "hashes.json"),
    }


def head_graph(rows, memory, probe_gates=False):
    ops, owners = [], {}

    def add(key, kind, **fields):
        i = len(ops)
        owners[i] = key
        ops.append(dict(id=i, kind=kind, deps=[i - 1] if i else [], **fields))

    def access(key, beats):
        add(
            key,
            "sram",
            sram_beats=beats,
            bytes=sum(n * (r + w) for n, r, w in beats),
            sram_traffic_class="attention",
        )

    for phase, offset, shape in phases(1, 512, rows):
        key = phase, None if phase == "kv_cast" else offset
        spec = {"shape": shape, "dtype": "fp32", "per_core_work": True}
        if memory:
            reads, writes, _ = local_service(phase, offset, shape, probe_gates)
            if reads:
                access(key, reads)
            add(key, "attention_control", native_opcode=phase, **spec)
        cube = phase in {"scores", "values"}
        opcode = None if cube else phase
        if memory and cube and tail_cube_cycles(phase, shape):
            opcode = f"attention_tail_{phase}"
        add(key, "gemm" if cube else "attention", native_opcode=opcode, **spec)
        if memory:
            access(key, writes)

    return ops, owners


def predicted(rows, latency, memory, probe_gates=False, *, timed=False):
    ops, owners = head_graph(rows, memory, probe_gates)
    plan = {
        "operations": ops,
        "cost_parameters": {"core_model": SSM_MODEL},
        "hardware": {"sram_first_ticks": latency},
    }
    if timed:
        samples = []
        for _ in range(21):
            start = perf_counter()
            simulate(plan, trace_level="none")
            samples.append(perf_counter() - start)
        return median(samples[1:])
    summary, trace = simulate(plan)
    if not summary["drained"]:
        raise ValueError("attention replay failed to drain")
    intervals_by_phase = defaultdict(int)
    for e in trace:
        intervals_by_phase[owners[e["id"]]] += e["end_tick"] - e["ready_tick"]
    return summary, intervals_by_phase


def score(case, latency, bundle=None):
    native = native_rows(case, bundle)
    rows = native["rows"]
    old, _ = predicted(rows, latency, memory=False)
    fast, costs = predicted(rows, latency, memory=True, probe_gates=True)
    production, _ = predicted(rows, latency, memory=True)
    phase_scores = []
    for key, ticks in native["phases"].items():
        phase, offset = key
        est = costs[key]
        phase_scores.append(
            {
                "phase": phase,
                "offset": offset,
                "native_ticks": ticks,
                "predicted_ticks": est,
                "error": est / ticks - 1,
                "native_sram_occupied_ticks": native["service_ticks"][key],
                "native_sram_beats": [
                    [n, count, is_read]
                    for (n, is_read), count in sorted(native["requests"][key].items())
                ],
            }
        )
    actual = native["native_window_ticks"]
    return {
        "case": case.name,
        "selected_positions": rows,
        "latency_ticks": latency,
        "native_ticks": actual,
        "old_compute_only_ticks": old["model_ticks"],
        "predicted_with_probe_ticks": fast["model_ticks"],
        "predicted_production_ticks": production["model_ticks"],
        "closed_error": fast["model_ticks"] / actual - 1,
        "production_error": production["model_ticks"] / actual - 1,
        "max_phase_error": max(abs(row["error"]) for row in phase_scores),
        "phase_scores": phase_scores,
        "native": native["native"],
        "workspace_bytes": native["workspace_bytes"],
        "manifest_sha256": native["manifest_sha256"],
    }


def tail_cubes(root):
    result = []
    for n in (65, 66):
        base = root / f"d512-s{n}"
        traced = root / f"tail{n}-cube"
        if read(base / "execution.summary.json") != read(
            traced / "execution.summary.json"
        ):
            raise ValueError("collecting the native tail trace perturbed the reference")
        ops = read(base / "bundle/workload.json")["operations"]
        trace = intervals(traced / "ssm.core0.swimlane.json", ops)
        for v in trace:
            if (
                v["tensor"] in ("attention_block1_dot", "attention_block1_pv")
                and v["unit"] == "CUBE"
            ):
                phase = "scores" if v["tensor"].endswith("_dot") else "values"
                m, n_out, k = v["dims"]
                if tail_cube_cycles(phase, (m, k, n_out)) != v["cycles"]:
                    raise ValueError(
                        "native tail CUBE residence differs from the profile"
                    )
                result.append(dict(selected_positions=n, **v))
    if len(result) != 4:
        raise ValueError("native attention did not emit both direct tail contractions")
    return result


def multicast_score(case, quiet_case=None):
    """Compare real heads synchronized by one native multicast and SRAM barrier."""
    meta = read(case / "validation.json")
    lanes = meta["lanes"] if "lanes" in meta else [0, meta["other_lane"]]
    native = checked_summary(case, len(lanes))
    bundle = case / "bundle"
    workload = read(bundle / "workload.json")
    by_name = {op["output"]: op["op_index"] for op in workload["operations"]}
    tensors = {t["tensor_id"]: t for t in workload["tensors"]}
    routers = [lane // 34 * 40 + lane % 34 for lane in lanes]
    routes = dict(
        tuple(map(int, row.split()))
        for row in (bundle / "core_routes.tsv").read_text().splitlines()
    )
    if routes != dict(enumerate(routers)) or len(native["cores"]) != len(lanes):
        raise ValueError("multicast fixture uses the wrong physical routers")
    copies, launches, commits, wire = defaultdict(dict), {}, {}, 0
    with (case / "execution.events.jsonl").open("rb") as stream:
        for raw in stream:
            if not raw.startswith((b'{"kind":"op_', b'{"kind":"copy_')):
                continue
            row = json.loads(raw)
            kind = row["kind"]
            if kind == "op_release":
                launches[row["op_index"]] = row["tick"]
            elif kind == "op_complete":
                commits[row["op_index"]] = row["tick"]
            else:
                if row["copy_id"] != 0:
                    raise ValueError(
                        "expected one native multicast, not per-peer copies"
                    )
                if kind == "copy_link":
                    wire += row["wire_bytes"]
                    continue
                if row["router"] in copies[kind]:
                    raise ValueError("native multicast repeated a milestone")
                copies[kind][row["router"]] = row
    send = copies["copy_send"][0]
    retired = copies["copy_retire"][0]
    arrivals, visible = copies["copy_arrive"], copies["copy_visible"]
    ends = [commits[by_name[tensor]] for tensor in meta["compared_outputs"]]
    starts = [launches[by_name[f"head_tp{i}_kv_fp32"]] for i in range(len(lanes))]
    tile_bytes = 64 * 512 * 2
    if (
        len(ends) != len(lanes)
        or max(starts) >= min(ends)
        or send["bytes"] != tile_bytes
        or wire != native["wire_bytes"]
        or set(arrivals) != set(routers[1:])
        or set(visible) != set(arrivals)
        or max(row["tick"] for row in visible.values()) > min(starts[1:])
        or max(row["tick"] for row in arrivals.values()) > retired["tick"]
        or any(
            not send["commit_tick"] < arrivals[r]["tick"] < visible[r]["tick"]
            or arrivals[r]["commit_tick"] != visible[r]["tick"]
            or arrivals[r]["flow_id"] != send["flow_id"]
            or visible[r]["flow_id"] != send["flow_id"]
            or visible[r]["address"] != tensors[f"head_tp{i}_kv"]["address"]
            or visible[r]["bytes"] != tile_bytes
            for i, r in enumerate(routers[1:], 1)
        )
    ):
        raise ValueError("KV visibility, wire volume or native head overlap is invalid")

    local, keys = head_graph(64, memory=True, probe_gates=True)
    join = len(local) * len(lanes)
    kv_first = min(i for i, key in keys.items() if key[0] == "kv_cast")
    ops = []
    for i, lane in enumerate(lanes):
        shift = i * len(local)
        for op in local:
            deps = [shift + dep for dep in op["deps"]]
            if i and op["id"] == kv_first:
                deps.extend(range(join + 2, join + len(lanes) + 1))
            ops.append(dict(op, id=op["id"] + shift, deps=deps, core=lane))
    ops.extend(
        [
            {"id": join, "kind": "sram", "bytes": tile_bytes, "core": 0},
            {
                "id": join + 1,
                "kind": "noc",
                "deps": [join],
                "bytes": tile_bytes,
                "src": 0,
                "destinations": routers[1:],
                "priority": "collective",
            },
            *(
                {
                    "id": join + 2 + i,
                    "kind": "sram",
                    "deps": [join + 1],
                    "bytes": tile_bytes,
                    "core": lane,
                }
                for i, lane in enumerate(lanes[1:])
            ),
        ]
    )
    top = {
        "operations": ops,
        "cost_parameters": {"core_model": SSM_MODEL},
        "hardware": {"sram_first_ticks": 660},
    }
    summary, trace = simulate(top)
    if (
        not summary["drained"]
        or summary["traffic"]["network_edge_wire_bytes"] != wire
        or summary["traffic"]["network_payload_bytes"] != tile_bytes
        or summary["traffic"]["received_payload_bytes"] != tile_bytes * (len(lanes) - 1)
    ):
        raise ValueError("fast backend lost the native multicast's physical traffic")
    timeline = {v["id"]: v for v in trace}
    barrier = max(
        timeline[i]["end_tick"] for i in range(join + 2, join + len(lanes) + 1)
    )
    fast_ends = [
        timeline[(i + 1) * len(local) - 1]["end_tick"] for i in range(len(lanes))
    ]
    if any(
        timeline[i * len(local) + kv_first]["start_tick"] < barrier
        for i in range(1, len(lanes))
    ):
        raise ValueError("fast head read an uncommitted KV")
    fast_multicast = timeline[join + 1]
    destinations = {
        str(r): {
            "native_arrival_tick": arrivals[r]["tick"],
            "native_sram_visible_tick": visible[r]["tick"],
            "native_consume_tick": starts[i],
            "fast_arrival_tick": fast_multicast["destination_ticks"][str(r)],
        }
        for i, r in enumerate(routers[1:], 1)
    }
    error = summary["model_ticks"] / max(ends) - 1
    head_errors = [fast / ref - 1 for fast, ref in zip(fast_ends, ends, strict=True)]
    if abs(error) >= 0.1 or max(map(abs, head_errors)) >= 0.1:
        raise ValueError("attention fanout timing is outside the tolerance")
    report = {
        "lanes": lanes,
        "heads": len(lanes),
        "native_ticks": max(ends),
        "predicted_ticks": summary["model_ticks"],
        "signed_error": error,
        "head_errors": head_errors,
        "payload_bytes": tile_bytes,
        "wire_bytes": wire,
        "native_retire_tick": retired["tick"],
        "native_input_visible_tick": max(row["tick"] for row in visible.values()),
        "native_input_consume_tick": min(starts[1:]),
        "destinations": destinations,
        "bundle_sha256": sha(bundle / "hashes.json"),
        "ssm_probe_sha256": meta["binary_sha256"],
        "native_trace_enabled_host_seconds": read(case / "execution.scheduler.json")[
            "host_simulation_seconds"
        ],
    }
    if quiet_case is not None:
        if checked_summary(quiet_case, len(lanes)) != native:
            raise ValueError("disabling trace changed the native multicast result")
        fast_quiet, _ = simulate(top, trace_level="none")
        if any(
            fast_quiet[key] != value
            for key, value in summary.items()
            if key not in {"cache_hits", "cache_misses"}
        ):
            raise ValueError("disabling trace changed fast multicast counters")
        samples = []
        for _ in range(20):
            start = perf_counter()
            simulate(top, trace_level="none")
            samples.append(perf_counter() - start)
        elapsed = read(quiet_case / "execution.scheduler.json")[
            "host_simulation_seconds"
        ]
        report["host_timing_no_trace"] = {
            "native_cycle_seconds": elapsed,
            "fast_samples_seconds": samples,
            "fast_median_seconds": median(samples),
            "speed_ratio": elapsed / median(samples),
        }
    return report


def quiet_speed(case, scored):
    if read(case / "execution.summary.json") != scored["native"]:
        raise ValueError("quiet S129 reference changed output or simulated timing")
    elapsed = read(case / "execution.scheduler.json")["host_simulation_seconds"]
    fast = predicted(
        129, scored["latency_ticks"], memory=True, probe_gates=True, timed=True
    )
    return {
        "scope": "one active D512 head; same workload and local SRAM service; both sides omit trace output",
        "latency_ticks": scored["latency_ticks"],
        "native_window_ticks": scored["native_ticks"],
        "predicted_window_ticks": scored["predicted_with_probe_ticks"],
        "absolute_timing_error": abs(scored["closed_error"]),
        "max_phase_error": scored["max_phase_error"],
        "core_config_sha256": sha(case / "execution.core_config.json"),
        "elf_bundle_manifest_sha256": scored["manifest_sha256"],
        "native_cycle_seconds": elapsed,
        "native_host_samples": 1,
        "fast_median_of_20_seconds": fast,
        "host_speed_ratio": elapsed / fast,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-64", type=Path, required=True)
    parser.add_argument("--quiet-129", type=Path)
    parser.add_argument("--quiet-129-20", type=Path)
    parser.add_argument("--multicast", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = args.root
    fits = [
        score(args.calibration_64 / "trace", 660, args.calibration_64 / "bundle"),
        *(score(root / f"d512-s{n}", 660) for n in (65, 66, 129)),
    ]
    holdouts = [
        *(score(root / f"d512-s{n}", 660) for n in (130, 193, 258)),
        score(root / "d512-s129-20", 1320),
    ]
    report = {
        "training": fits,
        "holdouts": holdouts,
        "native_tail_cubes": tail_cubes(root),
    }
    if args.multicast:
        report["two_head_cross_die"] = multicast_score(args.multicast)
    if args.quiet_129:
        report["same_head_host_timing"] = quiet_speed(args.quiet_129, fits[-1])
    if args.quiet_129_20:
        report["same_head_host_timing_20ns"] = quiet_speed(
            args.quiet_129_20, holdouts[-1]
        )
    write(args.report or root / "score.json", report)
    if any(
        max(
            abs(case["closed_error"]),
            abs(case["production_error"]),
            case["max_phase_error"],
        )
        >= 0.10
        for case in holdouts
    ):
        raise ValueError("attention holdout exceeds the 10 percent timing limit")
    if any(
        v["host_speed_ratio"] < 100
        for k, v in report.items()
        if k.startswith("same_head_host")
    ):
        raise ValueError("paired attention host speed ratio is below 100")


if __name__ == "__main__":
    main()
