"""Predict lowered FP4 request demand from small tiles and score native holdouts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from artifact_io import digest
from fast_runtime.engine import simulate
from fast_runtime.packed import (
    FP4_SRAM_REFERENCE,
    FP4_SRAM_TRAINING_SHAPE,
    fp4_sram_beats,
)
from packed_expert_accuracy import burst_ticks, metadata, read, request_footprint, save


def phase(output):
    if "_activation_" in output or "_x_k" in output:
        return "activation"
    if "_weight_" in output or output.endswith(("_transposed", "_weight")):
        return "decode"
    if output.endswith("_matmul"):
        return "matmul"
    if output.endswith("_sum"):
        return "accumulate"
    if output.endswith(("_bf16", "_fp32", "_joined", "_output", "_buffer")):
        return "finish"
    raise ValueError(f"unclassified lowered operator {output}")


def multiplicities(k, n):
    if k % 128 or n % 32 or min(k, n) <= 0:
        raise ValueError("this comparison uses complete K128 x N32 panels")
    kt, nt = k // 128, n // 32
    return {
        "activation": kt,
        "decode": kt * nt,
        "matmul": kt * nt,
        "accumulate": (kt - 1) * nt,
        "finish": nt,
    }


def observed(case, program=None):
    workload = read((program or case) / "bundle/workload.json")
    names = {op["op_index"]: phase(op["output"]) for op in workload["operations"]}
    counts = defaultdict(Counter)
    for node in request_footprint(case, program=program)["operations"]:
        item = names[node["id"]] if node["id"] else "boot"
        counts[item][("launch", 0, False)] += bool(node["id"])
        for burst in node["bursts"]:
            key = burst["tier"], burst["bytes"], burst["read"]
            counts[item][key] += burst["count"]
    return counts


def scaled(small, large, k, n):
    copies = multiplicities(k, n)
    predicted = {
        name: Counter(
            {
                key: round(count * copies[name] / base)
                for key, count in large[name].items()
            }
        )
        for name, base in multiplicities(256, 64).items()
    }
    # The early runtime writes constants from activation and weight tiles.
    # Use the nonnegative two-shape slope for each observed request size.
    boot = Counter()
    for key in small["boot"].keys() | large["boot"].keys():
        weights = max(
            0, min(small["boot"][key], large["boot"][key] / 2 - small["boot"][key])
        )
        activations = small["boot"][key] - weights
        boot[key] = round(
            activations * copies["activation"] + weights * copies["decode"]
        )
    predicted["boot"] = boot
    return predicted


def predict_ticks(by_phase, issue_ticks, latency):
    """Collapse the commutative single-port service sum by phase and beat size."""
    return sum(
        counts[("launch", 0, False)] * issue_ticks
        + sum(
            count * burst_ticks(tier, size, latency)
            for (tier, size, _), count in counts.items()
            if tier != "launch"
        )
        for counts in by_phase.values()
    )


def occupied_sram(case, latency):
    """Read actual reservations. A queued dependency can delay visibility."""
    counts, ticks = Counter(), Counter()
    end = 0
    with (case / "execution.events.jsonl").open("rb") as stream:
        for line in stream:
            if not line.startswith(b'{"kind":"sram_complete",'):
                continue
            row = json.loads(line)
            if row["src_id"] != 0:
                continue
            tier = row["storage_tier"]
            start, ready = row["start_tick"], row["service_end_tick"]
            if start < end or ready > row["tick"]:
                raise ValueError("overlapping native reservations on the SRAM port")
            if ready - start != burst_ticks(tier, row["bytes"], latency):
                raise ValueError("native SRAM service width differs from stated clock")
            end = ready
            counts[tier] += 1
            ticks[tier] += ready - start
    return counts, ticks


def traffic(by_phase):
    result = {}
    for phase_name, counts in sorted(by_phase.items()):
        totals = Counter({"launches": counts[("launch", 0, False)]})
        for (tier, size, is_read), count in counts.items():
            if tier != "launch" and count:
                totals[f"{tier}_transactions"] += count
                direction = "read" if is_read else "write"
                totals[f"{tier}_{direction}_bytes"] += count * size
        result[phase_name] = dict(totals)
    return result


def check_summary(ref):
    if not (
        ref["numeric_equal"]
        and ref["drained"]
        and ref["stop_code"] == 0
        and ref["sent"] == ref["received"] > 0
        and ref["cores"][0]["retired_blocks"] > 0
    ):
        raise ValueError("native run did not validate completion")


def score(case, prediction, actual, issue, latency, summary, shape):
    check_summary(summary)
    tick = predict_ticks(prediction, issue, latency)
    native_counts, native_ticks = occupied_sram(case, latency)
    for tier in ("sram", "doorbell"):
        count = sum(
            number
            for counts in actual.values()
            for (kind, _, _), number in counts.items()
            if kind == tier
        )
        if count != native_counts[tier]:
            raise ValueError("native SRAM reservation/issue counts disagree")
    ops, sram_phases = [], {}
    for i, names in enumerate(
        (("activation",), ("decode",), ("matmul",), ("accumulate", "finish"))
    ):
        name = names[0] if len(names) == 1 else "epilogue"
        beats = fp4_sram_beats(*shape, name)
        ops.append(
            {
                "id": i,
                "name": name,
                "kind": "sram",
                "sram_beats": beats,
                "bytes": sum(size * (r + w) for size, r, w in beats),
                "deps": [i - 1] if i else [],
            }
        )
        sram_phases[name] = sum(
            count * burst_ticks("sram", size, latency)
            for phase_name in names
            for (tier, size, _), count in actual[phase_name].items()
            if tier == "sram"
        )
    data_service, events = simulate(
        {"operations": ops, "hardware": {"sram_first_ticks": latency}}
    )
    data_native_ticks = sum(sram_phases.values())
    if data_service["resources"]["SRAM.0.0"] != data_service["model_ticks"]:
        raise ValueError("isolated production batches did not occupy a single port")
    stage_errors = {}
    for row in events:
        reference = sram_phases[row["name"]]
        modeled = row["end_tick"] - row["start_tick"]
        stage_errors[row["name"]] = {
            "native_ticks": reference,
            "modeled_ticks": modeled,
            "signed_error": modeled / reference - 1,
        }
    samples = []
    for _ in range(4):
        start = perf_counter()
        for _ in range(100):
            if predict_ticks(prediction, issue, latency) != tick:
                raise ValueError("non-deterministic cost")
        samples.append((perf_counter() - start) / 100)
    return {
        "case": case.name,
        "shape": shape,
        "sram_first_ticks": latency,
        "predicted_ticks": tick,
        "native_ticks": summary["model_ticks"],
        "exact_request_replay_ticks": predict_ticks(actual, issue, latency),
        "signed_latency_error": tick / summary["model_ticks"] - 1,
        "prediction_host_seconds": median(samples[1:]),
        "native_port_occupied_ticks": dict(native_ticks),
        "native_sram_only_occupied_fraction": native_ticks["sram"]
        / summary["model_ticks"],
        "production_data_sram": {
            "native_ticks": data_native_ticks,
            "modeled_ticks": data_service["model_ticks"],
            "signed_error": data_service["model_ticks"] / data_native_ticks - 1,
            "phases": stage_errors,
        },
        "predicted_traffic": traffic(prediction),
        "native_traffic": traffic(actual),
    }


def tp_control(case):
    summary = read(case / "execution.summary.json")
    check_summary(summary)
    if len(summary["cores"]) != 2 or not all(
        core["retired_blocks"] > 0 for core in summary["cores"]
    ):
        raise ValueError("expected two active native FP4 shards")
    active = {}
    outstanding, traffic, queue_time, peak = Counter(), Counter(), Counter(), 0
    end_ids = {
        op["op_index"]
        for op in read(case / "bundle/workload.json")["operations"]
        if op["output"]
        in ("packed_projection_tp0_output", "packed_projection_tp1_output")
    }
    window = {}
    with (case / "execution.events.jsonl").open("rb") as stream:
        for line in stream:
            if not line.startswith(
                (
                    b'{"kind":"op_release",',
                    b'{"kind":"op_complete",',
                    b'{"kind":"request",',
                    b'{"kind":"response",',
                    b'{"kind":"hbm_queued",',
                )
            ):
                continue
            row = json.loads(line)
            kind, core, tick = row["kind"], row["src_id"], row["tick"]
            if kind == "op_release" and core not in window:
                window[core] = [tick]
            if kind == "op_complete" and row["op_index"] in end_ids:
                window[core].append(tick)
            if row["storage_tier"] != "hbm":
                continue
            key = core, row["txn_id"]
            port = row["resource_router"]
            if kind == "request":
                if key in active or not row["is_read"]:
                    raise ValueError("invalid native FP4 HBM request")
                active[key] = (port, row["bytes"])
                traffic[(core, port)] += row["bytes"]
                outstanding[core] += 1
                peak = max(peak, len(outstanding))
            elif kind == "response":
                if active.pop(key) != (port, row["bytes"]):
                    raise ValueError("mismatched HBM response")
                outstanding[core] -= 1
                if not outstanding[core]:
                    del outstanding[core]
            elif kind == "hbm_queued":
                queue_time[(core, port)] += row["start_tick"] - tick
    if (
        active
        or outstanding
        or peak != 2
        or window.keys() != {0, 1}
        or any(len(bounds) != 2 for bounds in window.values())
    ):
        raise ValueError("incomplete or non-overlapping concurrent HBM reference")
    return {
        "case": case.name,
        "native_ticks": summary["model_ticks"],
        "active_projection_windows": window,
        "hbm_outstanding_cores_peak": peak,
        "hbm_ports": {
            str(core): sorted(port for i, port in traffic if i == core)
            for core in window
        },
        "hbm_bytes": {
            str(core): sum(b for (i, _), b in traffic.items() if i == core)
            for core in window
        },
        "hbm_bandwidth_queue_ticks": {
            str(core): sum(t for (i, _), t in queue_time.items() if i == core)
            for core in window
        },
        "native_summary": summary,
    }


def compare_tp(pair, training, issue):
    shared, split = pair
    for filename in (
        "core0/kernel.elf",
        "core1/kernel.elf",
        "schedule.tsv",
        "topology.txt",
        "core_routes.tsv",
        "decision_0.bin",
    ):
        if digest(shared / "bundle" / filename) != digest(split / "bundle" / filename):
            raise ValueError(f"port control changed {filename}")
    reference = (shared / "bundle/core0/expected.bin").read_bytes()
    if any(
        (case / "execution.core0.output.bin").read_bytes() != reference for case in pair
    ):
        raise ValueError("split HBM changed the native output")
    rows = [tp_control(case) for case in pair]
    if (
        any(row["hbm_bytes"] != {"0": 82944, "1": 41472} for row in rows)
        or rows[0]["hbm_ports"] != {"0": [36], "1": [36]}
        or rows[1]["hbm_ports"] != {"0": [36], "1": [37]}
    ):
        raise ValueError("HBM control did not preserve and move the intended demand")
    predictor = max(
        predict_ticks(scaled(*training, 2304, cols), issue, 660) for cols in (64, 32)
    )
    for row in rows:
        row["independent_shards_max_ticks"] = predictor
        row["signed_composition_error"] = predictor / row["native_ticks"] - 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs=2, type=Path, required=True)
    parser.add_argument("--holdouts", nargs="+", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--production-calibration", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path)
    parser.add_argument("--tp-placement-pair", nargs=2, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for case, expected in zip(args.train, ((128, 32), (256, 64)), strict=True):
        info, _, dtype = metadata(case)
        if (
            (info["input_features"], info["output_features"]) != expected
            or dtype != "fp4"
            or info["weight_storage"] != "HBM"
            or not info["tiled"]
        ):
            raise ValueError("unexpected training shape or precision")
    small, large = map(observed, args.train)
    info, _, dtype = metadata(args.production_calibration)
    if (
        (info["input_features"], info["output_features"]) != FP4_SRAM_TRAINING_SHAPE
        or dtype != "fp4"
        or info["weight_storage"] != "HBM"
        or not info["tiled"]
    ):
        raise ValueError("unexpected production calibration shape or precision")
    native_profile = observed(args.production_calibration)
    for name, beats in FP4_SRAM_REFERENCE.items():
        expected = {
            ("sram", size, is_read): count
            for size, reads, writes in beats
            for is_read, count in ((True, reads), (False, writes))
            if count
        }
        if expected != {
            key: n for key, n in native_profile[name].items() if key[0] == "sram"
        }:
            raise ValueError(
                f"production FP4 histogram differs from calibration: {name}"
            )
    issue = read(args.calibration)["fitted_release_and_issue_ticks"]["fp4"]
    rows = []
    for case in args.holdouts:
        info, summary, dtype = metadata(case)
        if dtype != "fp4" or not info["tiled"]:
            raise ValueError("FP4 tiled holdout required")
        shape = info["input_features"], info["output_features"]
        candidate = scaled(small, large, *shape)
        base = observed(case)
        rows.append(score(case, candidate, base, issue, 660, summary, shape))
        if args.sensitivity and shape == (2304, 32):
            other = args.sensitivity
            if (case / "execution.core0.output.bin").read_bytes() != (
                other / "execution.core0.output.bin"
            ).read_bytes():
                raise ValueError("SRAM latency sensitivity changed native output")
            now = read(other / "execution.summary.json")
            old, new = summary["cores"][0], now["cores"][0]
            for key in ("retired_insts", "retired_blocks"):
                if old[key] != new[key]:
                    raise ValueError(f"SRAM sensitivity changed {key}")
            rows.append(
                score(other, candidate, observed(other, case), issue, 1320, now, shape)
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    worst = max(abs(row["signed_latency_error"]) for row in rows)
    tp = (
        compare_tp(args.tp_placement_pair, (small, large), issue)
        if args.tp_placement_pair
        else []
    )
    tp_error = max((abs(row["signed_composition_error"]) for row in tp), default=None)
    worst_phase = max(
        abs(phase["signed_error"])
        for row in rows
        for phase in row["production_data_sram"]["phases"].values()
    )
    save(
        args.output,
        {
            "scope": "single active core, serialized native FP4 lowering",
            "training": [str(case) for case in args.train],
            "production_data_calibration": str(args.production_calibration),
            "frozen_issue_ticks": issue,
            "worst_absolute_latency_error": worst,
            "worst_production_data_phase_error": worst_phase,
            "cases": rows,
            "tp_port_control": tp,
            "tp_worst_absolute_composition_error": tp_error,
        },
    )
    print("worst absolute latency error:", worst)
    if max(worst, worst_phase, tp_error or 0) >= 0.1:
        raise SystemExit("FP4 request-profile timing exceeds 10%")


if __name__ == "__main__":
    main()
