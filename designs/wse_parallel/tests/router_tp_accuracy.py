"""Validate the BF16-resident eight-way FP32 router on the native WSE/SSM ABI."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from fast_runtime.native_batch_replay import capture, compile_batches, simulate_batches
from fast_runtime.ssm_calibration import keymap, train
from fast_runtime.tp import ROUTER_CORES
from packed_sram_service import check_summary, read, save

PHASES = ("input_fp32", "weight_fp32", "logits")
NAMES = {
    part: [f"request0_projection_tp{i}_{part}" for i in range(ROUTER_CORES)]
    for part in PHASES
}
JOIN = "request0_router_logits"
RANK = "request0_router_ranks"
OUTPUT = "request0_routing_weights"


def open_case(path, hidden):
    bundle = path / "bundle"
    meta = read(path / "validation.json")
    summary = read(path / "execution.summary.json")
    check_summary(summary)
    if (
        meta["shape"] != [1, hidden, 384]
        or meta["reference"]["intra_card_tp"] != ROUTER_CORES
    ):
        raise ValueError("case is not the matching router TP shape")
    if len(summary["cores"]) != ROUTER_CORES or any(
        c["retired_blocks"] <= 0 for c in summary["cores"]
    ):
        raise ValueError("missing active projection lanes")
    workload = read(bundle / "workload.json")
    ops = {op["output"]: op for op in workload["operations"]}
    ids = {name: op["op_index"] for name, op in ops.items()}
    return bundle, summary, workload, ids


def estimate(calibrations, signatures, target_ids):
    profiles, by_phase = {}, defaultdict(dict)
    for width, path in zip((256, 1024), calibrations, strict=True):
        bundle, _, _, ops = open_case(path, width)
        profiles[width] = train(bundle, path / "execution.events.jsonl")
        keys = keymap(bundle)
        for phase, names in NAMES.items():
            row = profiles[width][keys[ops[names[0]]]]
            if row["samples"] != ROUTER_CORES:
                raise ValueError("calibration does not cover every physical panel")
            by_phase[phase][width] = Fraction(
                row["nonpending_core_ticks"], row["samples"]
            )
    profile = dict(profiles[1024])
    predicted = {}
    for phase, names in NAMES.items():
        low, high = (by_phase[phase][w] for w in (256, 1024))
        forecast = round(high + (high - low) * Fraction(5120 - 1024, 1024 - 256))
        if forecast <= 0:
            raise ValueError("nonpositive intrinsic projection cost for " + phase)
        profile[signatures[target_ids[names[0]]]] = {
            "samples": 1,
            "nonpending_core_ticks": forecast,
        }
        predicted[phase] = {
            "train_k256": float(low),
            "train_k1024": float(high),
            "prediction_ticks": forecast,
        }
    return profile, predicted


def inspect(path, bundle, workload, ids):
    lookup = {op["op_index"]: op["output"] for op in workload["operations"]}
    tensors = {t["tensor_id"]: t for t in workload["tensors"]}
    src = tensors["request0_x"]
    if src["dtype"] != "BF16" or any(
        tensors[name.replace("weight_fp32", "weight")]["dtype"] != "BF16"
        for name in NAMES["weight_fp32"]
    ):
        raise ValueError("router does not use packed BF16 activation and panels")
    launches, completions, checks = {}, {}, set()
    fanout, return_bytes = defaultdict(int), defaultdict(int)
    with (path / "execution.events.jsonl").open("rb") as stream:
        for raw in stream:
            if not raw.startswith(
                (
                    b'{"kind":"op_release",',
                    b'{"kind":"op_complete",',
                    b'{"kind":"decision_verified",',
                    b'{"kind":"request",',
                )
            ):
                continue
            row = json.loads(raw)
            index, tick = row["op_index"], row["tick"]
            kind = row["kind"]
            if kind == "op_release":
                launches[index] = tick
            elif kind == "op_complete":
                completions[index] = tick
            elif kind == "decision_verified":
                checks.add(index)
            elif row["is_read"]:
                core, port, offset = (
                    row["src_id"],
                    row["resource_router"],
                    row["address"],
                )
                if (
                    core
                    and port == 0
                    and lookup.get(index) == NAMES["input_fp32"][core]
                ):
                    if src["address"] <= offset < src["address"] + src["bytes"]:
                        fanout[core] += min(
                            src["address"] + src["bytes"] - offset, row["bytes"]
                        )
                if core == 0 and 0 < port < ROUTER_CORES:
                    output = tensors[NAMES["logits"][port]]
                    if (
                        output["address"]
                        <= offset
                        < output["address"] + output["bytes"]
                    ):
                        if tick < completions[ids[NAMES["logits"][port]]]:
                            raise ValueError("owner read an unfinished panel")
                        return_bytes[port] += min(
                            output["address"] + output["bytes"] - offset, row["bytes"]
                        )
    if not launches.keys() == completions.keys() == lookup.keys():
        raise ValueError("missing native operation lifetime")
    required = {ids[name] for name in (JOIN, RANK, *NAMES["logits"])}
    if not required <= checks:
        raise ValueError("native device decision gates did not run")
    for peer in range(1, ROUTER_CORES):
        if fanout[peer] < src["bytes"] or return_bytes[peer] < 4 * (
            384 // ROUTER_CORES
        ):
            raise ValueError(f"remote input or logits were missing on core {peer}")
    overlap = min(completions[ids[n]] for n in NAMES["logits"]) - max(
        launches[ids[n]] for n in NAMES["input_fp32"]
    )
    if overlap <= 0:
        raise ValueError("shards did not overlap")
    error = 0.0
    with np.load(bundle / "oracle.npz") as oracle:
        for name in (JOIN, RANK, OUTPUT, *NAMES["logits"]):
            expected = oracle[name]
            actual = np.fromfile(
                path / f"execution.core0.tensor_{name}.bin", dtype="<f4"
            ).reshape(expected.shape)
            match = (
                np.allclose(actual, expected, atol=2e-5, rtol=2e-5)
                if name == OUTPUT
                else np.array_equal(actual, expected)
            )
            if not match:
                raise ValueError(f"router TP numeric mismatch: {name}")
            error = max(error, float(np.max(np.abs(actual - expected))))
    return completions, {
        "native_concurrent_projection_ticks": overlap,
        "activation_sram_pull_bytes_by_core": fanout,
        "logits_read_bytes_by_source_core": return_bytes,
        "maximum_value_absolute_error": error,
    }


def run(args):
    bundle, native, workload, ids = open_case(args.case, 5120)
    completions, proof = inspect(args.case, bundle, workload, ids)
    signature = keymap(bundle)
    profile, core_cost = estimate(args.train, signature, ids)
    trace = args.case / "execution.events.jsonl"
    actual = train(bundle, trace)
    for name, item in core_cost.items():
        r = actual[signature[ids[NAMES[name][0]]]]
        measured = r["nonpending_core_ticks"] / r["samples"]
        item.update(
            native_average_ticks=measured,
            signed_error=item["prediction_ticks"] / measured - 1,
        )
    start = perf_counter()
    demand = capture(bundle, trace, profile)
    capture_seconds = perf_counter() - start
    t = demand["traffic"]
    if (t["transactions"], t["network_payload_bytes"], t["network_wire_bytes"]) != (
        native["sent"],
        native["network_delivered_payload_bytes"],
        native["wire_bytes"],
    ):
        raise ValueError("replay traffic differs from native request demand")
    start = perf_counter()
    compiled = compile_batches(demand, 660)
    compile_seconds = perf_counter() - start
    samples = []
    for _ in range(4):
        start = perf_counter()
        replay = simulate_batches(
            compiled,
            keep_completions=True,
            shared_links=True,
            shared_sram_fifo=True,
            overlap_same_card_sram=True,
        )
        samples.append(perf_counter() - start)
    replay_ends = replay.pop("completion_ticks")

    def windows(ticks):
        projected = max(ticks[ids[n]] for n in NAMES["logits"])
        joined, ranked, weights = (ticks[ids[n]] for n in (JOIN, RANK, OUTPUT))
        return {
            "projection_until_last_panel": projected,
            "gather_after_last_panel": joined - projected,
            "rank_after_join": ranked - joined,
            "normalize_after_rank": weights - ranked,
        }

    moments = {}
    predicted_windows = windows(replay_ends)
    for label, reference in windows(completions).items():
        predicted = predicted_windows[label]
        moments[label] = {
            "native_ticks": reference,
            "prediction_ticks": predicted,
            "signed_error": predicted / reference - 1,
        }
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "batch_demand.json", demand)
    save(
        args.output / "score.json",
        {
            "scope": "TP8 BF16 panels and owner SRAM pull-based activations, not target multicast",
            "proof": proof,
            "native": native,
            "traffic": t,
            "intrinsic": core_cost,
            "milestones": moments,
            "replay": replay,
            "signed_error": replay["model_ticks"] / native["model_ticks"] - 1,
            "native_host_seconds": read(args.case / "execution.scheduler.json")[
                "host_simulation_seconds"
            ],
            "batch_capture_seconds": capture_seconds,
            "batch_compile_seconds": compile_seconds,
            "replay_host_seconds_median": median(samples[1:]),
            "replay_host_seconds": samples[1:],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs=2, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
