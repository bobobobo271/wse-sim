"""Validate full-width native router values and its untimed batch replay."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from fast_runtime.native_batch_replay import capture, compile_batches, simulate_batches
from fast_runtime.ssm_calibration import keymap, train
from packed_sram_service import check_summary, read, save


def logits_ops(bundle):
    return [
        op["op_index"]
        for op in read(bundle / "workload.json")["operations"]
        if op["output"].endswith("_router_logits")
    ]


def fitted(train_cases):
    points = []
    profiles, demands = {}, {}
    for path in train_cases:
        meta = read(path / "validation.json")
        check_summary(read(path / "execution.summary.json"))
        b, k, n = meta["shape"]
        if b != 1 or k not in (256, 1024) or n != 384:
            raise ValueError("independent router calibration must have K256 or K1024")
        bundle = path / "bundle"
        profile = train(bundle, path / "execution.events.jsonl")
        profiles[k] = profile
        (i,) = logits_ops(bundle)
        row = profile[keymap(bundle)[i]]
        points.append((k, Fraction(row["nonpending_core_ticks"], row["samples"])))
        demands[k] = capture(bundle, path / "execution.events.jsonl", profile)
    (k1, c1), (k2, c2) = sorted(points)
    if (k1, k2) != (256, 1024):
        raise ValueError("need two distinct calibration widths")
    # N64 tiling is unchanged and each calibration K is divisible by K128.
    full = c2 + (c2 - c1) * Fraction(5120 - k2, k2 - k1)
    if c2 < c1 or full <= 0:
        raise ValueError("nonmonotonic native projection calibration")
    return profiles[1024], round(full), points, demands


def blind_projection(demands, intrinsic):
    """Extrapolate SRAM windows using only the two smaller native programs."""
    low, high = (demands[k] for k in (256, 1024))
    low_first, high_first = low["nodes"][0], high["nodes"][0]
    if (
        low_first[:3] != [1, 0, []]
        or high_first[:3] != [1, 0, []]
        or [n[:3] for n in low["nodes"]] != [n[:3] for n in high["nodes"]]
    ):
        raise ValueError("isolated SRAM router template changed topology")
    # Every window is drained before the next one starts. With no other client
    # on this port, simulate counts by window type rather than retaining order.
    histograms = [
        Counter(map(json.dumps, node[-1])) for node in (low_first, high_first)
    ]
    windows = []
    for window in sorted(histograms[0].keys() | histograms[1].keys()):
        c1, c2 = (h[window] for h in histograms)
        count = max(0, round(c2 + (c2 - c1) * Fraction(5120 - 1024, 1024 - 256)))
        groups = json.loads(window)
        if any(tier != "sram" or port != 0 for tier, port, _, _ in groups):
            raise ValueError("template is only defined for exclusive same-core SRAM")
        windows.extend([groups] * count)
    nodes = [[*high_first[:3], intrinsic, windows], *high["nodes"][1:]]
    predicted_txns = sum(
        count
        for node in nodes
        for window in node[-1]
        for _, _, _, requests in window
        for _, _, count in requests
    )
    return {
        latency: {
            **simulate_batches(
                compile_batches({"schema_version": 1, "nodes": nodes}, latency),
                shared_links=True,
            ),
            "predicted_transactions": predicted_txns,
        }
        for latency in (660, 1320)
    }


def inspect(case):
    bundle = case / "bundle"
    summary = read(case / "execution.summary.json")
    check_summary(summary)
    meta = read(case / "validation.json")
    batch, _, _ = meta["shape"]
    if len(summary["cores"]) != batch or any(
        row["retired_blocks"] <= 0 for row in summary["cores"]
    ):
        raise ValueError("missing physical owner execution")
    reference_routes = meta["reference"]["routes"]
    stats = {"compared_tensors": 0, "validated_expert_weight_receives": 0}
    max_error = 0.0
    with np.load(bundle / "oracle.npz") as oracle:
        for name in oracle.files:
            expected = oracle[name]
            actual = np.fromfile(
                case / f"execution.core0.tensor_{name}.bin", dtype="<f4"
            ).reshape(expected.shape)
            if name.endswith(("_router_logits", "_router_ranks")):
                if not np.array_equal(actual, expected):
                    raise ValueError(f"exact tensor differs: {name}")
            elif not np.allclose(actual, expected, atol=2e-5, rtol=2e-5):
                raise ValueError(f"weight tensor differs: {name}")
            if name.endswith("_routing_weights"):
                request = int(name.split("_")[0].removeprefix("request"))
                if set(np.flatnonzero(actual).tolist()) != set(
                    reference_routes[request]["expert_ids"]
                ):
                    raise ValueError("device changed routing support")
            if name.endswith("_received_weight"):
                stats["validated_expert_weight_receives"] += 1
            stats["compared_tensors"] += 1
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    if stats["validated_expert_weight_receives"] != (48 if batch == 8 else 0):
        raise ValueError("expert observations incomplete")
    workload = read(bundle / "workload.json")
    ops = {op["op_index"]: op["output"] for op in workload["operations"]}
    exact_names = {
        row["producer"] for row in meta["reference"]["device_decision_checks"]
    }
    weight_names = {
        f"request{r['request_id']}_routing_weights" for r in reference_routes
    }
    weights = {
        tensor["tensor_id"]: tensor["address"]
        for tensor in workload["tensors"]
        if tensor["tensor_id"] in weight_names
    }
    producers = {name: i for i, name in ops.items() if name in weight_names}
    wanted = {i: name for i, name in ops.items() if name in exact_names | weight_names}
    handoffs = {}
    for i, name in ops.items():
        if name.endswith("_route_weight"):
            request, expert, _ = name.split("_", 2)
            source = int(request.removeprefix("request"))
            expert_id = int(expert.removeprefix("expert"))
            destination = expert_id % 8
            if source != destination:
                tensor = request + "_routing_weights"
                handoffs[i] = (
                    source,
                    destination,
                    tensor,
                    weights[tensor] + 4 * expert_id,
                )
    releases, ends, exact = {}, {}, set()
    reads_in_flight, reads_completed = {}, {}
    with (case / "execution.events.jsonl").open("rb") as stream:
        for line in stream:
            if not line.startswith(
                (
                    b'{"kind":"op_release",',
                    b'{"kind":"op_complete",',
                    b'{"kind":"decision_verified",',
                    b'{"kind":"request",',
                    b'{"kind":"response",',
                )
            ):
                continue
            event = json.loads(line)
            kind, index = event["kind"], event["op_index"]
            if index in wanted or index in handoffs:
                if kind == "op_release":
                    releases[index] = event["tick"]
                if kind == "op_complete":
                    ends[index] = event["tick"]
                if kind == "decision_verified":
                    exact.add(index)
            if (
                kind not in ("request", "response")
                or index not in handoffs
                or not event["is_read"]
            ):
                continue
            source, destination, tensor, element = handoffs[index]
            address = event["address"]
            extent = address + event["bytes"]
            if (
                event["src_id"] != destination
                or event["resource_router"] != source * 160
                or not address <= element < element + 4 <= extent
            ):
                continue
            transaction = (destination, event["txn_id"])
            if kind == "request":
                if event["tick"] < max(ends[producers[tensor]], releases[index]):
                    raise ValueError(
                        "remote weight read precedes its producer or launch"
                    )
                if transaction in reads_in_flight or transaction in reads_completed:
                    raise ValueError("duplicate remote weight read")
                reads_in_flight[transaction] = (index, tensor, address, extent)
            else:
                if reads_in_flight.pop(transaction) != (index, tensor, address, extent):
                    raise ValueError("remote weight response changed transaction")
                reads_completed[transaction] = (
                    index,
                    tensor,
                    address,
                    extent,
                    event["tick"],
                )
    if not (releases.keys() == ends.keys() == wanted.keys() | handoffs.keys()):
        raise ValueError("missing timing milestones")
    projections = [i for i, name in wanted.items() if name.endswith("_router_logits")]
    if max(releases[i] for i in projections) >= min(ends[i] for i in projections):
        raise ValueError("router owner projections did not overlap")
    if exact != {i for i, name in wanted.items() if name in exact_names}:
        raise ValueError("exact decision-gates did not run")
    expected_cross = sum(
        e % 8 != r["owner_card"] for r in reference_routes for e in r["expert_ids"]
    )
    if reads_in_flight or len(handoffs) != (expected_cross if batch == 8 else 0):
        raise ValueError("missing routed-weight nodes or response drain")
    handoff_proof = {}
    for index, (_, dst, tensor, element) in handoffs.items():
        candidates = [
            (returned, operation, txn)
            for (card, txn), (
                operation,
                name,
                addr,
                end_addr,
                returned,
            ) in reads_completed.items()
            if card == dst
            and name == tensor
            and addr <= element < element + 4 <= end_addr
            and (
                returned <= releases[index]
                or (operation == index and returned <= ends[index])
            )
        ]
        if not candidates:
            raise ValueError(f"no timed response covers {ops[index]}")
        returned, operation, txn = max(candidates)
        handoff_proof[ops[index]] = {
            "src_id": dst,
            "txn_id": txn,
            "response_tick": returned,
            "reused": operation != index,
        }
    return {
        **stats,
        "native": summary,
        "max_value_absolute_error": max_error,
        "verified_cross_card_weight_reads": len(reads_completed),
        "remote_weight_handoffs": handoff_proof,
        "milestones": {
            name: {"release_tick": releases[i], "end_tick": ends[i]}
            for i, name in wanted.items()
        },
    }


def score(case, profile, intrinsic, output):
    base = inspect(case)
    meta = read(case / "validation.json")
    latency = meta.get("sram_latency_ticks", int(meta["argv"][3]))
    bundle = case / "bundle"
    signatures = keymap(bundle)
    projection_signatures = {signatures[i] for i in logits_ops(bundle)}
    (projection_signature,) = projection_signatures
    shape_profile = dict(profile)
    shape_profile[projection_signature] = {
        "samples": 1,
        "nonpending_core_ticks": intrinsic,
    }
    # This held-out value is used only for scoring, never in shape_profile.
    observed = train(bundle, case / "execution.events.jsonl")[projection_signature]
    observed_ticks = observed["nonpending_core_ticks"] / observed["samples"]
    t = perf_counter()
    demand = capture(bundle, case / "execution.events.jsonl", shape_profile)
    prepare = perf_counter() - t
    ref = base["native"]
    if (
        demand["traffic"]["transactions"] != ref["sent"]
        or demand["traffic"]["network_payload_bytes"]
        != ref["network_delivered_payload_bytes"]
        or demand["traffic"]["network_wire_bytes"] != ref["wire_bytes"]
    ):
        raise ValueError("native and batch demand differ")
    save(output / (case.name + "-demand.json"), demand)
    t = perf_counter()
    jobs = compile_batches(demand, latency)
    compile_time = perf_counter() - t
    samples = []
    for _ in range(4):
        t = perf_counter()
        simulated = simulate_batches(jobs, shared_links=True)
        samples.append(perf_counter() - t)
    milestones = base["milestones"]
    completed = simulate_batches(jobs, keep_completions=True, shared_links=True)[
        "completion_ticks"
    ]
    for op in read(bundle / "workload.json")["operations"]:
        name = op["output"]
        if name in milestones:
            row = milestones[name]
            row["replay_end_tick"] = completed[op["op_index"]]
            row["completion_signed_error"] = (
                row["replay_end_tick"] / row["end_tick"] - 1
            )
    native_host = read(case / "execution.scheduler.json")["host_simulation_seconds"]
    by_request = {}
    for route in meta["reference"]["routes"]:
        request = f"request{route['request_id']}"
        previous, previous_replay = 0, 0
        stages = {}
        for suffix in ("router_logits", "router_ranks", "routing_weights"):
            boundary = milestones[f"{request}_{suffix}"]
            delta = boundary["end_tick"] - previous
            delta_replay = boundary["replay_end_tick"] - previous_replay
            stages[suffix] = {
                "native_ticks": delta,
                "replay_ticks": delta_replay,
                "signed_error": delta_replay / delta - 1,
            }
            previous, previous_replay = (
                boundary["end_tick"],
                boundary["replay_end_tick"],
            )
        by_request[request] = stages
    result = {
        **base,
        "batch": simulated,
        "signed_error": simulated["model_ticks"] / ref["model_ticks"] - 1,
        "summary_host_median_seconds": median(samples[1:]),
        "summary_host_seconds": samples[1:],
        "native_host_simulation_seconds": native_host,
        "sram_latency_ticks": latency,
        "nonpending_projection": {
            "native_core_mean_ticks": observed_ticks,
            "predicted_ticks": intrinsic,
            "samples": observed["samples"],
            "signed_error": intrinsic / observed_ticks - 1,
        },
        "milestone_deltas": by_request,
        "capture_seconds": prepare,
        "compile_seconds": compile_time,
        "opcode_fallback_ops": demand["opcode_fallback_ops"],
        "traffic": demand["traffic"],
    }
    if len(ref["cores"]) > 1:
        last_native_weight = max(
            row["end_tick"]
            for name, row in milestones.items()
            if name.endswith("_routing_weights")
        )
        native_tail = ref["model_ticks"] - last_native_weight
        weights = [
            op["op_index"]
            for op in read(bundle / "workload.json")["operations"]
            if op["output"].endswith("_routing_weights")
        ]
        tail = simulated["model_ticks"] - max(completed[i] for i in weights)
        t = perf_counter()
        rolling = compile_batches(demand, latency, cross_card_sram_rolling=True)
        rolling_compile_seconds = perf_counter() - t
        rolling_samples = []
        for _ in range(4):
            t = perf_counter()
            candidate = simulate_batches(
                rolling, keep_completions=True, shared_links=True, source_fifo="all"
            )
            rolling_samples.append(perf_counter() - t)
        ends = candidate.pop("completion_ticks")
        rolling_tail = candidate["model_ticks"] - max(ends[i] for i in weights)
        result["cross_card_tail"] = {
            "native_ticks": native_tail,
            "baseline_ticks": tail,
            "baseline_signed_error": tail / native_tail - 1,
            "rolling_ticks": rolling_tail,
            "rolling_signed_error": rolling_tail / native_tail - 1,
        }
        result["rolling_request_slots"] = {
            **candidate,
            "signed_error": candidate["model_ticks"] / ref["model_ticks"] - 1,
            "compile_seconds": rolling_compile_seconds,
            "summary_host_seconds": rolling_samples[1:],
            "summary_host_median_seconds": median(rolling_samples[1:]),
        }
        ablations = {
            "fifo_only": simulate_batches(jobs, shared_links=True, source_fifo="all")[
                "model_ticks"
            ],
            "rolling_only": simulate_batches(rolling, shared_links=True)["model_ticks"],
        }
        result["cross_card_ablations"] = {
            mode: {"model_ticks": ticks, "signed_error": ticks / ref["model_ticks"] - 1}
            for mode, ticks in ablations.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs=2, required=True)
    parser.add_argument("--case", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--memory-pair", type=Path, nargs=2, metavar=("BASELINE", "HOLDOUT")
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    profile, ticks, calibration, demands = fitted(args.train)
    blind = blind_projection(demands, ticks)
    rows = {}
    for case in args.case:
        batch, hidden, experts = read(case / "validation.json")["shape"]
        if experts != 384 or (hidden != 5120 and (batch, hidden) != (8, 256)):
            parser.error("expected K5120 holdout or B8/K256 concurrency control")
        cost = ticks if hidden == 5120 else round(dict(calibration)[hidden])
        row = score(case, profile, cost, args.output)
        rows[case.name] = {
            **row,
            "case_role": (
                "full-width holdout" if hidden == 5120 else "concurrency control"
            ),
            "shape": [batch, hidden, experts],
        }
    report = {
        "schema_version": 1,
        "error_limit_fraction": 0.10,
        "scope": "native text router; replay uses untimed request geometry",
        "train_k_intrinsic_core_ticks": {k: float(v) for k, v in calibration},
        "forecast_full_width_intrinsic_core_ticks": ticks,
        "exclusive_local_router_blind_predictions": blind,
        "cases": rows,
    }
    for row in rows.values():
        if len(row["native"]["cores"]) == 1:
            prediction = blind[row["sram_latency_ticks"]]
            row["blind_comparison"] = {
                "signed_error": prediction["model_ticks"] / row["native"]["model_ticks"]
                - 1,
                "transaction_count_signed_error": prediction["predicted_transactions"]
                / row["native"]["sent"]
                - 1,
            }
    if args.memory_pair:
        base, holdout = args.memory_pair
        # Both simulations consume the 10 ns request structure. The second
        # native event log is only used to check demand and score the outcome.
        first = rows[base.name]
        other = inspect(holdout)
        for key in (
            "sent",
            "network_delivered_payload_bytes",
            "wire_bytes",
            "retired_insts",
        ):
            if first["native"][key] != other["native"][key]:
                raise ValueError(f"memory pair changed traffic: {key}")
        base_hashes = read(base / "bundle/hashes.json")
        held_hashes = read(holdout / "bundle/hashes.json")
        if not any(name.endswith(".elf") for name in base_hashes):
            raise ValueError("baseline manifest omits executable hashes")
        for name, sha in base_hashes.items():
            if name.endswith(".elf") and held_hashes.get(name) != sha:
                raise ValueError(f"memory pair changed executable: {name}")
        if (base / "execution.core0.output.bin").read_bytes() != (
            holdout / "execution.core0.output.bin"
        ).read_bytes():
            raise ValueError("memory pair changed output bytes")
        memory = read(holdout / "validation.json")["sram_latency_ticks"]
        if (first["sram_latency_ticks"], memory) != (660, 1320):
            raise ValueError("expected a 10 to 20 ns SRAM control")
        demand = read(args.output / (base.name + "-demand.json"))
        predicted = simulate_batches(compile_batches(demand, memory), shared_links=True)
        native = other["native"]["model_ticks"]
        native_change = native - first["native"]["model_ticks"]
        predicted_change = predicted["model_ticks"] - first["batch"]["model_ticks"]
        report["memory_holdout"] = {
            "baseline": base.name,
            "held_out": holdout.name,
            "native_ticks": native,
            "predicted_ticks": predicted["model_ticks"],
            "signed_error": predicted["model_ticks"] / native - 1,
            "native_change_ticks": native_change,
            "predicted_change_ticks": predicted_change,
            "change_signed_error": predicted_change / native_change - 1,
        }
    save(args.output / "score.json", report)
    print(
        {
            name: (r["signed_error"], r["verified_cross_card_weight_reads"])
            for name, r in rows.items()
        }
    )


if __name__ == "__main__":
    main()
