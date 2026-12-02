"""Check native FP4 output shards selected from a sealed production plan."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from statistics import median
from time import perf_counter

from extend_core_accuracy import intervals
from packed_expert_accuracy import (
    compute_case,
    metadata,
    read,
    replay,
    request_footprint,
    save,
)
from fast_runtime.driver import load
from fast_runtime.packed import K_TILE, N_TILE, packed_bytes


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def production_shards(operations):
    """Group per-core planned SRAM transfers across the recorded FP4 shards."""
    by_shard = defaultdict(dict)
    by_shape = {}
    products = []
    for op in operations:
        if op.get("packed_dtype") != "fp4":
            continue
        if op["kind"] == "sram":
            shard = op["packed_projection"], op["core"]
            phase = op["name"].rsplit(".", 1)[-1]
            size, remainder = divmod(op["bytes"], op["cores"])
            if remainder or phase in by_shard[shard]:
                raise ValueError("production SRAM phase is not uniform per core")
            by_shard[shard][phase] = size
        if op.get("packed_phase") == "matmul":
            products.append(op)
    for op in products:
        shape = tuple(op["shape"])
        role = op["packed_role"]
        shard = op["packed_projection"], op["core"]
        sram = by_shard.pop(shard)
        if sram.keys() not in (
            {
                "operand",
                "packed_write",
                "decoded_write",
                "decoded_read",
            },
            {
                "operand",
                "packed_write",
                "activation_sram",
                "decode_sram",
                "matmul_sram",
                "epilogue_sram",
            },
        ):
            raise ValueError("missing production packed SRAM phase")
        entry = by_shape.setdefault(
            shape,
            {
                "groups_by_role": Counter(),
                "shards_by_role": Counter(),
                "sram": sram,
            },
        )
        if entry["sram"] != sram:
            raise ValueError("production SRAM footprint differs within a shape")
        entry["groups_by_role"][role] += 1
        entry["shards_by_role"][role] += op["cores"]
    if by_shard:
        raise ValueError("unmatched production FP4 shard SRAM phases")
    return by_shape


def assess(case, production, issue_ticks, output, demand_only):
    meta, native, dtype = metadata(case)
    shape = (1, meta["input_features"], meta["output_features"])
    if (
        dtype != "fp4"
        or not meta["tiled"]
        or meta.get("weight_storage", "HBM") != "HBM"
    ):
        raise ValueError("target shard requires tiled FP4 with HBM backing")
    if shape not in production:
        raise ValueError("shard shape does not occur in the production plan")
    plan = production[shape]
    _, k, n = shape
    backing = meta["weight_packed_bytes"] + meta["weight_scale_bytes"]
    # Older references record the latency only in the actual probe argv.
    sram_ticks = int(meta["argv"][3])
    if (
        sram_ticks != 660
        or meta.get("sram_latency_ticks", sram_ticks) != sram_ticks
        or backing != packed_bytes(k, n, dtype)
    ):
        raise ValueError(
            "target replay requires 660-tick SRAM and matching FP4 backing"
        )
    hbm_regions = []
    for line in (case / "bundle/regions.tsv").read_text().splitlines():
        fields = line.split()
        if fields[-1:] == ["hbm"]:
            if int(fields[2]) != 36:
                raise ValueError("target diagnostic expects HBM on router 36")
            hbm_regions.append((int(fields[0]), int(fields[1])))
    hbm_allocated = sum(size for _, size in hbm_regions)
    if hbm_allocated < backing:
        raise ValueError("native HBM mapping cannot contain the packed backing")

    trace = case / "trace"
    lane = trace / "ssm.core0.swimlane.json"
    output_hash = digest(case / "execution.core0.output.bin")
    compute = cube_blocks = lane_hash = None
    if not demand_only:
        if digest(trace / "execution.core0.output.bin") != output_hash:
            raise ValueError("unit tracing changed the native output")
        program = read(case / "bundle/workload.json")["operations"]
        blocks = intervals(lane, program)
        cube = [b for b in blocks if b["unit"] == "CUBE"]
        expected = ((k + K_TILE - 1) // K_TILE) * ((n + N_TILE - 1) // N_TILE)
        if len(cube) != expected or any(not row["fp32"] for row in cube):
            raise ValueError(
                "native CUBE tile count or arithmetic differs from the shard"
            )
        cube_blocks = len(cube)
        save(trace / "core_blocks.json", blocks)
        compute = compute_case(case)
        lane_hash = digest(lane)

    start = perf_counter()
    demand = request_footprint(case, expected_hbm=hbm_regions)
    elapsed = perf_counter() - start
    save(output / f"{case.name}-demand.json", demand)
    request_counts, request_bytes = Counter(), Counter()
    for operation in demand["operations"]:
        for burst in operation["bursts"]:
            tier = burst["tier"]
            if tier == "hbm" and (burst["port"] != 36 or not burst["read"]):
                raise ValueError(
                    "native HBM request differs from the diagnostic mapping"
                )
            request_counts[tier] += burst["count"]
            request_bytes[tier] += burst["count"] * burst["bytes"]
    if request_bytes["hbm"] != hbm_allocated:
        raise ValueError("native HBM read bytes differ from the registered allocation")

    predicted = replay(demand, issue_ticks)
    samples = []
    for _ in range(4):
        start = perf_counter()
        for _ in range(25):
            if replay(demand, issue_ticks) != predicted:
                raise ValueError("nondeterministic request replay")
        samples.append((perf_counter() - start) / 25)

    quiet = case / "quiet"
    quiet_seconds = None
    if quiet.exists():
        other = read(quiet / "execution.summary.json")
        for key in (
            "cores",
            "model_ticks",
            "sent",
            "received",
            "wire_bytes",
            "network_injected_payload_bytes",
            "network_delivered_payload_bytes",
        ):
            if other[key] != native[key]:
                raise ValueError(f"quiet run changed native {key}")
        if (
            not other["numeric_equal"]
            or not other["drained"]
            or other["stop_code"] != 0
            or digest(quiet / "execution.core0.output.bin") != output_hash
        ):
            raise ValueError("quiet native run failed functional equivalence")
        quiet_seconds = read(quiet / "execution.scheduler.json")[
            "host_simulation_seconds"
        ]
    host = median(samples[1:])
    return {
        "case": case.name,
        "shape": shape,
        "production_groups_by_role": dict(sorted(plan["groups_by_role"].items())),
        "production_shards_by_role": dict(sorted(plan["shards_by_role"].items())),
        "production_sram_bytes_per_shard_by_phase": plan["sram"],
        "production_sram_bytes_per_shard": sum(plan["sram"].values()),
        "cube_blocks": cube_blocks,
        "core0": native["cores"][0],
        "compute": compute,
        "core0_request_counts": dict(request_counts),
        "core0_request_bytes": dict(request_bytes),
        "packed_backing_bytes": backing,
        "native_hbm_allocated_bytes": hbm_allocated,
        "native_model_ticks": native["model_ticks"],
        "native_compile_seconds": meta.get("build_seconds"),
        "replay_model_ticks": predicted,
        "signed_replay_error": predicted / native["model_ticks"] - 1,
        "demand_preparation_seconds": elapsed,
        "replay_host_samples_seconds": samples,
        "replay_host_median_seconds": host,
        "native_traced_host_seconds": read(case / "execution.scheduler.json")[
            "host_simulation_seconds"
        ],
        "native_quiet_host_seconds": quiet_seconds,
        "quiet_host_speed_ratio": quiet_seconds / host if quiet_seconds else None,
        "kernel_elf_sha256": demand["kernel_elf_sha256"],
        "output_sha256": output_hash,
        "native_system_trace_sha256": digest(case / "execution.events.jsonl"),
        "native_unit_trace_sha256": lane_hash,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-bundle", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--cases", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--demand-only",
        action="store_true",
        help="score system timing without unit slices",
    )
    args = parser.parse_args()
    production = production_shards(load(args.production_bundle)["operations"])
    issue_ticks = read(args.calibration)["fitted_release_and_issue_ticks"]["fp4"]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [
        assess(case, production, issue_ticks, args.output, args.demand_only)
        for case in args.cases
    ]
    covered = {tuple(row["shape"]) for row in rows}
    if len(covered) != len(rows):
        raise ValueError("duplicate target shard shape")
    compute_max = max(
        (
            abs(phase["error"])
            for row in rows
            if row["compute"] is not None
            for phase in row["compute"]["phases"].values()
        ),
        default=None,
    )
    replay_max = max(abs(row["signed_replay_error"]) for row in rows)
    save(
        args.output / "score.json",
        {
            "scope": "single-output-shard native timing, matched untimed demand replay",
            "production_bundle_sha256": digest(
                args.production_bundle / "index.sha256.json"
            ),
            "calibration_sha256": digest(args.calibration),
            "frozen_issue_ticks": issue_ticks,
            "uncovered_production_shapes": sorted(production.keys() - covered),
            "compute_and_demand_replay_under_ten_percent": (
                None if compute_max is None else max(compute_max, replay_max) < 0.1
            ),
            "demand_replay_under_ten_percent": replay_max < 0.1,
            "max_compute_phase_absolute_error": compute_max,
            "max_demand_replay_absolute_error": replay_max,
            "cases": rows,
        },
    )
    print(
        "max compute phase error", compute_max, "max request replay error", replay_max
    )
    if replay_max >= 0.1 or (compute_max is not None and compute_max >= 0.1):
        raise SystemExit("target shard timing exceeds the 10% gate")


if __name__ == "__main__":
    main()
