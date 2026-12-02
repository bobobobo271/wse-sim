#!/usr/bin/env python3
"""Rectangular quantized linear with packed HBM or resident SRAM operands.

Nonzero dyadic inputs, seed1017, FP8 activation blocks32, BF16 result.
FP4 weights use per-row K32 scales; FP8 weights use 32x32 block scales.
This operator gate does not assert complete model precision or full decode.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from quant_moe_graph import linear, tiled_linear
from mx_quant_pipeline import reference as mx, scale_reference
from quant_pipeline import oracle as convert, packed_oracle
from partition_graph import export
from artifact_io import digest


def encode_weights(weights, kind):
    no, ni = weights.shape
    if kind == "FP4":
        decoded, packed, scales = mx(weights, "FP4")
    else:
        normalized = np.zeros_like(weights)
        decoded = np.zeros_like(weights)
        scale_array = np.empty((no // 32, ni // 32), np.uint8)
        for r in range(0, no, 32):
            for c in range(0, ni, 32):
                block = weights[r : r + 32, c : c + 32]
                encoded, scale = scale_reference(
                    np.array(
                        [[max(float(np.max(np.abs(block))), 1e-4) / 448]], np.float32
                    )
                )
                normalized[r : r + 32, c : c + 32] = block / scale
                decoded[r : r + 32, c : c + 32] = (
                    convert(block / scale, "FP8E4M3FN") * scale
                )
                scale_array[r // 32, c // 32] = encoded[0]
        packed, scales = packed_oracle(normalized, "FP8E4M3FN"), scale_array.tobytes()
    return decoded, packed, scales


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-features", type=int, default=96)
    parser.add_argument("--output-features", type=int, default=64)
    parser.add_argument("--kind", choices=("FP4", "FP8E4M3FN"), default="FP4")
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--resident-weight", action="store_true")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--second-shard", type=int, metavar="COLUMNS")
    layout.add_argument(
        "--shards",
        type=int,
        nargs="+",
        metavar="COLUMNS",
        help="explicit output widths for a single-card TP group",
    )
    layout.add_argument("--card-layout", action="store_true")
    parser.add_argument(
        "--shard-hbm-ports", nargs="+", type=int, help="local HBM port per FP4 shard"
    )
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    ni, no = args.input_features, args.output_features
    if args.tiled or args.card_layout:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.card_layout:
        from fast_runtime.packed import column_runs

        widths = [width for _, count, width in column_runs(no) for _ in range(count)]
        if len(widths) != 136 or sum(widths) != no:
            parser.error("--card-layout requires 136 nonempty aligned output shards")
    elif args.shards:
        widths = args.shards
    else:
        widths = [no] if args.second_shard is None else [no, args.second_shard]
    if any(d <= 0 or d % 32 for d in (ni, *widths)) or ni * sum(widths) > 12000000:
        raise ValueError(
            "positive aligned dimensions and bounded operator oracle required"
        )
    tp = len(widths)
    cards = 1 if args.card_layout or args.shards else 8
    if tp > 1 and not (
        args.tiled
        and (
            (args.resident_weight and args.kind == "FP8E4M3FN")
            or (args.shards and not args.resident_weight and args.kind == "FP4")
        )
    ):
        parser.error("multiple shards require tiled SRAM FP8 or explicit HBM FP4")
    hbm_shards = tp > 1 and not args.resident_weight
    ports = args.shard_hbm_ports
    if ports is not None and (
        not hbm_shards or len(ports) != tp or any(not 0 <= p < 8 for p in ports)
    ):
        parser.error("specify one HBM port in 0..7 per explicit FP4 shard")
    if hbm_shards and ports is None:
        ports = [0] * tp
    start = perf_counter()
    rng = np.random.default_rng(1017)
    x = rng.integers(-31, 32, (1, ni)).astype(np.float32) / 32
    weights = rng.integers(-31, 32, (sum(widths), ni)).astype(np.float32) / 32
    decoded, packed, scales = encode_weights(weights, args.kind)
    activation, _, _ = mx(x, "FP8E4M3FN")
    expected = convert(
        (activation.astype(np.float64) @ decoded.astype(np.float64).T).astype(
            np.float32
        ),
        "BF16",
    )
    s = Source()
    s.param("x", (1, ni))
    data = {"x": x}
    prefix = "resident_wkv" if args.resident_weight else "expert0_w1"
    if hbm_shards:
        prefix = "packed_projection"
    hbm_ports = {}
    if args.tiled:
        from fast_runtime.packed import K_TILE, N_TILE

        accumulated = np.zeros((1, sum(widths)), dtype=np.float32)
        shards = []
        offset = 0
        for core, width in enumerate(widths):
            name = prefix if tp == 1 else f"{prefix}_tp{core}"
            shards.append(tiled_linear(s, name, "x", args.kind, width, K_TILE, N_TILE))
            for n0 in range(0, width, N_TILE):
                for k0 in range(0, ni, K_TILE):
                    tile_name = f"{name}_n{n0}_k{k0}"
                    r = offset + n0
                    panel = weights[r : r + min(N_TILE, width - n0), k0 : k0 + K_TILE]
                    values, tile, scale = encode_weights(panel, args.kind)
                    data[tile_name + "_packed"] = tile
                    data[tile_name + "_scales"] = scale
                    if hbm_shards:
                        hbm_ports[tile_name + "_packed"] = ports[core]
                        hbm_ports[tile_name + "_scales"] = ports[core]
                    partial = (
                        activation[:, k0 : k0 + panel.shape[1]].astype(np.float64)
                        @ values.astype(np.float64).T
                    )
                    accumulated[:, r : r + panel.shape[0]] += partial.astype(np.float32)
            offset += width
        expected = convert(accumulated, "BF16")
        result = shards[0]
        if tp > 1:
            shape = (1, sum(widths))
            buffer = s.constant("gather_buffer", shape, [[0.0] * shape[1]])
            result, begin = buffer, 0
            for i, (shard, width) in enumerate(zip(shards, widths, strict=True)):
                name = (
                    "gather_output"
                    if i == tp - 1
                    else ("gather_local" if i == 0 else f"gather_shard{i}")
                )
                result = s.op(
                    name, f"pl.assemble({result}, {shard}, [0,{begin}])", shape
                )
                begin += width
    else:
        result = linear(s, prefix, "x", args.kind, no)
        data.update({prefix + "_packed": packed, prefix + "_scales": scales})
    source = s.render(result, "QuantizedLinear")
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    origin = args.output / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        data,
        core,
        code_start=2 << 30,
        backing_bytes=4 << 30,
        observations=[result],
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (origin / "backing_bytes.txt").write_text(str(4 << 30) + "\n")
    (origin / "runtime.txt").write_text(
        "scope quantized_linear\nmax_cycles 100000000\ntick_limit 4000000001\n"
    )
    np.savez(origin / "oracle.npz", **{result: expected})
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "sram_placement": "card-pool",
                "intra_card_tp": tp,
                "native_active_cards": cards,
                **({"hbm_tensor_ports": hbm_ports} if hbm_ports else {}),
                "device_decision_checks": [{"tensor": result, "producer": result}],
            }
        )
    )
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file()
            }
        )
    )
    export(origin, args.output / "bundle", args.ssm)
    sram_latency = 660
    command = [
        str(args.binary),
        str(args.output / "bundle"),
        str(args.output / "execution"),
        str(sram_latency),
        "1",
        str(cards * tp),
    ]
    if tp > 1:
        command.append("event")
    report = {
        "passed": None,
        "argv": command,
        "input_features": ni,
        "output_features": sum(widths),
        "shard_output_features": widths,
        **({"shard_hbm_ports": ports} if hbm_shards else {}),
        "active_cards": cards,
        "weight_dtype": args.kind,
        "tiled": args.tiled,
        "weight_storage": "SRAM" if args.resident_weight else "HBM",
        "weight_packed_bytes": len(packed),
        "weight_scale_bytes": len(scales),
        "sram_latency_ticks": sram_latency,
        "tolerance": 0,
        "seed": 1017,
        "condition": __doc__,
        "build_seconds": perf_counter() - start,
    }
    if not args.build_only:
        start = perf_counter()
        with (args.output / "run.log").open("w") as log:
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        actual = args.output / "execution.core0.output.bin"
        report["run_seconds"] = perf_counter() - start
        report["returncode"] = status.returncode
        report["passed"] = (
            status.returncode == 0
            and actual.exists()
            and actual.read_bytes() == expected.tobytes()
        )
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if report["passed"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
