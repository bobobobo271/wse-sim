"""Build and run local BF16-to-FP32 casts on the native WSE/SSM ABI."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from pypto import language as pl

from artifact_io import digest
from full_router_pipeline import bf16_exact
from packed_kv_pipeline import GraphLowering, Source
from packed_sram_service import check_summary, read, save
from partition_graph import export
from quant_graph import cast

CALIBRATION = (256, 1024, 2048, 4096)
SEED = 1017


def build(output, ssm, cores, lengths, projection=False, fp32_operands=False):
    rng = np.random.default_rng(SEED)
    src = Source()
    data, oracle = {}, {}
    for core, elements in enumerate(lengths or (5120,) * cores):
        if projection:
            stem = f"projection_tp{core}"
            dtype = "FP32" if fp32_operands else "BF16"
            x = src.param(stem + "_input", (1, elements), dtype)
            w = src.param(stem + "_weight", (elements, 48), dtype)
            x_value = rng.integers(-15, 16, (1, elements)).astype(np.float32) / 16
            w_value = rng.integers(-7, 8, (elements, 48)).astype(np.float32) / 256
            a, b = x, w
            if fp32_operands:
                data[x], data[w] = x_value, w_value
            else:
                data[x], data[w] = bf16_exact(x_value), bf16_exact(w_value)
                a = cast(src, stem + "_activation_fp32", x, "FP32")
                b = cast(src, stem + "_weight_fp32", w, "FP32")
                oracle[a], oracle[b] = x_value, w_value
            y = src.op(stem + "_logits", f"pl.matmul({a}, {b})", (1, 48))
            oracle[y] = (
                x_value.astype(np.float64) @ w_value.astype(np.float64)
            ).astype("f4")
            continue
        rows, cols = (5120, 48) if elements == 5120 * 48 else (1, elements)
        stem = f"convert_tp{core}_case{core}"
        x = src.param(stem + "_packed", (rows, cols), "BF16")
        value = rng.integers(-127, 128, (rows, cols)).astype(np.float32) / 64
        data[x] = bf16_exact(value)
        oracle[cast(src, stem + "_wide", x, "FP32")] = value
    # The host checks each additional observation independently. A single
    # return is enough to boot and finish this PyPTO program on every core.
    result = next(iter(oracle))
    text = src.render(result, "ResidentRouterCast")
    origin = output / "frontend" / "bundle"
    core0 = origin / "core0"
    backing = 256 << 20
    GraphLowering(
        pl.parse_program(text),
        ssm,
        data,
        core0,
        code_start=128 << 20,
        backing_bytes=backing,
        observations=list(oracle),
    ).lower()
    (core0 / "source.py").write_text(text)
    (core0 / "expected.bin").write_bytes(oracle[result].astype("<f4").tobytes())
    (origin / "backing_bytes.txt").write_text(f"{backing}\n")
    (origin / "runtime.txt").write_text(
        "scope resident_router_cast\nmax_cycles 100000000\ntick_limit 4000000001\n"
    )
    np.savez(origin / "oracle.npz", **oracle)
    save(
        origin / "decision.json",
        {
            "precision": "FP32 diagnostic" if fp32_operands else "mixed diagnostic",
            "model_acceptance": False,
            "seed": SEED,
            "batch_size": 1,
            "native_active_cards": 1,
            "intra_card_tp": cores,
            "sram_placement": "assigned-core",
            "device_decision_checks": [
                {"tensor": name, "producer": name} for name in oracle
            ],
        },
    )
    save(
        origin / "hashes.json",
        {
            str(p.relative_to(origin)): digest(p)
            for p in sorted(origin.rglob("*"))
            if p.is_file()
        },
    )
    bundle = output / "bundle"
    export(origin, bundle, ssm)
    workload = read(bundle / "workload.json")
    if {op.get("core_instance", 0) for op in workload["operations"]} != set(
        range(cores)
    ):
        raise ValueError("requested native core placement did not survive lowering")
    return bundle, oracle


def execute(bundle, oracle, output, binary, cores, latency):
    output.mkdir(parents=True, exist_ok=False)
    env = {
        "WSE_SSM_COMPACT_UNIT_TRACE": "1",
        "GFSIM_CORE_TRACE_PREFIX": str(output / "ssm"),
        "GFSIM_CORE_TRACE_IDS": ",".join(str(i) for i in range(cores)),
    }
    command = [
        str(binary),
        str(bundle),
        str(output / "execution"),
        str(latency),
        "1",
        str(cores),
        "cycle",
    ]
    start = perf_counter()
    with (output / "run.log").open("w") as log:
        subprocess.run(
            command,
            env=dict(os.environ, **env),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    wall = perf_counter() - start
    summary = read(output / "execution.summary.json")
    check_summary(summary)
    for name, expected in oracle.items():
        actual = output / f"execution.core0.tensor_{name}.bin"
        if actual.read_bytes() != expected.astype("<f4").tobytes():
            raise ValueError(f"native router value mismatch: {name}")
    save(
        output / "fixture.json",
        {
            "argv": command,
            "environment": env,
            "native_seconds": wall,
            "latency_ticks": latency,
            "cores": cores,
            "seed": SEED,
            "exact_tensors": len(oracle),
            "bundle": str(bundle.resolve()),
            "binary_sha256": digest(binary),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for options in ("ssm", "binary", "output"):
        parser.add_argument("--" + options, type=Path, required=True)
    parser.add_argument("--cores", type=int, choices=(1, 8), default=1)
    parser.add_argument("--latency", type=int, nargs="+", default=[660])
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--projection", action="store_true")
    parser.add_argument("--fp32-operands", action="store_true")
    args = parser.parse_args()
    if args.lengths and (
        len(args.lengths) != args.cores
        or not all(0 < n <= 5120 * 48 for n in args.lengths)
    ):
        parser.error("give one positive shape no larger than a router panel per core")
    if args.fp32_operands and not args.projection:
        parser.error("FP32 operands require --projection")
    bundle, expected = build(
        args.output,
        args.ssm,
        args.cores,
        args.lengths,
        args.projection,
        args.fp32_operands,
    )
    for latency in args.latency:
        execute(
            bundle,
            expected,
            args.output / f"sram{latency}",
            args.binary,
            args.cores,
            latency,
        )
