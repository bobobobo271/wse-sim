"""Compare the fixed EP64 unpack reservation with real FP4/E8M0 SSM execution.

Inputs are resident SRAM, N output rows by K input columns, one E8M0 byte
per 32 consecutive K values. CPU only constructs inputs and the exact oracle.
No fitted constants or production timing changes are made by this experiment.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "frontend"), str(ROOT / "kernels")]

import numpy as np
from attention_graph import Source
from artifact_io import digest
from fixed_ep64.gemm_pipeline import GemmPipelineMixin
from fixed_ep64.mapping import packed
from local_fused_probe import capture_window
from owner_core_pipeline import execute
from quant_graph import read_mx


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def fixture(k, n, seed):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, (n, k), dtype=np.uint8)
    codes.flat[:16] = np.arange(16, dtype=np.uint8)
    scales = rng.integers(112, 139, (n, k // 32), dtype=np.uint8)
    # Normal finite powers of two, spanning both branches of exponent decoding.
    scales.flat[:min(scales.size, 4)] = [112, 126, 127, 138][:min(scales.size, 4)]
    magnitudes = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    values = np.copysign(magnitudes[codes & 7], np.where(codes & 8, -1., 1.))
    values = np.ldexp(values, np.repeat(scales.astype(np.int32) - 127, 32, axis=1)).astype(np.float32)
    # E2M1 times these powers of two is exactly BF16-representable.
    bits = values.view(np.uint32)
    assert np.all((bits & 65535) == 0)
    expected = (bits >> 16).astype("<u2").tobytes()
    flat = codes.ravel()
    data = {"codes": (flat[::2] | flat[1::2] << 4).tobytes(), "scales": scales.tobytes()}
    return data, expected


def prediction(hardware, k, n):
    # Call the actual production method, rather than duplicate its formula.
    calls = []
    class Recorder:
        capture = True
        context = {"iteration_id": 1}
        def event(self, name, resource, deps, **kw):
            calls.append({"name": name, "resource": resource, **kw})
            return SimpleNamespace(end=max((d.end for d in deps), default=0) + kw["ticks"])
    model = GemmPipelineMixin()
    model.s = Recorder()
    model.h = hardware
    model.ledger = {"fp4_unpack_scale": {"FLOPs": 0, "logical_bytes": 0, "calls": 0}}
    model._gemm_service(0, 0, "fp4_unpack_scale", (), 4*k*n, packed(k, n, "fp4"), written=2*k*n)
    return {"events": calls, "ticks": sum(c["ticks"] for c in calls),
            "cycles": sum(c["ticks"] for c in calls)/40,
            "vec_cycles": calls[1]["ticks"]/40}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--latency", type=int, default=660)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--score-only", action="store_true", help="rescore saved native evidence without rerunning")
    p.add_argument("--replay-from", type=Path, help="reuse an identical ELF and initial SRAM image")
    p.add_argument("--scheduler", choices=("event", "cycle"), default="event")
    args = p.parse_args()
    if args.k % 32 or args.k <= 0 or not 1 <= args.n <= 64:
        p.error("requires positive K multiple of 32 and 1<=N<=64")
    args.ssm = args.ssm.resolve(); args.binary = args.binary.resolve(); args.output = args.output.resolve()
    if not args.score_only:
        args.output.mkdir(parents=True, exist_ok=False)
    if args.trace:
        os.environ["GFSIM_CORE_TRACE_PREFIX"] = str(args.output / "ssm")
    data, expected = fixture(args.k, args.n, args.seed)
    s = Source()
    codes = s.param("codes", (args.n, args.k), "FP4")
    scales = s.param("scales", (args.n, args.k//32), "UINT8")
    out = read_mx(s, "weights_bf16", codes, scales, args.n, args.k, "BF16")
    source = s.render(out, "FP4WeightDequant", "BF16")
    data.update({k: np.asarray(v, np.float32) for k, v in s.constants.items()})
    args.kernel = "kv-unpack"  # Existing harness's eight-million-cycle bound only.
    start = perf_counter()
    if args.replay_from and not args.score_only:
        base = args.replay_from.resolve()
        meta = json.loads((base / "validation.json").read_text())
        assert (meta["k"], meta["n"], meta["seed"]) == (args.k, args.n, args.seed)
        assert meta["probe_sha256"] == digest(args.binary)
        reference = base / "reference"
        cmd = [str(args.binary), str(reference), str(args.output/"execution"), str(args.latency), "1", "1", args.scheduler]
        with (args.output/"run.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        actual = (args.output/f"execution.core0.tensor_{out}.bin").read_bytes()
        assert actual == expected
        meta.update(native_command=cmd, latency=args.latency, numeric_exact=True,
                    replay_from=str(base), core_config_sha256=digest(args.output/"execution.core_config.json"))
        save(args.output/"validation.json", meta)
    elif not args.score_only:
        if args.scheduler != "event":
            p.error("cycle control requires --replay-from to ensure identical ELF")
        execute(args, source, out, data, expected,
                {"operator": "expert_fp4_e8m0_dequant", "k": args.k, "n": args.n,
                 "scale_block": 32, "packed_weight_bytes": args.k*args.n//2,
                 "scale_bytes": args.k*args.n//32, "bf16_output_bytes": len(expected)}, "<u2")
    elapsed = perf_counter()-start if not args.score_only else None
    assert (args.output / f"execution.core0.tensor_{out}.bin").read_bytes() == expected
    validation, summary, ticks, sram_service, accesses = capture_window(args.output)
    assert summary["stop_code"] == 0
    assert (validation["k"], validation["n"], validation["seed"], validation["latency"]) == (args.k, args.n, args.seed, args.latency)
    hardware_path = ROOT / "configs/fixed_ep64/hardware.json"
    pred = prediction(json.loads(hardware_path.read_text()), args.k, args.n)
    report = {"schema_version": "fp4-dequant-ssm-comparison-1", "k": args.k, "n": args.n,
              "seed": args.seed, "sram_first_ticks": args.latency,
              "scheduler": validation["native_command"][-1],
              "native_ticks": ticks, "native_cycles": ticks/40, "native_us": ticks/66000,
              "prediction": pred, "signed_relative_error": pred["ticks"]/ticks-1,
              "absolute_relative_error": abs(pred["ticks"]/ticks-1),
              "matched_production_latency": args.latency == 660,
              "within_10_percent": abs(pred["ticks"]/ticks-1) <= .1 if args.latency == 660 else None,
              "numeric_exact": validation["numeric_exact"], "retired_insts": summary["retired_insts"],
              "retired_blocks": summary["retired_blocks"], "drained": summary["drained"],
              "host_build_and_run_seconds": elapsed, "native_sram_service_sum_ticks": sram_service,
              "accesses": [{"bytes": size, "read": read, "count": count} for (size, read), count in sorted(accesses.items())],
              "timing_boundary": "entry doorbell complete through final completion, excluding completion doorbell service; includes native issue, intermediate SRAM and retire",
              "native_lowering": "existing read_mx: FP4 cast, eight-stage E8M0 compare/select, multiply, BF16 cast; all intermediate operations execute on device",
              "accuracy_scope": "semantic full-path comparison with existing executable lowering; not an isolated Vec arithmetic calibration or a lower bound for an optimized fused kernel",
              "ssm_commit": subprocess.check_output(["git", "-C", str(args.ssm), "rev-parse", "HEAD"], text=True).strip(),
              "hashes": {"hardware": digest(hardware_path), "production_cost": digest(ROOT/"fixed_ep64/gemm_pipeline.py"),
                         "probe": digest(args.binary), "test": digest(Path(__file__)), "elf": validation["elf_sha256"]}}
    if args.trace:
        from extend_core_accuracy import intervals, active_cycles
        reference = (args.replay_from.resolve() if args.replay_from else args.output) / "reference"
        mapping = json.loads((reference/"mapped_pypto_operations.json").read_text())
        for i, op in enumerate(mapping):
            op["op_index"] = i
        blocks = intervals(args.output/"ssm.core0.swimlane.json", mapping)
        save(args.output/"native_blocks.json", blocks)
        report["vec_slot_union_cycles"] = active_cycles(blocks)
        report["vec_slot_scope"] = "native vector allocation-through-retirement lifetime; includes operand and memory waits, not pure arithmetic cycles"
        report["native_blocks_by_op"] = dict(Counter(b["ir_op"] for b in blocks))
    save(args.output/"comparison.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("accesses", "prediction")}, indent=2))


if __name__ == "__main__":
    main()
