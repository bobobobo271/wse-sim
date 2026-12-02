#!/usr/bin/env python3
"""Three attention calls with device-carried FP8/E8M0 SWA state, positions127..129.

The dense arithmetic is FP32 diagnostic. Cache bytes/scales are real packed
device storage; this tests ring updates and dequantization, not full decode.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate
from attention_graph import append_attention
from attention_pipeline import inputs, reference, PROJECT
from mx_quant_pipeline import reference as mx_reference
from partition_graph import export as partition

sys.path.insert(0, str(PROJECT / "tools"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--stage", choices=("all", "export", "run", "verify"), default="all")
    a = p.parse_args()
    exporting = a.stage in ("all", "export")
    bundle = a.output / "frontend/bundle" if exporting else a.output / "bundle"
    if exporting:
        s = Source()
        data, oracle, byte_checks, records = {}, {}, {}, []
        initial = inputs(a.seed, 127)
        cache, packed, scales = mx_reference(initial["cache"], "FP8E4M3FN")
        current_packed, current_scales = bytearray(packed), bytearray(scales)
        bindings = {}
        outputs = []
        for step, position in enumerate((127, 128, 129)):
            values = inputs(a.seed, position)
            values["x"] *= np.float32(1 + step / 8)
            values.update(
                cache=cache,
                cache_packed=bytes(current_packed),
                cache_scales=bytes(current_scales),
            )
            expected = reference(values, position, packed_swa=True)
            cache = expected["kv_updated"]
            _, new_row, new_scale = mx_reference(expected["kv_new"], "FP8E4M3FN")
            ring = position % 128
            current_packed[ring * 32 : (ring + 1) * 32] = new_row
            current_scales[ring : ring + 1] = new_scale
            f = Source()
            f.param("x", (1, 32))
            append_attention(f, position, packed_swa=True)
            names = s.import_fragment(f, f"step{step}_", bindings)
            for declaration in f.params:
                name = declaration.split(":", 1)[0]
                if name not in bindings and name not in f.constants:
                    data[names[name]] = values[name]
            bindings = {
                "cache_packed": names["cache_packed_updated"],
                "cache_scales": names["cache_scales_updated"],
            }
            for name, value in expected.items():
                oracle[names[name]] = value
            byte_checks[names["cache_packed_updated"]] = bytes(current_packed)
            byte_checks[names["cache_scales_updated"]] = bytes(current_scales)
            outputs.append(names["output"])
            records.append(
                {
                    "step": step,
                    "position": position,
                    "ring_position": ring,
                    "valid_length": 128,
                    "version_before": position,
                    "version_after": position + 1,
                    "packed_tensor": names["cache_packed_updated"],
                    "scale_tensor": names["cache_scales_updated"],
                }
            )
        result = s.param("result_buffer", (3, 32))
        data[result] = np.zeros((3, 32), np.float32)
        for step, value in enumerate(outputs):
            result = s.op(
                f"result{step}", f"pl.assemble({result}, {value}, [{step}, 0])", (3, 32)
            )
        expected_result = np.concatenate([oracle[x] for x in outputs], axis=0)
        data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
        source = s.render(result, "PackedSwaAttention")
        core = bundle / "core0"
        GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
        (core / "source.py").write_text(source)
        (core / "expected.bin").write_bytes(expected_result.astype("<f4").tobytes())
        (bundle / "runtime.txt").write_text(
            "scope packed_swa_attention_three_steps\nmax_cycles 8000000\ntick_limit 320000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
        )
        np.savez(
            bundle / "oracle.npz",
            **{
                **oracle,
                **{
                    name: np.frombuffer(value, dtype=np.uint8)
                    for name, value in byte_checks.items()
                },
            },
        )
        for name, value in byte_checks.items():
            (bundle / f"expected_{name}.bin").write_bytes(value)
        decision = {
            "precision": "mixed diagnostic",
            "model_acceptance": False,
            "seed": a.seed,
            "steps": records,
            "packed_bytes_per_version": 4096,
            "scale_bytes_per_version": 128,
            "dense_precision": "FP32 diagnostic",
            "mode": "device loop-carried SWA state",
            "layer": "SWA_three_steps",
            "device_decision_checks": [
                {"tensor": name, "producer": name, "dtype": "|u1"}
                for name in byte_checks
            ],
        }
        (bundle / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
        (bundle / "hashes.json").write_text(
            json.dumps(
                {
                    str(f.relative_to(bundle)): hashlib.sha256(
                        f.read_bytes()
                    ).hexdigest()
                    for f in sorted(bundle.rglob("*"))
                    if f.is_file()
                },
                indent=2,
            )
            + "\n"
        )
        validate(bundle)
        partition(bundle, a.output / "bundle", a.ssm)
        bundle = a.output / "bundle"
    if a.stage == "export":
        return
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(bundle),
        str(a.output / "execution"),
        "660",
        "0",
        "8",
    ]
    returncode = None
    if a.stage != "verify":
        with (a.output / "run.log").open("w") as log:
            returncode = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT
            ).returncode
    summary_path = a.output / "execution.summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    execution_ok = (
        returncode in (None, 0)
        and summary.get("drained", False)
        and summary.get("numeric_equal", False)
        and summary.get("stop_code") == 0
    )
    checks = {}
    if execution_ok:
        with np.load(bundle / "oracle.npz") as oracle:
            for name in oracle.files:
                if name.endswith(("cache_packed_updated", "cache_scales_updated")):
                    # These are deliberately in-place state allocations.
                    # Native producer-completion checks captured each version
                    # before a later step overwrote its bytes.
                    continue
                actual = np.fromfile(
                    a.output / f"execution.core0.tensor_{name}.bin", dtype="<f4"
                )
                expected = oracle[name].ravel()
                exact = name.endswith(("kv_quantized", "kv_updated"))
                checks[name] = bool(
                    np.array_equal(actual, expected)
                    if exact
                    else np.allclose(actual, expected, atol=2e-5, rtol=2e-5)
                )
        from stream_verify import verify as verify_events

        events = verify_events(a.output)
        checks["all_six_packed_versions_at_producer_completion"] = (
            events["checked_device_decisions"] == 6
        )
    report = {
        "pass": execution_ok and bool(checks) and all(checks.values()),
        "returncode": returncode,
        "verification_only": a.stage == "verify",
        "argv": cmd,
        "checks": checks,
        "tolerance": "packed bytes/scales/dequantized BF16 cache exact; FP32 attention atol=rtol=2e-5",
        "full_model_acceptance": False,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
