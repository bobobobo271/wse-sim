#!/usr/bin/env python3
"""Reduced Engram: device hash, FP8/E8M0 row reads, FP8 projection and gates.

Hidden32, mHC4, n-grams2/3/4, two heads/gram, head32, seed1017. Inputs and
outputs use BF16 rounding. FP32 gate intermediates use abs/rel2e-5; hashes,
packed table bytes, BF16 output and row addresses require exact agreement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate
from quant_pipeline import oracle, packed_oracle
from mx_quant_pipeline import reference as mx_reference
from engram_graph import append_hash, append_engram


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cards", type=int, choices=(1, 8), default=1)
    a = p.parse_args()
    rng = np.random.default_rng(1017)
    primes = ((17, 19), (23, 29), (31, 37))
    total = sum(sum(x) for x in primes)
    tokens = np.array([[3, 53, 11, 7]], np.int64)
    multipliers = (
        2
        * np.random.default_rng(10007).integers(
            0, (np.iinfo(np.int64).max // 64) // 2, size=(1, 4), dtype=np.int64
        )
        + 1
    )
    hashes, offset = [], 0
    products = tokens * multipliers
    rolling = int(products[0, 0])
    for i, heads in enumerate(primes, 1):
        rolling ^= int(products[0, i])
        for prime in heads:
            hashes.append(rolling % prime + offset)
            offset += prime
    table = rng.integers(-15, 16, (total, 32)).astype(np.float32) / 4
    table_scales = rng.integers(124, 129, (total, 1), dtype=np.uint8)
    table_decoded = oracle(
        table * np.exp2(table_scales.astype(np.float32) - 127), "BF16"
    )
    wkv = rng.integers(-7, 8, (160, 192)).astype(np.float32) / 8
    ws = rng.integers(122, 125, (5, 6), dtype=np.uint8)
    wd = wkv * np.repeat(np.repeat(np.exp2(ws.astype(np.float32) - 127), 32, 0), 32, 1)
    x = oracle(rng.integers(-31, 32, (4, 32)).astype(np.float32) / 16, "BF16")
    qw = oracle(rng.integers(8, 25, (4, 32)).astype(np.float32) / 16, "BF16")
    kw = oracle(rng.integers(8, 25, (4, 32)).astype(np.float32) / 16, "BF16")
    activation = mx_reference(table_decoded[hashes].reshape(1, 192), "FP8E4M3FN")[0]
    kv = oracle(
        (activation.astype(np.float64) @ wd.astype(np.float64).T).astype(np.float32),
        "BF16",
    )
    key = kv[:, :128].reshape(4, 32)
    value = kv[:, 128:]
    h2 = np.mean(x * x, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    k2 = np.mean(key * key, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    rstd = (
        np.float32(1)
        / np.sqrt(h2 + np.float32(1e-20))
        * (np.float32(1) / np.sqrt(k2 + np.float32(1e-20)))
    )
    dot = (
        np.sum(x * (qw * kw) * key, axis=1, keepdims=True, dtype=np.float64).astype(
            np.float32
        )
        * rstd
        * np.float32(32**-0.5)
    )
    signed = np.copysign(np.sqrt(np.maximum(np.abs(dot), np.float32(1e-6))), dot)
    gate = (1 / (1 + np.exp(-signed.astype(np.float64)))).astype(np.float32)
    expected = oracle(x + gate * value, "BF16")
    s = Source()
    s.param("x", (4, 32))
    s.param("tokens", (1, 4), "INT64")
    s.param("multipliers", (1, 4), "INT64")
    names = append_hash(s, "hash", "tokens", "multipliers", primes)
    result = append_engram(s, "engram", "x", names, total)
    source = s.render(result, "EngramGraph")
    data = {
        "x": x,
        "tokens": tokens.astype("<i8").tobytes(),
        "multipliers": multipliers.astype("<i8").tobytes(),
        "engram_table": packed_oracle(table, "FP8E4M3FN"),
        "engram_table_scales": table_scales.tobytes(),
        "engram_wkv": packed_oracle(wkv, "FP8E4M3FN"),
        "engram_wkv_scales": ws.tobytes(),
        "engram_q_weight": qw,
        "engram_k_weight": kw,
    }
    data |= {name: np.array(v, np.float32) for name, v in s.constants.items()}
    bundle = a.output / ("frontend/bundle" if a.cards == 8 else "bundle")
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope engram_reduced_mixed\nmax_cycles 3000000\ntick_limit 120000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "hashes": hashes,
                "layer": 1,
                "device_decision_checks": [
                    {"tensor": name, "producer": name, "dtype": "<i8"} for name in names
                ],
            }
        )
    )
    np.savez(
        bundle / "oracle.npz",
        **{
            name: np.array([[value]], dtype="<i8")
            for name, value in zip(names, hashes, strict=True)
        },
    )
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(bundle)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(bundle.rglob("*"))
                if f.is_file()
            },
            indent=2,
        )
    )
    validate(bundle)
    if a.cards == 8:
        from partition_graph import export

        target = a.output / "bundle"
        export(bundle, target, a.ssm)
        bundle = target
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(bundle),
        str(a.output / "execution"),
        "660",
        "4",
        str(a.cards),
    ]
    with (a.output / "run.log").open("w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    checks = {"exact_bf16_output": completed.returncode == 0}
    errors = {}
    refs = {"engram_kv": kv, "engram_activation": activation}
    refs |= {f"engram_lookup{i}": table_decoded[[row]] for i, row in enumerate(hashes)}
    refs |= {f"engram_copy{i}_gate": gate[[i]] for i in range(4)}
    for name, reference in refs.items():
        f = a.output / f"execution.core0.tensor_{name}.bin"
        actual = (
            np.fromfile(f, "<f4").reshape(reference.shape)
            if f.exists()
            else np.full(reference.shape, np.nan)
        )
        error = float(np.max(np.abs(actual - reference)))
        exact = not name.endswith("_gate")
        checks[name] = bool(
            np.array_equal(actual, reference)
            if exact
            else np.allclose(actual, reference, atol=2e-5, rtol=2e-5)
        )
        errors[name] = error if np.isfinite(error) else None
    for name, value in zip(names, hashes, strict=True):
        f = a.output / f"execution.core0.tensor_{name}.bin"
        checks[name] = f.exists() and int(np.fromfile(f, "<i8")[0]) == value
    if a.cards == 8 and completed.returncode == 0:
        graph = json.loads((bundle / "workload.json").read_text())
        tensors = {t["tensor_id"]: t for t in graph["tensors"]}
        data_base = tensors["engram_table"]["address"]
        scale_base = tensors["engram_table_scales"]["address"]
        expected_data = {(data_base + row * 32) // 128 * 128 for row in hashes}
        expected_scales = {(scale_base + row) // 128 * 128 for row in hashes}
        requests = []
        for line in (a.output / "execution.events.jsonl").open():
            event = json.loads(line)
            if event["kind"] == "request" and event.get("storage_tier") == "hbm":
                requests.append(event)
        data_requests = [e for e in requests if e["address"] in expected_data]
        checks["row_lookup_hbm_addresses"] = bool(requests) and all(
            e["is_read"]
            and e["bytes"] == 128
            and e["address"] in expected_data | expected_scales
            for e in requests
        )
        checks["row_lookup_data_exactly_once"] = (
            len(data_requests) == len(expected_data)
            and {e["address"] for e in data_requests} == expected_data
        )
        (a.output / "lookup_traffic.json").write_text(
            json.dumps(
                {
                    "logical_rows": hashes,
                    "hbm_read_bytes": sum(e["bytes"] for e in requests),
                    "native_cacheline_bytes": 128,
                    "data_line_addresses": sorted(expected_data),
                    "scale_line_addresses": sorted(expected_scales),
                    "request_count": len(requests),
                    "table_data_bytes": total * 32,
                    "table_scan": False,
                },
                indent=2,
            )
            + "\n"
        )
    report = {
        "pass": all(checks.values()),
        "checks": checks,
        "max_abs_error": errors,
        "argv": cmd,
        "seed": 1017,
        "hashes": hashes,
        "tolerance": {
            "gate": {"atol": 2e-5, "rtol": 2e-5},
            "other_checked_outputs": "exact",
        },
        "scope": f"reduced Engram operator; {a.cards} physical cards, owner core0; not full decode",
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
