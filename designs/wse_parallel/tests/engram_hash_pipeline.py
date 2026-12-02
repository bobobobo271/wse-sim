#!/usr/bin/env python3
"""Exact INT64 Engram hash and device-indexed lookup, layer IDs 1 and 14.

Synthetic 64-entry compressed vocabulary; official odd-multiplier RNG rule;
three n-grams, two heads each, primes 17..37. Products exceed 32 bits. Only
the initial token/history enter memory; hashes and row addresses run on SSM.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from packed_kv_pipeline import Source, GraphLowering, validate
from engram_graph import append_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = Source()
    primes = ((17, 19), (23, 29), (31, 37))
    total = sum(sum(x) for x in primes)
    token_map = (np.arange(64, dtype=np.int64) * 7) % 64
    table = (np.arange(total * 32).reshape(total, 32) % 251 - 125).astype(
        np.float32
    ) / 8
    tokens = np.array([[int(token_map[37]), 53, 11, 7]], np.int64)
    data = {
        "initial_token": np.array([[37]], "<i4").tobytes(),
        "token_map": token_map.astype("<i8").tobytes(),
        "history": np.array([[0, 53, 11, 7]], "<i8").tobytes(),
        "table": table,
        "result_buffer": np.zeros((12, 32), np.float32),
    }
    for name, shape, dtype in (
        ("initial_token", (1, 1), "INT32"),
        ("token_map", (64, 1), "INT64"),
        ("history", (1, 4), "INT64"),
        ("table", (total, 32), "FP32"),
        ("result_buffer", (12, 32), "FP32"),
    ):
        s.param(name, shape, dtype)
    s.op("token", "pl.read(initial_token, [0, 0])", (1, 1))
    s.op("compressed", "pl.view(token_map, [1, 1], [token, 0])", (1, 1))
    current = s.op("tokens", "pl.assemble(history, compressed, [0, 0])", (1, 4))
    expected_hashes = {}
    rows = []
    output = "result_buffer"
    for layer in (1, 14):
        prefix = f"layer{layer}"
        multipliers = (
            2
            * np.random.default_rng(10007 * layer).integers(
                0, (np.iinfo(np.int64).max // 64) // 2, size=(1, 4), dtype=np.int64
            )
            + 1
        )
        parameter = s.param(prefix + "_multipliers", (1, 4), "INT64")
        data[parameter] = multipliers.astype("<i8").tobytes()
        names = append_hash(s, prefix, current, parameter, primes)
        products = tokens * multipliers
        rolling = int(products[0, 0])
        hashes = []
        offset = 0
        for i, heads in enumerate(primes, 1):
            rolling ^= int(products[0, i])
            for prime in heads:
                hashes.append(rolling % prime + offset)
                offset += prime
        for name, row in zip(names, hashes, strict=True):
            expected_hashes[name] = row
            index = s.op(name + "_index", f"pl.read({name}, [0, 0])", (1, 1))
            value = s.op(
                name + "_row", f"pl.view(table, [1, 32], [{index}, 0])", (1, 32)
            )
            output = s.op(
                name + "_joined",
                f"pl.assemble({output}, {value}, [{len(rows)}, 0])",
                (12, 32),
            )
            rows.append(table[row])
    source = s.render(output, "EngramHash")
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(np.array(rows, "<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope engram_hash\nmax_cycles 300000\ntick_limit 12000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "expected_hashes": expected_hashes,
            }
        )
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
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(bundle),
        str(a.output / "execution"),
        "660",
        "4",
        "1",
    ]
    with (a.output / "run.log").open("w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    checks = {"lookup_output": completed.returncode == 0}
    actual = {}
    for name, value in expected_hashes.items():
        path = a.output / f"execution.core0.tensor_{name}.bin"
        actual[name] = int(np.fromfile(path, "<i8")[0]) if path.exists() else None
        checks[name] = actual[name] == value
    report = {
        "pass": all(checks.values()),
        "checks": checks,
        "actual_hashes": actual,
        "expected_hashes": expected_hashes,
        "argv": cmd,
        "integer_tolerance": 0,
        "lookup_tolerance": 0,
        "layers": [1, 14],
        "precision": "INT64 hash, FP32 lookup diagnostic",
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
