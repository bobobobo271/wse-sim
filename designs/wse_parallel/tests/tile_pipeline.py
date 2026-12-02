#!/usr/bin/env python3
"""Run nonzero PyPTO IR -> native CUBE/VEC -> external WSE storage checks.

Conditions: one core, one PE/CUBE/VEC, core=1.65GHz, NoC=2GHz, 660 ticks
external SRAM first latency, workers=4. Dyadic matrix/elementwise/reduction
inputs require exact output. exp uses a 2-ULP bound for FP32 multiply by
log2(e), followed by exp2; the bound is fixed before execution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from pypto import ir, language as pl

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "kernels"))
from tile_codegen import Program, lower_matmul  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssm", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--latency-ticks", type=int, default=660)
    args = ap.parse_args()
    results = []

    def execute(name, bundle, ulp=0):
        directory = bundle.parent
        (bundle / "runtime.txt").write_text(
            f"scope native_tile_{name}\nmax_cycles 500000\ntick_limit 20000001\nulp_tolerance {ulp}\n"
        )
        cmd = [
            str(args.ssm / "bin/wse_ssm_probe"),
            str(bundle),
            str(directory / "execution"),
            str(args.latency_ticks),
            str(args.workers),
            "1",
        ]
        start = time.monotonic()
        with (directory / "run.log").open("w") as log:
            run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        record = {
            "case": name,
            "argv": cmd,
            "exit_code": run.returncode,
            "host_seconds": time.monotonic() - start,
            "ulp_tolerance": ulp,
            "files": {
                str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(bundle.rglob("*"))
                if p.is_file()
            },
        }
        summary = directory / "execution.summary.json"
        if summary.exists():
            record["summary"] = json.loads(summary.read_text())
        results.append(record)
        print(name, "PASS" if run.returncode == 0 else "FAIL", flush=True)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    for m, n, k in [(1, 8, 8), (4, 8, 4), (16, 16, 16), (32, 32, 32)]:
        name = f"m{m}n{n}k{k}"
        bundle = args.output / name / "bundle"
        source = f"""import pypto.language as pl
@pl.program
class Matmul:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(self, a: pl.Tensor[[{m}, {k}], pl.FP32], b: pl.Tensor[[{k}, {n}], pl.FP32]) -> pl.Tensor[[{m}, {n}], pl.FP32]:
        c = pl.matmul(a, b)
        return c
"""
        program = pl.parse_program(source)
        lower_matmul(program, args.ssm, bundle / "core0")
        (bundle / "core0/source.py").write_text(source)
        execute(name, bundle)

    for op in ["add", "sub", "mul", "div", "row_sum", "row_max", "exp"]:
        rows, cols = 4, 32
        reduction = op.startswith("row_")
        binary = op in {"add", "sub", "mul", "div"}
        bparam = f", b: pl.Tensor[[{rows}, {cols}], pl.FP32]" if binary else ""
        boperand = ", b" if binary else ""
        source = f"""import pypto.language as pl
@pl.program
class Vector:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[{rows}, {cols}], pl.FP32]{bparam}) -> pl.Tensor[[{rows}, {1 if reduction else cols}], pl.FP32]:
        c = pl.{op}(a{boperand})
        return c
"""
        program = pl.parse_program(source)
        function = program.get_function("kernel")
        assignment, returned = function.body.stmts
        assert assignment.value.op.name == "tensor." + op
        assert returned.value[0].same_as(assignment.var)
        shape = [int(d.value) for d in function.params[0].type.shape]
        assert shape == [rows, cols]
        code = Program(args.ssm)
        code.op_id = "kernel:0"
        if binary:
            code.binary(op, 0x20000, 0x21000, 0x22000, *shape)
        elif reduction:
            code.reduce_rows(op[4:], 0x20000, 0x22000, *shape)
        else:
            code.unary(op, 0x20000, 0x22000, *shape)
        code.finish()
        bundle = args.output / op / "bundle"
        core = bundle / "core0"
        code.save(core)
        a = (
            np.arange(rows * cols, dtype=np.float32).reshape(rows, cols) % 23 - 11
        ) / 16
        b = np.full_like(a, 0.5)
        oracle = {
            "add": lambda a=a, b=b: a + b,
            "sub": lambda a=a, b=b: a - b,
            "mul": lambda a=a, b=b: a * b,
            "div": lambda a=a, b=b: a / b,
            "row_sum": lambda a=a: a.sum(-1, keepdims=True),
            "row_max": lambda a=a: a.max(-1, keepdims=True),
            "exp": lambda a=a: np.exp(a.astype(np.float64)).astype(np.float32),
        }[op]()
        for name, data in [("a", a), ("b", b), ("expected", oracle)]:
            (core / (name + ".bin")).write_bytes(data.astype("<f4").tobytes())
        (core / "source.py").write_text(source)
        (core / "ir.py").write_text(ir.python_print(program))
        execute(op, bundle, 2 if op == "exp" else 0)
    if any(r["exit_code"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
