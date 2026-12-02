#!/usr/bin/env python3
"""PyPTO typed casts -> native TCVT + actual packed external storage roundtrip.

Fixed seed 1017; 4x32 signed nonzero values, including quantization ties. Exact
oracle comparison: representable decode values do not need relaxed tolerance.
Only codec conversion is tested here; block scale selection is a separate op.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from pypto import DataType, ir, language as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from tile_codegen import Program


def oracle(x, kind):
    if kind == "BF16":
        bits = x.view(np.uint32)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return rounded.view(np.float32)
    if kind == "FP4":
        values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    else:
        values = np.array(
            [
                (
                    (i % 8) / 8 * 2 ** (-6)
                    if i // 8 == 0
                    else (1 + (i % 8) / 8) * 2.0 ** (i // 8 - 7)
                )
                for i in range(127)
            ],
            np.float32,
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("quantization oracle expects finite input")
    magnitude = np.abs(x)
    upper = np.minimum(np.searchsorted(values, magnitude), len(values) - 1)
    lower = np.maximum(upper - 1, 0)
    low_distance = magnitude - values[lower]
    high_distance = np.abs(values[upper] - magnitude)
    choose_lower = (low_distance < high_distance) | (
        (low_distance == high_distance) & (lower % 2 == 0)
    )
    chosen = np.where(choose_lower, lower, upper)
    return np.copysign(values[chosen], x)


def packed_oracle(x, kind):
    """Dense little-endian storage, low FP4 nibble is the earlier element."""
    decoded = oracle(x, kind).ravel()
    if kind == "BF16":
        return (decoded.view(np.uint32) >> 16).astype("<u2").tobytes()
    values = (
        np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
        if kind == "FP4"
        else np.array(
            [
                (
                    (i % 8) / 8 * 2 ** (-6)
                    if i // 8 == 0
                    else (1 + (i % 8) / 8) * 2.0 ** (i // 8 - 7)
                )
                for i in range(127)
            ],
            np.float32,
        )
    )
    codes = np.searchsorted(values, np.abs(decoded)).astype(np.uint8)
    codes |= np.signbit(decoded).astype(np.uint8) << (3 if kind == "FP4" else 7)
    return (
        (codes[::2] | (codes[1::2] << 4)).tobytes()
        if kind == "FP4"
        else codes.tobytes()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    results = []
    types = {
        DataType.FP32: (1, 4),
        DataType.BF16: (5, 2),
        DataType.FP8E4M3FN: (7, 1),
        DataType.FP4: (11, 0.5),
    }
    types = {str(k): v for k, v in types.items()}
    for kind in ["BF16", "FP8E4M3FN", "FP4"]:
        source = f"""import pypto.language as pl
@pl.program
class Codec:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[4, 32], pl.FP32]) -> pl.Tensor[[4, 32], pl.FP32]:
        packed = pl.cast(x, target_type=pl.{kind}, mode="rint")
        decoded = pl.cast(packed, target_type=pl.FP32, mode="rint")
        return decoded
"""
        program = pl.parse_program(source)
        fn = program.get_function("kernel")
        root = a.output / kind
        bundle = root / "bundle"
        folder = bundle / "core0"
        folder.mkdir(parents=True, exist_ok=True)
        code = Program(a.ssm)
        addresses = {"x": 0x20000}
        cursor = 0x21000
        for statement in fn.body.stmts:
            if isinstance(statement, ir.ReturnStmt):
                continue
            call = statement.value
            if call.op.name != "tensor.cast":
                raise ValueError("unsupported typed codec IR")
            arg = call.args[0]
            shape = tuple(int(d.value) for d in statement.var.type.shape)
            src, sw = types[str(arg.type.dtype)]
            dst, dw = types[str(statement.var.type.dtype)]
            code.op_id = statement.var.name
            code.memory_barrier()
            code.convert(addresses[arg.name], cursor, *shape, src, dst, sw, dw)
            addresses[statement.var.name] = cursor
            cursor += 0x1000
        code.finish()
        code.save(folder)
        values = (
            np.random.default_rng(1017).integers(-43, 44, (4, 32)).astype(np.float32)
            / 7
        )
        values[0, :8] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -1.25]
        (folder / "input.bin").write_bytes(values.astype("<f4").tobytes() + bytes(512))
        (folder / "expected.bin").write_bytes(
            oracle(values, kind).astype("<f4").tobytes()
        )
        (folder / "initial_memory.tsv").write_text("131072 input.bin\n")
        (folder / "output_address.txt").write_text(str(addresses["decoded"]) + "\n")
        (folder / "dump_ranges.tsv").write_text(
            f"{addresses['packed']} {int(128*types[str(getattr(DataType,kind))][1])} packed\n"
        )
        (folder / "source.py").write_text(source)
        (folder / "ir.py").write_text(ir.python_print(program))
        (bundle / "runtime.txt").write_text(
            "scope packed_codec_diagnostic\nmax_cycles 100000\ntick_limit 4000001\n"
        )
        cmd = [
            str(a.ssm / "bin/wse_ssm_probe"),
            str(bundle),
            str(root / "execution"),
            "660",
            "4",
            "1",
        ]
        with (root / "run.log").open("w") as log:
            completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        packed_path = root / "execution.core0.packed.bin"
        packed_exact = (
            packed_path.exists()
            and packed_path.read_bytes() == packed_oracle(values, kind)
        )
        results.append(
            {
                "dtype": kind,
                "exit_code": completed.returncode,
                "packed_exact": packed_exact,
                "argv": cmd,
            }
        )
        (a.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(kind, completed.returncode, flush=True)
    if any(r["exit_code"] or not r["packed_exact"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
