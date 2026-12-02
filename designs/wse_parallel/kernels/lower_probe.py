"""Restricted scalar FP32 matmul lowering from a validated PyPTO IR object.

Uses the pinned SSM encoder catalog, not a prebuilt ELF. This bring-up path
does not claim CUBE tiling, quantization, or coverage of a decode model.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import struct
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lower(program, ssm, output, seed=271, instance=0):
    from pypto import DataType, ir

    f = program.get_function("gemm")
    if f is None or len(f.body.stmts) != 2:
        raise ValueError("requires one matmul assignment followed by return")
    assign, ret = f.body.stmts
    if not isinstance(assign, ir.AssignStmt) or not isinstance(assign.value, ir.Call):
        raise ValueError("expected an IR call")
    call = assign.value
    if call.op.name != "tensor.matmul" or any(call.kwargs.values()):
        raise ValueError("only non-transposed, dense tensor.matmul is lowered")
    if len(call.args) != 2 or any(
        not arg.same_as(param) for arg, param in zip(call.args, f.params, strict=True)
    ):
        raise ValueError("matmul must consume the declared arguments")
    if any(p.type.dtype != DataType.FP32 for p in f.params):
        raise ValueError("probe supports FP32 only")
    shapes = [[int(x.value) for x in p.type.shape] for p in f.params]
    (m, k), (bk, n) = shapes
    if k != bk or min(m, n, k) < 1 or max(m, n, k) > 16:
        raise ValueError("scalar probe requires compatible dimensions in 1..16")
    if [int(x.value) for x in assign.var.type.shape] != [m, n]:
        raise ValueError("matmul result shape differs from IR operands")
    if (
        not isinstance(ret, ir.ReturnStmt)
        or len(ret.value) != 1
        or not ret.value[0].same_as(assign.var)
    ):
        raise ValueError("return must expose the computed matmul result")
    encoder_path = ssm / "scripts/generate_pyc_block_elf.py"
    spec = importlib.util.spec_from_file_location("ssm_encoder", encoder_path)
    encoder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = encoder
    spec.loader.exec_module(encoder)
    table_path = ssm / "model/pyc/davo/tables/pto_decode_table.json"
    table = json.loads(table_path.read_text())
    payload = bytearray()
    listing = []
    entry_pc = 0x80000 + instance * 0x20000

    def emit(symbol, **fields):
        form = encoder._form_by_symbol(table, symbol)
        encoded = encoder._encode(form, fields)
        listing.append(
            {
                "pc": entry_pc + len(payload),
                "opcode": symbol,
                "fields": fields,
                "bytes": encoded.hex(),
                "op_id": "gemm:0",
            }
        )
        payload.extend(encoded)

    # a0/a1/a2 hold input/output bases. FP32 scalar instructions use SrcType=1
    # (isa/instruction/MInstOperands.cpp FCVTMap). No host-computed output enters
    # the device image. Each scalar dot product is one actual ISA block.
    emit("OP_BSTART_FALL")
    for reg, page in [(11, 32), (12, 33), (13, 34)]:
        emit("OP_LUI", RegDst=reg, imm20=page + instance * 16)
    emit("OP_BSTOP")
    for i in range(m):
        for j in range(n):
            emit("OP_BSTART_FALL")
            emit("OP_ADDI", RegDst=16, SrcL=0, uimm12=0)
            for kk in range(k):
                emit("OP_LWI", RegDst=14, SrcL=11, simm12=i * k + kk)
                emit("OP_LWI", RegDst=15, SrcL=12, simm12=kk * n + j)
                emit("OP_FMUL", RegDst=17, SrcL=14, SrcR=15, SrcType=1)
                emit("OP_FADD", RegDst=16, SrcL=16, SrcR=17, SrcType=1)
            emit("OP_SWI", SrcL=16, SrcR=13, simm12=i * n + j)
            emit("OP_BSTOP")
    emit("OP_BSTART_FALL")
    emit("OP_LUI", RegDst=18, imm20=0x10009)
    emit("OP_LUI", RegDst=19, imm20=5)
    emit("OP_ADDI", RegDst=19, SrcL=19, uimm12=0x555)
    emit("OP_SWI", SrcL=19, SrcR=18, simm12=0)
    emit("OP_BSTOP")
    # Fetch padding is part of the load image, never an extra workload op.
    code_size = len(payload)
    payload.extend(bytes(256))
    output.mkdir(parents=True, exist_ok=True)
    (output / "kernel.elf").write_bytes(
        encoder._elf(bytes(payload), encoder.ElfLayout(entry_pc=entry_pc))
    )
    (output / "ir.py").write_text(ir.python_print(program))
    (output / "instructions.json").write_text(json.dumps(listing, indent=2))
    (output / "code_size.txt").write_text(str(code_size) + "\n")
    rng = random.Random(seed)
    a = [rng.randint(-9, 9) / 4 for _ in range(m * k)]
    b = [rng.randint(-9, 9) / 4 for _ in range(k * n)]
    # Independent arithmetic oracle, exactly representable dyadic inputs here.
    expected = [
        sum(a[i * k + t] * b[t * n + j] for t in range(k))
        for i in range(m)
        for j in range(n)
    ]
    for name, values in [("a", a), ("b", b), ("expected", expected)]:
        (output / (name + ".bin")).write_bytes(
            struct.pack("<" + "f" * len(values), *values)
        )
    bundle = {
        "schema_version": "wse-probe-1",
        "scope": "gemm_probe_only",
        "seed": seed,
        "shape": [m, n, k],
        "dtype": "FP32",
        "instance": instance,
        "lowering": "scalar_lwi_fmul_fadd_swi",
        "op_id": "gemm:0",
        "inputs": [
            {"file": "a.bin", "address": 0x20000 + instance * 0x10000},
            {"file": "b.bin", "address": 0x21000 + instance * 0x10000},
        ],
        "output": {"address": 0x22000 + instance * 0x10000, "bytes": m * n * 4},
        "elf": "kernel.elf",
        "ir": "ir.py",
        "encoder_sha256": sha(encoder_path),
        "opcode_catalog_sha256": sha(table_path),
        "files": {
            p.name: sha(p)
            for p in sorted(output.iterdir())
            if p.is_file() and p.name != "bundle.json"
        },
    }
    (output / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
    from gemm_probe import GemmProbe

    lower(GemmProbe, args.ssm.resolve(), args.output.resolve())
