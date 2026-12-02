"""Measure SSM's native CUBE/VEC block timings on isolated PyPTO tile fixtures."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from pypto import ir, language as pl

PROJECT = Path(__file__).resolve().parents[1]
for path in (PROJECT, PROJECT / "kernels", PROJECT / "tools"):
    sys.path.insert(0, str(path))

from fast_runtime.costs import DEFAULT, predict  # noqa: E402
from native_trace import stream_events  # noqa: E402
from tile_codegen import Program  # noqa: E402

ADDRESSES = (0x20000, 0x28000, 0x30000)
DTYPES = {"FP32": (1, 4), "BF16": (5, 2), "FP8E4M3FN": (7, 1), "FP4": (11, 0.5)}
MATRIX_SHAPES = (
    (1, 16, 16),
    (1, 32, 64),
    (1, 64, 32),
    (4, 16, 32),
    (16, 16, 16),
    (16, 32, 32),
    (16, 16, 64),
    (1, 17, 19),
    (32, 16, 32),
)
VECTOR_SHAPES = (
    ("add", 1, 31),
    ("add", 1, 128),
    ("add", 1, 1024),
    ("mul", 4, 64),
    ("row_sum", 4, 32),
    ("row_sum", 4, 128),
    ("row_max", 4, 128),
    ("exp", 1, 64),
    ("exp", 1, 256),
)

HOLDOUT_CASES = (
    ("matmul", (1, 64, 128), "FP32"),
    ("matmul", (8, 32, 64), "FP32"),
    ("matmul", (16, 64, 16), "BF16"),
    ("matmul", (8, 32, 64), "BF16"),
    ("matmul", (1, 128, 32), "FP8E4M3FN"),
    ("matmul", (16, 64, 32), "FP8E4M3FN"),
    ("add", (1, 193), "FP32"),
    ("mul", (4, 128), "FP32"),
    ("row_sum", (4, 64), "FP32"),
    ("row_sum", (4, 256), "FP32"),
    ("row_max", (4, 64), "FP32"),
    ("row_sum", (8, 128), "FP32"),
    ("exp", (1, 128), "FP32"),
    ("exp", (1, 512), "FP32"),
)


# Disjoint from the original fit and the M32 geometry sweep.
INDEPENDENT_CASES = (
    ("matmul", (32, 32, 128), "FP32"),
    ("matmul", (17, 64, 64), "FP32"),
    ("matmul", (20, 17, 19), "FP32"),
    ("matmul", (32, 8, 16), "FP32"),
    ("matmul", (30, 64, 32), "BF16"),
    ("matmul", (32, 64, 4), "BF16"),
    ("matmul", (32, 16, 8), "FP8E4M3FN"),
    ("matmul", (32, 256, 32), "FP8E4M3FN"),
    ("matmul", (1, 32, 8), "FP32"),
    ("matmul", (7, 256, 32), "FP32"),
    ("matmul", (12, 33, 33), "BF16"),
    ("matmul", (6, 128, 64), "FP8E4M3FN"),
    ("add", (3, 333), "FP32"),
    ("mul", (16, 31), "FP32"),
    ("row_max", (16, 32), "FP32"),
    ("row_sum", (4, 16), "FP32"),
    ("row_max", (8, 256), "FP32"),
    ("exp", (2, 129), "FP32"),
)


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(data, dtype):
    if dtype == "FP32":
        return data.astype("<f4").tobytes()
    if dtype == "BF16":
        return (data.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
    # The fixture domain is {-2,-1,-0.5,0.5,1,2}. Its FP8 and packed
    # FP4 encodings are exact. The output oracle uses the logical data.
    mag = (
        {0.5: 0x30, 1.0: 0x38, 2.0: 0x40}
        if dtype == "FP8E4M3FN"
        else {0.5: 1, 1.0: 2, 2.0: 4}
    )
    sign = 0x80 if dtype == "FP8E4M3FN" else 0x8
    u = np.fromiter(
        (mag[abs(v)] | (sign if v < 0 else 0) for v in data.flat), dtype=np.uint8
    ).reshape(data.shape)
    if dtype == "FP4":
        if data.shape[-1] % 2:
            raise ValueError("packed FP4 row requires an even element count")
        u = u[:, ::2] | (u[:, 1::2] << 4)
    return u.tobytes()


def fixture(args, root, op, shape, dtype, *, core=0, operands=None, gated=False):
    target = root / "bundle" / f"core{core}"
    target.mkdir(parents=True, exist_ok=True)
    offset = core << 20
    a, b, out = (address + offset for address in ADDRESSES)
    code = Program(args.ssm, entry=0x80000 + offset)
    if gated:
        code.gate(core + 1)
    code.op_id = "kernel:0"
    initial = []
    rng = np.random.default_rng(1017)
    domain = np.array([-2, -1, -0.5, 0.5, 1, 2], dtype=np.float32)
    if op == "matmul":
        m, k, n = shape
        left, right = (
            operands
            if operands is not None
            else (rng.choice(domain, (m, k)), rng.choice(domain, (k, n)))
        )
        oracle = (left.astype("f8") @ right.astype("f8")).astype("<f4")
        types = [(m, k, dtype), (k, n, dtype)]
        output_dims = (m, n)
        expression = "pl.matmul(a, b, out_dtype=pl.FP32)"
    else:
        rows, cols = shape
        left = rng.integers(-12, 13, (rows, cols)).astype("<f4") / 16
        right = rng.choice(domain, (rows, cols)) if op in ("add", "mul") else None
        types = [(rows, cols, "FP32")]
        if right is not None:
            types.append((rows, cols, "FP32"))
        expression = f"pl.{op}(a{', b' if right is not None else ''})"
        oracle = {
            "row_sum": lambda: left.sum(1, keepdims=True),
            "row_max": lambda: left.max(1, keepdims=True),
            "add": lambda: left + right,
            "mul": lambda: left * right,
            "exp": lambda: np.exp(left.astype("f8")).astype("<f4"),
        }[op]()
        output_dims = oracle.shape
    signature = ", ".join(
        f"{name}: pl.Tensor[[{r}, {c}], pl.{dt}]"
        for name, (r, c, dt) in zip(("a", "b"), types, strict=False)
    )
    source = f"""import pypto.language as pl
@pl.program
class Kernel:
    @pl.function(type=pl.FunctionType.InCore)
    def compute(self, {signature}) -> pl.Tensor[[{output_dims[0]}, {output_dims[1]}], pl.FP32]:
        z = {expression}
        return z
"""
    program = pl.parse_program(source)
    fn = program.get_function("compute")
    assign, ret = fn.body.stmts
    if assign.value.op.name != f"tensor.{op}" or not ret.value[0].same_as(assign.var):
        raise ValueError("unexpected PyPTO operator")
    dims = [tuple(int(d.value) for d in t.type.shape) for t in fn.params]
    if dims != [t[:2] for t in types]:
        raise ValueError("unexpected IR shape")

    if op == "matmul":
        (m, k), (_, n) = dims
        encoded, width = DTYPES[dtype]
        source_layout = 22 if m <= 16 else 21
        if dtype != "FP4" and ((k & (k - 1)) or (n & (n - 1))):
            # Direct odd-size CELL descriptors are not admitted by this SSM
            # build. Lower the logical tensor to a zero-padded legal tile.
            kp, npad = 1 << (k - 1).bit_length(), 1 << (n - 1).bit_length()
            left = np.pad(left, ((0, 0), (0, kp - k)))
            right = np.pad(right, ((0, kp - k), (0, npad - n)))
            oracle = np.pad(oracle, ((0, 0), (0, npad - n)))
            k, n = kp, npad
        if dtype == "FP4":
            # The pinned v058 regression baseline uses packed FP4 with
            # row-major operand descriptors and a four-source MX block.
            sa, sb = 0x38000, 0x39000
            left_scale = np.full((m, (k + 31) // 32), 127, dtype=np.uint8)
            right_scale = np.full(((k + 31) // 32, n), 127, dtype=np.uint8)
            for addr, scale, name in (
                (sa, left_scale, "scale_a"),
                (sb, right_scale, "scale_b"),
            ):
                (target / (name + ".bin")).write_bytes(scale.tobytes())
                initial.append(f"{addr} {name}.bin\n")
            code.load(a, m, k, encoded, width, layout=0, stride_bytes=k // 2)
            code.load(sa, *left_scale.shape, 13, 1, layout=0)
            code.load(b, k, n, encoded, width, layout=0, stride_bytes=n // 2)
            code.load(sb, *right_scale.shape, 13, 1, layout=0)
            code.word((encoded << 27) | 0x0431181, "TMATMULMX")
            code.word((encoded << 20) | 0x1023, "B.DATR FP4")
            code.dims(m, n, k)
            code.word(0x0830C213, "B.IOT first source pair")
            code.binder(
                max(256, code.capacity(m, n, 4, 0)), source0=1, source1=0, destination=1
            )
            code.end()
            code.store(out, m, n, layout=0)
        else:
            code.load(
                a,
                m,
                k,
                encoded,
                width,
                layout=source_layout,
                stride_bytes=int(k * width),
            )
            code.load(b, k, n, encoded, width, layout=23, stride_bytes=int(n * width))
            code.word((encoded << 27) | 0x31181, "TMATMUL")
            code.word((encoded << 20) | 0x1023, "B.DATR input dtype")
            code.dims(m, n, k)
            code.binder(
                code.capacity(m, n, 4, source_layout),
                source0=1,
                source1=0,
                destination=1,
            )
            code.end()
            code.store(out, m, n, layout=25 if source_layout == 22 else 24)
        save(target / "executed_shape.json", [m, k, n])
    elif right is not None:
        code.binary(op, a, b, out, *dims[0])
    elif op.startswith("row_"):
        code.reduce_rows(op[4:], a, out, *dims[0])
    else:
        code.unary(op, a, out, *dims[0])
    if gated:
        code.gate(core + 1, complete=True)
    code.finish()
    code.save(target)
    (target / "source.py").write_text(source)
    (target / "ir.py").write_text(ir.python_print(program))
    (target / "expected.bin").write_bytes(oracle.astype("<f4").tobytes())
    (target / "output_address.txt").write_text(f"{out}\n")
    for name, address, tensor in zip(("a", "b"), (a, b), (left, right), strict=True):
        if tensor is not None:
            path = target / (name + ".bin")
            path.write_bytes(pack(tensor, dtype))
            initial.append(f"{address} {path.name}\n")
    (target / "initial_memory.tsv").write_text("".join(initial))
    (target.parent / "runtime.txt").write_text(
        "scope core_tile_validation\nmax_cycles 100000\ntick_limit 4000001\n"
        f"ulp_tolerance {2 if op == 'exp' else 0}\n"
    )
    return target.parent


def interval(e):
    return {
        "name": e["name"],
        "begin": e["ts"],
        "end": e["ts"] + e["dur"],
        "cycles": e["dur"],
    }


def native_intervals(path, op):
    threads, processes = {}, {}
    blocks, issue, transfers = [], [], []
    for e in stream_events(path):
        phase = e.get("ph")
        pid, tid = e.get("pid"), e.get("tid")
        name = e["name"]
        if phase == "M":
            if name == "process_name":
                processes[pid] = e["args"]["name"]
            elif name == "thread_name":
                threads[pid, tid] = e["args"]["name"]
            continue
        if phase != "X":
            continue
        process = processes.get(pid, "")
        hint = e.get("args", {}).get("block-hint", "")
        track = threads.get((pid, tid), "")
        if process.startswith("TLSU_") and ("TLOAD" in name or "TSTORE" in name):
            transfers.append(interval(e))
        if op == "matmul" and process.startswith("CUBE_") and "TMATMUL" in name:
            if "MAD issue_uops=" in hint:
                match = re.search(r"MACs/uop=(\d+).*MAD issue_uops=(\d+)", hint)
                macs, uops = map(int, match.groups())
                issue.append({**interval(e), "uops": uops, "macs_per_uop": macs})
            elif "BUF" in track:
                blocks.append(interval(e))
        if op != "matmul" and (
            process.startswith(("VEC_", "VECTOR_")) or "VECTOR_" in track
        ):
            if "uops=" in hint:
                issue.append(
                    {
                        **interval(e),
                        "track": track,
                        "uops": int(re.search(r"uops=(\d+)", hint).group(1)),
                    }
                )
            elif re.search(r"\bT(?:ADD|MULS?|ROWSUM|ROWMAX|EXP)\b", name):
                blocks.append(interval(e))
    if not blocks or not issue or not transfers:
        raise ValueError(
            f"missing native phase (blocks={blocks}, issue={issue}, transfers={transfers})"
        )
    begin, end = min(e["begin"] for e in blocks), max(e["end"] for e in blocks)
    first, last = min(e["begin"] for e in issue), max(e["end"] for e in issue)
    if op == "matmul" and (len(blocks) != 1 or not begin <= first <= last <= end):
        raise ValueError("unexpected CUBE phase boundary")
    return {
        "native_block_cycles": end - begin,
        "operator_begin": begin,
        "operator_end": end,
        "issue_window_cycles": last - first,
        "issued_uops": sum(e["uops"] for e in issue),
        "blocks": blocks,
        "issue": issue,
        "transfers": transfers,
    }


def run(args, base, bundle, op, shape, dtype, latency):
    root = base / f"sram{latency}"
    root.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        GFSIM_CORE_TRACE_PREFIX=str(root / "ssm"),
        GFSIM_CORE_TRACE_IDS="0",
        GFSIM_CORE_TRACE_WINDOW="0:100000",
    )
    command = [
        str(args.binary),
        str(bundle),
        str(root / "execution"),
        str(latency),
        "0",
        "1",
        "cycle",
    ]
    with (root / "run.log").open("w") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    record = {
        "op": op,
        "shape": shape,
        "dtype": dtype,
        "latency_ticks": latency,
        "command": command,
        "exit_code": result.returncode,
        "output": str(root),
    }
    if result.returncode:
        record["failure"] = (root / "run.log").read_text().splitlines()[:3]
        if (root / "execution.summary.json").exists():
            record["ssm"] = json.loads((root / "execution.summary.json").read_text())
        return record
    summary = json.loads((root / "execution.summary.json").read_text())
    if not (
        summary["numeric_equal"]
        and summary["drained"]
        and summary["retired_insts"]
        and summary["retired_blocks"]
        and summary["sent"] == summary["received"]
    ):
        raise ValueError("incomplete SSM run")
    trace = root / "ssm.core0.swimlane.json"
    record.update(
        binary_sha256=digest(args.binary),
        elf_sha256=digest(bundle / "core0/kernel.elf"),
        trace_sha256=digest(trace),
        ssm=summary,
    )
    try:
        record.update(native_intervals(trace, op))
    except ValueError as exc:
        record["trace_error"] = str(exc)
        return record
    executed = bundle / "core0/executed_shape.json"
    if executed.exists():
        record["executed_shape"] = json.loads(executed.read_text())
    # Check the operator window against data transfer activity, including
    # instructions that were already in flight when the arithmetic started.
    window = (record["operator_begin"] * 40, record["operator_end"] * 40)
    transactions = {}
    overlap = {"operand_or_result": 0, "instruction_or_other": 0}
    with (root / "execution.events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "request":
                transactions[event["txn_id"]] = event
            elif event["kind"] == "response":
                request = transactions.pop(event["txn_id"])
                if request["tick"] < window[1] and window[0] < event["tick"]:
                    category = (
                        "operand_or_result"
                        if ADDRESSES[0] <= request["address"] < 0x40000
                        else "instruction_or_other"
                    )
                    overlap[category] += 1
    if transactions:
        raise ValueError("unmatched SSM transaction")
    record["external_transactions_overlapping_operator"] = overlap
    kind = (
        "gemm" if op == "matmul" else "reduction" if op.startswith("row_") else "vector"
    )
    fast_dtype = "FP8" if dtype == "FP8E4M3FN" else dtype
    cost = predict(
        kind, shape, fast_dtype, 1, 1, 1, None, 1, tuple(sorted(DEFAULT.items()))
    )
    record["fast"] = {
        "block_cycles": cost.duration / 40,
        "issue_occupancy_cycles": cost.issue / 40,
        "logical_work": cost.logical,
        "padded_work": cost.padded,
        "signed_error": (cost.duration / 40) / record["native_block_cycles"] - 1,
    }
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", required=True, type=Path)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--match", default="")
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--holdout", action="store_true")
    suite.add_argument("--independent", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    results = []
    matrices = list(itertools.product(("FP32", "BF16"), MATRIX_SHAPES))
    matrices += [("FP8E4M3FN", s) for s in ((1, 32, 32), (16, 32, 32), (1, 64, 64))]
    matrices += [("FP4", s) for s in ((4, 4, 8), (1, 64, 32), (16, 64, 32))]
    cases = [("matmul", s, d) for d, s in matrices] + [
        (op, (r, c), "FP32") for op, r, c in VECTOR_SHAPES
    ]
    if args.holdout:
        cases = HOLDOUT_CASES
    elif args.independent:
        cases = INDEPENDENT_CASES
    for op, shape, dtype in cases:
        base = args.output / (op + "-" + dtype + "-" + "x".join(map(str, shape)))
        if args.match and not re.search(args.match, base.name):
            continue
        bundle = fixture(args, base, op, shape, dtype)
        for latency in (
            (660, 1320)
            if (op, shape, dtype)
            in {
                ("matmul", (16, 16, 16), "FP32"),
                ("matmul", (16, 32, 32), "BF16"),
                ("add", (1, 128), "FP32"),
                ("row_sum", (4, 128), "FP32"),
            }
            else (660,)
        ):
            row = run(args, base, bundle, op, shape, dtype, latency)
            results.append(row)
            save(args.output / "raw_comparison.json", results)
            print(
                base.name,
                latency,
                row["exit_code"],
                row.get("native_block_cycles", row.get("trace_error")),
                flush=True,
            )

    if not results:
        raise ValueError("no matching validation cases")
    if any("fast" not in row and row["dtype"] != "FP4" for row in results):
        raise SystemExit(
            "supported native tile validation failed; see raw_comparison.json"
        )


if __name__ == "__main__":
    main()
