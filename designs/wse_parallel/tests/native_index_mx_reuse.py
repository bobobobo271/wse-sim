"""Compare native BF16 and lossless FP4-value MX index dots with one retained key tile."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from tile_codegen import Program


M, N, K = 32, 64, 128
Q, B, QS, BS, OUT = 0x100000, 0x200000, 0x300000, 0x400000, 0x22000
QP, BP = 0x500000, 0x600000
MAGNITUDES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
E4M3 = np.array([0, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C], dtype=np.uint8)


def operands(seed, queries):
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 16, (queries * M, K), dtype=np.uint8)
    b = rng.integers(0, 16, (K, N), dtype=np.uint8)
    qs = rng.integers(124, 131, (queries * M, K // 32), dtype=np.uint8)
    bs = rng.integers(124, 131, (N, K // 32), dtype=np.uint8)
    q_value = MAGNITUDES[q & 7] * np.where(q & 8, -1, 1)
    b_value = MAGNITUDES[b & 7] * np.where(b & 8, -1, 1)
    q_value *= np.exp2(qs.astype(np.int16) - 127).repeat(32, axis=1)
    b_value *= np.exp2(bs.astype(np.int16) - 127).repeat(32, axis=1).T
    reference = (q_value @ b_value).astype("<f4").tobytes()

    def bf16(x):
        return (x.astype("<f4").view("<u4") >> 16).astype("<u2")

    def fp8(x):
        return E4M3[x & 7] | ((x & 8) << 4)

    def fp4(x):
        return x[:, ::2] | (x[:, 1::2] << 4)

    return {
        "bf16": {Q: bf16(q_value), B: bf16(b_value)},
        "mx": {Q: fp8(q), B: fp8(b), QS: qs, BS: bs},
        "mx_packed": {QP: fp4(q), BP: fp4(b), QS: qs, BS: bs},
    }, reference


def assemble(program, queries, mode, retain, retain_window=8, query_batch=1):
    mx = mode != "bf16"
    dtype, width = (7, 1) if mx else (5, 2)
    if mode == "mx_packed":
        # Expand the shared key once and each distinct query once from packed FP4.
        for row in range(0, K, 32):
            program.convert_matrix(BP + row * N // 2, B + row * N, 32, N, 11, 7, .5, 1)
        for query in range(queries):
            program.convert_matrix(QP + query * M * K // 2, Q + query * M * K,
                                   M, K, 11, 7, .5, 1)
        program.memory_barrier()

    def load_key():
        # Use the M hand for retained keys and leave the T hand for queries.
        hand = 2 if retain else 0
        program.load(B, K, N, dtype, width, layout=23, destination=hand)
        if mx:
            program.load(BS, N, K // 32, 13, 1, layout=21, destination=hand)

    tile_rows = query_batch*M
    for query in range(0,queries,query_batch):
        if retain and query % retain_window == 0:
            if query:
                program.memory_barrier()
            load_key()
        program.load(Q + query * M * K * width, tile_rows, K, dtype, width, layout=21)
        if mx:
            program.load(QS + query * M * (K // 32), tile_rows, K // 32, 13, 1, layout=21)
        if not retain:
            load_key()
        program.word((dtype << 27) | (0x0431181 if mx else 0x031181),
                     "TMATMULMX" if mx else "TMATMUL")
        if mx:
            program.word((dtype << 20) | 0x1023, "B.DATR MX operand dtype")
        program.dims(tile_rows, N, K)
        size = program.capacity(tile_rows, N, 4, 21)
        if mx and retain:
            program.word(0x00104213, "B.IOT current Q and Q scale")
            program.binder(size, source0=33, source1=32, destination=1)
        elif mx:
            program.word(0x08304213, "B.IOT current Q and Q scale")
            program.binder(size, source0=1, source1=0, destination=1)
        elif retain:
            program.binder(size, source0=0, source1=32, destination=1)
        else:
            program.binder(size, source0=1, source1=0, destination=1)
        program.end()
        program.store(OUT + query * M * N * 4, tile_rows, N, layout=24)
    program.finish()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(args, mode, retain, payloads, golden):
    root = args.output / f"{mode}_{'retain' if retain else 'reload'}"
    core = root / "bundle" / "core0"
    core.mkdir(parents=True)
    lines = []
    for addr, data in payloads.items():
        name = f"operand_{addr:x}.bin"
        (core / name).write_bytes(data.tobytes())
        lines.append(f"{addr} {name}\n")
    (core / "initial_memory.tsv").write_text("".join(lines))
    (core / "output_address.txt").write_text(f"{OUT}\n")
    (core / "expected.bin").write_bytes(golden)
    (core.parent / "runtime.txt").write_text(
        "scope index_mx_key_reuse\nmax_cycles 200000\ntick_limit 8000001\n"
    )
    program = Program(args.ssm)
    assemble(program, args.queries, mode, retain, args.retain_window, args.query_batch)
    program.save(core)
    env = dict(os.environ, GFSIM_CORE_TRACE_PREFIX=str(root / "pipe"), GFSIM_CORE_TRACE_IDS="0",
               GFSIM_CORE_TRACE_WINDOW="0:200000")
    command = [str(args.binary), str(core.parent), str(root / "execution"), "0", "1", "1", "cycle"]
    with (root / "run.log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=120, env=env)
    datapath = root / "execution.core0.output.bin"
    record = dict(mode=mode, retain_key_tile=retain, queries=args.queries, query_batch=args.query_batch,
                  shape=[M*args.query_batch, N, K],
                  retain_window=min(args.queries, args.retain_window) if retain else args.query_batch,
                  seed=args.seed, elf_sha256=sha((core / "kernel.elf").read_bytes()),
                  oracle_sha256=sha(golden), returncode=status.returncode,
                  exact=datapath.exists() and datapath.read_bytes() == golden,
                  command=command)
    summary = root / "execution.summary.json"
    if summary.is_file():
        try:
            record["execution"] = json.loads(summary.read_bytes())
        except json.JSONDecodeError as err:
            # Older probes can print a non-finite error as bare 'inf'.
            record["summary_error"] = str(err)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ssm", "binary", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1017)
    parser.add_argument("--queries", type=int, choices=(1, 2, 4, 8, 16, 32), default=8)
    parser.add_argument("--retain-window", type=int, choices=(1, 2, 4, 8, 16, 32), default=8)
    parser.add_argument("--query-batch", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--modes", nargs="+", choices=("bf16", "mx", "mx_packed"),
                        default=("bf16", "mx", "mx_packed"))
    args = parser.parse_args()
    if args.queries % args.query_batch or args.retain_window % args.query_batch:
        parser.error("query batch must divide the number of queries and the key retention window")
    for name in ("ssm", "binary", "output"):
        setattr(args, name, getattr(args, name).resolve())
    payloads, golden = operands(args.seed, args.queries)
    args.output.mkdir(parents=True, exist_ok=False)
    records = [run(args, mode, retain, payloads[mode], golden)
               for mode in args.modes for retain in (False, True)]
    data = dict(probe_sha256=sha(args.binary.read_bytes()), cases=records)
    (args.output / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    for record in records:
        execution = record.get("execution", {})
        print(record["mode"], record["retain_key_tile"], record["exact"], execution.get("cycles"))
    return not all(
        not r["returncode"] and r["exact"] and r.get("execution", {}).get("drained")
        and not r["execution"]["stop_code"] and r["execution"]["retired_blocks"]
        and r["execution"]["sent"] == r["execution"]["received"]
        for r in records
    )


if __name__ == "__main__":
    raise SystemExit(main())
