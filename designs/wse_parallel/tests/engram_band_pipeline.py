"""Run resident Engram panels continuously, reusing code and scratch on one SSM core."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from fast_runtime import engram_panel
from fast_runtime.driver import write
from lower_graph import GraphLowering
from mx_quant_pipeline import reference as mx
from quant_linear_pipeline import encode_weights
from quant_moe_graph import packed_shard_source
from quant_pipeline import packed_oracle
from tile_codegen import Program


BANK_OFFSET = 8 << 20
BANK_STRIDE = 2 << 20
OUTPUT_BASE = 24 << 20
OUTPUT_STRIDE = 512


class BandLowering(GraphLowering):
    def allocate(self, name, shape, dtype="FP32", padded=False):
        tensor = super().allocate(name, shape, dtype, padded)
        if name == getattr(self, "band_result", None):
            self.code.output_range = (tensor.address, tensor.address + OUTPUT_STRIDE)
        return tensor


class BandProgram(Program):
    """Registers 21/22 carry the finite panel index and resident parameter offset.

    Only packed weight/scale addresses are relocated. All arithmetic, constants,
    activation data and scratch addresses come from the ordinary PyPTO lowering.
    Every iteration ends at a timed completion gate before reusing scratch.
    """

    def __init__(self, ssm, entry, ranges, panels):
        super().__init__(ssm, entry)
        self.in_body = False
        self.ranges, self.panels = ranges, panels
        self.output_range = (0, 0)
        self.op_id = "band_init"
        self.scalar()
        super().immediate(21, 1)
        super().immediate(22, BANK_OFFSET)
        self.end()
        self.loop_pc = self.entry + len(self.code)
        self.dynamic_gate(False)
        self.in_body = True

    def emit(self, symbol, **fields):
        if self.in_body and fields.get("RegDst") in (21, 22, 23):
            raise ValueError("panel lowering clobbers a reserved band ABI register")
        super().emit(symbol, **fields)

    def immediate(self, reg, value):
        if self.output_range[0] <= value < self.output_range[1]:
            if reg not in (11, 13, 17):
                raise ValueError("an output address appeared outside the pointer ABI")
            super().immediate(reg, OUTPUT_BASE + value - self.output_range[0])
            # Retain the complete padded native store in a separate panel slot.
            super().emit("OP_SUBI", RegDst=23, SrcL=21, uimm12=1)
            super().emit("OP_SLLI", RegDst=23, SrcL=23, shamt=9)
            super().emit("OP_ADD", RegDst=reg, SrcL=reg, SrcR=23, SrcRType=0)
            return
        super().immediate(reg, value)
        if any(begin <= value < end for begin, end in self.ranges):
            if reg not in (11, 13, 17):
                raise ValueError("a parameter address appeared outside the pointer ABI")
            self.emit("OP_ADD", RegDst=reg, SrcL=reg, SrcR=22, SrcRType=0)

    def dynamic_gate(self, complete):
        self.memory_barrier()
        self.emit("OP_BSTART_SYS")
        super().immediate(18, 0x1000A004 if complete else 0x1000A000)
        self.emit("OP_SWI", SrcL=21, SrcR=18, simm12=0)
        self.end()

    def finish(self):
        self.in_body = False
        self.dynamic_gate(True)
        self.op_id = "band_loop"
        branch_pc = self.entry + len(self.code)
        self.emit("OP_BSTART_SPLIT_COND", simm25=(self.loop_pc - branch_pc) // 2)
        self.emit("OP_ADDI", RegDst=21, SrcL=21, uimm12=1)
        super().immediate(23, BANK_STRIDE)
        self.emit("OP_ADD", RegDst=22, SrcL=22, SrcR=23, SrcRType=0)
        self.emit("OP_SETC_LTUI", SrcL=21, shamt=0, uimm12=self.panels + 1)
        self.end()
        super().finish()


def build(args):
    reference = args.output / "reference"
    core = reference / "core0"
    k, n = args.k, engram_panel.N
    rng = np.random.default_rng(args.seed)
    x = rng.integers(-31, 32, (1, k)).astype(np.float32) / 32
    activation, _, _ = mx(x, "FP8E4M3FN")
    builder, source, result = packed_shard_source(
        k, n, "FP8E4M3FN", 128, n, bf16_output=True
    )
    common = {"x": packed_oracle(x, "BF16")}
    common.update(
        {key: np.asarray(value, np.float32) for key, value in builder.constants.items()}
    )
    banks, expected = [], []
    for _ in range(args.panels):
        weights = rng.integers(-31, 32, (n, k)).astype(np.float32) / 32
        accumulated = np.zeros((1, n), np.float32)
        bank = {}
        for first in range(0, k, 128):
            decoded, packed, scales = encode_weights(
                weights[:, first : first + 128], "FP8E4M3FN"
            )
            prefix = f"packed_n0_k{first}"
            bank[prefix + "_packed"] = packed
            bank[prefix + "_scales"] = scales
            accumulated += (
                activation[:, first : first + 128].astype(np.float64)
                @ decoded.astype(np.float64).T
            ).astype(np.float32)
        banks.append(bank)
        expected.append(packed_oracle(accumulated, "BF16"))
    if len(set(expected)) != args.panels:
        raise ValueError(
            "continuous panel outputs must distinguish every parameter bank"
        )
    lower = BandLowering(
        pl.parse_program(source),
        args.ssm,
        {**common, **banks[0]},
        core,
        observations=[result],
        code_start=32 << 20,
        backing_bytes=64 << 20,
    )
    parameters = {name: lower.bindings[name] for name in banks[0]}
    ranges = [(t.address, t.address + t.logical_bytes) for t in parameters.values()]
    if max(end for _, end in ranges) - min(begin for begin, _ in ranges) > BANK_STRIDE:
        raise ValueError("resident parameter bank exceeds its finite stride")
    lower.code = BandProgram(args.ssm, 32 << 20, ranges, args.panels)
    lower.band_result = result
    lower.lower()
    graph = json.loads((core / "graph.json").read_text())
    (core / "output_address.txt").write_text(
        str(OUTPUT_BASE + (args.panels - 1) * OUTPUT_STRIDE) + "\n"
    )
    (core / "dump_ranges.tsv").write_text(
        "".join(
            f"{OUTPUT_BASE + i * OUTPUT_STRIDE} {2 * n} panel{i}\n"
            for i in range(args.panels)
        )
    )
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected[-1])
    loads = []
    for line in (core / "initial_memory.tsv").read_text().splitlines():
        address, filename = line.split()
        if int(address) not in {t.address for t in parameters.values()}:
            loads.append(line + "\n")
    regions = [
        (t["address"], (t["bytes"] + 255) // 256 * 256)
        for t in graph["tensors"]
        if t["tensor_id"] not in parameters
        and t["address"] is not None
        and t["bytes"] > 0
    ]
    for panel, bank in enumerate(banks):
        for name, raw in bank.items():
            t = parameters[name]
            filename = f"bank{panel}_{name}.bin"
            padded = t.storage_elements
            raw = raw + bytes(padded - len(raw))
            (core / filename).write_bytes(raw)
            address = t.address + BANK_OFFSET + panel * BANK_STRIDE
            loads.append(f"{address} {filename}\n")
            regions.append((address, len(raw)))
        (reference / f"panel{panel}.bin").write_bytes(expected[panel])
    (core / "initial_memory.tsv").write_text("".join(loads))
    code_bytes = int((core / "code_size.txt").read_text())
    if code_bytes + 256 > 3_200_000:
        raise ValueError("reusable band code exceeds the production code reservation")
    regions.append((32 << 20, (code_bytes + 256 + 65535) // 65536 * 65536))
    regions.append((OUTPUT_BASE, args.panels * OUTPUT_STRIDE))
    regions.sort()
    if any(
        a + size > b for (a, size), (b, _) in zip(regions, regions[1:], strict=False)
    ):
        raise ValueError("continuous band storage overlaps")
    scratch = (
        sum(size for address, size in regions if address < BANK_OFFSET)
        + args.panels * OUTPUT_STRIDE
    )
    parameter_bytes = sum(
        size for address, size in regions if BANK_OFFSET <= address < OUTPUT_BASE
    )
    parameter_padding = parameter_bytes - args.panels * sum(
        t.logical_bytes for t in parameters.values()
    )
    if scratch + parameter_padding + 2 * 5120 * 5 > engram_panel.LANE_ARENA_BYTES:
        raise ValueError("continuous band scratch exceeds its production arena")
    (reference / "regions.tsv").write_text(
        "".join(f"{a} {size} 0 sram\n" for a, size in regions)
    )
    (reference / "schedule.tsv").write_text(
        "".join(f"{i + 1} 0\n" for i in range(args.panels))
    )
    (reference / "decision_checks.tsv").write_text(
        "".join(
            f"{i + 1} {OUTPUT_BASE + i * OUTPUT_STRIDE} panel{i}.bin\n"
            for i in range(args.panels)
        )
    )
    (reference / "core_routes.tsv").write_text("0 0\n")
    (reference / "topology.txt").write_text("wse8-line-comb-v1\n")
    (reference / "backing_bytes.txt").write_text(f"{64 << 20}\n")
    (reference / "runtime.txt").write_text(
        "scope engram_band\nmax_cycles 40000000\ntick_limit 1600000001\n"
    )
    write(
        reference / "manifest.json",
        {
            "schema_version": "wse-engram-continuous-band-2",
            "panels": args.panels,
            "seed": args.seed,
            "k": args.k,
            "source_sha256": digest(core / "source.py"),
            "code_bytes": code_bytes,
            "scratch_bytes": scratch,
            "parameter_padding_charged_to_arena": parameter_padding,
            "resident_parameter_bytes_including_alignment": parameter_bytes,
            "output_base": OUTPUT_BASE,
            "output_stride": OUTPUT_STRIDE,
            "abi": "single core and ELF; r21 panel index; r22 resident weight/scale offset; scratch reused only after checked WRSP",
            "file_sha256": {
                str(p.relative_to(reference)): digest(p)
                for p in sorted(reference.rglob("*"))
                if p.is_file()
            },
        },
    )
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ssm", "binary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--panels", type=int, choices=(2, 5, 6), required=True)
    parser.add_argument("--k", type=int, choices=(128, 6144), default=6144)
    parser.add_argument("--seed", type=int, default=1059)
    parser.add_argument("--latency", type=int, default=660)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = build(args)
    if args.build_only:
        return
    command = [
        str(args.binary),
        str(reference),
        str(args.output / "execution"),
        str(args.latency),
        "1",
        "1",
        "event",
    ]
    with (args.output / "run.log").open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((args.output / "execution.summary.json").read_text())
    if not (
        summary["numeric_equal"]
        and summary["drained"]
        and not summary["stop_code"]
        and summary["retired_blocks"]
        and summary["retired_insts"]
        and summary["sent"] == summary["received"]
        and not summary["wire_bytes"]
    ):
        raise ValueError("continuous band failed numeric, retirement or drain checks")
    if (args.output / "execution.core0.output.bin").read_bytes() != (
        reference / "core0/expected.bin"
    ).read_bytes():
        raise ValueError("final band output differs from the independent oracle")
    for i in range(args.panels):
        if (args.output / f"execution.core0.panel{i}.bin").read_bytes() != (
            reference / f"panel{i}.bin"
        ).read_bytes():
            raise ValueError(
                "a completed panel was overwritten before the band retired"
            )
    write(
        args.output / "validation.json",
        {
            "passed": True,
            "panels": args.panels,
            "seed": args.seed,
            "latency": args.latency,
            "native_command": command,
            "bundle": str(reference.resolve()),
            "bundle_sha256": digest(reference / "manifest.json"),
            "probe_sha256": digest(args.binary),
            "core_config_sha256": digest(args.output / "execution.core_config.json"),
            "summary": summary,
        },
    )


if __name__ == "__main__":
    main()
