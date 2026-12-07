"""Measure native SSM Vector throughput with one or four active PE contexts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from artifact_io import digest
from tile_codegen import Program


INPUT = 0x90000
RESULT = 0xA0000
ROWS = COLS = 32
TILE_BYTES = ROWS * COLS * 4
BLOCKS = 24


class VectorProbe(Program):
    def binder(self, capacity, source0=None, source1=None, destination=0):
        size = capacity.bit_length() - 7 if capacity else 0
        func = 6 if source0 is None else (5 if source1 is None else 4)
        self.word(
            0x80E13 | (func << 12) | (size << 15) | (destination << 7)
            | ((source0 or 0) << 20) | ((source1 or 0) << 26),
            "B.IOT PE_MASK=1111",
        )

    def build(self, configured_pes, active_pes, chunks, path):
        self.scalar()
        if configured_pes == 1:
            self.immediate(9, 0)
        else:
            self.emit("OP_SSRGET", RegDst=9, SSR_ID=0x0802)
        self.immediate(10, active_pes)
        self.end()
        # All configured threads read their PE ID. Threads outside the active
        # set go directly to the thread's finisher.
        guard = len(self.code)
        self.emit("OP_BSTART_SPLIT_COND", simm25=0)
        self.emit("OP_SETC_GE", SrcL=9, SrcR=10)
        self.end()
        for _ in range(chunks):
            self.load(INPUT, ROWS, COLS, layout=0)
            self.load(INPUT + TILE_BYTES, ROWS, COLS, layout=0)
            for _ in range(BLOCKS):
                self.word(0x08019181, "TADD FP32")
                self.dims(COLS, ROWS, COLS)
                self.binder(TILE_BYTES, source0=1, source1=0)
                self.end()
        self.scalar()
        self.emit("OP_SLLI", RegDst=13, SrcL=9, shamt=12)
        self.emit("OP_ADDI", RegDst=17, SrcL=0, uimm12=COLS*4)
        self.immediate(14, RESULT)
        self.emit("OP_ADD", RegDst=13, SrcL=13, SrcR=14)
        self.end()
        self.word(0x08111181, "TSTORE FP32")
        self.dims(COLS, ROWS, COLS)
        self.emit("OP_BIOR", RegDst=0, RegSrc0=13, RegSrc1=17, RegSrc2=0)
        self.binder(0, source0=0)
        self.end()
        self.memory_barrier()
        finish = len(self.code)
        self.finish()
        self.code[guard:guard+4] = self.encoder._encode(
            self.forms["OP_BSTART_SPLIT_COND"], {"simm25":(finish-guard)//2}
        )
        inputs = [float(i % 29 + 1) for i in range(ROWS*COLS)]
        bias = [float(i % 13 + 3) for i in range(ROWS*COLS)]
        self.code.extend(bytes(INPUT-self.entry-len(self.code)))
        self.code.extend(struct.pack("<2048f", *inputs, *bias))
        self.save(path)
        elf = path/"kernel.elf"
        image = bytearray(elf.read_bytes())
        struct.pack_into("<H", image, 18, 0xE9)  # ELF e_machine: LinxV5.
        elf.write_bytes(image)
        for _ in range(BLOCKS):
            inputs, bias = bias, [a+b for a,b in zip(inputs,bias)]
        return struct.pack("<1024f", *bias)


def run_case(ssm, out, name, configured_pes, active_pes, chunks):
    path = out/name
    expected = VectorProbe(ssm).build(configured_pes, active_pes, chunks, path)
    binary = ssm/"bin/gfsim"
    trace = path/"swim.json"
    result = path/"result.bin"
    cmd = [str(binary), "-f", str(path/"kernel.elf"), "--pto-v02", "true",
           "-m", "30000", "--test-finisher", "true",
           "--swimlane", "1", "--swimfile", str(trace),
           "--dump-memory", f"{RESULT:#x}:{TILE_BYTES*active_pes}:{result}",
           "--conf", "fourpe", "-s", "core.soc_enable=false",
           "core.soc_random=false", "core.soc_default_latency=30"]
    if configured_pes == 1:
        cmd.extend(["core.threadCount=1", "core.vec_core_num=1", "core.cube_core_num=1",
                    "fourpe.pe_cluster_enable=false"])
    (path/"command.json").write_text(json.dumps(cmd, indent=2)+"\n")
    log = path/"run.log"
    with log.open("w") as stream:
        subprocess.run(cmd, cwd=ssm, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=60, check=True)
    output = log.read_text()
    assert re.search(r"test.finisher.*pass", output, re.IGNORECASE), log
    retired = int(re.search(r"Retired VCALL Block Num\.+:\s+(\d+)", output)[1])
    assert retired == active_pes*chunks*BLOCKS, log
    data = json.loads(trace.read_text())
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    pids = {e["pid"]: e["args"]["name"] for e in events
            if e.get("name") == "process_name"
            and e["args"]["name"].startswith("VECTOR_")}
    tracks = {(e["pid"],e["tid"]):e["args"]["name"] for e in events
              if e.get("name") == "thread_name" and e["pid"] in pids}
    spans = {i:[] for i in range(active_pes)}
    fma = {i:[] for i in range(active_pes)}
    for event in events:
        if event.get("ph") == "X" and event.get("pid") in pids and event["name"].endswith(" TADD"):
            pe = int(pids[event["pid"]].removeprefix("VECTOR_"))
            name = tracks[event["pid"],event["tid"]]
            window = (event["ts"], event["ts"]+event["dur"])
            if "_SLOT" in name:
                spans[pe].append(window)
            elif name.endswith("_FMA"):
                uops = int(event["args"]["block-hint"].rsplit(" uops=", 1)[1])
                fma[pe].append((*window, uops))
    assert all(len(seq) == chunks*BLOCKS for seq in spans.values()), log
    assert all(sum(op[2] for op in seq) == chunks*BLOCKS*TILE_BYTES//128
               for seq in fma.values()), log
    # Sweep the original FMA issue intervals, without double-counting tile slots.
    edges = Counter()
    for seq in fma.values():
        for start, end, _ in seq:
            edges[start] += 1
            edges[end] -= 1
    concurrency = Counter()
    previous, active = min(edges), 0
    for cycle, change in sorted(edges.items()):
        concurrency[active] += cycle-previous
        active += change
        previous = cycle
    assert concurrency[active_pes] > 0 and max(concurrency) == active_pes
    start = min(a for seq in spans.values() for a,b in seq)
    end = max(b for seq in spans.values() for a,b in seq)
    processed = active_pes*chunks*BLOCKS*TILE_BYTES
    reference = path/"functional.bin"
    # gfrun's single-worker control executes the same per-PE Tile commands
    # and input. gfsim's four-worker run is proved by its own retire/PE traces.
    functional_elf = path/"kernel.elf"
    if configured_pes != 1:
        VectorProbe(ssm).build(1, 1, chunks, path/"functional")
        functional_elf = path/"functional/kernel.elf"
    functional_cmd = [
        str(ssm/"bin/gfrun"), "-f", str(functional_elf), "--test-finisher", "1",
        "--dump-memory", f"{RESULT:#x}:{TILE_BYTES}:{reference}",
    ]
    (path/"functional_command.json").write_text(json.dumps(functional_cmd, indent=2)+"\n")
    with (path/"functional.log").open("w") as stream:
        subprocess.run(functional_cmd, cwd=ssm, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=60, check=True)
    assert reference.read_bytes() == expected, path/"functional.log"
    return {"configured_pes":configured_pes, "active_pes":active_pes,
            "blocks_per_pe":chunks*BLOCKS, "window_cycles":end-start,
            "retired_vector_blocks":retired,
            "result_bytes_processed":processed, "result_bytes_per_cycle":processed/(end-start),
            "fma_issue_cycles_by_concurrent_pes":dict(sorted(concurrency.items())),
            "fma_b_per_busy_cycle_per_pe":{
                pe:sum(uops*128 for a,b,uops in seq)/sum(b-a for a,b,uops in seq)
                for pe,seq in fma.items()
            },
            "pe_windows":{i:[min(a for a,b in seq), max(b for a,b in seq)] for i,seq in spans.items()},
            "gfsim_output_exact":result.read_bytes() == expected*active_pes,
            "gfsim_output_sha256":digest(result),
            "gfrun_single_worker_output_exact":True, "gfrun_output_sha256":digest(reference),
            "elf_sha256":digest(path/"kernel.elf")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ssm = args.ssm.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cases = (("one_pe",1,1,1), ("four_pe_one_active",4,1,1),
             ("one_pe_fixed_work",1,1,4), ("four_pe",4,4,1))
    result = {"ssm_revision":subprocess.check_output(
                  ["git", "-C", str(ssm), "rev-parse", "HEAD"], text=True).strip(),
              "ssm_worktree_status":subprocess.check_output(
                  ["git", "-C", str(ssm), "status", "--porcelain"], text=True).splitlines(),
              "sha256":{name:digest(ssm/name) for name in (
                  "bin/gfsim", "bin/gfrun", "configs/core.toml", "configs/vec.toml",
                  "configs/fourpe.conf", "configs/bctrl.toml")},
              "tile_shape":[ROWS,COLS], "dtype":"FP32", "operator":"TADD",
              "data_definition":"deterministic per-lane positive integer input and reference",
              "byte_metric":"arithmetic result payload, excludes source operand traffic",
              "timing_boundary":"first Vector tile allocation through last Vector tile completion",
              "cases":{}}
    for name, configured, active, chunks in cases:
        result["cases"][name] = run_case(ssm, out, name, configured, active, chunks)
    report = json.dumps(result, indent=2)
    (out/"summary.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
