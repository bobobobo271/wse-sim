"""Measure local Tile convert → multiply → cast with four SSM Vector PEs."""
import argparse
import json
import re
import struct
import subprocess
from pathlib import Path

from ssm_vec_pe_probe import VectorProbe, INPUT, RESULT
from artifact_io import digest


# A 32x32 block keeps both FP4 and FP8 conversion cells complete.
ELEMENTS = 1024
FORMATS = {"fp4": (11, .5), "fp8": (7, 1)}


def image(ssm, out, fmt, pes, tiles, resident_reuse):
    p = VectorProbe(ssm)
    p.scalar()
    if pes == 4:
        p.emit("OP_SSRGET", RegDst=9, SSR_ID=0x0802)
    else:
        p.immediate(9, 0)
    p.end()
    src, size = FORMATS[fmt]

    def cvt(a, b, width, offset=0):
        p.word((a << 27) | 0x01B19181, "TCVT")
        p.word((b << 20) | 0x1023, "B.DATR destination dtype / RNE")
        p.emit("OP_B_DIM_LB0", RegSrc=0, uimm17=32)
        p.emit("OP_B_DIM_LB1", RegSrc=0, uimm17=32)
        p.binder(ELEMENTS*width, source0=offset)
        p.end()

    # Independent tiles, with the elementwise scales already expanded to
    # FP32. This isolates the conversion and multiply from packed scale setup.
    for first in range(0,tiles,resident_reuse):
        p.load(INPUT, 32, 32, src, size, layout=21, stride_bytes=int(32*size))
        p.load(INPUT+4096, 32, 32, layout=21)
        if resident_reuse==1:
            p.memory_barrier()
        for i in range(min(resident_reuse,tiles-first)):
            cvt(src, 1, 4, 1+3*i)
            p.word(0x08219181, "TMUL FP32")
            p.word(0x01F01023 | (29 << 7), "B.DATR CUBE_M32")
            p.dims(32, 32, 32)
            p.binder(ELEMENTS*4, source0=0, source1=1+3*i)
            p.end()
            cvt(1, 5, 2)
        p.memory_barrier()

    p.scalar()
    p.emit("OP_SLLI", RegDst=13, SrcL=9, shamt=12)
    p.emit("OP_ADDI", RegDst=17, SrcL=0, uimm12=64)
    p.immediate(14, RESULT)
    p.emit("OP_ADD", RegDst=13, SrcL=13, SrcR=14)
    p.end()
    p.word(0x28111181, "TSTORE BF16")
    p.word(0x01F01023 | (24 << 7), "B.DATR CELL to row major")
    p.emit("OP_B_DIM_LB0", RegSrc=0, uimm17=32)
    p.emit("OP_B_DIM_LB1", RegSrc=0, uimm17=32)
    p.emit("OP_BIOR", RegDst=0, RegSrc0=13, RegSrc1=17, RegSrc2=0)
    p.binder(0, source0=0)
    p.end()
    p.memory_barrier()
    p.finish()

    # FP4 0x2/0x4 and E4M3 0x38/0x40 both alternate 1 and 2.
    packed = bytes([0x42])*512 if fmt=="fp4" else bytes([0x38,0x40])*512
    scales = [float(2 if index//32%2 else 1) for index in range(ELEMENTS)]
    p.code.extend(bytes(INPUT-p.entry-len(p.code)))
    p.code.extend(packed.ljust(4096,b"\0"))
    p.code.extend(struct.pack("<1024f",*scales))
    p.save(out)
    elf = out/"kernel.elf"
    data = bytearray(elf.read_bytes())
    struct.pack_into("<H",data,18,0xE9)
    elf.write_bytes(data)
    return b"".join(struct.pack("<f",scale*(1+index%2))[2:]
                    for index,scale in enumerate(scales))


def run(ssm, out, fmt, pes, tiles, resident_reuse):
    expect = image(ssm,out,fmt,pes,tiles,resident_reuse)
    path = out/"swim.json"
    cmd = [str(ssm/"bin/gfsim"),"-f",str(out/"kernel.elf"),"--conf","fourpe",
           "--test-finisher","true","--swimlane","1","--swimfile",str(path),"-m","30000",
           "-s","core.soc_enable=false","core.soc_random=false","core.soc_default_latency=30"]
    if pes==1:
        cmd.extend(["core.threadCount=1","core.cube_core_num=1",
                    "core.vec_core_num=1","fourpe.pe_cluster_enable=false"])
    (out/"command.json").write_text(json.dumps(cmd,indent=2)+"\n")
    log = out/"run.log"
    with log.open("w") as stream:
        subprocess.run(cmd,cwd=ssm,stdout=stream,stderr=subprocess.STDOUT,timeout=60,check=True)
    output = log.read_text()
    assert re.search(r"test.finisher.*pass",output,re.I), log
    assert int(re.search(r"Retired VCALL Block Num\.+:\s+(\d+)",output)[1]) == tiles*pes*3
    events = json.loads(path.read_text())["traceEvents"]
    names = {(e["pid"],e["tid"]):e["args"]["name"] for e in events if e.get("name")=="thread_name"}
    per_pe = [[] for _ in range(pes)]
    for e in events:
        track = names.get((e.get("pid"),e.get("tid")),"")
        if not (e["ph"]=="X" and track.startswith("VECTOR_") and "_SLOT" in track):
            continue
        op = e["name"].split()[-1]
        if op in ("TCVT","TMUL"):
            block = int(e["name"].split()[0][1:])
            per_pe[int(track.split("_")[1])].append((block,(e["ts"],e["ts"]+e["dur"],op)))
    per_chain = []
    stage_cycles = []
    for spans in per_pe:
        # Allocation overlap can reorder spans in time. Block IDs follow the
        # dependency chain for this unrolled program on each PE.
        spans.sort()
        spans[:]=[span for _,span in spans]
        assert [op for _,_,op in spans] == ["TCVT","TMUL","TCVT"]*tiles, log
        per_chain.append([spans[i+2][1]-spans[i][0] for i in range(0,len(spans),3)])
        stage_cycles.extend([[end-start for start,end,_ in spans[i:i+3]]
                             for i in range(0,len(spans),3)])
    if pes==1:
        ref = out/"functional.bin"
        ref_cmd = [str(ssm/"bin/gfrun"),"-f",str(out/"kernel.elf"),"--test-finisher","1",
                   "--dump-memory",f"{RESULT:#x}:{len(expect)}:{ref}"]
        with (out/"functional.log").open("w") as stream:
            subprocess.run(ref_cmd,cwd=ssm,stdout=stream,stderr=subprocess.STDOUT,timeout=60,check=True)
        assert ref.read_bytes()==expect, out/"functional.log"
    return {"tiles_per_pe":tiles,"retired_vector_blocks":tiles*pes*3,
            "chain_cycles_by_pe":per_chain,
            "stage_cycles":stage_cycles,
            "wave_cycles":max(s[-1][1] for s in per_pe)-min(s[0][0] for s in per_pe),
            "elf_sha256":digest(out/"kernel.elf"),"trace_sha256":digest(path),
            "functional_single_pe_exact":pes==1}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resident-reuse",type=int,choices=(1,4),default=1)
    args = parser.parse_args()
    ssm,out = args.ssm.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    result = {"ssm_revision":subprocess.check_output(["git","-C",str(ssm),"rev-parse","HEAD"],text=True).strip(),
              "gfsim_sha256":digest(ssm/"bin/gfsim"),"elements_per_tile":ELEMENTS,
              "fp32_scales_preexpanded":True,"resident_reuse":args.resident_reuse,"cases":{}}
    for fmt in FORMATS:
        for pes in (1,4):
            name = f"{fmt}_{pes}pe"
            result["cases"][name] = run(ssm,out/name,fmt,pes,16,args.resident_reuse)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
