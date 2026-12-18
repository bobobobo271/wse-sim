"""Execute packed FP4/E8M0 scale expansion and conversion on native SSM."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess

from ssm_vec_pe_probe import VectorProbe, INPUT, RESULT
from artifact_io import digest

N = 16
OBSERVED = RESULT + 0x10000


def save(p, data, folder):
    p.code.extend(bytes(INPUT-p.entry-len(p.code)))
    p.code.extend(data)
    p.save(folder)
    elf = folder/'kernel.elf'
    blob = bytearray(elf.read_bytes())
    struct.pack_into('<H',blob,18,0xE9)
    elf.write_bytes(blob)
    return elf


def reference(ssm, elf, count, address=RESULT):
    out = elf.parent/'functional.bin'
    command = [str(ssm/'bin/gfrun'),'-f',str(elf),'--test-finisher','1',
               '--dump-memory',f'{address:#x}:{count}:{out}']
    with (elf.parent/'functional.log').open('w') as log:
        subprocess.run(command,cwd=ssm,stdout=log,stderr=subprocess.STDOUT,timeout=30,check=True)
    return out.read_bytes()


def check_codes(ssm, output):
    p = VectorProbe(ssm)
    p.convert_matrix(INPUT,RESULT,32,8,13,1,1,4)
    p.memory_barrier()
    p.finish()
    elf = save(p,bytes(range(256)),output/'codes')
    actual = struct.unpack('<256I',reference(ssm,elf,1024))
    for i, word in enumerate(actual):
        expected = struct.unpack('<I',struct.pack('<f',2.0**(i-127) if i<255 else float('nan')))[0]
        if i==255:
            assert word&0x7f800000 == 0x7f800000 and word&0x7fffff
        else:
            assert word==expected,(i,hex(word),hex(expected))
    return digest(elf)


def image(ssm, output, fmt, pes):
    p = VectorProbe(ssm)
    source_dtype, source_bytes = (11,.5) if fmt=='fp4' else (7,1)
    if pes==4:
        p.emit('OP_BSTART_SYS')
        p.emit('OP_SSRGET',RegDst=9,SSR_ID=0x0802)
    else:
        p.scalar()
        p.immediate(9,0)
    p.end()

    def cvt(src,dst,cols,width,operand):
        p.word((src<<27)|0x01B19181,'TCVT')
        p.word((dst<<20)|0x1023,'B.DATR destination dtype / RNE')
        p.emit('OP_B_DIM_LB0',RegSrc=0,uimm17=cols)
        p.emit('OP_B_DIM_LB1',RegSrc=0,uimm17=32)
        p.binder(p.capacity(32,cols,width,21),source0=operand)
        p.end()

    for _ in range(N):
        p.load(INPUT,32,32,source_dtype,source_bytes,layout=21,stride_bytes=int(32*source_bytes))
        p.load(INPUT+4096,32,1,13,1,layout=21,stride_bytes=1)
        p.memory_barrier()
        cvt(13,1,1,4,0)
        cvt(source_dtype,1,32,4,2)
        p.word(0x0C719181,'TROWEXPANDMUL FP32')
        p.word(0x01F01023 | (29 << 7),'B.DATR CUBE_M32')
        p.dims(32,32,32)
        p.binder(4096,source0=0,source1=1)
        p.end()
        cvt(1,5,32,2,0)
        p.memory_barrier()

    p.scalar()
    p.emit('OP_SLLI',RegDst=13,SrcL=9,shamt=12)
    p.emit('OP_ADDI',RegDst=17,SrcL=0,uimm12=64)
    p.immediate(14,RESULT)
    p.emit('OP_ADD',RegDst=13,SrcL=13,SrcR=14)
    p.end()
    p.word(0x28111181,'TSTORE BF16')
    p.word(0x01F01023|(24<<7),'B.DATR CELL to row major')
    p.emit('OP_B_DIM_LB0',RegSrc=0,uimm17=32)
    p.emit('OP_B_DIM_LB1',RegSrc=0,uimm17=32)
    p.emit('OP_BIOR',RegDst=0,RegSrc0=13,RegSrc1=17,RegSrc2=0)
    p.binder(0,source0=0)
    p.end()
    p.memory_barrier()
    # Standalone gfsim dumps backing memory with the committed scalar-store
    # overlay. Observe the completed tile store through architectural loads
    # and publish its bytes by scalar store after the measured Vector chain.
    p.scalar()
    p.immediate(14,OBSERVED-RESULT)
    p.emit('OP_ADD',RegDst=14,SrcL=13,SrcR=14)
    p.end()
    for _ in range(32):
        p.scalar()
        for _ in range(8):
            p.emit('OP_LDI',RegDst=16,SrcL=13,simm12=0)
            p.emit('OP_SDI',SrcL=16,SrcR=14,simm12=0)
            p.emit('OP_ADDI',RegDst=13,SrcL=13,uimm12=8)
            p.emit('OP_ADDI',RegDst=14,SrcL=14,uimm12=8)
        p.end()
    p.memory_barrier()
    p.finish()
    codes = bytes(118+row%17 for row in range(32))
    if fmt == 'fp4':
        magnitude = (0,.5,1,1.5,2,3,4,6)
        encoded = [(row+col)%16 for row in range(32) for col in range(32)]
        encoded = [0 if code==8 else code for code in encoded]
        packed = bytes(lo | (hi<<4) for lo,hi in zip(encoded[::2],encoded[1::2],strict=True))
        values = [magnitude[code%8] * (-1 if code>=8 else 1) for code in encoded]
    else:
        levels = (0,.5,.75,1,1.25,2,3,6,-.5,-1,-2,-6)
        raw = (0x00,0x30,0x34,0x38,0x3a,0x40,0x44,0x4c,0xb0,0xb8,0xc0,0xcc)
        offsets = [(row+col)%len(raw) for row in range(32) for col in range(32)]
        packed = bytes(raw[i] for i in offsets)
        values = [levels[i] for i in offsets]
    folder = output/f'{fmt}_{pes}pe'
    elf = save(p,packed.ljust(4096,b'\0')+codes,folder)
    expected = b''.join(struct.pack('<f',value*2.0**(codes[i//32]-127))[2:]
                        for i,value in enumerate(values))
    return elf,expected


def time_probe(ssm, output, fmt, pes):
    elf,expected = image(ssm,output,fmt,pes)
    if pes==1:
        assert reference(ssm,elf,len(expected),OBSERVED)==expected
    path = elf.parent/'trace.json'
    product = elf.parent/'timed_output.bin'
    output_bytes = (pes-1)*4096+len(expected)
    cmd = [str(ssm/'bin/gfsim'),'-f',str(elf),'--conf','fourpe','--test-finisher','true',
           '--dump-memory',f'{OBSERVED:#x}:{output_bytes}:{product}',
           '--swimlane','1','--swimfile',str(path),'-m','30000','-s','core.soc_enable=false',
           'core.soc_random=false','core.soc_default_latency=30']
    if pes==1:
        cmd.extend(['core.threadCount=1','core.cube_core_num=1','core.vec_core_num=1','fourpe.pe_cluster_enable=false'])
    with (elf.parent/'command.json').open('w') as out:
        json.dump(cmd,out)
    log = elf.parent/'run.log'
    with log.open('w') as stream:
        subprocess.run(cmd,cwd=ssm,stdout=stream,stderr=subprocess.STDOUT,timeout=60,check=True)
    txt = log.read_text()
    assert re.search(r'test.finisher.*pass',txt,re.I)
    raw = product.read_bytes()
    assert len(raw)==output_bytes
    assert all(raw[i*4096:i*4096+len(expected)]==expected for i in range(pes)),(fmt,pes,product)
    retired = int(re.search(r'Retired VCALL Block Num\.+:\s+(\d+)',txt)[1])
    assert retired==N*pes*4
    events=json.loads(path.read_bytes())['traceEvents']
    tracks={(e['pid'],e['tid']):e['args']['name'] for e in events if e.get('name')=='thread_name'}
    per_pe=[[] for _ in range(pes)]
    for e in events:
        track=tracks.get((e.get('pid'),e.get('tid')),'')
        if e['ph']=='X' and track.startswith('VECTOR_') and '_SLOT' in track:
            name=e['name'].split()
            if name[-1] in ('TCVT','TROWEXPANDMUL'):
                per_pe[int(track.split('_')[1])].append((int(name[0][1:]),e['ts'],e['dur'],name[-1]))
    stats=[]
    for pe in per_pe:
        pe.sort()
        assert len(pe)==4*N
        for i in range(0,len(pe),4):
            chain=pe[i:i+4]
            assert [t[-1] for t in chain]==['TCVT','TCVT','TROWEXPANDMUL','TCVT']
            stats.append(dict(cycles=chain[-1][1]+chain[-1][2]-chain[0][1],stage_cycles=[t[2] for t in chain]))
    return dict(retired_vector_blocks=retired,max_chain_cycles=max(x['cycles'] for x in stats),
                chain_samples=stats,elf_sha256=digest(elf),trace_sha256=digest(path),
                functional_single_pe_exact=pes==1, timing_outputs_exact=pes,
                output_sha256=digest(product))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssm',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    ssm,out = args.ssm.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    result = dict(all_e8m0_codes_exact_sha256=check_codes(ssm,out),
                  ssm_revision=subprocess.check_output(['git','-C',str(ssm),'rev-parse','HEAD'],text=True).strip(),
                  gfsim_sha256=digest(ssm/'bin/gfsim'),tile_elements=1024,scale_block_elements=32,
                  gfrun_sha256=digest(ssm/'bin/gfrun'),
                  tile_shape=[32,32],weights_and_scales_prepacked=True,cases={})
    for fmt in ('fp4','fp8'):
        for pes in (1,4):
            key = f'{fmt}_{pes}pe'
            result['cases'][key] = time_probe(ssm,out,fmt,pes)
            print(key,result['cases'][key]['max_chain_cycles'],flush=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
