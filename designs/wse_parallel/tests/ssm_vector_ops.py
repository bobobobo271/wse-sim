"""Native SSM vector calibration. Inputs, outputs and timing intervals are private per PE."""
import argparse
import hashlib
import json
import math
import random
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pe4_native import VectorProbe, INPUT, save, observe

OUT=0x180000
STRIDE=32768
A,B=INPUT,INPUT+16384
OPS=('add','mul','sum','cast','fp4_fp8','swiglu','softmax','rmsnorm')
TRAIN=(8,12,24,32,48,64)
VALID=(6,14,22,30,46,62,70,82,94,106,118,126)


class Private(VectorProbe):
    def immediate(self,reg,value):
        super().immediate(reg,value)
        if value in (A,B,OUT):
            self.emit('OP_ADD',RegDst=reg,SrcL=reg,SrcR=8)


def image(ssm,folder,op,n,pes,seed):
    logical=n
    # SSM's M32 reduction and binary descriptors require physical powers of
    # two. Keep the real row length for RMS; use neutral padded input.
    if op=='fp4_fp8' or (op in ('cast','mul') and n<=64):
        n=4*((n+3)//4)
    if op not in ('cast','fp4_fp8','mul'):
        n=1<<(n-1).bit_length()
    p=Private(ssm)
    def scalar(opcode,value,rows,cols):
        code={'mul':0x0A219181,'add':0x0A019181}[opcode]
        p.scalar()
        p.immediate(20,struct.unpack('<I',struct.pack('<f',value))[0])
        p.end()
        p.word(code,'scalar')
        p.word(0x01F01023|(29<<7),'M32')
        p.dims(cols,rows,cols)
        p.emit('OP_BIOR', RegDst=0, RegSrc0=20, RegSrc1=0, RegSrc2=0)
        p.binder(p.capacity(rows,cols,4,21),source0=0)
        p.end()
    if pes>1:
        p.emit('OP_BSTART_SYS')
        p.emit('OP_SSRGET',RegDst=9,SSR_ID=0x0802)
    else:
        p.scalar()
        p.immediate(9,0)
    p.emit('OP_SLLI',RegDst=8,SrcL=9,shamt=15)
    p.end()
    if pes in (2,3):
        p.scalar()
        p.immediate(10,pes)
        p.end()
        guard=len(p.code)
        p.emit('OP_BSTART_SPLIT_COND',simm25=0)
        p.emit('OP_SETC_GE',SrcL=9,SrcR=10)
        p.end()
    def vec(word,left=0,right=None,cols=n,reduced=False,expand=False):
        p.word(word,'vector')
        if expand or (op in ('softmax','rmsnorm') and not reduced):
            p.word(0x01F01023|(29<<7),'CUBE_M32')
        p.dims(cols,32,1<<(cols-1).bit_length() if reduced else cols)
        p.binder(p.capacity(32,1 if reduced else cols,4,21),source0=left,source1=right)
        p.end()
    def cvt(src,dst,width):
        p.word((src<<27)|0x01B19181,'TCVT')
        p.word((dst<<20)|0x1023,'dst')
        p.emit('OP_B_DIM_LB0',RegSrc=0,uimm17=n)
        p.emit('OP_B_DIM_LB1',RegSrc=0,uimm17=32)
        p.binder(p.capacity(32,n,width,21),source0=0)
        p.end()
    outtype,width,cols=1,4,n
    if op=='fp4_fp8':
        p.load(A,32,n,11,.5,layout=21,stride_bytes=n//2)
        cvt(11,7,1)
        outtype,width=7,1
    else:
        p.load(A,32,n,layout=21)
        if op in ('add','mul','swiglu'):
            p.load(B,32,n,layout=21)
        if op=='add':
            vec(0x08019181,1,0)
        elif op=='mul':
            vec(0x08219181,1,0)
        elif op=='cast':
            cvt(1,5,2)
            outtype,width=5,2
        elif op=='sum':
            vec(0x0C019181,reduced=True)
            cols=1
        elif op=='swiglu':
            # A = up, B = gate. B * A / (1 + 2**(-log2(e) * B)).
            p.tile_scalar('mul',-math.log2(math.e),32,n)
            vec(0x09219181)
            p.tile_scalar('add',1,32,n)
            vec(0x08319181,3,0)
            vec(0x08219181,0,5)
            cvt(1,5,2)
            outtype,width=5,2
        elif op=='softmax':
            vec(0x0C119181,reduced=True)
            vec(0x0C619181,1,0,expand=True)
            scalar('mul',math.log2(math.e),32,n)
            vec(0x09219181)
            vec(0x0C019181,reduced=True)
            vec(0x09419181,cols=1)
            vec(0x0C719181,2,0,expand=True)
            cvt(1,5,2)
            outtype,width=5,2
        elif op=='rmsnorm':
            vec(0x08219181,0,0)
            vec(0x0C019181,reduced=True)
            scalar('mul',1/logical,32,1)
            scalar('add',1.e-6,32,1)
            vec(0x09619181,cols=1)
            vec(0x0C719181,5,0,expand=True)
        else:
            raise ValueError(op)
    p.store(OUT,32,cols,outtype,width,layout=24,source=0)
    size=32*cols*width
    assert size%64==0
    p.scalar()
    p.immediate(13,OUT)
    p.end()
    # With a 32 KiB stride, move the observation buffer clear of all
    # four output tiles. Observe each PE before inspecting backing memory.
    observe(p,size,delta=0x20000)
    if pes in (2,3):
        finish=len(p.code)
        p.finish()
        p.code[guard:guard+4]=p.encoder._encode(
            p.forms['OP_BSTART_SPLIT_COND'],{'simm25':(finish-guard)//2})
    rng=random.Random(seed)
    inputs=bytearray()
    expected=[]
    for pe in range(pes):
        a=[rng.randint(-16,16)/8 for _ in range(n*32)]
        b=[rng.randint(-16,16)/8 for _ in a]
        for i in range(len(a)):
            if i%n>=logical:
                a[i]=-100 if op=='softmax' else 0
                b[i]=0
        left=struct.pack('<%df'%len(a),*a)
        if op=='fp4_fp8':
            codes=[rng.choice([*range(8),*range(9,16)]) for _ in a]
            left=bytes(lo+16*hi for lo,hi in zip(codes[::2],codes[1::2]))
            values=[(0,48,56,60,64,68,72,76)[x%8]+(128 if x>=8 else 0) for x in codes]
        elif op=='add':
            values=[x+y for x,y in zip(a,b)]
        elif op=='mul':
            values=[x*y for x,y in zip(a,b)]
        elif op=='cast':
            values=a
        elif op=='swiglu':
            values=[x*y/(1+math.exp(-y)) for x,y in zip(a,b)]
        else:
            values=[]
            for i in range(0,len(a),n):
                r=a[i:i+n]
                if op=='sum':
                    values.append(sum(r))
                elif op=='softmax':
                    e=[math.exp(x-max(r)) for x in r]
                    values.extend(x/sum(e) for x in e)
                else:
                    rms=math.sqrt(sum(x*x for x in r)/logical+1.e-6)
                    values.extend(x/rms for x in r)
        expected.append(values)
        inputs+=left.ljust(16384,b'\0')+struct.pack('<%df'%len(b),*b).ljust(16384,b'\0')
    elf=save(p,inputs,folder)
    return elf,expected,width,size,n


def run(job):
    binary,folder,op,n,pes,seed=job
    uid=folder.name
    row=dict(op=op,n=n,pes=pes,seed=seed,case=uid)
    try:
        ssm=binary.parents[1]
        elf,expected,width,size,physical=image(ssm,folder,op,n,pes,seed)
        row['physical']=physical
        trace=folder/'trace.json'
        dest=folder/'out.bin'
        cmd=[str(binary),'-f',str(elf),'--conf','fourpe','--test-finisher','true',
             '--dump-memory',f'{OUT+0x20000:#x}:{STRIDE*(pes-1)+size}:{dest}',
             '--swimlane','1','--swimfile',str(trace),'-m','100000','-s','core.soc_enable=false',
             'core.soc_random=false','core.soc_default_latency=30']
        if pes==1:
            cmd.extend(['core.threadCount=1','core.cube_core_num=1','core.vec_core_num=1','fourpe.pe_cluster_enable=false'])
        row.update(elf=hashlib.sha256(elf.read_bytes()).hexdigest(),cmd=cmd)
        with (folder/'log').open('w') as log:
            subprocess.run(cmd,cwd=ssm,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        raw=dest.read_bytes()
        errors=[]
        for pe,exp in enumerate(expected):
            block=raw[STRIDE*pe:STRIDE*pe+size]
            assert len(block)==size
            if width==1:
                actual=list(block)
            elif width==2:
                actual=[struct.unpack('<f',b'\0\0'+block[i:i+2])[0] for i in range(0,size,2)]
            else:
                actual=struct.unpack('<%df'%(size//4),block)
            # All nontranscendental inputs and outputs are exactly representable.
            tol={'swiglu':.008,'softmax':.008,'rmsnorm':.0001}.get(op,0)
            assert all(math.isfinite(x) for x in actual) and len(actual)==len(exp)
            errors.append(max(abs(x-y)/max(1e-7,abs(y)) for x,y in zip(actual,exp)))
        rows=[]
        events=json.loads(trace.read_bytes())['traceEvents']
        tracks={(e['pid'],e['tid']):e['args']['name'] for e in events if e['name']=='thread_name'}
        for e in events:
            if e['ph']!='X': continue
            track=tracks.get((e['pid'],e['tid']),'')
            if ((track.startswith('TLSU_') and any(s in e['name'] for s in ['TLOAD','TSTORE']))
                    or (track.startswith('VECTOR_') and '_SLOT' in track)):
                rows.append([track,e['name'],e['ts'],e['dur']])
        loads=[e for e in rows if 'TLOAD' in e[1]]
        stores=[e for e in rows if 'TSTORE' in e[1]]
        assert len(stores)==pes and len(loads)==pes*(1+(op in ('add','mul','swiglu')))
        vec=[[e for e in rows if e[0].startswith(f'VECTOR_{pe}_SLOT')] for pe in range(pes)]
        assert all(vec)
        row.update(numeric=max(errors)<=tol,errors=errors,tolerance=tol,events=rows,
                   cycles=max(e[2]+e[3] for e in stores)-min(e[2] for e in loads),
                   execution=[max(e[2]+e[3] for e in v)-min(e[2] for e in v) for v in vec])
    except Exception as exc:
        row['error']=repr(exc)
    print(uid,row.get('cycles'),row.get('numeric'),str(row.get('errors',row.get('error')))[:90],flush=True)
    return row


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('binary',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--ops',nargs='+',default=OPS,choices=OPS)
    ap.add_argument('--cols',nargs='+',type=int,default=TRAIN)
    ap.add_argument('--pes',nargs='+',type=int,default=[1,4],choices=[1,2,3,4])
    ap.add_argument('--seed',type=int,default=1017)
    ap.add_argument('--jobs',type=int,default=6)
    args=ap.parse_args()
    if not all(4<=n<=128 and n%2==0 for n in args.cols):
        ap.error('width must be even between 4 and 128')
    root=args.output.resolve()
    root.mkdir(parents=True)
    binary=args.binary.resolve()
    jobs=[(binary,root/f'{op}_{n}_{pe}',op,n,pe,args.seed)
          for n in args.cols for op in args.ops for pe in args.pes]
    result=dict(binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
                generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),samples=[])
    with ProcessPoolExecutor(args.jobs) as pool:
        for sample in pool.map(run,jobs):
            result['samples'].append(sample)
            (root/'samples.json').write_text(json.dumps(result,indent=1))

