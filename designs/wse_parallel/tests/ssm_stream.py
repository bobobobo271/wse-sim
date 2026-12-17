"""Native four-thread streaming probes for SSM. Run only on 910B1."""
import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import time
from pathlib import Path
import numpy as np
from ssm_fa import Flash, INPUT, OUT, STRIDE, DELTA, observe, pack, bf, save


class Stream(Flash):
    def scalar_op(self, name, x, n, value, word=0x0a219181):
        self.scalar()
        self.immediate(20, struct.unpack('<I',struct.pack('<f',value))[0])
        self.end()
        self.word(word,'scalar')
        self.word(0x01F01023 | (29 << 7),'M32')
        self.dims(n,32,n)
        self.emit('OP_BIOR',RegDst=0,RegSrc0=20,RegSrc1=0,RegSrc2=0)
        self.bind(name,n,x)

    def cast(self,name,x,n,src,dst,width):
        self.word((src<<27)|0x01B19181,'TCVT')
        self.word((dst<<20)|0x1023,'dtype')
        self.emit('OP_B_DIM_LB0',RegSrc=0,uimm17=n)
        self.emit('OP_B_DIM_LB1',RegSrc=0,uimm17=32)
        self.bind(name,n,x,width=width)

    def fa(self, length, n, v):
        for i,a in enumerate(range(0,length,n)):
            self.load(INPUT,32,512,5,2,layout=21)
            self.add('q',0)
            self.load(INPUT+32768+a*1024,512,n,5,2,layout=23)
            self.add('k',0)
            self.cube('score',n,512,'q','k')
            if a+n>length:
                self.load(INPUT+32768+math.ceil(length/n)*n*1024,32,n,layout=21)
                self.add('mask',0)
                self.vec('score','add',n,'score','mask')
            self.scalar_op('s','score',n,math.log2(math.e)/math.sqrt(512))
            self.vec('local','maximum',n,'s',queue=2)
            if i:
                for label,a0,cols,queue in [('max',0,1,2),('den',256,1,2),('out',512,v,3)]:
                    self.load(OUT+0x10000+a0,32,cols,layout=21,destination=queue)
                    self.add(label,queue)
                self.vec('next','max',1,'local','max',queue=2)
                self.vec('diff','sub',1,'max','next')
                self.vec('alpha','exp',1,'diff')
                self.vec('oldsum','mul',1,'den','alpha')
                self.vec('oldout','rowmul',v,'out','alpha',queue=3)
            key='next' if i else 'local'
            self.vec('shift','rowsub',n,'s',key)
            if a+n<length:
                self.store(OUT+0x10000,32,1,layout=24,source=self.tag(key))
            self.vec('exp','exp',n,'shift')
            self.vec('partden','sum',n,'exp',queue=2)
            if i:
                self.vec('den','add',1,'oldsum','partden',queue=2)
            else:
                self.tags[2][0]='den'
            if a+n<length:
                self.store(OUT+0x10100,32,1,layout=24,source=self.tag('den'))
            self.cast('prob','exp',n,1,5,2)
            self.load(INPUT+32768+math.ceil(length/n)*n*1024+32*n*4+a*v*2,n,v,5,2,layout=23)
            self.add('v',0)
            self.cube('pv' if i else 'out',v,n,'prob','v')
            if i:
                self.vec('out','add',v,'oldout','pv',queue=3)
            if a+n<length:
                self.store(OUT+0x10200,32,v,layout=24,source=self.tag('out'))
                self.memory_barrier()
        self.vec('inv','inv',1,'den')
        self.vec('final','rowmul',v,'out','inv')

    def finish_output(self,v):
        self.store(OUT,32,v,layout=24,source=self.tag('final'))
        self.scalar()
        self.immediate(13,OUT)
        self.end()
        observe(self,32*v*4,delta=DELTA)


def attention(p,length,n,v,seed,offset):
    p.fa(length,n,v)
    p.finish_output(v)
    rng=np.random.default_rng(seed)
    def rand(m,k):
        return rng.integers(-16,17,(m,k))/16.
    q=rand(32,512)
    q[8:]=0
    k,val=rand(length,512),rand(length,512)
    scores=q@k.T/math.sqrt(512)
    e=np.exp(scores-scores.max(axis=1,keepdims=True))
    dense=e/e.sum(axis=1,keepdims=True)@val
    num=den=0.
    peak=-np.inf
    for a in range(0,length,n):
        s=scores[:,a:a+n]
        m=np.maximum(peak,s.max(axis=1,keepdims=True))
        factor=np.exp(peak-m)
        exp=np.exp(s-m)
        den=den*factor+exp.sum(axis=1,keepdims=True)
        num=num*factor+bf(exp)@val[a:a+n]
        peak=m
    ref=num/den
    pad=(-length)%n
    kt=np.pad(k,((0,pad),(0,0))).reshape(-1,n,512).transpose(0,2,1)
    mask=np.zeros((32,n),dtype='<f4')
    if pad:
        mask[:,-pad:]=-10000.
    shared=pack(q)+pack(kt)+mask.tobytes()
    chunks=[]
    for i in range(4):
        col=offset+i*v
        block=shared+pack(np.pad(val[:,col:col+v],((0,pad),(0,0))))
        assert len(block)<=STRIDE
        chunks.append(block.ljust(STRIDE,b'\0'))
    section=slice(offset,offset+4*v)
    return b''.join(chunks),ref[:,section],dense[:,section]


def parse_trace(path):
    spans=[]
    tracks={}
    with path.open('rb') as f:
        for line in f:
            if line==b'  {\n':
                buf=[line]
            elif line in (b'  },\n',b'  }\n'):
                chunk=b''.join(buf)+b'}'
                if b'"thread_name"' not in chunk and b'"ph": "X"' not in chunk:
                    continue
                e=json.loads(chunk)
                key=e['pid'],e['tid']
                if e['name']=='thread_name':
                    tracks[key]=e['args']['name']
                    continue
                track=tracks.get(key,'')
                if ((track.startswith('TLSU_') and any(s in e['name'] for s in ('TLOAD','TSTORE')))
                        or (track.startswith('VECTOR_') and '_SLOT' in track)
                        or (track.startswith('CUBE_') and 'BUF' in track and 'TMATMUL' in e['name'])):
                    stid=int(re.search(r'STID(\d+)',e['args']['block-hint'])[1])
                    spans.append([track,e['name'],e['ts'],e['dur'],stid])
            elif line.startswith(b'   '):
                buf.append(line)
    assert {e[-1] for e in spans}==set(range(4))
    return spans


def run(binary,folder,kind,length,n,v,seed,offset):
    folder.mkdir(parents=True)
    start=time.monotonic()
    row=dict(kind=kind,length=length,n=n,v=v,seed=seed,offset=offset,
             binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
             generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        ssm=binary.parents[1]
        p=Stream(ssm)
        p.start(4)
        if kind=='fa':
            data,ref,dense=attention(p,length,n,v,seed,offset)
        else:
            from ssm_moe import expert
            data,ref,dense=expert(p,length,n,v,seed,offset)
        elf=save(p,data,folder)
        out=folder/'out.bin'
        trace=folder/'trace.json'
        cmd=[str(binary),'-f',str(elf),'--conf','fourpe','--test-finisher','true',
             '--dump-memory',f'{OUT+DELTA:#x}:{3*STRIDE+32*v*4}:{out}',
             '--swimlane','1','--swimfile',str(trace),'-m','3000000','-s',
             'core.soc_enable=false','core.soc_random=false','core.soc_default_latency=30',
             'dfx.swimCounterSampleInterval=512']
        row.update(elf=hashlib.sha256(elf.read_bytes()).hexdigest(),cmd=cmd)
        with (folder/'log').open('w') as log:
            subprocess.run(cmd,cwd=ssm,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
        raw=out.read_bytes()
        y=np.concatenate([np.frombuffer(raw,'<f4',32*v,pe*STRIDE).reshape(32,v) for pe in range(4)],axis=1)
        assert np.isfinite(y).all() and ref.shape==y.shape==dense.shape
        rows=8 if kind=='fa' else 32
        def rel(x):
            return float(np.linalg.norm((y-x)[:rows])/np.linalg.norm(x[:rows]))
        np.savez_compressed(folder/'values.npz',actual=y,reference=ref,dense=dense)
        row.update(relative=rel(ref),dense=rel(dense),absolute=float(abs(y-ref).max()),
                   pe_errors=[float(np.linalg.norm((y-ref)[:rows,j:j+v])/np.linalg.norm(ref[:rows,j:j+v]))
                              for j in range(0,4*v,v)])
        row['events']=parse_trace(trace)
    except Exception as exc:
        row['error']=repr(exc)
    row['elapsed']=time.monotonic()-start
    (folder/'result.json').write_text(json.dumps(row))
    print(folder.name,{k:x for k,x in row.items() if k not in ('events','cmd','binary','generator','elf')},flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('binary',type=Path)
    a.add_argument('folder',type=Path)
    a.add_argument('kind',choices=['fa','moe'])
    a.add_argument('dims',nargs=5,type=int)
    args=a.parse_args()
    run(args.binary.resolve(),args.folder.resolve(),args.kind,*args.dims)
