"""SSM gfsim composition probes. Per-thread scratch, equal cold input layouts."""
import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path
from pe4_native import VectorProbe, save, observe, INPUT, RESULT

A=INPUT
B=A+4096
X=0x100000
Y=X+4096
Z=Y+4096
W=Z+4096
O=W+4096


class Probe(VectorProbe):
    def immediate(self,reg,value):
        super().immediate(reg,value)
        if value in (X,Y,Z,W,O):
            self.emit('OP_ADD',RegDst=reg,SrcL=reg,SrcR=8)


def assemble(ssm,case,pes):
    p=Probe(ssm)
    if pes==4:
        p.emit('OP_BSTART_SYS')
        p.emit('OP_SSRGET',RegDst=9,SSR_ID=0x0802)
    else:
        p.scalar()
        p.immediate(9,0)
    p.emit('OP_SLLI',RegDst=8,SrcL=9,shamt=15)
    p.end()
    def op(fn,*args,**kw):
        fn(*args,**kw)
        p.memory_barrier()
    data=struct.pack('<1024f',*([1.]*1024))*2
    expected=[1.]*1024
    if case=='softmax':
        op(p.reduce_rows,'max',A,X,32,32)
        op(p.expand_rows,X,Y,32,32)
        op(p.binary,'sub',A,Y,Z,32,32)
        op(p.unary,'exp',Z,W,32,32)
        op(p.reduce_rows,'sum',W,X,32,32)
        op(p.expand_rows,X,Y,32,32)
        op(p.binary,'div',W,Y,O,32,32)
        expected=[1/32]*1024
    elif case=='rmsnorm':
        op(p.binary,'mul',A,A,X,32,32)
        op(p.reduce_rows,'sum',X,Y,32,32)
        p.load(Y,32,1,layout=0)
        p.tile_scalar('mul',1/32,32,1)
        p.store(Z,32,1,layout=0,source=0)
        p.memory_barrier()
        op(p.unary,'rsqrt',Z,W,32,1)
        op(p.expand_rows,W,X,32,32)
        op(p.binary,'mul',A,X,O,32,32)
    elif case=='top2':
        # Order statistic, values only, unique positive inputs per row.
        data=struct.pack('<1024f',*(list(range(1,33))*32))+bytes(4096)
        op(p.reduce_rows,'max',A,X,32,32)
        op(p.expand_rows,X,Y,32,32)
        # Distinct integers in [1,32]. ReLU(1 + x - max) is exactly
        # the winner mask. Suppress that value before the second reduce.
        op(p.binary,'sub',A,Y,W,32,32)
        p.load(W,32,32,layout=0)
        p.tile_scalar('add',1,32,32)
        p.tile_scalar('max',0,32,32)
        p.tile_scalar('mul',32,32,32)
        p.store(X,32,32,layout=0,source=0)
        p.memory_barrier()
        op(p.binary,'sub',A,X,Z,32,32)
        op(p.reduce_rows,'max',Z,O,32,32)
        expected=[31.]*32
    elif case in ('fp4_fp8_cube','kv_qk'):
        # Unit scales. Separate E8M0 broadcast checks in ssm_vec_native_scale_probe.
        dt=7 if case=='fp4_fp8_cube' else 5
        size=1 if dt==7 else 2
        val=b'\x38' if dt==7 else b'\x80\x3f'
        data=bytes([0x22])*4096+val*1024
        op(p.convert_matrix,A,X,32,32,11,dt,.5,size,source_stride=16)
        p.load(B,32,32,dt,size,layout=21)
        p.load(X,32,32,dt,size,layout=23)
        p.word((dt<<27)|0x31181,'TMATMUL')
        p.word((dt<<20)|0x1023,'rhs')
        p.dims(32,32,32)
        p.binder(4096,source0=1,source1=0,destination=1)
        p.end()
        op(p.store,O,32,32,layout=24)
        expected=[32.]*1024
    elif case=='unequal':
        # All PEs do the first matrix, only IDs 0/1/2 do the second,
        # 0/1 the third, 0 the last. Each result is separately addressed.
        data=b'\x80\x3f'*4096
        for i in range(4):
            if i:
                p.scalar()
                p.immediate(10,4-i)
                p.end()
                guard=len(p.code)
                p.emit('OP_BSTART_SPLIT_COND',simm25=0)
                p.emit('OP_SETC_GE',SrcL=9,SrcR=10)
                p.end()
            op(p.matmul,A,B,O,32,32,32,5,2)
            if i:
                p.code[guard:guard+4]=p.encoder._encode(p.forms['OP_BSTART_SPLIT_COND'],
                                                       {'simm25':(len(p.code)-guard)//2})
        expected=[32.]*1024
    elif case=='load_store':
        p.load(A,32,32,layout=0)
        op(p.store,O,32,32,layout=0,source=0)
    else:
        raise ValueError(case)
    p.scalar()
    p.immediate(13,O)
    p.end()
    observe(p,len(expected)*4)
    return p,data,struct.pack('<%df'%len(expected),*expected)


def run(ssm,path,case,pes):
    p,data,expected=assemble(ssm,case,pes)
    elf=save(p,data,path)
    trace=path/'trace.json'
    out=path/'out.bin'
    cmd=[str(ssm/'bin/gfsim.original'),'-f',str(elf),'--conf','fourpe','--test-finisher','true',
         '--dump-memory',f'{O+0x10000:#x}:{32768*(pes-1)+len(expected)}:{out}',
         '--swimlane','1','--swimfile',str(trace),'-m','120000','-s','core.soc_enable=false',
         'core.soc_random=false','core.soc_default_latency=30']
    if pes==1:
        cmd+=['core.threadCount=1','core.cube_core_num=1','core.vec_core_num=1','fourpe.pe_cluster_enable=false']
    (path/'command.json').write_text(json.dumps(cmd))
    with (path/'log').open('w') as log:
        subprocess.run(cmd,cwd=ssm,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    raw=out.read_bytes()
    exact=[raw[32768*i:32768*i+len(expected)]==expected for i in range(pes)]
    events=json.loads(trace.read_bytes())['traceEvents']
    tracks={(e['pid'],e['tid']):e['args']['name'] for e in events if e['name']=='thread_name'}
    rows=[]
    for e in events:
        if e['ph']!='X': continue
        t=tracks.get((e['pid'],e['tid']),'')
        if (t.startswith('TLSU_') and any(s in e['name'] for s in ['TLOAD','TSTORE'])
                or t.startswith('VECTOR_') and '_SLOT' in t
                or t.startswith('CUBE_') and '_BUF' in t):
            rows.append([t,e['name'],e['ts'],e['dur']])
    return dict(exact=exact,events=rows,elf_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
                window=max(r[2]+r[3] for r in rows)-min(r[2] for r in rows))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('ssm',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('cases',nargs='*',default=['load_store','fp4_fp8_cube','kv_qk','softmax','rmsnorm','top2','unequal'])
    args=ap.parse_args()
    root=args.out.resolve()
    root.mkdir(parents=True)
    results={}
    for case in args.cases:
        for pes in [1,4]:
            key=case+'_'+str(pes)
            try:
                row=run(args.ssm.resolve(),root/key,case,pes)
            except Exception as e:
                row=dict(error=str(e))
            results[key]=row
            print(key,row.get('exact'),row.get('window'),str(row.get('error',''))[:100],flush=True)
            (root/'chains.json').write_text(json.dumps(results,indent=2))
