"""One- and four-worker SSM timing controls. Execute on the remote simulator host."""
import json, struct, subprocess, argparse, hashlib
from pathlib import Path
from ssm_vec_pe_probe import VectorProbe, INPUT, RESULT
from ssm_vec_native_scale_probe import save

def observe(p, size, src=13, delta=0x10000):
    # gfsim's raw DRAM dump omits pending tile stores. Read the architectural
    # result through scalar loads after a fence, then publish it to the dump.
    p.memory_barrier()
    p.scalar()
    p.immediate(14, delta)
    p.emit('OP_ADD',RegDst=14,SrcL=src,SrcR=14)
    p.end()
    for _ in range(size//64):
        p.scalar()
        for _ in range(8):
            p.emit('OP_LDI',RegDst=16,SrcL=src,simm12=0)
            p.emit('OP_SDI',SrcL=16,SrcR=14,simm12=0)
            for r in (src,14):
                p.emit('OP_ADDI',RegDst=r,SrcL=r,uimm12=8)
        p.end()
    p.memory_barrier()
    p.finish()

def run(ssm, folder, pes, dtype, m, n, k=128, mix=False):
    p=VectorProbe(ssm)
    if pes==4:
        p.emit('OP_BSTART_SYS')
        p.emit('OP_SSRGET',RegDst=9,SSR_ID=0x0802)
    else:
        p.scalar()
        p.immediate(9,0)
    p.end()
    dt,width,value={'bf16':(5,2,b'\x80\x3f'),'fp8':(7,1,b'\x38'),'fp4':(11,.5,b'\x22')}[dtype]
    layout=22 if m==16 else 21
    fp4=dt==11
    if mix:
        p.load(INPUT+0x7000,32,32,layout=0)
        p.load(INPUT+0x7000,32,32,layout=0)
    p.load(INPUT,m,k,dt,width,layout=layout,stride_bytes=int(k*width))
    if fp4:
        p.load(INPUT+0x6000,m,k//32,13,1,layout=0 if m==16 else 21)
    # N8 FP4 packs two successive K elements into a byte. Prepack the
    # constant RHS (identical nibbles) and load without dense-byte remapping.
    p.load(INPUT+0x2000,k,n,dt,width,layout=23,stride_bytes=int(n*width))
    if fp4:
        if m==16:
            p.load(INPUT+0x6000,k//32,n,13,1,layout=0)
        else:
            p.load(INPUT+0x6000,n,k//32,13,1,layout=21)
    p.memory_barrier()
    p.word(dt<<27 | (0x0431181 if fp4 else 0x31181),'dot')
    p.word(dt<<20 | 0x1023,'rhs')
    p.dims(m,n,k)
    if fp4:
        p.word(0x08304e13,'A and scale A')
    p.binder(p.capacity(m,n,4,layout),source0=1,source1=0,destination=1)
    p.end()
    if mix:
        p.word(0x08019181,'TADD FP32')
        p.dims(32,32,32)
        p.binder(4096,source0=3,source1=2)
        p.end()
    p.scalar()
    p.emit('OP_SLLI',RegDst=13,SrcL=9,shamt=13)
    p.emit('OP_ADDI',RegDst=17,SrcL=0,uimm12=n*4)
    p.immediate(14,RESULT)
    p.emit('OP_ADD',RegDst=13,SrcL=13,SrcR=14)
    p.end()
    p.word(0x08111181,'TSTORE')
    if layout:
        p.word(0x01F01023 | ((25 if m==16 else 24)<<7),'layout')
    p.emit('OP_B_DIM_LB0',RegSrc=0,uimm17=n)
    p.emit('OP_B_DIM_LB1',RegSrc=0,uimm17=m)
    p.emit('OP_BIOR',RegDst=0,RegSrc0=13,RegSrc1=17,RegSrc2=0)
    p.binder(0,source0=16)
    p.end()
    size=m*n*4
    observe(p,size)
    data=(value*(0x6000//len(value)))+bytes([127])*4096+struct.pack('<f',1.)*1024
    elf=save(p,data,folder)
    dest=folder/'out.bin'
    trace=folder/'trace.json'
    cmd=[str(ssm/'bin/gfsim'),'-f',str(elf),'--conf','fourpe','--test-finisher','true',
         '--dump-memory',f'{RESULT+0x10000:#x}:{8192*(pes-1)+size}:{dest}',
         '--swimlane','1','--swimfile',str(trace),'-m','100000','-s','core.soc_enable=false',
         'core.soc_random=false','core.soc_default_latency=30']
    if pes==1:
        cmd+=['core.threadCount=1','core.cube_core_num=1','core.vec_core_num=1','fourpe.pe_cluster_enable=false']
    (folder/'cmd.json').write_text(json.dumps(cmd))
    with (folder/'log').open('w') as log:
        subprocess.run(cmd,cwd=ssm,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=100)
    raw=dest.read_bytes()
    exact=[raw[8192*i:8192*i+size]==struct.pack('<f',float(k))*(m*n) for i in range(pes)]
    events=json.loads(trace.read_bytes())['traceEvents']
    names={e['pid']:e['args']['name'] for e in events if e['name']=='process_name'}
    tracks={(e['pid'],e['tid']):e['args']['name'] for e in events if e['name']=='thread_name'}
    samples=[]
    for e in events:
        if e['ph']!='X': continue
        name=names.get(e['pid'],'')
        track=tracks.get((e['pid'],e['tid']),'')
        hint=e.get('args',{}).get('block-hint','')
        if (('TMATMUL' in e['name'] and name.startswith('CUBE_') and ('BUF' in track or 'MAD issue_uops=' in hint))
                or ('TADD' in e['name'] and '_SLOT' in track)
                or (name.startswith('TLSU_') and ('TLOAD' in e['name'] or 'TSTORE' in e['name']))):
            samples.append([name,track,e['name'],e['ts'],e['dur'],hint])
    return dict(dtype=dtype,m=m,n=n,k=k,pes=pes,mix=mix,exact=exact,events=samples,
                elf=hashlib.sha256(elf.read_bytes()).hexdigest())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('ssm',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--formats',nargs='+',default=['bf16','fp8'])
    args=ap.parse_args()
    root=args.out.resolve()
    root.mkdir(parents=True)
    ssm=args.ssm.resolve()
    rows={}
    for dt in args.formats:
        for m,n in [(16,32),(32,16),(32,32),(16,16),(16,64),(32,64),(16,8),(16,4)]:
            for pes in (1,4):
                for mix in ([False,True] if (m,n,dt)==(32,32,'bf16') else [False]):
                    key=f'{dt}_{m}_{n}_{pes}_{int(mix)}'
                    try:
                        rows[key]=run(ssm,root/key,pes,dt,m,n,mix=mix)
                    except Exception as exc:
                        rows[key]=dict(error=repr(exc))
                    print(key,rows[key].get('exact'),len(rows[key].get('events',[])),flush=True)
                    (root/'cube.json').write_text(json.dumps(rows,indent=2))

