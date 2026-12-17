"""One M32 routed expert, 5120 -> 2304 -> 5120. Native 4-PE panel execution."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import subprocess
import hashlib
import json
import time
import numpy as np
from ssm_moe import expert, ACT, MAG
from ssm_stream import Stream, STRIDE, OUT, INPUT, DELTA, save, parse_trace


class Panel(Stream):
    def finish(self):
        # Leave scalar observers on slower threads time to publish. Excluded
        # from the two timing windows, after the last tensor store.
        for _ in range(12):
            self.memory_barrier()
        super().finish()


def down(p, packed, scales, seed, tile=256):
    data=bytearray()
    matrices=[]
    for i in range(4):
        rng=np.random.default_rng(seed+i)
        codes=rng.integers(0,16,(2304,32),dtype='u1')
        codes[codes==8]=0
        gain=rng.integers(120,124,(32,72),dtype='u1')
        weights=np.where(codes>=8,-1.,1.)*MAG[codes%8]
        matrices.append(weights*np.exp2(gain.astype(int)-127).repeat(32,axis=1).T)
        raw=packed.reshape(32,-1,tile).transpose(1,0,2).tobytes()
        raw+=scales.reshape(32,-1,tile//32).transpose(1,0,2).tobytes()
        raw+=(codes[:,::2]+16*codes[:,1::2]).tobytes()
        raw+=gain.reshape(32,-1,tile//32).transpose(1,0,2).tobytes()
        data+=raw.ljust(STRIDE,b'\0')
    a=INPUT
    sa=a+32*2304
    w=sa+2304
    sw=w+16*2304
    out8=OUT+0x10000
    for j in range(0,2304,32):
        p.convert_matrix(w+16*j,out8+32*j,32,32,11,7,.5,1,source_stride=16)
    p.memory_barrier()
    for j in range(0,2304,tile):
        p.load(a+32*j,32,tile,7,1,layout=21)
        p.load(sa+j,32,tile//32,13,1,layout=21)
        p.load(out8+32*j,tile,32,7,1,layout=23)
        p.load(sw+j,32,tile//32,13,1,layout=21)
        for arg in ['x','sx','w','sw']:
            p.add(arg,0)
        p.word(0x38431181,'TMATMULMX')
        p.word(0x701023,'E4M3')
        p.dims(32,32,tile)
        p.word(0x08304e13,'A and scale')
        p.bind('partial' if j else 'final',32,'w','sw',queue=3)
        if j:
            p.vec('final','add',32,'final','partial',queue=3)
    p.finish_output(32)
    return data,np.hstack(matrices)


def decode(x,s):
    z=x%128
    assert (z<127).all() and (s<255).all()
    levels=np.where(z<8,z*2.**-9,(1+z%8/8)*np.exp2((z//8).astype(int)-7))
    return np.where(x>=128,-1.,1.)*levels*np.exp2(s.astype(int)-127).repeat(32,axis=1)


def run(job):
    binary,root,stage,index=job
    folder=root/f'{stage}{index:02d}'
    folder.mkdir()
    p=Panel(binary.parents[1])
    p.start(4)
    seed=(30000 if stage=='gate' else 40000)+4*index
    gate=stage=='gate'
    if gate:
        data,samples=expert(p,5120,32,32,seed,0,gate_only=True)
        base,size=ACT,1088
    else:
        with np.load(root/'handoff.npz') as x:
            data,w=down(p,x['packed'],x['scales'],seed)
            ref=x['ref']@w
            actual_input=x['decoded']@w
            dense=x['before_quant']@w
        base,size=OUT,4096
    elf=save(p,data,folder)
    out=folder/'out.bin'
    trace=folder/'trace.json'
    cmd=[str(binary),'-f',str(elf),'--conf','fourpe','--test-finisher','true',
         '--dump-memory',f'{base+DELTA:#x}:{3*STRIDE+size}:{out}',
         '--swimlane','1','--swimfile',str(trace),'-m','3000000','-s',
         'core.soc_enable=false','core.soc_random=false','core.soc_default_latency=30',
         'dfx.swimCounterSampleInterval=512']
    meta=dict(seed=seed,stage=stage,index=index,cmd=cmd,elf=hashlib.sha256(elf.read_bytes()).hexdigest())
    start=time.monotonic()
    with (folder/'log').open('w') as log:
        subprocess.run(cmd,cwd=binary.parents[1],stdout=log,stderr=subprocess.STDOUT,
                       timeout=1800,check=True)
    raw=out.read_bytes()
    if gate:
        packed=np.hstack([np.frombuffer(raw,'u1',1024,i*STRIDE).reshape(32,32) for i in range(4)])
        scales=np.column_stack([np.frombuffer(raw,'u1',32,i*STRIDE+1024) for i in range(4)])
        y=decode(packed,scales)
        ref=np.hstack([x[3]['fp']*x[3]['scale'] for x in samples])
        dense=np.hstack([x[3]['act'] for x in samples])
        np.savez_compressed(folder/'values.npz',packed=packed,scales=scales,decoded=y,ref=ref,before_quant=dense)
    else:
        y=np.hstack([np.frombuffer(raw,'<f4',1024,i*STRIDE).reshape(32,32) for i in range(4)])
        np.savez_compressed(folder/'values.npz',actual=y,ref=ref,actual_input=actual_input,dense=dense)
        meta['down_error']=float(np.linalg.norm(y-actual_input)/np.linalg.norm(actual_input))
    meta.update(relative=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),
                pe_errors=[float(np.linalg.norm((y-ref)[:,j:j+32])/np.linalg.norm(ref[:,j:j+32])) for j in range(0,128,32)],
                absolute=float(np.max(abs(y-ref))),events=parse_trace(trace),
                elapsed=time.monotonic()-start)
    (folder/'result.json').write_text(json.dumps(meta))
    print(folder.name,meta['relative'],meta.get('down_error'),meta['pe_errors'],flush=True)
    return meta['relative']


def combine(root,stage,count):
    groups=[]
    for i in range(count):
        with np.load(root/f'{stage}{i:02d}'/'values.npz') as x:
            groups.append(dict(x))
    all_arrays={k:np.hstack([x[k] for x in groups]) for k in groups[0]}
    key='decoded' if stage=='gate' else 'actual'
    assert all_arrays[key].shape==(32,128*count)
    np.savez_compressed(root/('handoff.npz' if stage=='gate' else 'output.npz'),**all_arrays)
    print(stage,[(k,float(np.linalg.norm(all_arrays[key]-x)/np.linalg.norm(x)))
                 for k,x in all_arrays.items() if x.shape==all_arrays[key].shape and k!='packed'],flush=True)


if __name__=='__main__':
    binary,root=map(lambda f:Path(f).resolve(),sys.argv[1:3])
    root.mkdir(exist_ok=True)
    assert hashlib.sha256(binary.read_bytes()).hexdigest()=='4cd7f1dab488efcae30376c4be3956463df2cd1fbfb14733d12676c6c298979f'
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        for stage,count in [('gate',18),('down',40)]:
            if len(sys.argv)>4:
                run((binary,root,'gate',0))
                with np.load(root/'gate00'/'values.npz') as x:
                    np.savez_compressed(root/'handoff.npz',**{k:np.tile(v,(1,18)) for k,v in x.items()})
                run((binary,root,'down',0))
                break
            pending=[(binary,root,stage,i) for i in range(count)
                     if not (root/f'{stage}{i:02d}'/'result.json').exists()]
            list(pool.map(run,pending))
            combine(root,stage,count)
            for i in range(count):
                r=json.loads((root/f'{stage}{i:02d}'/'result.json').read_text())
                assert max(r['pe_errors'])<0.005,(stage,i,r['pe_errors'])
