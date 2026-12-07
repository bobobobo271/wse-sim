"""Measure routed M32/N32/K512 gate/up through an exact FP32 K chain."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kernels'))
from tile_codegen import Program


M,N,K = 32,32,512
A,B,SA,SB = 0x100000,0x200000,0x300000,0x400000
B8,OUT = 0x500000,0x28000
PARTIAL,ACC = 0x600000,0x610000


def vectors(seed, panels, valid_rows):
    rng = np.random.default_rng(seed)
    a_raw = rng.integers(0,16,(panels,M,K),dtype=np.uint8)
    b_raw = rng.integers(0,16,(panels,K,N),dtype=np.uint8)
    a_raw[:,valid_rows:] = 0
    a_scale = rng.integers(125,130,(panels,M,K//32),dtype=np.uint8)
    b_scale = rng.integers(125,130,(panels,N,K//32),dtype=np.uint8)
    magnitudes = np.array([0,.5,1,1.5,2,3,4,6],np.float32)
    fp8_codes = np.array([0,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c],np.uint8)
    a8 = fp8_codes[a_raw%8] | ((a_raw&8)<<4)
    b4 = b_raw[:,:,::2] | (b_raw[:,:,1::2]<<4)
    a = magnitudes[a_raw%8]*(1-2*(a_raw>=8).astype(np.float32))*np.exp2(a_scale.astype(np.int16)-127).repeat(32,axis=2)
    b = magnitudes[b_raw%8]*(1-2*(b_raw>=8).astype(np.float32))*np.exp2(b_scale.astype(np.int16)-127).repeat(32,axis=2).transpose(0,2,1)
    a16 = (a.astype('<f4').view('<u4')>>16).astype('<u2')
    b16 = (b.astype('<f4').view('<u4')>>16).astype('<u2')
    oracle = np.sum(a.astype('<f8') @ b.astype('<f8'),axis=0).astype('<f4').tobytes()
    return dict(a8=a8,b4=b4,sa=a_scale,sb=b_scale,a16=a16,b16=b16),oracle


def assemble(p, panels, mx, accumulator):
    size = p.capacity(M,N,4,21)
    for panel in range(panels):
        accumulate = panel>0 and accumulator!='vec'
        prior = ACC + ((panel-1)%2)*4096
        target = OUT if panel==panels-1 else ACC + (panel%2)*4096
        if mx:
            for start in range(0,K,32):
                p.convert_matrix(B+panel*K*N//2+start*N//2,B8+start*N,32,N,11,7,.5,1,source_stride=N//2)
            p.memory_barrier()
            if accumulate and accumulator=='sram-cube':
                p.load(prior,M,N,layout=21)
            p.load(A+panel*M*K,M,K,7,1,layout=21)
            p.load(SA+panel*M*(K//32),M,K//32,13,1,layout=21)
            p.load(B8,K,N,7,1,layout=23)
            p.load(SB+panel*N*(K//32),N,K//32,13,1,layout=21)
            p.word((7<<27)|(0x0631181 if accumulate else 0x0431181),
                   'TMATMULMX.ACC' if accumulate else 'TMATMULMX')
        else:
            if accumulate and accumulator=='sram-cube':
                p.load(prior,M,N,layout=21)
            p.load(A+panel*M*K*2,M,K,5,2,layout=21)
            p.load(B+panel*K*N*2,K,N,5,2,layout=23)
            p.word((5<<27)|(0x231181 if accumulate else 0x31181),'TMATMUL.ACC' if accumulate else 'TMATMUL')
        control = ((2 if panel else 0) | (1 if panel+1<panels else 0)) if accumulator=='internal' else 0
        p.word(((7 if mx else 5)<<20)|0x1023|(control<<27),'B.DATR RHS and accumulator')
        p.dims(M,N,K)
        if mx:
            if accumulate:
                c = 4 if accumulator=='sram-cube' else 16
                p.word((c<<20)|(3<<26)|0x4213,'B.IOT accumulator and A')
                p.word((2<<20)|(1<<26)|0x4213,'B.IOT ScaleA and B')
                p.binder(size,source0=0,destination=1)
            else:
                p.word(0x08304213,'B.IOT A and ScaleA')
                p.binder(size,source0=1,source1=0,destination=1)
        elif accumulate:
            c = 2 if accumulator=='sram-cube' else 16
            p.word(0x04004213|(c<<20),'B.IOT accumulator and A')
            p.binder(size,source0=0,destination=1)
        else:
            p.binder(size,source0=1,source1=0,destination=1)
        p.end()
        if accumulator=='vec':
            p.store(PARTIAL if panel else target,M,N,layout=24)
            p.memory_barrier()
            if panel:
                p.binary('add',prior,PARTIAL,target,M,N)
        if accumulator=='sram-cube':
            p.store(target,M,N,layout=24)
        p.memory_barrier()
    if accumulator in ('internal','cell'):
        p.store(OUT,M,N,layout=24)
    p.finish()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    operands,oracle = vectors(args.seed,args.panels,args.valid_rows)
    results = []
    binary = args.ssm/'bin'/'wse_ssm_probe_event_vec_v3'
    for mx in (False,True):
        mode = 'mx' if mx else 'bf16_expanded'
        case = args.output/mode
        bundle = case/'bundle'
        core = bundle/'core0'
        core.mkdir(parents=True)
        stored = [('a8',A),('b4',B),('sa',SA),('sb',SB)] if mx else [('a16',A),('b16',B)]
        for name,_ in stored:
            (core/f'{name}.bin').write_bytes(operands[name].tobytes())
        (core/'initial_memory.tsv').write_text(''.join(f'{address} {name}.bin\n' for name,address in stored))
        (core/'expected.bin').write_bytes(oracle)
        (core/'output_address.txt').write_text(f'{OUT}\n')
        (bundle/'runtime.txt').write_text('scope expert_mx_chain\nmax_cycles 800000\ntick_limit 32000001\n')
        code = Program(args.ssm)
        assemble(code,args.panels,mx,args.accumulator)
        code.save(core)
        cmd = [str(binary),str(bundle),str(case/'execution'),'0','1','1','cycle']
        with (case/'run.log').open('w') as log:
            trace_env = dict(GFSIM_CORE_TRACE_PREFIX=str(case/'pipe'),GFSIM_CORE_TRACE_IDS='0',
                             GFSIM_CORE_TRACE_WINDOW='0:800000') if args.trace else {}
            status = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=120,
                                    env=dict(os.environ,**trace_env)).returncode
        out = case/'execution.core0.output.bin'
        exact = not status and out.read_bytes()==oracle
        result = dict(mode=mode,returncode=status,numeric_exact=exact,seed=args.seed,
                      valid_rows=args.valid_rows,shape=[M,N,K*args.panels],panels=args.panels,
                      accumulator=args.accumulator,argv=cmd,elf_sha256=digest(core/'kernel.elf'),probe_sha256=digest(binary),
                      oracle_sha256=digest(core/'expected.bin'))
        if exact:
            result['execution'] = json.loads((case/'execution.summary.json').read_text())
            trace = case/'pipe.core0.swimlane.json'
            if trace.exists():
                result['trace_sha256'] = digest(trace)
        results.append(result)
        print(json.dumps(result),flush=True)
    (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    return all(r['numeric_exact'] for r in results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssm',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--panels',choices=(1,2,10),type=int,required=True)
    parser.add_argument('--seed',type=int,default=1017)
    parser.add_argument('--valid-rows',choices=(1,19,32),type=int,default=32)
    parser.add_argument('--accumulator',choices=('vec','cell','internal','sram-cube'),default='vec')
    parser.add_argument('--trace',action='store_true')
    raise SystemExit(not run(parser.parse_args()))
