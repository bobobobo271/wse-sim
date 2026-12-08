"""Measure a routed M32 gate/up projection through an exact FP32 K chain."""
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


M = 32
A,B,SA,SB = 0x100000,0x200000,0x300000,0x400000
B8,OUT = 0x500000,0x28000
PARTIAL,ACC = 0x600000,0x610000


def vectors(seed, panels, valid_rows, cols, panel_k=512, dense_e4m3=False, tile_rows=M):
    K = panel_k
    rng = np.random.default_rng(seed)
    # Generate the same logical A/B/scale arrays for every tested partition.
    # The K512 layout retains the original probe's random stream.
    base_panels = panels*K//512
    a_raw = rng.integers(0,16,(base_panels,M,512),dtype=np.uint8)
    b_raw = rng.integers(0,16,(base_panels,512,cols),dtype=np.uint8).reshape(panels,K,cols)
    a_raw[:,valid_rows:] = 0
    a_scale = rng.integers(125,130,(base_panels,M,16),dtype=np.uint8)
    b_scale = rng.integers(125,130,(base_panels,cols,16),dtype=np.uint8)
    if K != 512:
        a_raw = a_raw.transpose(1,0,2).reshape(M,panels,K).transpose(1,0,2)
        a_scale = a_scale.transpose(1,0,2).reshape(M,panels,K//32).transpose(1,0,2)
        b_scale = b_scale.transpose(1,0,2).reshape(cols,panels,K//32).transpose(1,0,2)
    magnitudes = np.array([0,.5,1,1.5,2,3,4,6],np.float32)
    fp8_codes = np.array([0,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c],np.uint8)
    a8 = fp8_codes[a_raw%8] | ((a_raw&8)<<4)
    b4 = b_raw[:,:,::2] | (b_raw[:,:,1::2]<<4)
    a = magnitudes[a_raw%8]*(1-2*(a_raw>=8).astype(np.float32))
    if dense_e4m3:
        # All E4M3 mantissas, with restricted exponents so the exact FP32
        # reference does not depend on how the K reduction is associated.
        code = rng.integers(0,32,a_raw.shape,dtype=np.uint8)
        a8 = (0x38+(code&15)) | ((code&16)<<3)
        a8[:,valid_rows:] = 0
        a = np.ldexp(1+(a8&7).astype(np.float32)/8,((a8>>3)&15).astype(np.int16)-7)
        a = np.where(a8&128,-a,a)
        a[a8==0] = 0
    a *= np.exp2(a_scale.astype(np.int16)-127).repeat(32,axis=2)
    b = magnitudes[b_raw%8]*(1-2*(b_raw>=8).astype(np.float32))*np.exp2(b_scale.astype(np.int16)-127).repeat(32,axis=2).transpose(0,2,1)
    a,a8,a_scale = a[:,:tile_rows],a8[:,:tile_rows],a_scale[:,:tile_rows]
    a16 = (a.astype('<f4').view('<u4')>>16).astype('<u2')
    b16 = (b.astype('<f4').view('<u4')>>16).astype('<u2')
    oracle = np.sum(a.astype('<f8') @ b.astype('<f8'),axis=0).astype('<f4').tobytes()
    return dict(a8=a8,b4=b4,sa=a_scale,sb=b_scale,a16=a16,b16=b16),oracle


def assemble(p, panels, mx, accumulator, cols, panel_k=512, packed_rhs=False, tile_rows=M):
    K = panel_k
    layout = 22 if tile_rows<=16 else 21
    output_layout = 25 if layout==22 else 24
    rhs_dtype = (11 if packed_rhs else 7) if mx else 5
    size = p.capacity(tile_rows,cols,4,layout)
    for panel in range(panels):
        accumulate = panel>0 and accumulator!='vec'
        prior = ACC + ((panel-1)%2)*size
        target = OUT if panel==panels-1 else ACC + (panel%2)*size
        if mx:
            if not packed_rhs:
                for start in range(0,K,32):
                    p.convert_matrix(B+panel*K*cols//2+start*cols//2,B8+start*cols,32,cols,11,7,.5,1,source_stride=cols//2)
                p.memory_barrier()
            if accumulate and accumulator=='sram-cube':
                p.load(prior,tile_rows,cols,layout=layout)
            p.load(A+panel*tile_rows*K,tile_rows,K,7,1,layout=layout)
            p.load(SA+panel*tile_rows*(K//32),tile_rows,K//32,13,1,layout=layout)
            if packed_rhs:
                p.load(B+panel*K*cols//2,K,cols,rhs_dtype,.5,layout=23)
            else:
                p.load(B8,K,cols,rhs_dtype,1,layout=23)
            p.load(SB+panel*cols*(K//32),cols,K//32,13,1,layout=layout)
            p.word((7<<27)|(0x0631181 if accumulate else 0x0431181),
                   'TMATMULMX.ACC' if accumulate else 'TMATMULMX')
        else:
            if accumulate and accumulator=='sram-cube':
                p.load(prior,tile_rows,cols,layout=layout)
            p.load(A+panel*tile_rows*K*2,tile_rows,K,5,2,layout=layout)
            p.load(B+panel*K*cols*2,K,cols,5,2,layout=23)
            p.word((5<<27)|(0x231181 if accumulate else 0x31181),'TMATMUL.ACC' if accumulate else 'TMATMUL')
        control = ((2 if panel else 0) | (1 if panel+1<panels else 0)) if accumulator=='internal' else 0
        p.word((rhs_dtype<<20)|0x1023|(control<<27),'B.DATR RHS and accumulator')
        p.dims(tile_rows,cols,K)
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
            p.store(PARTIAL if panel else target,tile_rows,cols,layout=output_layout)
            p.memory_barrier()
            if panel:
                p.binary('add',prior,PARTIAL,target,tile_rows,cols)
        if accumulator=='sram-cube':
            p.store(target,tile_rows,cols,layout=output_layout)
        p.memory_barrier()
    if accumulator in ('internal','cell'):
        p.store(OUT,tile_rows,cols,layout=output_layout)
    p.finish()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    operands,oracle = vectors(args.seed,args.panels,args.valid_rows,args.cols,args.panel_k,args.dense_e4m3,args.tile_rows)
    results = []
    binary = args.binary or args.ssm/'bin'/'wse_ssm_probe_event_vec_v3'
    for mx in (False,True):
        mode = 'mx' if mx else 'bf16_expanded'
        if args.mode != 'both' and mode != args.mode:
            continue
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
        (bundle/'runtime.txt').write_text(
            f'scope expert_mx_chain\nmax_cycles {args.max_cycles}\ntick_limit {40*args.max_cycles+1}\n')
        code = Program(args.ssm)
        assemble(code,args.panels,mx,args.accumulator,args.cols,args.panel_k,args.packed_rhs,args.tile_rows)
        code.save(core)
        cmd = [str(binary),str(bundle),str(case/'execution'),'0','1','1','cycle']
        with (case/'run.log').open('w') as log:
            trace_env = dict(GFSIM_CORE_TRACE_PREFIX=str(case/'pipe'),GFSIM_CORE_TRACE_IDS='0',
                             GFSIM_CORE_TRACE_WINDOW=f'0:{args.max_cycles}') if args.trace else {}
            status = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=120,
                                    env=dict(os.environ,**trace_env)).returncode
        out = case/'execution.core0.output.bin'
        exact = not status and out.exists() and out.read_bytes()==oracle
        result = dict(mode=mode,returncode=status,numeric_exact=exact,seed=args.seed,
                      valid_rows=args.valid_rows,shape=[args.tile_rows,args.cols,args.panel_k*args.panels],
                      panels=args.panels,panel_k=args.panel_k,packed_rhs=mx and args.packed_rhs,
                      dense_e4m3=args.dense_e4m3,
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
    parser.add_argument('--binary',type=Path,help='Use an independently built gfsim_core probe')
    parser.add_argument('--packed-rhs',action='store_true',help='Load packed E2M1 RHS directly into an N8 tile')
    parser.add_argument('--dense-e4m3',action='store_true',help='Exercise all three activation mantissa bits')
    parser.add_argument('--panels',choices=(1,2,5,10),type=int,required=True)
    parser.add_argument('--panel-k',choices=(512,1024),type=int,default=512)
    parser.add_argument('--cols',choices=(16,32,64),type=int,default=32)
    parser.add_argument('--mode',choices=('both','bf16_expanded','mx'),default='both')
    parser.add_argument('--seed',type=int,default=1017)
    parser.add_argument('--tile-rows',choices=(16,32),type=int,default=32)
    parser.add_argument('--valid-rows',type=int,default=32)
    parser.add_argument('--accumulator',choices=('vec','cell','internal','sram-cube'),default='vec')
    parser.add_argument('--trace',action='store_true')
    parser.add_argument('--max-cycles',type=int,default=800000)
    args = parser.parse_args()
    if args.max_cycles<=0:
        parser.error('--max-cycles must be positive')
    if not 1<=args.valid_rows<=args.tile_rows:
        parser.error('--valid-rows must fit the selected physical tile')
    if args.tile_rows==16 and args.mode!='bf16_expanded':
        parser.error('M16 is enabled only for the BF16 chain')
    element_bytes = 1 if args.mode == 'mx' else 2
    if max(args.tile_rows,args.cols)*args.panel_k*element_bytes>65536:
        parser.error('each loaded matrix operand must fit a 64 KiB Local Tile')
    raise SystemExit(not run(args))
