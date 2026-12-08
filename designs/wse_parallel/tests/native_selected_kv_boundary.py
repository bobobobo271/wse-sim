"""Verify ordered SWA/selected KV boundary copies on native SSM."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kernels'))
from tile_codegen import Program


WIDTH = 512
ROW_BYTES = WIDTH*2
WINDOW_TAIL = 4
BOUNDARY_ROWS = 128
OUT, SWA, SELECTED = 0x28000, 0x100000, 0x200000
PROBABILITIES, PRODUCT = 0x300000, 0x48000


def assemble(code,reuse,av_check):
    destination = OUT
    spans = ((SWA,WINDOW_TAIL),)
    if not reuse:
        spans += ((SELECTED,BOUNDARY_ROWS-WINDOW_TAIL),)
    for source,rows in spans:
        for start in range(0,rows,32):
            count = min(32,rows-start)
            code.load(source+start*ROW_BYTES,count,WIDTH,5,2,layout=0)
            code.store(destination,count,WIDTH,5,2,layout=0,source=0)
            destination += count*ROW_BYTES
    code.memory_barrier()
    if av_check:
        code.matmul(PROBABILITIES,OUT,PRODUCT,8,64,BOUNDARY_ROWS,5,2,b_stride=ROW_BYTES)
        code.memory_barrier()
    code.finish()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(args):
    out = args.output.resolve()
    bundle = out/'bundle'
    core = bundle/'core0'
    core.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(args.seed)
    q = rng.integers(-63,64,(BOUNDARY_ROWS,WIDTH)).astype('<f4')/32
    bits = (q.view('<u4')>>16).astype('<u2')
    (core/'swa_tail.bin').write_bytes(bits[:WINDOW_TAIL].tobytes())
    (core/'selected_head.bin').write_bytes(bits[WINDOW_TAIL:].tobytes())
    cached_at = OUT+WINDOW_TAIL*ROW_BYTES if args.reuse else SELECTED
    initializer = f'{SWA} swa_tail.bin\n{cached_at} selected_head.bin\n'
    if args.av_check:
        probs = rng.integers(0,33,(8,BOUNDARY_ROWS)).astype('<f4')/64
        prob_bits = (probs.view('<u4')>>16).astype('<u2')
        (core/'probs.bin').write_bytes(prob_bits.tobytes())
        initializer += f'{PROBABILITIES} probs.bin\n'
        expected = (probs.astype('<f8')@q[:,:64].astype('<f8')).astype('<f4').tobytes()
    else:
        expected = bits.tobytes()
    (core/'initial_memory.tsv').write_text(initializer)
    (core/'expected.bin').write_bytes(expected)
    (core/'output_address.txt').write_text(f'{PRODUCT if args.av_check else OUT}\n')
    (bundle/'runtime.txt').write_text('scope selected_kv_boundary\nmax_cycles 200000\ntick_limit 8000001\n')
    code = Program(args.ssm.resolve())
    assemble(code,args.reuse,args.av_check)
    code.save(core)
    binary = args.ssm.resolve()/'bin/wse_ssm_probe_event_vec_v3'
    command = [str(binary),str(bundle),str(out/'execution'),str(args.latency_ticks),'1','1','cycle']
    with (out/'run.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    status = json.loads((out/'execution.summary.json').read_bytes())
    output = (out/'execution.core0.output.bin').read_bytes()
    assert output==expected and status['numeric_equal'] and status['drained']
    assert status['sent']==status['received'] and not status['stop_code']
    assert status['retired_blocks'] and status['retired_insts']
    record = dict(shape=[BOUNDARY_ROWS,WIDTH],order=['swa_tail','selected_head'],
                  rows=[WINDOW_TAIL,BOUNDARY_ROWS-WINDOW_TAIL],seed=args.seed,reused=args.reuse,
                  latency_ticks=args.latency_ticks,av_check=args.av_check,
                  command=command,elf_sha256=sha((core/'kernel.elf').read_bytes()),
                  expected_sha256=sha(expected),output_sha256=sha(output),
                  probe_sha256=sha(binary.read_bytes()),execution=status)
    (out/'verification.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ssm',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=1017)
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--latency-ticks',type=int,choices=(0,660),default=0)
    p.add_argument('--av-check',action='store_true')
    run(p.parse_args())
