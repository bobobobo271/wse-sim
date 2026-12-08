"""Run the 32×160 BF16 mHC square-sum shard with a real SSM core."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kernels'))
from tile_codegen import Program


ROWS, WIDTH = 32, 160
PARTS = ((0x100000,0x130000,128),(0x200000,0x230000,32))
OUTPUT = 0x28000


def assemble(code):
    for source,subtotal,width in PARTS:
        code.load(source,ROWS,width,5,2,layout=21)
        code.word((5<<27)|0x01B19181,'TCVT BF16 to FP32')
        code.word(0x00101023,'B.DATR FP32')
        code.emit('OP_B_DIM_LB0',RegSrc=0,uimm17=width)
        code.emit('OP_B_DIM_LB1',RegSrc=0,uimm17=ROWS)
        code.binder(code.capacity(ROWS,width,4,21),source0=0)
        code.end()
        # Forward the widened tile and then the squared tile through TileReg.
        code.word(0x08219181,'TMUL FP32 square in TileReg')
        code.dims(width,ROWS,width)
        code.binder(code.capacity(ROWS,width,4,21),source0=0,source1=0)
        code.end()
        code.word(0x0C019181,'TROWSUM FP32')
        code.dims(width,ROWS,width)
        code.binder(code.capacity(ROWS,1,4,21),source0=0)
        code.end()
        code.store(subtotal,ROWS,1,layout=24,source=0)
        code.memory_barrier()
    code.binary('add',PARTS[0][1],PARTS[1][1],OUTPUT,1,ROWS)
    code.finish()


def run(args):
    out = args.output.resolve()
    bundle = out/'bundle'
    core = bundle/'core0'
    core.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    x = rng.integers(-61,62,(ROWS,WIDTH)).astype('<f4')/32
    x[args.valid_rows:] = 0
    raw = (x.view('<u4')>>16).astype('<u2')
    expected = np.sum(np.square(x,dtype='<f8'),axis=1).astype('<f4').tobytes()
    addresses = []
    start = 0
    for i,(source,_,width) in enumerate(PARTS):
        name = f'shard_{i}.bin'
        (core/name).write_bytes(raw[:,start:start+width].tobytes())
        addresses.append(f'{source} {name}\n')
        start += width
    (core/'initial_memory.tsv').write_text(''.join(addresses))
    (core/'expected.bin').write_bytes(expected)
    (core/'output_address.txt').write_text(f'{OUTPUT}\n')
    (bundle/'runtime.txt').write_text('scope mhc_norm_shard\nmax_cycles 200000\ntick_limit 8000001\n')
    code = Program(args.ssm)
    assemble(code)
    code.save(core)
    binary = args.ssm.resolve()/'bin'/'wse_ssm_probe_event_vec_v3'
    command = [str(binary),str(bundle),str(out/'execution'),'0','1','1','cycle']
    env = dict(os.environ)
    if args.trace:
        env.update(GFSIM_CORE_TRACE_PREFIX=str(out/'pipe'),GFSIM_CORE_TRACE_IDS='0',
                   GFSIM_CORE_TRACE_WINDOW='0:200000')
    with (out/'run.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=120)
    status = json.loads((out/'execution.summary.json').read_text())
    output = (out/'execution.core0.output.bin').read_bytes()
    if (output != expected or not status['numeric_equal'] or not status['drained']
            or status['sent'] != status['received'] or not status['retired_blocks']):
        raise AssertionError('mHC norm output or retirement contract failed')
    result = dict(shape=[ROWS,WIDTH],valid_rows=args.valid_rows,seed=args.seed,argv=command,
                  input_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                  output_sha256=hashlib.sha256(output).hexdigest(),
                  expected_sha256=hashlib.sha256(expected).hexdigest(),
                  elf_sha256=hashlib.sha256((core/'kernel.elf').read_bytes()).hexdigest(),
                  probe_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),execution=status)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssm',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=1017)
    parser.add_argument('--valid-rows',type=int,choices=range(1,ROWS+1),default=19)
    parser.add_argument('--trace',action='store_true')
    run(parser.parse_args())
