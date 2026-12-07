"""One-core BF16 M32/N64/K128 BlockISA accumulator-chain witness."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kernels'))
from tile_codegen import Program


def run(ssm, root, panels, cellreg, fence):
    case = root/f'k{panels*128}'
    bundle = case/'bundle'
    core = bundle/'core0'
    core.mkdir(parents=True)
    seed = 1017
    m,n,k = 32,64,128
    rng = np.random.default_rng(seed)
    a = rng.integers(-7,8,(panels,m,k)).astype('<f4')/8
    b = rng.integers(-7,8,(panels,k,n)).astype('<f4')/8
    left,right,out = 0x100000,0x300000,0x23000
    (core/'a.bin').write_bytes((a.view('<u4')>>16).astype('<u2').tobytes())
    (core/'b.bin').write_bytes((b.view('<u4')>>16).astype('<u2').tobytes())
    (core/'expected.bin').write_bytes(np.sum(a.astype('f8')@b.astype('f8'),axis=0).astype('<f4').tobytes())
    (core/'initial_memory.tsv').write_text(f'{left} a.bin\n{right} b.bin\n')
    (core/'output_address.txt').write_text(f'{out}\n')
    (bundle/'runtime.txt').write_text('scope resident_acc\nmax_cycles 2000000\ntick_limit 80000001\n')
    code = Program(ssm)
    for panel in range(panels):
        code.load(left+panel*m*k*2,m,k,dtype=5,element_bytes=2,layout=21)
        code.load(right+panel*n*k*2,k,n,dtype=5,element_bytes=2,layout=23)
        # v058_cube_single.S uses two B.IOT carriers for ACC's C/A/B inputs.
        # Binding C to U#1 chains prior outputs without a TSTORE/TLOAD pair.
        code.word((5<<27)|(0x231181 if panel else 0x31181),'TMATMUL.ACC' if panel else 'TMATMUL')
        cctrl = 0 if cellreg else (2 if panel else 0) | (1 if panel+1<panels else 0)
        code.word(0x00501023|(cctrl<<27),'B.DATR BF16 accumulator control')
        code.dims(m,n,k)
        capacity = code.capacity(m,n,4,21)
        if panel:
            code.word(0x04004213|(16<<20),'B.IOT C=U#1, A=T#2, no destination')
            code.binder(capacity,source0=0,destination=1)
        else:
            code.binder(capacity,source0=1,source1=0,destination=1)
        code.end()
        if fence:
            code.memory_barrier()
    code.store(out,m,n,layout=24)
    code.finish()
    code.save(core)
    cmd = [str(ssm/'bin/wse_ssm_probe'),str(bundle),str(case/'execution'),'0','1','1']
    with (case/'run.log').open('w') as log:
        rc = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,
                            env=dict(os.environ,CUBC_DEBUG_ACCID='1'),timeout=180).returncode
    text = (case/'run.log').read_text()
    result = dict(m=m,n=n,k=k*panels,panels=panels,seed=seed,argv=cmd,returncode=rc,cellreg=cellreg,fence=fence,
                  exact_output=rc==0,internal_chain_heads=text.count('[ACCID] HEADREG'),
                  internal_chain_mids=text.count('[ACCID] MIDREG'))
    (case/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return rc == 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ssm',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--panels',type=int,nargs='+',default=[2,18,40])
    p.add_argument('--cellreg',action='store_true')
    p.add_argument('--fence',action='store_true')
    args=p.parse_args()
    results=[run(args.ssm.resolve(),args.output.resolve(),n,args.cellreg,args.fence) for n in args.panels]
    raise SystemExit(not all(results))
