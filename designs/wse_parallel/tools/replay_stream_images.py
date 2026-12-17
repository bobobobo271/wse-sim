"""Check that current sources emit byte-identical SSM input images for a report."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from ssm_expert_full import Panel, down
from ssm_stream import Stream, attention, save
from ssm_moe import expert


def verify(root, ssm):
    report=json.loads((root/'summary.json').read_text())
    assert hashlib.sha256((ssm/'bin/gfsim.original').read_bytes()).hexdigest()==report['binary']
    assert (ssm/'configs/fourpe.conf').read_bytes()==(root/'fourpe.conf').read_bytes()
    mismatches=[]
    for row in report['rows']:
        path=row['path']
        meta=json.loads((root/path/'result.json').read_text())
        seed=meta['seed']
        stage=row['stage']
        p=(Panel if stage in ('gate','down') else Stream)(ssm)
        p.start(4)
        if stage=='down':
            with np.load(root/'expert2/handoff.npz') as x:
                data,_=down(p,x['packed'],x['scales'],seed)
        elif stage=='fa':
            data,_,_=attention(p,row['k'],row['block'],128,seed,0)
        else:
            data=expert(p,row['k'],32,32,seed,0,gate_only=stage=='gate')[0]
        with tempfile.TemporaryDirectory() as folder:
            elf=save(p,data,Path(folder))
            if hashlib.sha256(elf.read_bytes()).hexdigest()!=meta['elf']:
                mismatches.append(path)
    print('images',len(report['rows']),'mismatches',mismatches)
    if mismatches:
        raise SystemExit(1)


if __name__=='__main__':
    verify(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
