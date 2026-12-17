"""SSM BF16 online attention. Real Cube -> Vec -> Cube dependencies, no score spill."""
import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pe4_native import VectorProbe, INPUT, observe, save

STRIDE = 1 << 20
OUT = 0x500000
DELTA = 4*STRIDE


class Flash(VectorProbe):
    def immediate(self, reg, value):
        super().immediate(reg, value)
        if reg in (11, 13):
            self.emit('OP_ADD', RegDst=reg, SrcL=reg, SrcR=8)

    def start(self, pes):
        self.tags = [[], [], [], []]
        self.offset = 0
        self.emit('OP_BSTART_SYS')
        self.emit('OP_SSRGET', RegDst=9, SSR_ID=0x0802)
        self.emit('OP_SLLI', RegDst=8, SrcL=9, shamt=20)
        self.end()
        if pes in (2, 3):
            self.scalar()
            self.immediate(10, pes)
            self.end()
            self.guard = len(self.code)
            self.emit('OP_BSTART_SPLIT_COND', simm25=0)
            self.emit('OP_SETC_GE', SrcL=9, SrcR=10)
            self.end()

    def tag(self, name):
        for queue, tags in enumerate(self.tags):
            if name in tags:
                return queue*16+tags.index(name)
        raise ValueError(name)

    def add(self, name, queue):
        for tags in self.tags:
            if name in tags:
                tags[tags.index(name)] = None
        self.tags[queue].insert(0, name)
        del self.tags[queue][16:]

    def operand(self, name, m, n, rhs=False):
        self.load(INPUT+self.offset, m, n, 5, 2, layout=23 if rhs else 21, destination=0)
        self.offset += m*n*2
        self.add(name, 0)

    def bind(self, name, cols, x, y=None, queue=1, width=4):
        self.binder(self.capacity(32, cols, width, 21), source0=self.tag(x),
                    source1=None if y is None else self.tag(y), destination=queue)
        self.end()
        self.add(name, queue)

    def cube(self, name, n, k, x, y):
        self.word(0x28031181, 'TMATMUL')
        self.word(0x501023, 'BF16')
        self.dims(32, n, k)
        self.bind(name, n, x, y, queue=3 if name=='out' else 1)

    def vec(self, name, op, n, x, y=None, queue=1):
        words = dict(scale=0x0A219181, maximum=0x0C119181, sub=0x08119181,
                     exp=0x09219181, sum=0x0C019181, mul=0x08219181, add=0x08019181,
                     max=0x08B19181, rowsub=0x0C619181, rowmul=0x0C719181, inv=0x09419181)
        self.word(words[op], op)
        self.word(0x01F01023 | (29 << 7), 'CUBE_M32')
        self.dims(n, 32, n)
        if op == 'scale':
            self.emit('OP_BIOR', RegDst=0, RegSrc0=20, RegSrc1=0, RegSrc2=0)
        self.bind(name, 1 if op in ('sum', 'maximum') else n, x, y, queue)

    def block(self, i, d, n, v):
        first = i == 0
        self.cube('score', n, d, 'q', f'k{i}')
        self.scalar()
        self.immediate(20, struct.unpack('<I', struct.pack('<f', math.log2(math.e)/math.sqrt(d)))[0])
        self.end()
        self.vec('s', 'scale', n, 'score')
        maximum = 'm0' if first else 'local'
        self.vec(maximum, 'maximum', n, 's', queue=2)
        if not first:
            maximum = 'm1' if self.previous == 'm0' else 'm0'
            self.vec(maximum, 'max', 1, 'local', self.previous, queue=2)
            self.vec('diff', 'sub', 1, self.previous, maximum)
            self.vec('alpha', 'exp', 1, 'diff')
            self.vec('oldsum', 'mul', 1, 'den', 'alpha')
            self.vec('oldout', 'rowmul', v, 'out', 'alpha', queue=3)
        self.previous = maximum
        self.vec('shift', 'rowsub', n, 's', maximum)
        self.vec('exp', 'exp', n, 'shift')
        self.vec('den' if first else 'partden', 'sum', n, 'exp', queue=2)
        if not first:
            self.vec('den', 'add', 1, 'oldsum', 'partden', queue=2)
        self.word(0x09B19181, 'TCVT')
        self.word(0x501023, 'BF16')
        self.emit('OP_B_DIM_LB0', RegSrc=0, uimm17=n)
        self.emit('OP_B_DIM_LB1', RegSrc=0, uimm17=32)
        self.bind('prob', n, 'exp', width=2)
        self.cube('out' if first else 'pv', v, n, 'prob', f'v{i}')
        if not first:
            self.vec('out', 'add', v, 'oldout', 'pv', queue=3)


def pack(x):
    return (x.astype('<f4').view('<u4') >> 16).astype('<u2').tobytes()


def bf(x):
    bits = x.astype('<f4').view('<u4')
    return ((bits+32767+((bits >> 16) & 1)) & np.uint32(0xffff0000)).view('<f4').astype('d')


def image(ssm, folder, pes, rows, d, n, v, blocks, seed):
    p = Flash(ssm)
    p.start(pes)
    p.operand('q',32,d)
    for i in range(blocks):
        p.operand(f'k{i}',d,n,True)
        p.operand(f'v{i}',n,v,True)
    p.memory_barrier()
    for i in range(blocks):
        p.block(i, d, n, v)
    p.vec('recip', 'inv', 1, 'den')
    p.vec('final', 'rowmul', v, 'out', 'recip')
    p.store(OUT, 32, v, layout=24, source=p.tag('final'))
    p.scalar()
    p.immediate(13, OUT)
    p.end()
    observe(p, 32*v*4, delta=DELTA)
    if pes in (2, 3):
        finish = len(p.code)
        p.finish()
        p.code[p.guard:p.guard+4] = p.encoder._encode(
            p.forms['OP_BSTART_SPLIT_COND'], {'simm25': (finish-p.guard)//2})
    rng = np.random.default_rng(seed)
    inputs, refs = bytearray(), []
    assert p.offset <= STRIDE
    for pe in range(pes):
        def rand(m, k):
            return rng.integers(-16, 17, (m,k))/16.
        q = rand(32, d)
        q[rows:] = 0
        ks, vs = rand(n*blocks, d), rand(n*blocks, v)
        data = bytearray()
        den = out = 0.
        maximum = -np.inf
        for i in range(blocks):
            k, val = ks[i*n:(i+1)*n], vs[i*n:(i+1)*n]
            if not i:
                data += pack(q)
            data += pack(k.T)
            data += pack(val)
            logits = (q @ k.T)/math.sqrt(d)
            new = np.maximum(maximum, logits.max(axis=1, keepdims=True))
            alpha = np.exp(maximum-new)
            prob = np.exp(logits-new)
            den = den*alpha + prob.sum(axis=1, keepdims=True)
            out = out*alpha + bf(prob) @ val
            maximum = new
        scores = (q @ ks.T)/math.sqrt(d)
        probs = np.exp(scores-scores.max(axis=1, keepdims=True))
        refs.append((out/den, (probs/probs.sum(axis=1, keepdims=True)) @ vs))
        assert len(data) == p.offset
        inputs += data.ljust(STRIDE, b'\0') if pe+1 < pes else data
    return save(p, inputs, folder), refs


def run(job):
    binary, folder, pes, rows, d, n, v, blocks, seed = job
    row = dict(case=folder.name, pes=pes, rows=rows, d=d, n=n, v=v, blocks=blocks, seed=seed)
    try:
        ssm = binary.parents[1]
        elf, refs = image(ssm, folder, pes, rows, d, n, v, blocks, seed)
        dest, trace = folder/'out.bin', folder/'trace.json'
        size = 32*v*4
        cmd = [str(binary), '-f', str(elf), '--conf', 'fourpe', '--test-finisher', 'true',
               '--dump-memory', f'{OUT+DELTA:#x}:{STRIDE*(pes-1)+size}:{dest}',
               '--swimlane', '1', '--swimfile', str(trace), '-m', '300000', '-s',
               'core.soc_enable=false', 'core.soc_random=false', 'core.soc_default_latency=30']
        if pes == 1:
            cmd.extend(['core.threadCount=1','core.cube_core_num=1','core.vec_core_num=1','fourpe.pe_cluster_enable=false'])
        row.update(elf=hashlib.sha256(elf.read_bytes()).hexdigest(), cmd=cmd)
        with (folder/'log').open('w') as log:
            subprocess.run(cmd, cwd=ssm, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=220)
        raw = dest.read_bytes()
        errors, dense, absolute = [], [], []
        for pe, (ref, direct) in enumerate(refs):
            result = np.frombuffer(raw, '<f4', 32*v, STRIDE*pe).reshape(32,v)
            assert np.isfinite(result).all()
            def rel(a,b):
                return float(np.linalg.norm((a-b)[:rows])/np.linalg.norm(b[:rows]))
            errors.append(rel(result,ref))
            dense.append(rel(result,direct))
            absolute.append(float(abs(result-ref).max()))
        row.update(errors=errors, dense=dense, absolute=absolute,
                   numeric=max(errors)<.005 and max(dense)<.01 and max(absolute)<.003)
        events=json.loads(trace.read_bytes())['traceEvents']
        tracks={(e['pid'],e['tid']):e['args']['name'] for e in events if e['name']=='thread_name'}
        spans=[]
        for e in events:
            if e['ph']!='X':
                continue
            track=tracks.get((e['pid'],e['tid']),'')
            if ((track.startswith('TLSU_') and any(s in e['name'] for s in ('TLOAD','TSTORE')))
                    or (track.startswith('VECTOR_') and '_SLOT' in track)
                    or (track.startswith('CUBE_') and 'BUF' in track and 'TMATMUL' in e['name'])):
                stid = int(re.search(r'STID(\d+)',e['args']['block-hint'])[1])
                spans.append([track, e['name'], e['ts'], e['dur'], stid])
        row.update(events=spans)
        assert {a[4] for a in spans} == set(range(pes))
    except Exception as exc:
        row['error']=repr(exc)
    print(folder.name, row.get('numeric'), row.get('errors',row.get('error')), flush=True)
    return row


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('binary',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--shapes',nargs='+',required=True,help='rows,d,n,v,blocks')
    parser.add_argument('--pes',nargs='+',type=int,default=[1,4])
    parser.add_argument('--seed',type=int,default=1017)
    parser.add_argument('--jobs',type=int,default=6)
    args=parser.parse_args()
    binary=args.binary.resolve()
    folder=args.folder.resolve()
    folder.mkdir(parents=True)
    jobs=[]
    for shape in args.shapes:
        dims=tuple(map(int,shape.split(',')))
        rows,d,n,v,b=dims
        assert rows in (8,32) and d in (64,128,256,512) and n in (16,32,64)
        assert v in (32,64,128) and 1<=b<=7
        assert all(pe in (1,2,3,4) for pe in args.pes)
        for pe in args.pes:
            jobs.append((binary,folder/(shape+'_'+str(pe)),pe,*dims,args.seed))
    data=dict(binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
              generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),samples=[])
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in pool.map(run,jobs):
            data['samples'].append(r)
            (folder/'samples.json').write_text(json.dumps(data,indent=1))
