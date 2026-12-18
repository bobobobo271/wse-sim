"""Routed expert through actual FP4 decode, MX matmuls and activation re-quantization."""
import math
import numpy as np
from ssm_fa import INPUT, OUT, STRIDE, bf

G8, U8, D8 = OUT+0x10000, OUT+0x40000, OUT+0x70000
ACT, SCALE = OUT+0x80000, OUT+0x81000
MAG = np.array([0,.5,1,1.5,2,3,4,6])
CODES = np.array([0,48,56,60,64,68,72,76],dtype='u1')


def e4m3(x):
    codes=np.arange(127)
    levels=np.where(codes<8,codes*2.**-9,(1+(codes%8)/8)*np.exp2(codes//8-7))
    high=np.minimum(np.searchsorted(levels,abs(x)),126)
    low=np.maximum(high-1,0)
    lo=abs(x)-levels[low]
    hi=levels[high]-abs(x)
    return np.copysign(levels[np.where((lo<hi)|((lo==hi)&(low%2==0)),low,high)],x)


def encode(rng,k,v,shared_seed=None):
    data=bytearray()
    def matrix(m,n,weight):
        codes=rng.integers(0,16,(m,n),dtype='u1')
        codes[codes==8]=0
        if weight:
            data.extend((codes[:,::2]+16*codes[:,1::2]).tobytes())
            scales=rng.integers(120,124,(n,m//32),dtype='u1')
        else:
            data.extend((CODES[codes%8]+((codes&8)<<4)).tobytes())
            scales=rng.integers(122,126,(m,n//32),dtype='u1')
        if not weight and k>512:
            data.clear()
            data.extend((CODES[codes%8]+((codes&8)<<4)).reshape(32,-1,512).transpose(1,0,2).tobytes())
        if k>512 and scales.shape[1]>16:
            data.extend(scales.reshape(32,-1,16).transpose(1,0,2).tobytes())
        else:
            data.extend(scales.tobytes())
        gain=np.exp2(scales.astype(int)-127).repeat(32,axis=1)
        return np.where(codes>=8,-1.,1.)*MAG[codes%8]*(gain.T if weight else gain)
    weights=rng
    if shared_seed is not None:
        rng=np.random.default_rng(shared_seed)
    x=matrix(32,k,False)
    rng=weights
    gate=x@matrix(k,32,True)
    up=x@matrix(k,32,True)
    down=matrix(32,v,True)
    y=bf(gate*up/(1+np.exp(-gate)))
    s=np.exp2(np.ceil(np.log2(np.maximum(abs(y).max(axis=1,keepdims=True),1e-4)/448)))
    return data,(e4m3(y/s)*s)@down,y@down,dict(gate=gate,up=up,act=y,norm=y/s,fp=e4m3(y/s),scale=s)


def expert(p,k,n,v,seed,offset,*,gate_only=False):
    assert k%32==0 and k<=5120 and n==32 and v==32
    a=INPUT
    sa=a+32*k
    g=sa+k
    sg=g+16*k
    u=sg+k
    su=u+16*k
    d=su+k
    sd=d+16*v
    def convert(address,out,length):
        for j in range(0,length,32):
            p.convert_matrix(address+16*j,out+32*j,32,32,11,7,.5,1,source_stride=16)
            p.add('w4',0)
            p.add('w8',0)
            if k in (3072,4096) and (j+32)%512 == 0:
                p.memory_barrier()
    def mx(name,x,sx,w,sw,length):
        p.load(x,32,length,7,1,layout=21)
        p.load(sx,32,length//32,13,1,layout=21)
        p.load(w,length,32,7,1,layout=23)
        p.load(sw,32,length//32,13,1,layout=21)
        for arg in ['x','sx','w','sw']:
            p.add(arg,0)
        p.word(0x38431181,'TMATMULMX')
        p.word(0x701023,'E4M3')
        p.dims(32,32,length)
        p.word(0x08304e13,'A and scale')
        p.bind(name,32,'w','sw',queue=3)
    convert(g,G8,k)
    convert(u,U8,k)
    if k == 2048:
        p.memory_barrier()
    if gate_only:
        # Re-issue the last Up tile before the projection fence.
        convert(u+16*(k-32),U8+32*(k-32),32)
    else:
        convert(d,D8,32)
    p.memory_barrier()
    def projection(label,w,sw):
        tile=min(512,k)
        assert k%tile==0
        for j in range(0,k,tile):
            mx(label if not j else 'delta',a+32*j,sa+j,w+32*j,sw+j,tile)
            if j:
                p.vec(label,'add',32,label,'delta',queue=3)
            if k == 2048:
                p.memory_barrier()
        if label=='gate' and k>512:
            p.store(OUT+0x85000,32,32,layout=24,source=p.tag('gate'))
            p.memory_barrier()
    projection('gate',G8,sg)
    projection('up',U8,su)
    if k>512:
        p.load(OUT+0x85000,32,32,layout=21,destination=3)
        p.add('gate',3)
    if offset in (1,2):
        old='gate' if offset==1 else 'up'
        p.tags[3][p.tags[3].index(old)]='final'
        p.finish_output(v)
        p.tags[3][p.tags[3].index('final')]=old
    p.scalar_op('neg','gate',32,-math.log2(math.e))
    p.vec('exp','exp',32,'neg')
    p.scalar_op('sum','exp',32,1.,0x0a019181)
    p.vec('inv','inv',32,'sum')
    p.vec('silu','mul',32,'gate','inv')
    p.vec('y','mul',32,'silu','up')
    p.cast('bf','y',32,1,5,2)
    p.cast('act','bf',32,5,1,4)
    if offset==3:
        p.tags[1][0]='final'
        p.finish_output(v)
        p.tags[1][0]='act'
    p.vec('sq','mul',32,'act','act')
    p.vec('peak2','maximum',32,'sq')
    p.word(0x09519181,'TSQRT')
    p.word(0x01F01023|(29<<7),'M32')
    p.dims(1,32,1)
    p.bind('amax',1,'peak2')
    p.scalar_op('nz','amax',1,1e-4,0x0ab19181)
    # RNE for E8M0 uses a geometric midpoint. A BF16 row maximum divided
    # by 448 is rounded upward by moving the threshold to a power of two.
    p.scalar_op('raw','nz',1,1.4142134/448)
    p.cast('scale','raw',1,1,13,1)
    p.store(ACT+1024 if gate_only else SCALE,32,1,13,1,layout=24,source=p.tag('scale'))
    p.cast('gain','scale',1,13,1,4)
    p.vec('rg','inv',1,'gain')
    p.vec('norm','rowmul',32,'act','rg')
    if offset==4:
        p.tags[1][0]='final'
        p.finish_output(v)
        p.tags[1][0]='norm'
    p.cast('packed','norm',32,1,7,1)
    p.store(ACT,32,32,7,1,layout=24,source=p.tag('packed'))
    p.memory_barrier()
    if gate_only:
        p.scalar()
        p.immediate(13,ACT)
        p.end()
        from pe4_native import observe
        from ssm_fa import DELTA
        observe(p,1088,delta=DELTA)
        samples=[encode(np.random.default_rng(seed+i),k,v,shared_seed=7171) for i in range(4)]
        return b''.join(x[0].ljust(STRIDE,b'\0') for x in samples),samples
    if offset==5:
        p.load(ACT,32,32,7,1,layout=21)
        p.add('fp',0)
        p.cast('final','fp',32,7,1,4)
        p.finish_output(v)
    mx('final',ACT,SCALE,D8,sd,32)
    p.finish_output(v)
    samples=[encode(np.random.default_rng(seed+i),k,v) for i in range(4)]
    if offset:
        samples=[(x[0],x[3][['gate','up','act','norm','fp'][offset-1]],x[2]) for x in samples]
    assert all(len(x[0])==sd+v-INPUT for x in samples)
    return (b''.join(x[0].ljust(STRIDE,b'\0') for x in samples),
            *(np.hstack([x[j] for x in samples]) for j in (1,2)))
