"""One fixed placement: EP64 / ENP64 and eight die-local 16-core groups."""
import math

GROUPS=tuple(tuple((g//2)*34+(g%2)*16+i for i in range(16)) for g in range(8))
MAIN=tuple(c for group in GROUPS for c in group)
AUX=tuple(d*34+i for d in range(4) for i in (32,33))

def align(n,a=4096):return math.ceil(n/a)*a

def columns(n,count=16):
    """N64 tiles cyclic over cores; valid last tile, pad to power-of-two N."""
    out=[[] for _ in range(count)]
    for tile,start in enumerate(range(0,n,64)):
        valid=min(64,n-start);pad=1<<(valid-1).bit_length()
        out[tile%count].append((start,valid,pad))
    return out

def physical(expert,owner,request_position,layer,draft=False):
    """Base: eid%64, eid//64. Extra slot duplicates e=card on card+32.

    Experts 0..63 split deterministically 50/50 between their two replicas.
    Each contribution selects exactly one physical slot; no duplicate compute.
    """
    if expert<64 and (owner+request_position+layer)%2:
        return (expert+32)%64,2 if draft else 6
    return expert%64,expert//64

def slot_table(draft=False):
    n=2 if draft else 6
    return [{'card':c,'slot':s,'group':s,'logical_expert':c+64*s if s<n else (c-32)%64,
             'replica':s==n,'cores':list(GROUPS[s])} for c in range(64) for s in range(n+1)]

def packed(k,n,dtype):
    if dtype=='fp4':return math.ceil(k*n/2)+math.ceil(k*n/32)
    if dtype=='fp8':return k*n+math.ceil(k*n/32)
    return k*n*(4 if dtype=='fp32' else 2)
