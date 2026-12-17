"""Opt-in BF16 attention panel for the no-HBM SSM profile.

A panel represents independent per-thread dense attention with prearranged
K-transpose and V, a single output slice and no masks. This API does not
silently convert the sparse decode graph to register-resident attention.
"""
from .ssm_fa import schedule

# Geometries with all four activity counts in the final verification run.
# (valid rows, head width, keys per block, output columns, block count)
VERIFIED = frozenset({
    (8,128,32,32,2), (8,512,16,32,4), (8,512,32,32,2), (8,512,32,64,2),
    (32,512,16,64,2), (8,512,64,64,1), (32,256,32,64,2), (8,256,16,32,2),
    (32,128,32,64,2), (32,64,64,64,2), (8,256,32,32,3), (8,128,32,32,3)
})


def panel_shape(rows,d,n,v,blocks):
    # Reblock *before* building K/V operands. The two BF16 probability
    # roundings differ, so this is unsuitable for bitwise replay of 4x16.
    if (rows,d,n,v,blocks) == (8,128,16,32,4):
        n,blocks = 32,2
    if (rows,d,n,v,blocks) not in VERIFIED:
        raise ValueError('unverified FA panel; keep the existing split kernel')
    return dict(rows=rows,d=d,n=n,v=v,blocks=blocks)


def run_panel(s,card,core,deps,*,rows,d,n,v,blocks,pes):
    if not s.hw.get('no_hbm') or not (0<=core<136 and 0<=card<64):
        raise ValueError('expected EP64 no-HBM core')
    dims = panel_shape(rows,d,n,v,blocks)
    prefix = f'System/Cards/Card {card}/Die {core//34}/Core {core}/'
    return schedule(s,prefix,deps,pes=pes,**dims)[0]
