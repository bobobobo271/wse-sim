"""40 routers/die: complete 8-column by 5-row mesh, deterministic XY routing.

Router traversal is network forwarding, never staging through an intermediate
core's SRAM. Source and destination can be any attached SRAM router.
"""
from functools import lru_cache
COLUMNS=8
ROWS=5
ROUTERS=COLUMNS*ROWS

@lru_cache(maxsize=65536)
def route_in_die(source,target):
    if source//ROUTERS!=target//ROUTERS:raise ValueError('different dies')
    at=source;edges=[]
    dx=target%COLUMNS-at%COLUMNS
    for _ in range(abs(dx)):
        nxt=at+(1 if dx>0 else -1);edges.append((at,nxt));at=nxt
    dy=target//COLUMNS-at//COLUMNS
    for _ in range(abs(dy)):
        nxt=at+(COLUMNS if dy>0 else -COLUMNS);edges.append((at,nxt));at=nxt
    return tuple(edges)

def directed_edges(die):
    base=die*ROUTERS;out=[]
    for y in range(ROWS):
        for x in range(COLUMNS):
            a=base+y*COLUMNS+x
            for nx,ny in [(x+1,y),(x,y+1)]:
                if nx<COLUMNS and ny<ROWS:
                    b=base+ny*COLUMNS+nx;out.extend([(a,b),(b,a)])
    return tuple(out)
