"""Per-die 8x5 mesh and distributed SRAM endpoints with shared card I/O.

0..10239: die routers (r0..33 attach SRAM; r37 legacy HBM only, r38 die port,
r39 external port). LEAF..LEAF+7: reserved; SPINE..SPINE+1:
fabric routers; GATE..GATE+63: shared card interfaces, not cores/SRAM.
All four dies can inject/eject at their own external port. Card NIC and mesh
budgets are shared after this fan-in, never replicated per SRAM or per die.
SERVER_PORT..SERVER_PORT+63: eight shared egress ports per server.
"""
from functools import lru_cache
from .mesh import route_in_die
LEAF=64*160
SPINE=LEAF+8
GATE=SPINE+2
SERVER_PORT=GATE+64
EXTERNAL_PORTS=8
CARDS_PER_SERVER=8

def hbm_router(card,die):
    """Legacy mesh-HBM scenario only; direct-per-core workloads never call it."""
    assert 0<=card<64 and 0<=die<4
    return card*160+die*40+37

@lru_cache(maxsize=65536)
def path(source,target,external_port=None):
    assert 0<=source<LEAF and 0<=target<LEAF
    c,d=source//160,target//160
    if c==d:
        if source//40==target//40:return route_in_die(source,target)
        at=source//40*40+38;end=target//40*40+38
        edges=list(route_in_die(source,at))
        while at!=end:
            nxt=at+(40 if end>at else -40);edges.append((at,nxt));at=nxt
        edges.extend(route_in_die(at,target));return tuple(edges)
    source_port=source//40*40+39;target_port=target//40*40+39
    edges=list(route_in_die(source,source_port));edges.append((source_port,GATE+c))
    if c//CARDS_PER_SERVER==d//CARDS_PER_SERVER:edges.append((GATE+c,GATE+d))
    else:
        # Eight physical card ports feed eight SHARED server egress ports.
        # Each card can select all ports, but server capacity is not multiplied
        # by its eight cards. The default pairs ports with the same index.
        port=(c+d)%EXTERNAL_PORTS if external_port is None else external_port
        tx,rx=port if isinstance(port,tuple) else (port,port)
        if not (0<=tx<EXTERNAL_PORTS and 0<=rx<EXTERNAL_PORTS and tx//4==rx//4):
            raise ValueError('inter-server ports must attach to the same fabric router')
        a,b=(SERVER_PORT+(card//CARDS_PER_SERVER)*EXTERNAL_PORTS+port
             for card,port in ((c,tx),(d,rx)))
        r=SPINE+tx//4
        edges.extend([(GATE+c,a),(a,r),(r,b),(b,GATE+d)])
    edges.append((GATE+d,target_port));edges.extend(route_in_die(target_port,target))
    return tuple(edges)

def link(s,a,b):
    h=s.hw
    if a<LEAF and b<LEAF:
        card=a//160;die=a%160//40;assert card==b//160
        cross=a//40!=b//40
        if cross:assert a%40==b%40==38 and abs(a-b)==40
        else:assert abs(a-b)==8 or (abs(a-b)==1 and a//8==b//8)
        parent=f'System/Cards/Card {card}/'+('Interdie' if cross else f'Die {die}/NoC')
        key=f'{parent}/Link {a}>{b}'
        bw=h['interdie_wire_Bps'] if cross else h['noc_wire_Bps']
        flight=h['link_die_ticks'] if cross else h['link_local_ticks']
        credit=h['interdie_credit_flits'] if cross else h['noc_credit_flits']
    elif min(a,b)<LEAF and GATE<=max(a,b)<SERVER_PORT:
        router=min(a,b);card=router//160;die=router%160//40
        assert max(a,b)==GATE+card and router%40==39
        parent=f'System/Cards/Card {card}/Die {die}/External port'
        s.resource(parent,f'System/Cards/Card {card}/Die {die}','io',card_id=card,die_id=die)
        key=parent+('/TX' if a<LEAF else '/RX')
        # One router-width interface per die. No extra unlimited crossbar.
        bw=h['noc_wire_Bps'];flight=h['link_local_ticks'];credit=h['noc_credit_flits']
    elif GATE<=a<SERVER_PORT and GATE<=b<SERVER_PORT:
        c,d=a-GATE,b-GATE;assert 0<=c<64 and 0<=d<64 and c//8==d//8
        parent=f'System/Interconnect/Server {c//8}/Mesh'
        s.resource(parent.rsplit('/',1)[0],'System/Interconnect','server_fabric',server_id=c//8)
        s.resource(parent,parent.rsplit('/',1)[0],'mesh',server_id=c//8)
        key=f'{parent}/Card {c} to {d}'
        bw=h['su_wire_Bps_per_card']/7;flight=h['link_su_ticks'];credit=h['su_credit_flits']
    elif (GATE<=a<SERVER_PORT) or (GATE<=b<SERVER_PORT):
        gate=a if GATE<=a<SERVER_PORT else b
        endpoint=b if gate==a else a
        card=gate-GATE;server,port=divmod(endpoint-SERVER_PORT,8)
        assert SERVER_PORT<=endpoint<SERVER_PORT+64 and card//8==server
        parent=f'System/Interconnect/Server {server}'
        s.resource(parent,'System/Interconnect','server_fabric',server_id=server)
        key=f'{parent}/Card {card} NIC Port {port} '+('TX' if gate==a else 'RX')
        bw=h['server_nic_wire_Bps_per_card']/8;flight=h['link_su_ticks'];credit=h['su_credit_flits']
    else:
        endpoint=max(a,b);spine=min(a,b)
        server,port=divmod(endpoint-SERVER_PORT,8);r=spine-SPINE
        assert SERVER_PORT<=endpoint<SERVER_PORT+64 and r==port//4
        parent=f'System/Interconnect/Server {server}'
        s.resource(parent,'System/Interconnect','server_fabric',server_id=server)
        key=f'{parent}/Router {r} Shared Port {port} '+('TX' if a==endpoint else 'RX')
        bw=h['server_uplink_wire_Bps']/8;flight=h['router_link_ticks'];credit=h['router_credit_flits']
    s.resource(key,parent,'link',source_router=a,target_router=b,raw_Bps=bw,flight_ticks=flight,
               credit_flits=credit)
    return key,min(bw,credit*64*66e9/(2*flight)),flight
