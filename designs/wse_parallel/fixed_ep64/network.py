"""Eight full-mesh servers and two finite, shared external fabric routers.

Node IDs 0..10239 are real die routers, 10240..10247 server switches,
10248..10249 fabric routers. Every direction has its own finite service budget.
"""
from functools import lru_cache
from comparison.topology import path as local_path
LEAF=64*160
SPINE=LEAF+8

@lru_cache(maxsize=65536)
def path(source,target):
    assert 0<=source<LEAF and 0<=target<LEAF
    c,d=source//160,target//160
    if c==d:return local_path(source,target)
    edges=list(local_path(source,c*160+39))
    if c//8==d//8:edges.append((c*160+39,d*160+39))
    else:
        a,b=LEAF+c//8,LEAF+d//8;r=SPINE+(c//8+d//8)%2
        edges.extend([(c*160+39,a),(a,r),(r,b),(b,d*160+39)])
    edges.extend(local_path(d*160+39,target))
    return tuple(edges)

def link(s,a,b):
    h=s.hw;card=a//160;die=a%160//40
    if a<LEAF and b<LEAF and a//160==b//160:
        cross=a//40!=b//40
        parent=f'System/Cards/Card {card}/'+('Interdie' if cross else f'Die {die}/NoC')
        key=f'{parent}/Link {a}>{b}'
        bw=h['interdie_wire_Bps'] if cross else h['noc_wire_Bps']
        flight=h['link_die_ticks'] if cross else h['link_local_ticks']
        credit=h['interdie_credit_flits'] if cross else h['noc_credit_flits']
    elif a<LEAF and b<LEAF:
        assert a//1280==b//1280
        parent=f'System/Interconnect/Server {a//1280}/Mesh'
        s.resource(parent.rsplit('/',1)[0],'System/Interconnect','server_fabric',server_id=a//1280)
        s.resource(parent,parent.rsplit('/',1)[0],'mesh',server_id=a//1280)
        key=f'{parent}/Card {a//160} to {b//160}'
        bw=h['su_wire_Bps_per_card']/7;flight=h['link_su_ticks'];credit=h['su_credit_flits']
    else:
        server=(b-LEAF if a<LEAF else a-LEAF if b<LEAF else min(a,b)-LEAF)
        parent=f'System/Interconnect/Server {server}'
        s.resource(parent,'System/Interconnect','server_fabric',server_id=server)
        if min(a,b)<LEAF:
            c=min(a,b)//160;key=f'{parent}/Card {c} NIC '+('TX' if a<LEAF else 'RX')
            bw=h['server_nic_wire_Bps_per_card'];flight=h['link_su_ticks'];credit=h['su_credit_flits']
        else:
            r=max(a,b)-SPINE;key=f'{parent}/Router {r} '+('TX' if a<SPINE else 'RX')
            bw=h['server_uplink_wire_Bps']/h['fabric_routers'];flight=h['router_link_ticks'];credit=h['router_credit_flits']
    s.resource(key,parent,'link',source_router=a,target_router=b,raw_Bps=bw,flight_ticks=flight)
    return key,min(bw,credit*64*66e9/(2*flight)),flight
