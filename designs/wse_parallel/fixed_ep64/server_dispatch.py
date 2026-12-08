"""Lossless activation fanout from a bounded SRAM endpoint on the receiving server."""
from collections import Counter, defaultdict
from struct import Struct

from comparison.topology import router
from .hbm_workload import MXFP8_HIDDEN_ROW
from .mapping import AUX, GROUPS


CARDS_PER_SERVER = 8
ROWS_PER_BURST = 20
WAVE_ROWS = 32
BURSTS_PER_WAVE = (WAVE_ROWS+ROWS_PER_BURST-1)//ROWS_PER_BURST
RELAY_ROW = Struct('<HBBB')
HEADER_BYTES = 8


def dispatch_window(position, server, tokens):
    """Stable wave and burst within a server. Count an activation only once."""
    wave = position//WAVE_ROWS
    positions = tokens[server,wave]
    if not positions or positions[-1] != position:
        positions.append(position)
    return wave*BURSTS_PER_WAVE + (len(positions)-1)//ROWS_PER_BURST


def server_bursts(records):
    bursts = defaultdict(dict)
    for position,dest,slot,window in RELAY_ROW.iter_unpack(records):
        server = dest//CARDS_PER_SERVER
        children = bursts[server,window]
        children.setdefault((dest,slot),[]).append(position)
    return bursts


def relay_endpoints(owner, server, children=None):
    send_core = AUX[2*(server%4)]
    card = server*CARDS_PER_SERVER+owner%CARDS_PER_SERVER
    if children:
        rows = Counter()
        for (destination,_),positions in children.items():
            rows[destination] += len(positions)
        card = min(rows,key=lambda d:(-rows[d],(d-card)%CARDS_PER_SERVER))
    core = AUX[2*((owner//CARDS_PER_SERVER)%4)+1]
    return send_core,card,core


def relay_dispatch(w, owner, window, children, routes, routed, packed):
    """Commit each expert slice before it becomes eligible for tile packing."""
    s = w.s
    send_core,relay,relay_core = routes
    positions = sorted({row for rows in children.values() for row in rows})
    contributions = sum(len(rows) for rows in children.values())
    data_bytes = len(positions)*MXFP8_HIDDEN_ROW
    header_bytes = contributions*HEADER_BYTES
    nbytes = data_bytes+header_bytes
    waits = w._acquire(owner,send_core,[routed,packed],nbytes)
    waits = w._acquire(relay,relay_core,waits,nbytes)
    loaded = s.direct_read(owner,[(send_core,data_bytes)],waits,'moe.relay_source_read',
                           token_positions=positions,dispatch_window=window,relay_card=relay)
    header = s.memory(owner,header_bytes,waits,'moe.relay_header_write',
                      hbm=False,core=send_core,relay_card=relay,dispatch_window=window)
    arrived = w._network(owner,send_core,relay,relay_core,nbytes,[loaded,header],'moe.relay_uplink',
                         dispatch_window=window,source_card=owner,relay_card=relay)

    commits = []
    retired = []
    stats = w.relay_dispatch_stats
    early_retirement = w.h.get('moe_dispatch_source_retirement',False)
    for (dest,slot),rows in sorted(children.items()):
        root = GROUPS[slot][0]
        count = len(rows)
        size = count*MXFP8_HIDDEN_ROW
        packet = size+count*HEADER_BYTES
        info = dict(owner_card=owner,source_card=owner,relay_card=relay,physical_slot=slot,
                    dispatch_window=window,token_positions=rows,input_rows=count,
                    logical_expert=dest+64*slot if slot<6 else (dest-32)%64)
        waits = w._acquire(dest,root,[arrived],packet)
        read = s.memory(relay,packet,waits,'moe.relay_fanout_read',hbm=False,core=relay_core,**info)
        link_done = s.transfer(router(relay,relay_core),router(dest,root),packet,[read],
                               'moe.relay_fanout_transfer',source_retirement=early_retirement,**info)
        moved,tx_done = link_done if early_retirement else (link_done,link_done)
        if early_retirement:
            key = 'fanout_source_retirement_lead_ticks'
            stats[key] = stats.get(key,0)+moved.end-tx_done.end
        copied = s.memory(dest,packet,[moved],'moe.relay_fanout_receive',hbm=False,core=root,**info)
        claim = w.reserve_expert_inbox(owner,dest,slot,root,count,copied,window)
        done = s.direct_write(dest,[(root,size)],[copied,claim],'moe.dispatch_spool_write',
                              append_claim_id=claim.id,**info)
        w.comm_release[dest,root] = done
        retired.append(tx_done)
        commits.append(((owner,dest,slot,window),count,done))
        stats['fanout_payload_bytes'] += packet
        if relay != dest:
            stats['server_mesh_fanout_payload_bytes'] += packet
        w.direct_staging_stats['network_payload_bytes'] += packet
    w.comm_release[relay,relay_core] = s.join('moe.relay_slot_drained',retired)
    stats['bursts'] += 1
    stats['cross_server_contributions'] += contributions
    stats['unique_uplink_rows'] += len(positions)
    stats['uplink_payload_bytes'] += nbytes
    return commits


def multicast_dispatch(w, owner, window, children, send_core, routed, packed):
    """Pack each activation once and send its unchanged bytes to the selected experts."""
    s = w.s
    destinations = defaultdict(list)
    for child,rows in sorted(children.items()):
        for row in rows:
            destinations[row].append(child)
    packets = defaultdict(list)
    for row,targets in sorted(destinations.items()):
        assert len(targets)>1
        packets[tuple(targets)].append(row)

    data_bytes = len(destinations)*MXFP8_HIDDEN_ROW
    contributions = sum(map(len,children.values()))
    size = data_bytes+contributions*HEADER_BYTES
    source_wait = w._acquire(owner,send_core,[routed,packed],size)
    loaded = s.direct_read(owner,[(send_core,data_bytes)],source_wait,'moe.multicast_source_read',
                           owner_card=owner,token_positions=tuple(sorted(destinations)),dispatch_window=window)
    headers = s.memory(owner,size-data_bytes,[loaded],'moe.multicast_headers',hbm=False,core=send_core)
    ready = {}
    offsets = {}
    received = defaultdict(list)
    for child,rows in children.items():
        dest,slot = child
        root = GROUPS[slot][0]
        ready[child] = w._acquire(dest,root,[],len(rows)*(MXFP8_HIDDEN_ROW+HEADER_BYTES))
        offsets[child] = {row:i for i,row in enumerate(rows)}

    retired = []
    sent = 0
    for targets,rows in packets.items():
        packet = len(rows)*(MXFP8_HIDDEN_ROW+len(targets)*HEADER_BYTES)
        source = s.memory(owner,packet,[headers],'moe.multicast_source_send',hbm=False,core=send_core,
                          owner_card=owner,token_positions=tuple(rows),dispatch_window=window)
        end,tx = s.server_multicast(router(owner,send_core),[router(c,GROUPS[g][0]) for c,g in targets],
            packet,[source,*(d for child in targets for d in ready[child])],'moe.dispatch_multicast',
            owner_card=owner,token_positions=tuple(rows),dispatch_window=window)
        sent += packet
        retired.append(tx)
        for child in targets:
            dest,slot = child
            received[child].append(s.memory(dest,len(rows)*(MXFP8_HIDDEN_ROW+HEADER_BYTES),[end],
                'moe.multicast_destination_write',hbm=False,core=GROUPS[slot][0],owner_card=owner,
                physical_slot=slot,dispatch_window=window,token_positions=tuple(rows),
                bucket_row_offsets=tuple(offsets[child][row] for row in rows)))
    assert sent==size
    w.comm_release[owner,send_core] = s.join('moe.multicast_source_retired',retired)
    commits = []
    for (dest,slot),rows in sorted(children.items()):
        root = GROUPS[slot][0]
        arrival = s.join('moe.multicast_bucket_received',received[dest,slot])
        claim = w.reserve_expert_inbox(owner,dest,slot,root,len(rows),arrival,window)
        done = s.direct_write(dest,[(root,len(rows)*MXFP8_HIDDEN_ROW)],[arrival,claim],
            'moe.dispatch_spool_write',owner_card=owner,physical_slot=slot,dispatch_window=window,
            token_positions=tuple(rows),input_rows=len(rows),append_claim_id=claim.id,
            logical_expert=dest+64*slot if slot<6 else (dest-32)%64)
        w.comm_release[dest,root] = done
        commits.append(((owner,dest,slot,window),len(rows),done))
    stats = w.relay_dispatch_stats
    stats['bursts'] += 1
    stats['cross_server_contributions'] += contributions
    stats['unique_uplink_rows'] += len(destinations)
    stats['uplink_payload_bytes'] += sent
    stats['multicast_packets'] = stats.get('multicast_packets',0)+len(packets)
    w.direct_staging_stats['network_payload_bytes'] += sent
    return commits
