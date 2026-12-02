"""Summarize observed reservation pressure; never sum overlapping waits into latency."""
from collections import defaultdict
from pathlib import Path
import json

def summarize(out):
    out=Path(out);trace=out/'b64';rows=json.loads((trace/'resource_statistics.json').read_text());r=json.loads((trace/'summary.json').read_text());step=r['T_step_seconds']
    groups=defaultdict(lambda:{'wire_or_storage_bytes':0,'resource_count':0,'max_reservation_fraction':0.,'max_interval_mean_Bps':0.})
    for x in rows:
        k=x['resource'];kind=x['kind']
        if kind=='link':kind='die_noc' if '/NoC/' in k else 'interdie' if '/Interdie/' in k else 'server_mesh' if '/Mesh/' in k else 'server_nic' if ' NIC ' in k else 'server_router_uplink'
        g=groups[kind];g['wire_or_storage_bytes']+=x['bytes'];g['resource_count']+=1;g['max_reservation_fraction']=max(g['max_reservation_fraction'],x['reservation_fraction']);g['max_interval_mean_Bps']=max(g['max_interval_mean_Bps'],x['bytes']/step)
    ops=json.loads((trace/'op_statistics.json').read_text())
    data={'measurement_seconds':step,'groups':dict(groups),'top_reserved_resources':sorted(rows,key=lambda x:x['reservation_fraction'],reverse=True)[:12],'top_aggregate_wait_ops':[{'op':k,**v} for k,v in sorted(ops.items(),key=lambda x:x[1]['queue_ticks'],reverse=True)[:12]],'interpretation':'reservation fractions are measured per physical resource. Summed queue ticks overlap across paths/messages and are not an additive latency breakdown. Low peak occupation and long dispatch/combine waits indicate dependency/submission-order reservation effects; no hardware bottleneck attribution is validated.'}
    (out/'bottlenecks.json').write_text(json.dumps(data,indent=2));return data
