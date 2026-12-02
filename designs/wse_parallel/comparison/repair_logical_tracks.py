"""Re-encode logical instant tracks, preserving every event/time/flow.

Perfetto keeps coincident instants on a track in a scoped-slice stack. Thousands
of fan-in completion markers on one global track can exceed its depth limit.
Spread logical markers by event_id over 256 logical lanes, not hardware lanes.
"""
from pathlib import Path
import hashlib,json,zlib
from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb
from .native_trace import uuid


def packets(f):
    while True:
        tag=f.read(1)
        if not tag:return
        assert tag==b'\x0a',tag
        value=shift=0
        while True:
            b=f.read(1)[0];value|=(b&127)<<shift
            if not b&128:break
            shift+=7
        data=f.read(value);assert len(data)==value
        yield pb.TracePacket.FromString(data)


def repair(path):
    path=Path(path);tmp=path.with_suffix('.repacked');names={};count=0
    logical=uuid('System/Dependencies')
    lanes=[]
    with tmp.open('wb') as dst:
        descriptors=pb.Trace()
        for i in range(256):
            key=f'System/Dependencies/Lane {i}';lanes.append(uuid(key))
            d=descriptors.packet.add().track_descriptor;d.uuid=lanes[-1];d.parent_uuid=logical;d.name=f'Lane {i}'
        dst.write(descriptors.SerializeToString())
        with path.open('rb') as src:
            for outer in packets(src):
                if outer.compressed_packets:trace=pb.Trace.FromString(zlib.decompress(outer.compressed_packets))
                else:trace=pb.Trace(packet=[outer])
                for p in trace.packet:
                    for a in p.interned_data.debug_annotation_names:names[a.iid]=a.name
                    if p.track_event.track_uuid==logical:
                        e=p.track_event;assert e.type==3
                        event_id=next(a.int_value for a in e.debug_annotations if (a.name or names.get(a.name_iid))=='event_id')
                        e.track_uuid=lanes[event_id%256];count+=1
                packet=pb.TracePacket(compressed_packets=zlib.compress(trace.SerializeToString(),1))
                dst.write(pb.Trace(packet=[packet]).SerializeToString())
    old=path.with_suffix('.pre-logical-lanes.pftrace');path.rename(old);tmp.rename(path)
    return {'file':str(path),'logical_instants_reassigned':count,'original_preserved':str(old)}

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1]);results=[]
    for name in ['wse_lite_decode.pftrace','wse_lite_decode_focus.pftrace']:results.append(repair(root/name))
    resources=json.loads((root/'resources.json').read_text())
    for i in range(256):resources[f'System/Dependencies/Lane {i}']={'parent':'System/Dependencies','name':f'Lane {i}','kind':'logical'}
    (root/'resources.json').write_text(json.dumps(resources,indent=2))
    m=json.loads((root/'trace_manifest.json').read_text());m['logical_completion_lanes']=256
    m['serialization_repair']={'reason':'avoid Perfetto coincident-instant depth limit','model_time_or_events_changed':False,'files':results}
    (root/'trace_manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps(results),flush=True)
