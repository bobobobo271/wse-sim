"""Streaming native Perfetto writer. No process/thread aliases flatten the tree.

All captured resource events are present. Explicit flow arrows are emitted for
inter-stage/transfer boundaries; all dependency IDs remain in event arguments.
The completion markers used by flows refer to the source event ID and end tick.
"""
from array import array
from collections import defaultdict
from pathlib import Path
import hashlib,json,zlib,gzip
import orjson
from functools import lru_cache
from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb


@lru_cache(maxsize=65536)
def uuid(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],'little') or 1


class Writer:
    def __init__(self,path):
        self.path=Path(path);self.f=self.path.open('wb');self.buf=bytearray();self.described=set()
        self.n=0;self.intern={}
        self.packet(pb.TracePacket(trusted_packet_sequence_id=1,sequence_flags=1))
    def packet(self,p):
        self.buf.extend(pb.Trace(packet=[p]).SerializeToString())
        if len(self.buf)>1024*1024:self.flush()
    def flush(self):
        if self.buf:
            p=pb.TracePacket(compressed_packets=zlib.compress(self.buf,1))
            self.f.write(pb.Trace(packet=[p]).SerializeToString());self.buf.clear()
    def descriptor(self,key,resources):
        if key in self.described:return
        r=resources[key];parent=r['parent']
        if parent:self.descriptor(parent,resources)
        p=pb.TracePacket();d=p.track_descriptor;d.uuid=uuid(key);d.name=r['name']
        if parent:d.parent_uuid=uuid(parent)
        self.packet(p);self.described.add(key)
    def event(self,key,name,start,end,args,resources,incoming=(),outgoing=()):
        if key=='System/Dependencies':
            lane=f'{key}/Lane {args["event_id"]%256}'
            if lane not in resources:resources[lane]={'parent':key,'name':lane.split('/')[-1],'kind':'logical'}
            key=lane
        self.descriptor(key,resources)
        p=pb.TracePacket(timestamp=start//66,trusted_packet_sequence_id=1)
        t=p.track_event;t.track_uuid=uuid(key);t.name_iid=self.interned(p,'event_names',name);t.type=3 if end==start else 1
        t.terminating_flow_ids.extend(incoming);t.flow_ids.extend(outgoing)
        for k,v in args.items():
            a=t.debug_annotations.add();a.name_iid=self.interned(p,'debug_annotation_names',k)
            if isinstance(v,bool):a.bool_value=v
            elif isinstance(v,int):a.int_value=v
            elif isinstance(v,float):a.double_value=v
            elif isinstance(v,str) and k in ('run_id','estimate_source','dtype','unit_id','transfer_group'):
                a.string_value_iid=self.interned(p,'debug_annotation_string_values',v)
            elif v is not None:a.string_value=v if isinstance(v,str) else json.dumps(v,separators=(',',':'))
        self.packet(p)
        if end>start:
            p=pb.TracePacket(timestamp=end//66,trusted_packet_sequence_id=1)
            p.track_event.track_uuid=uuid(key);p.track_event.type=2;self.packet(p)
        self.n+=1
    def interned(self,p,field,value):
        key=(field,value);i=self.intern.get(key)
        if i is None:
            i=len(self.intern)+1;self.intern[key]=i
            entry=getattr(p.interned_data,field).add();entry.iid=i
            if field=='debug_annotation_string_values':entry.str=value.encode()
            else:entry.name=value
        return i
    def counter(self,key,parent,name,tick,value,resources):
        if key not in resources:resources[key]={'parent':parent,'name':name,'kind':'counter'}
        if key not in self.described:
            self.descriptor(parent,resources)
            p=pb.TracePacket();p.track_descriptor.uuid=uuid(key);p.track_descriptor.parent_uuid=uuid(parent)
            p.track_descriptor.name=name;p.track_descriptor.counter.unit_name='bytes';self.packet(p);self.described.add(key)
        p=pb.TracePacket(timestamp=tick//66,trusted_packet_sequence_id=1)
        t=p.track_event;t.type=4;t.track_uuid=uuid(key);t.counter_value=value;self.packet(p)
    def close(self):self.flush();self.f.close()


class Capture:
    def __init__(self,out,focus_layer=20):
        self.out=Path(out);self.main=Writer(self.out/'wse_lite_decode.pftrace')
        self.focus=Writer(self.out/'wse_lite_decode_focus.pftrace');self.focus_layer=focus_layer
        self.offset=None;self.ends=array('Q');self.tracks=array('Q');self.base=0
        self.last={};self.first=None;self.last_tick=0;self.count=0;self.layers=set();self.cores=set();self.cards=set()
        self.bounds={};self.detail=[];self.samples=[];self.flow_count=0;self.resources=None;self.raw_files={}
        (self.out/'events').mkdir(exist_ok=True)
        self.aggregate=defaultdict(lambda: {'bytes':0,'FLOPs':0,'busy_ticks':0,'queued_ticks':0,'events':0})
    def __call__(self,e,s):
        r=e['resource'];meta=s.resources.get(r,{})
        if self.first is None:self.first=e['event_id'];self.base=self.first
        idx=e['event_id']-self.base
        assert idx==len(self.ends)
        self.ends.append(e['end_tick'])
        self.resources=s.resources
        if 'System/Dependencies' not in s.resources:
            s.resource('System/Dependencies','System','logical')
        key=r or 'System/Dependencies'
        if r:
            if s.reservations is None:
                assert e['start_tick']>=self.last.get(r,0),(r,e)
            # Backfilled events arrive in dependency/submission order, not time
            # order. The reservation book validates every resource interval.
            self.last[r]=max(self.last.get(r,0),e['end_tick'])
        assert e['start_tick']>=e['ready_tick'] and e['end_tick']>=e['start_tick']
        self.last_tick=max(self.last_tick,e['end_tick']);self.count+=1
        layer=e.get('layer_id',-1);self.layers.add(layer)
        card=meta.get('card_id')
        if card is None and 'source_router' in e:card=e['source_router']//160
        core=meta.get('core_id')
        if card is not None:self.cards.add(card)
        if core is not None:self.cores.add((card,core))
        if r and card is not None:
            k=(card,layer,meta['kind'])
            if k not in self.bounds:self.bounds[k]=[e['start_tick'],e['end_tick']]
            else:self.bounds[k]=[min(self.bounds[k][0],e['start_tick']),max(self.bounds[k][1],e['end_tick'])]
        stats=self.aggregate[(layer,meta.get('kind','logical'))]
        for field,val in [('bytes',e['bytes']),('FLOPs',e['FLOPs']),('busy_ticks',e['active_ticks']),('queued_ticks',e['start_tick']-e['ready_tick']),('events',1)]:stats[field]+=val
        focus=layer==self.focus_layer and (card==0 or r is None or e.get('source_router',-100)//160==0 or e.get('target_router',-100)//160==0)
        # All arguments required to trace back work are encoded in the native file.
        args={k:v for k,v in e.items() if k not in ('resource','op_name','start_tick','end_tick')}
        args.update({k:meta[k] for k in ('card_id','die_id','core_id','unit_id') if k in meta})
        if 'estimate_source' not in args:args['estimate_source']='dependency join' if not r else 'configured aggregate resource model'
        if layer not in self.raw_files:
            self.raw_files[layer]=gzip.open(self.out/'events'/f'layer_{layer:02d}.jsonl.gz','wb',compresslevel=1)
        self.raw_files[layer].write(orjson.dumps({**e,**{k:meta[k] for k in ('card_id','die_id','core_id','unit_id') if k in meta}})+b'\n')
        incoming=[]
        # Core-local SRAM->compute->MEM chain keeps dependency IDs. Draw flow
        # arrows at joins, HBM, network and selected detailed core boundaries.
        show=(not r or meta.get('kind')=='hbm' or core==0 or (meta.get('kind')=='link' and e.get('modeled_link',[None])[0]==e.get('source_router')))
        if show:
            ids=e['dependency_ids']
            shown=ids if len(ids)<=4 else [ids[0],ids[1],ids[-1]]
            for dep in shown:
                di=dep-self.base
                if di<0:continue  # warm iteration boundary explicitly captured in manifest
                assert self.ends[di]<=e['start_tick'],(dep,e['event_id'])
                fid=(e['event_id']<<10)+len(incoming)+1
                # joins can have >1024 dependencies: robust stable edge identity
                fid=(e['event_id']<<32)|dep
                incoming.append(fid);self.flow_count+=1
                marker={'event_id':dep,'consumer_event_id':e['event_id'],'completion_tick':self.ends[di]}
                self.main.event('System/Dependencies','producer.complete',self.ends[di],self.ends[di],marker,s.resources,outgoing=[fid])
                if focus:self.focus.event('System/Dependencies','producer.complete',self.ends[di],self.ends[di],marker,s.resources,outgoing=[fid])
        self.main.event(key,e['op_name'],e['start_tick'],e['end_tick'],{'event_id':e['event_id'],'layer_id':layer,'queued_ticks':e['start_tick']-e['ready_tick']},s.resources,incoming=incoming)
        if focus:
            self.focus.event(key,e['op_name'],e['start_tick'],e['end_tick'],args,s.resources,incoming=incoming)
            if card==0 and (core is None or core<2):self.detail.append({**e,**meta})
        if len(self.samples)<100 and e['event_id']%1009==0:self.samples.append(e)
    def close(self,w,result):
        s=w.s;start=result['iteration_end_ticks'][0];end=result['iteration_end_ticks'][1]
        args={'run_id':s.context['run_id'],'iteration_id':1,'T_step_ticks':end-start,'estimate_source':'scheduled complete iteration'}
        self.main.event('System','Speculative decode iteration',start,end,args,s.resources)
        for c in range(64):
            parent=f'System/Cards/Card {c}'
            for label,field in [('HBM allocated','per_card_hbm_bytes'),('SRAM allocated','per_card_sram_bytes')]:
                self.main.counter(parent+'/'+label,parent,label,start,w.memory[field],s.resources)
        self.main.close();self.focus.close()
        for f in self.raw_files.values():f.close()
        manifest={'raw_event_files':'events/layer_XX.jsonl.gz; full metadata keyed by event_id, native main retains event_id/layer_id',
                  'format':'native Perfetto TrackEvent with uuid/parent_uuid, no process/thread descriptors',
                  'clock':'1/66 ns; timestamps floor once to integer ns, duration error <1 ns',
                  'capture_iteration':1,'warm_iterations_excluded':1,'start_tick':start,'end_tick':end,
                  'T_step_ticks':end-start,'events':self.count,'flow_edges':self.flow_count,
                  'cards':sorted(self.cards),'active_cores':len(self.cores),'layers':sorted(self.layers),
                  'resource_tracks':len(self.main.described),'focus_layer':self.focus_layer,
                  'focus_scope':'Card 0 layer 20, associated transfer paths, all dependency joins and source-completion markers',
                  'flow_scope':'HBM, source links, core 0; joins >4 predecessors show first two and last; complete edges retained as dependency_ids',
                  'preview_source':'same scheduler events, matplotlib; not Perfetto UI screenshots',
                  'event_granularity':'full-shape op distributed quotient/remainder work shards; aggregate circuit streams',
                  'scheduler_policy':w.s.scheduling_policy,
                  'validation':{'streaming_serial_overlap_checks':w.s.reservations is None,'reservation_interval_checks':w.s.reservations is not None,'dependency_checks_for_captured_edges':True},
                  'run':{k:v for k,v in result.items() if k not in ('memory','workload_ledger')}}
        (self.out/'trace_manifest.json').write_text(json.dumps(manifest,indent=2))
        (self.out/'resources.json').write_text(json.dumps(s.resources,indent=2))
        (self.out/'preview_events.json').write_text(json.dumps({'bounds':[{'card':c,'layer':l,'kind':k,'start_tick':v[0],'end_tick':v[1]} for (c,l,k),v in self.bounds.items()],'detail':self.detail,'samples':self.samples}))
        (self.out/'layer_resource_stats.json').write_text(json.dumps([{'layer':l,'kind':k,**v} for (l,k),v in self.aggregate.items()],indent=2))
        return manifest
