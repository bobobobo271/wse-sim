"""Fixed-policy analytical workload. No placement search and no numerical oracle.

M32/K128/N64 template counts are aggregated, with explicit M-tail padding,
per-core N tiles and Vec K-reduction. Routed weights are physically resident.
"""
import math
from functools import lru_cache
from array import array
from collections import defaultdict
from heapq import heappop, heappush
import numpy as np
from wse_sim.engine.scheduler import Scheduler,Done,split
from wse_sim.engine.topology import resources,router
from .mapping import GROUPS,MAIN,AUX,align,columns,expert_columns,packed,physical,router_k_cores,slot_table
from .mhc_normalization import MHC_CORES, coefficient_row_offset, normalize_coefficients, residual_rsqrt
from .compression_projection import COMPRESSION_DIE_CORES, compression_split_enabled
from .network import hbm_router
from .pipeline import bank_layout, route_ready_groups
from .vector_cost import vector_rate, vector_ticks, vector_workers
from .core import vector_kind
from .ssm_ops import swiglu_workers
from .attention_reductions import (column_projection_layers, die_projection_groups,
    die_projection_columns, uses_die_projection, output_projection_column_workers)
from .attention_dataflow import distributed_qa_workers

# Text-only checkpoint 08c8657, excluding matrices in specs(), experts and
# the SSD table. Draft and target share embed/head but these are distinct.
TEXT_PARAMETERS = {
    'embed.weight': 129280*5120*2,
    'markov_head.embed.weight': 129280*256*2,
    'norm_weights': 2*440320+110080+44032+20480+10240+4096+1024,
    'engram.qk_weights': 2*81920,
    'ffn.gate_biases': 2*62976,
    'attn.sink': 11008,
    'confidence_head.proj.weight': 10752,
    'mhc.base_scale': 2*(4128+516),
}


@lru_cache(maxsize=1024)
def _uniform_stage_parts(flops, traffic, count):
    return tuple((split(flops,count,i),split(traffic,count,i)) for i in range(count))


class Workload:
    def __init__(self,h,m,batch,capture=False,scheduling_policy="gap_backfill",pipeline_policy="serial"):
        assert batch in [512,1024,2048,4096,8192,16384]
        self.h=h;self.m=m;self.batch=batch;self.b=batch//64;self.ep=64;self.optimized=True
        self.s=Scheduler(h,capture,scheduling_policy);resources(self.s)
        self.kv_worker_costs = {}
        self.matrix_costs = {}
        self.ledger=defaultdict(lambda:{'FLOPs':0,'logical_bytes':0,'calls':0})
        self.state={};self.iteration=0;self.route_cursor=0
        self.current_cores=MAIN;self.weights={};self.allocations=[]
        self.routing=[];self.route_totals=[]
        combine_rows=h.get('combine_tile_rows',0)
        if combine_rows<0 or combine_rows and pipeline_policy!='expert_streaming':
            raise ValueError('chunked combine requires expert_streaming and a positive tile size')
        if h.get('return_ready_order',False) and pipeline_policy!='expert_streaming':
            raise ValueError('source-ready returns require expert_streaming')
        self.route_group_masks=[]
        self.route_row_groups=[]
        self.return_row_ids=[]
        self.relay_row_records=[]
        relay_flag=h.get('moe_server_relay_dispatch',False)
        relay_duplicates=h.get('moe_relay_duplicate_rows',False)
        direct_window_rows = h.get('nohbm_direct_dispatch_window_rows',0)
        if relay_flag:
            from .server_dispatch import CARDS_PER_SERVER, RELAY_ROW, dispatch_window
            if h.get('moe_split_dispatch'):
                raise ValueError('server relay owns the cross-server dispatch windows')
        if direct_window_rows:
            from .server_dispatch import WAVE_ROWS
            if (not (h.get('no_hbm') and relay_flag and relay_duplicates and h.get('moe_receiver_append'))
                    or direct_window_rows<0 or direct_window_rows%WAVE_ROWS):
                raise ValueError('direct dispatch windows require no HBM, duplicate-only relay, '
                                 'receiver append and whole producer waves')
        stream_returns=h.get('moe_stream_return_tiles',False)
        if stream_returns and (combine_rows<4 or not h.get('return_ready_order')):
            raise ValueError('streamed return tiles require ready-order returns and combine groups of at least four rows')
        rng=np.random.default_rng(h['seed'])
        prefer_owner_server=h.get('moe_replica_owner_server',False)
        split_entry_only = h.get('moe_split_dispatch_entry_only',False)
        # The driver may use only a cold prefix. Still generate *all* expert
        # choices and totals for both iterations: these size the fixed inboxes.
        # Avoid building inactive relay packets and row records.
        used_routes = h.get('_driver_route_range',range(86))
        for it in range(2):
            for layer in [40,41,42,*range(40)]:
                draft=layer>=40;ne,top,q=(128,3,self.b*3) if draft else (384,6,self.b*4)
                split_dispatch = (not draft and h.get('moe_split_dispatch',False)
                                  and (not split_entry_only or layer==0))
                direct_windows = (q+direct_window_rows-1)//direct_window_rows if direct_window_rows else 0
                route={}
                # Avoid a NumPy scalar read/write for every contribution.
                totals = [[0]*(3 if draft else 7) for _ in range(64)]
                group_masks={}
                row_order={} if stream_returns and not draft else None
                return_ids={} if h.get('nohbm_return_inbox') and not draft else None
                relay_records={} if relay_flag and not draft else None
                need_packets = len(self.routing) in used_routes
                if not need_packets:
                    owners = np.arange(64)[:,None,None]
                    ids = (rng.integers(0,ne,(64,q,1))+np.arange(top)*17)%ne
                    card = ids%64
                    alt = (card+32)%64
                    replica = ((owners+np.arange(q)[None,:,None]+layer)%2).astype(bool)
                    if prefer_owner_server:
                        replica = np.where(owners//8==card//8,False,
                                           np.where(owners//8==alt//8,True,replica))
                    replica = (ids<64) & replica
                    width = 3 if draft else 7
                    dest = np.where(replica,alt,card)
                    slot = np.where(replica,width-1,ids//64)
                    totals = np.bincount((dest*width+slot).ravel(),minlength=64*width).reshape(64,width)
                for owner in range(64 if need_packets else 0):
                    # Uniform starting expert, fixed coprime spacing: distinct top-k.
                    ids=(rng.integers(0,ne,(q,1))+np.arange(top)*17)%ne
                    counts=defaultdict(int)
                    masks=defaultdict(int)
                    groups=defaultdict(bytearray) if row_order is not None else None
                    row_ids=defaultdict(lambda: array('H')) if return_ids is not None else None
                    relay_tokens=defaultdict(list) if relay_records is not None else None
                    encoded=bytearray() if relay_records is not None else None
                    for qi,row in enumerate(ids.tolist()):
                        group_bit=1 << (qi//combine_rows) if combine_rows else 0
                        placements=(physical(int(expert),owner,qi,layer,draft,
                                             prefer_owner_server=prefer_owner_server) for expert in row)
                        duplicate_servers=None
                        if relay_tokens is not None and relay_duplicates:
                            placements=list(placements)
                            duplicate_servers=set()
                            visited=set()
                            for card,_ in placements:
                                server=card//CARDS_PER_SERVER
                                if server in visited:
                                    duplicate_servers.add(server)
                                visited.add(server)
                        for rank,(card,slot) in enumerate(placements):
                            if (relay_tokens is not None and card//CARDS_PER_SERVER!=owner//CARDS_PER_SERVER
                                    and (duplicate_servers is None or card//CARDS_PER_SERVER in duplicate_servers)):
                                window=dispatch_window(qi,card//CARDS_PER_SERVER,relay_tokens)
                                bucket=(card,slot,window)
                                encoded.extend(RELAY_ROW.pack(qi,card,slot,window))
                            elif (relay_tokens is not None and direct_windows>1
                                  and card//CARDS_PER_SERVER != owner//CARDS_PER_SERVER):
                                # Relay windows are nonnegative. Keep direct windows in
                                # producer order without sharing the relay inbox claims.
                                bucket=(card,slot,qi//direct_window_rows-direct_windows)
                            else:
                                bucket = (card,slot,qi//128) if split_dispatch else (card,slot)
                            counts[bucket]+=1
                            totals[card][slot] += 1
                            if combine_rows:
                                masks[bucket] |= group_bit
                            if groups is not None:
                                groups[bucket].append(qi//combine_rows)
                            if row_ids is not None:
                                row_ids[bucket].append(qi*top+rank)
                    if row_order is not None:
                        row_order[owner] = b''.join(groups[key] for key in counts)
                    if return_ids is not None:
                        return_ids[owner] = row_ids
                    if relay_records is not None:
                        relay_records[owner]=bytes(encoded)
                    route[owner]=dict(counts)
                    if combine_rows:
                        group_masks[owner]=dict(masks)
                totals = np.asarray(totals,dtype=np.int64)
                assert int(totals.sum())==64*q*top
                self.routing.append(route);self.route_totals.append(totals)
                if h.get('nohbm_return_inbox'):
                    self.return_row_ids.append(return_ids)
                if relay_flag:
                    self.relay_row_records.append(relay_records)
                if stream_returns:
                    self.route_row_groups.append(row_order)
                if combine_rows:
                    self.route_group_masks.append(group_masks)
        self.memory=self.capacity()
        if pipeline_policy not in ('serial','expert_double_buffer','expert_streaming'):
            raise ValueError(pipeline_policy)
        self.pipeline_policy=pipeline_policy;self.expert_banks={}
        self.pipeline_layout=bank_layout(h['core_staging_bytes']) if pipeline_policy!='serial' else None
        self.pipeline_stats={'tiles':0,'reuses':0,'max_inflight_tiles':0,'overlapping_tile_starts':0,'lease_samples':[],'early_input_tiles':0,'early_return_buckets':0,'contribution_rows':0}
        if combine_rows:
            self.pipeline_stats.update(combine_groups=0,early_combine_groups=0,
                                       combine_release_lead_ticks=0,max_combine_release_lead_ticks=0)
        if h.get('moe_expert_wave_interleave'):
            self.pipeline_stats.update(expert_waves_issued=0,expert_wave_group_switches=0)
        if stream_returns:
            self.pipeline_stats.update(stream_return_buckets=0,stream_return_fragments=0,
                                       stream_return_advanced_rows=0,stream_return_lead_ticks=0)
        self.phase=None
        self.decode_wave_layout = None
        self.decode_owner_waves = {}

    def decode_input_waves(self, card, dependency, layer):
        if (self.decode_wave_layout is None or not 0<layer<40
                or layer in self.decode_wave_layout['whole_layer_attention']
                or layer in self.return_sram_index_aliases):
            return ()
        version, complete, waves = self.decode_owner_waves.get(card,(None,None,()))
        if version != (self.iteration,layer-1) or dependency != complete:
            return ()
        return waves

    def decode_layer_frontier(self, dependencies, layer):
        return min(min((wave.end for wave in self.decode_input_waves(card,dep,layer)),default=dep.end)
                   for card,dep in enumerate(dependencies))

    def decode_residual_offsets(self, first):
        layout = self.decode_wave_layout
        assert 0<=first<layout['residual_rows']
        return {core:base+first*layout['residual_row_bytes'] for core,base in layout['residual_base'].items()}

    def specs(self):
        """Actual matrix storage shapes and fixed output-column owners."""
        aligned = self.h.get('deepinfer_precision')
        gate_type = 'bf16' if aligned else 'fp32'
        for layer in range(43):
            for name,k,n,dt,cores in [('q_a',5120,1280,'fp8',MAIN),('kv',5120,512,'fp8',GROUPS[0]),
                ('wo_b',8192,5120,'fp8',MAIN),('mhc_attn',20480,24,'fp32',GROUPS[0]),
                ('mhc_ffn',20480,24,'fp32',GROUPS[0]),('router',5120,128 if layer>=40 else 384,gate_type,GROUPS[0])]:
                if name == 'q_a' and layer<40 and self.h.get('nohbm_qa_distributed'):
                    yield f'{layer}.q_a',k,n,dt,distributed_qa_workers()
                elif name == 'wo_b' and layer in column_projection_layers(self.h):
                    yield f'{layer}.wo_b',k,n,dt,output_projection_column_workers()
                elif name == 'wo_b' and uses_die_projection(self.h,layer):
                    groups = die_projection_groups()
                    for group,lanes in enumerate(groups):
                        yield f'{layer}.wo_b.{group}',k//len(groups),n,dt,lanes
                elif name == 'wo_b' and self.h.get('attention_wo_b_split_k', False):
                    for group, lanes in enumerate(GROUPS):
                        yield f'{layer}.wo_b.{group}', k//len(GROUPS), n, dt, lanes
                elif name == 'router' and layer < 40 and self.h.get('moe_router_split_k'):
                    placement = router_k_cores(self.h)
                    for part, lanes in enumerate(placement):
                        yield f'{layer}.router_k{part}', k//len(placement), n, dt, lanes
                else:
                    yield f'{layer}.{name}',k,n,dt,cores
            for g in range(8):
                yield f'{layer}.q_b.{g}',1280,4096,'fp8',GROUPS[g]
                yield f'{layer}.wo_a.{g}',4096,1024,'fp8' if aligned else 'bf16',GROUPS[g]
            for name,k,n in [('gate',5120,2304),('up',5120,2304),('down',2304,5120)]:
                yield f'{layer}.shared.{name}',k,n,'fp8',GROUPS[7]
            if layer in (2,8,14,20):
                ratio=self.m['compress_ratios'][layer]
                if compression_split_enabled(self.h,self.m,layer):
                    for part, lanes in enumerate(COMPRESSION_DIE_CORES):
                        yield f'{layer}.compress_k{part}',1280,512,gate_type,lanes[:8]
                        yield f'{layer}.compress_gate_k{part}',1280,512,gate_type,lanes[8:]
                else:
                    yield f'{layer}.compress',5120,512,gate_type if ratio==2 else 'bf16',GROUPS[0]
                    if ratio==2:
                        gate_cores = GROUPS[0][8:] if self.h.get('kv_split_compression_gate') else GROUPS[0]
                        yield f'{layer}.compress_gate',5120,512,gate_type,gate_cores
                yield f'{layer}.index_k',512,128,'bf16',GROUPS[0]
            if layer in (2,8,14,20,24,28,32,36):
                yield f'{layer}.index_q',1280,4096,'fp8',MAIN
                yield f'{layer}.index_weight',5120,32,'bf16',GROUPS[0]
            if layer in (1,14):yield f'{layer}.engram',6144,25600,'fp8',MAIN
        yield 'lm_head',5120,129280,'bf16',MAIN
        yield 'dspark.feature',15360,5120,'fp8',MAIN
        yield 'dspark.main_kv',5120,1536,'fp8',MAIN
        yield 'dspark.markov',256,129280,'bf16',MAIN

    def capacity(self):
        usage=[0]*136;public=[0]*136;shared=[0]*136;routed=[0]*136
        def allocate(core,name,size,category):
            start=align(usage[core]);end=start+align(size)
            self.allocations.append({'core':core,'tensor':name,'category':category,'offset':start,'valid_bytes':size,'allocated_bytes':end-start})
            usage[core]=end;return end-start
        # Every physical expert has a unique persistent shard across all layers.
        for draft,layers,slots in [(False,range(40),range(7)),(True,range(40,43),range(3))]:
            for layer in layers:
                for slot in slots:
                    for name,k,n in [('gate',5120,2304),('up',5120,2304),('down',2304,5120)]:
                        spec=expert_columns(n,balanced=not draft and self.h.get('expert_balanced_columns',False))
                        for i,c in enumerate(GROUPS[slot]):
                            size=sum(packed(k,pad,'fp4') for _,_,pad in spec[i])
                            routed[c]+=allocate(c,f'{layer}.slot{slot}.{name}',size,'routed_fp4_scales')
        reserve=sum(self.h[k] for k in ('core_code_bytes','core_stack_bytes','core_workspace_bytes','core_staging_bytes','core_comm_bytes'))
        for c in range(136):
            for label,key in [('code','core_code_bytes'),('stack','core_stack_bytes'),('workspace','core_workspace_bytes'),('double_buffer','core_staging_bytes'),('communication','core_comm_bytes')]:allocate(c,label,self.h[key],'reserved')
        # Keep the immutable keys used by this window on the auxiliary cores.
        index_rows = 126976//2 if self.h.get('nohbm_archive_inactive_kv') else 3*(126976//2)+126976
        index=index_rows*68
        for i,c in enumerate(AUX):allocate(c,'shared_index_prefix',split(index,8,i),'index_cache')
        for name,k,n,dt,cores in self.specs():
            shards=columns(n,len(cores));entry=[]
            split_mhc=self.h.get('mhc_split_k',False) and name.endswith(('.mhc_attn','.mhc_ffn'))
            projection_group = int(name.rsplit('.', 1)[-1]) if '.wo_b.' in name else None
            if projection_group is not None and int(name.split('.')[0]) in self.h.get('die_projection_layers',()):
                assert k==2048 and n==5120 and len(cores)==32
                shards = die_projection_columns()
            if split_mhc:
                cores=MHC_CORES
                assert k%(128*len(cores))==0
                shards=[columns(n,1)[0]]*len(cores)
            for i,c in enumerate(cores):
                local_k=k//len(cores) if split_mhc else k
                size=sum(packed(local_k,pad,dt) for _,_,pad in shards[i])
                is_shared='.shared.' in name;budget=self.h['shared_weight_budget_per_core'] if is_shared else self.h['public_weight_budget_per_core']
                spent=shared[c] if is_shared else public[c]
                resident=bool(not self.h.get('no_hbm') and size and spent+align(size)<=budget
                              and align(usage[c])+align(size)<=self.h['sram_bytes_per_core'])
                if resident:
                    delta=allocate(c,name,size,'shared_weight' if is_shared else 'public_weight')
                    if is_shared:shared[c]+=delta
                    else:public[c]+=delta
                entry.append({'core':c,'bytes':size,'resident':resident,'columns':shards[i]})
                if split_mhc:
                    entry[-1]['k_range']=(i*local_k,local_k)
                if projection_group is not None:
                    entry[-1]['k_range']=(projection_group*local_k,local_k)
            self.weights[name]={'k':k,'n':n,'dtype':dt,'shards':entry}
        self.fixed_layouts = dict(self.weights)
        kv=356*(3*(126976//2)+126976+self.b*(3*((4096+8)//2)+4096+8))
        swa=self.b*43*136*528
        if self.h.get('deepinfer_precision'):
            # Physical shards include expanded runtime scales, column padding
            # and page alignment. Account for unexecuted parameters separately.
            dense = sum(align(shard['bytes']) for spec in self.weights.values()
                        for shard in spec['shards']) + sum(TEXT_PARAMETERS.values())
        else:
            dense=9846748608+1340866560+114247680+7932874632-3*128*18800640
        routed_hbm=(40*7+3*3)*18800640
        # The fixed b=256 layout serves the HBM sweep. The optional no-HBM
        # placement sizes the same two regions for its actual token count.
        spool_tokens = 4*(self.b if self.h.get('nohbm_rightsize_workspace') else 256)
        spool=spool_tokens*136*512*8+spool_tokens*6*5120*4
        hbm=dense+routed_hbm+202758032400//64+kv+swa+spool
        assert max(usage)<=self.h['sram_bytes_per_core']
        if not self.h.get('no_hbm'):
            assert hbm<=self.h['hbm_bytes_per_card']
        rows=[{'core':c,'group':next((g for g,cs in enumerate(GROUPS) if c in cs),None),'role':'matrix' if c in MAIN else 'auxiliary','routed_fp4_scales':routed[c],'public_weights':public[c],'shared_weights':shared[c],'total':usage[c]} for c in range(136)]
        return {'within_capacity':True,'per_card_hbm_bytes':hbm,'per_card_sram_bytes':sum(usage),'per_core':rows,
                'routed_fp4_scales_resident':sum(routed),'public_resident':sum(public),'shared_resident':sum(shared),
                'dense_backing':dense,'routed_physical_backing':routed_hbm,'engram_hbm':202758032400//64,
                'kv_bytes':kv,'swa_bytes':swa,'hb_workspace_spool':spool,'index_prefix_sram':index,
                'fixed_placement_across_batches':True,'init_minimum_seconds':sum(usage)/10e12,'initialization_measured':False}

    def stage(self,card,name,deps,flops,traffic,*,unit='Vec',dtype='bf16',shape=None,cores=None,per_core=None,output_bytes=None,outputs=None,kv_formats=None,cube_flops_per_cycle=None,cube_launches=1,staging_output_spans=None,**meta):
        cores=tuple(cores or self.current_cores);s=self.s;deps=tuple(deps)
        parts=per_core or _uniform_stage_parts(int(flops),int(traffic),len(cores))
        if self.h.get('mhc_distributed_norm') and s.context.get('layer_id',40)<40 and name in (
                'mHC.attn_post','mHC.ffn_post'):
            rows = flops//(5120*40)
            start = meta.get('token_offset',s.context.get('query_tile',0)*32)
            meta['coefficient_row_offset_bytes'] = coefficient_row_offset(self.mhc_coefficient_layout,name,start,rows)
            parts = [(work,nbytes+rows*20*4) for work,nbytes in parts]
            if self.h.get('mhc_carried_mix'):
                deps += (self.carried_coefficients(card,name,start,s.context['layer_id']),)
                meta.update(coefficient_layer_id=s.context['layer_id'],coefficient_role=name.split('.')[1].split('_')[0])
        if unit=='Cube':
            peak = (self.h['cube_flops_per_s_per_core'][dtype] if cube_flops_per_cycle is None
                    else cube_flops_per_cycle*self.h['core_hz'])
            rate = peak*self.h['cube_efficiency']
        else:
            rate = vector_rate(self.h)
        trace = s.tracing_card(card)
        fused = None
        if (unit=='Vec' and name in ('expert.swiglu','shared.swiglu')
                and self.h.get('ssm_vector_templates')):
            # The calibrated arithmetic stays unchanged. Both Gate and Up
            # are stored as BF16 after the FP32 accumulators are cast.
            pair = 4 if self.h.get('deepinfer_precision') else 8
            if per_core is None:
                assert traffic%pair==0 and flops==18*(traffic//pair)
                elements=[split(traffic//pair,len(cores),i) for i in range(len(cores))]
                parts=[(18*m,pair*m) for m in elements]
            else:
                assert all(n%pair==0 for _,n in parts)
                elements=[n//pair for _,n in parts]
            fused=tuple(swiglu_workers(m) for m in elements)
            if outputs is None and output_bytes is None:
                outputs=[2*m for m in elements]  # BF16, two bytes per output
        if (not trace and s.native is not None and unit in ('Cube','Vec')
                and staging_output_spans is None):
            calibrated = fused
            if kv_formats is not None and 'ssm_vector' in self.h:
                # The SSM calibration is fixed for this workload. Cache only
                # each lane's prescribed duration, not its queue position.
                signature = tuple(kv_formats)
                calibrated = self.kv_worker_costs.get(signature)
                if calibrated is None:
                    calibrated = tuple((tuple if s.pe_mode else max)(vector_workers(self.h,'kv',*fmt)) for fmt in signature)
                    self.kv_worker_costs[signature] = calibrated
            return s.native.stage(s,card,cores,parts,deps,self.ledger[name],unit=='Cube',rate,cube_launches,outputs,output_bytes,calibrated,vector_kind(name) if s.pe_mode else 1)
        flops=sum(f for f,n in parts);traffic=sum(n for f,n in parts)
        self.ledger[name]['FLOPs']+=flops;self.ledger[name]['logical_bytes']+=traffic;self.ledger[name]['calls']+=1
        ready=max((d.end for d in deps),default=0);ends=[]
        for i,(c,(f,n)) in enumerate(zip(cores,parts)):
            if not f and not n:continue
            key=f'System/Cards/Card {card}/Die {c//34}/Core {c}'
            read_ticks=self.h['sram_first_ticks']+math.ceil(n*66e9/self.h['sram_Bps_per_core'])
            ct=640*cube_launches+math.ceil(f*66e9/rate) if unit=='Cube' else vector_ticks(f,rate)
            workers=fused[i] if fused is not None else ()
            if workers:
                ct=max(workers)
            if kv_formats is not None and 'ssm_vector' in self.h:
                workers=vector_workers(self.h,'kv',*kv_formats[i])
                ct=max(workers)
            written=outputs[i] if outputs is not None else split(output_bytes,len(cores),i) if output_bytes is not None else math.ceil(n/8)
            wt=40+math.ceil(written*66e9/self.h['sram_Bps_per_core'])
            if staging_output_spans is not None:
                assert len(cores)==1 and sum(size for _,size in staging_output_spans)==written
                wt=sum(40+math.ceil(size*66e9/self.h['sram_Bps_per_core']) for _,size in staging_output_spans)
            write_port=key+('/SRAM' if self.h.get('no_hbm') else '/MEM')
            if not trace and not s.pe_mode:
                t=ready
                for resource,duration,nb,ff in [(key+'/SRAM',read_ticks,n,0),(key+'/'+unit,ct,0,f),(write_port,wt,written,0)]:
                    start,end=s.allocate(resource,t,duration);st=s.stats[resource]
                    st['bytes']+=nb;st['flops']+=ff;st['busy_ticks']+=duration;st['queue_ticks']+=start-t;st['events']+=1;t=end
                s.count+=3;ends.append(Done(s.count-1,t))
            else:
                cm=dict(meta)
                if 'output_columns_by_lane' in cm:cm['output_columns']=cm.pop('output_columns_by_lane')[i]
                if 'staging_output_offsets' in cm:cm['staging_output_offset_bytes']=cm.pop('staging_output_offsets')[c]
                if 'staging_input_offsets' in cm:cm['staging_input_offset_bytes']=cm.pop('staging_input_offsets')[c]
                if 'staging_selected_offsets' in cm:cm['staging_selected_offset_bytes']=cm.pop('staging_selected_offsets')[c]
                read=s.event(name+'.read',key+'/SRAM',deps,ticks=read_ticks,nbytes=n,**cm)
                task=s.event(name,key+'/'+unit,[read],ticks=ct,flops=f,dtype=dtype,tensor_tile_range={'core_partition':i,'cores':len(cores),'shape':shape},
                             vec_worker_ticks=workers,estimate_source='SSM tile calibration' if workers else 'fixed template analytical per-core cost',**cm)
                if staging_output_spans is not None:
                    cm['staging_output_spans'] = staging_output_spans
                ends.append(s.event(name+'.writeback',write_port,[task],ticks=wt,nbytes=written,**cm))
        return s.join(name+'.all_shards',ends or deps)

    def fetch_to(self,card,nbytes,deps,name,cores,**meta):
        nbytes=int(nbytes);read=self.s.memory(card,nbytes,deps,name,**meta)
        return self.s.tree([(card*160+c//34*40+37,router(card,c),split(nbytes,len(cores),i)) for i,c in enumerate(cores)],[read],name+'.noc_scatter')

    @staticmethod
    def packed_kv_sources(positions):
        # N64 output-column ownership: KV512 on eight cores, index128 on two.
        return [(c,positions*36) for c in GROUPS[0][:8]]+[(c,positions*34) for c in GROUPS[0][:2]]

    @staticmethod
    def swa_sources(rows):return [(c,rows*66) for c in GROUPS[0][:8]]

    @staticmethod
    def main_kv_sources(rows):return [(c,rows*66) for c in MAIN[:24]]

    def store_from(self,card,nbytes,deps,name,sources,**meta):
        """Legacy HBM hook; direct topology supplies explicit SRAM endpoints."""
        assert sum(n for _,n in sources)==nbytes
        return self.s.memory(card,nbytes,deps,name,**meta)

    def candidate_spool(self,card,size,deps,cores=AUX):
        gathered=self.s.tree([(router(card,c),hbm_router(card,c//34),split(size,128,i)) for i,c in enumerate(MAIN)],deps,'index.candidate_gather',collective=True)
        spool=self.s.memory(card,size,[gathered],'index.merge_workspace_write')
        return self.fetch_to(card,size,[spool],'index.merge_workspace_read',cores)

    def attention_working_set(self,card,amount,deps,cores,group,parts=None):
        read=self.s.memory(card,amount,deps,'attention.kv_working_set_read',target_die=cores[0]//34,group_id=group)
        if parts is None:
            return self.s.tree([(hbm_router(card,cores[0]//34),router(card,c),amount) for c in cores],[read],f'attention.kv_delivery.G{group}',broadcast=True)
        rows=sum(p['rows'] for p in parts);assert amount%rows==0
        return self.s.tree([(hbm_router(card,cores[0]//34),router(card,cores[p['lane']]),p['rows']*(amount//rows)) for p in parts],
                           [read],f'attention.kv_row_scatter.G{group}')

    def engram_lookup(self,card,dest,rows,deps):
        port=hbm_router(dest,card%4)
        request=self.s.transfer(router(card,AUX[0]),port,rows*8,deps,'engram.lookup_request')
        read=self.s.memory(dest,rows*264,[request],'engram.table_rows')
        return self.s.transfer(port,router(card,AUX[0]),rows*264,[read],'engram.row_return')

    def engram_delivery(self,card,q,responses):return responses

    def expert_output_store(self,card,slot,nbytes,deps,**meta):
        core=GROUPS[slot][0]
        drain=self.s.transfer(router(card,core),hbm_router(card,core//34),nbytes,deps,'expert.output_to_hbm')
        return self.s.memory(card,nbytes,[drain],'expert.output_spool_write',physical_slot=slot,**meta)

    def expert_input(self,card,slot,rows,deps,shared,**meta):
        inp=self.fetch_to(card,rows*5120*2,deps,'shared.input' if shared else 'expert.input',GROUPS[slot],physical_slot=slot,**meta)
        return self.collective(card,inp,rows*5120*2,'expert.input_broadcast',GROUPS[slot])

    def expert_output(self,card,slot,rows,dep,**meta):
        out=self.collective(card,dep,rows*5120*2,'expert.output_gather',GROUPS[slot],broadcast=False)
        return self.expert_output_store(card,slot,rows*5120*2,[out],**meta)

    def moe_dispatch(self,owner,dest,slot,count,deps,source_spool,**meta):
        size=count*(5120*2+8)
        assert size<=self.h['core_comm_bytes'],'one deterministic route bucket exceeds finite receive buffer'
        arrival=self.s.transfer(router(owner,AUX[0]),hbm_router(dest,slot//2),size,deps,'moe.dispatch',physical_slot=slot,logical_expert=meta['logical_expert'])
        return self.s.memory(dest,count*5120*2,[arrival],'moe.dispatch_spool_write',physical_slot=slot,owner_card=owner,
                             input_row_offset=meta['input_row_offset'],input_rows=count)

    def moe_return(self,dest,slot,owner,count,deps,**meta):
        read=self.s.memory(dest,count*5120*2,deps,'moe.return_spool_read',**meta)
        return self.s.transfer(hbm_router(dest,slot//2),router(owner,AUX[0]),count*5120*2,[read],'moe.combine_return',physical_slot=slot)

    def shared_return(self,card,q,dep):return dep

    def shared_return_groups(self,card,q,dep,tile_rows):
        return self.shared_return(card,q,dep)

    def dispatch_buckets(self, route, routes, source_spools):
        for owner, counts in route.items():
            for key, count in sorted(counts.items()):
                yield owner, key, count

    def fetch(self,card,nbytes,deps,name,**meta):return self.fetch_to(card,nbytes,deps,name,self.current_cores)

    def weight(self,card,nbytes,deps,name):
        # Fallback only for aggregated inherited DSpark/Engram operations.
        # These weights stay in HBM; explicit matrices use tensor placement.
        return self.fetch_to(card,math.ceil(nbytes),deps,name,MAIN)

    def weight_refill(self,card,shards,deps,name,key):
        return self.fetch_to(card,sum(x['bytes'] for x in shards if not x['resident']),deps,name,
                             tuple(x['core'] for x in shards))

    def collective(self,card,dep,nbytes,name,cores,broadcast=True):
        root=cores[0]
        gathered=self.s.tree([(router(card,c),router(card,root),split(nbytes,len(cores),i)) for i,c in enumerate(cores)],[dep],name+'.gather',collective=True)
        if not broadcast:return gathered
        return self.s.tree([(router(card,root),router(card,c),nbytes) for c in cores],[gathered],name+'.broadcast',broadcast=True,collective=True)

    def tp(self,card,dep,nbytes,name):return self.collective(card,dep,nbytes,name,self.current_cores)

    def pack_dense(self, card, name, deps, cores, elements):
        # One E8M0 byte per 32 E4M3 elements. A source owns complete groups.
        assert len(cores) == len(elements) and all(n % 32 == 0 for n in elements)
        ops = self.h['routed_expert_fp8']['quant_ops_per_element']
        return self.stage(card, name+'.mxfp8_pack', deps, 0, 0, cores=cores,
                          per_core=[(n*ops, n*2) for n in elements],
                          outputs=[n+n//32 for n in elements],
                          storage_dtype='e4m3+e8m0', scale_block_elements=32)

    def gemm(self,card,name,key,m,deps,*,k=None,n=None,cores=None,storage=None,result_bytes=None):
        if key in self.weights:
            info=self.weights[key];k,n,storage=info['k'],info['n'],info['dtype'];shards=info['shards'];cores=tuple(x['core'] for x in shards)
        else:
            cores=tuple(cores)
            layer, _, tensor = key.partition('.')
            balanced = (storage=='fp4' and self.h.get('expert_balanced_columns',False)
                        and tensor.startswith('slot') and layer.isdecimal() and int(layer)<40)
            partition = expert_columns(n,len(cores),balanced=balanced)
            shards=[{'core':c,'bytes':sum(packed(k,pad,storage) for _,_,pad in tiles),'resident':True,'columns':tiles}
                    for c,tiles in zip(cores,partition)]
        aligned = self.h.get('deepinfer_precision',False)
        packed_input = aligned and storage == 'fp8'
        if packed_input and name in ('engram.key_value','dspark.features','dspark.main_kv'):
            # These producers deliver BF16 to each active column worker.
            deps = [self.pack_dense(card,name,deps,cores,
                                    [m*k if x['bytes'] else 0 for x in shards])]
        miss=sum(x['bytes'] for x in shards if not x['resident'])
        loaded=self.weight_refill(card,shards,deps,name+'.weight_refill',key) if miss else self.s.join(name+'.resident',deps)
        # Only the fixed layout is cacheable. Residency changes while a weight is
        # staged, so the actual refill and dependency join above run on every call.
        cacheable = (self.s.native is not None and key in self.weights and
                     self.weights[key] is self.fixed_layouts.get(key))
        cost_key = key,m
        plan = self.matrix_costs.get(cost_key) if cacheable else None
        if plan is None:
            mt=math.ceil(m/32);kp=math.ceil(k/128)*128
            split_k='k_range' in shards[0]
            parts=[];converted=[];reductions=[];valid_rows=[]
            for shard in shards:
                width=sum(pad for _,_,pad in shard['columns']);valid=sum(v for _,v,_ in shard['columns'])
                valid_rows.append(m*valid)
                if not width:
                    parts.append((0,0));converted.append((0,0));reductions.append((0,0));continue
                local_k=shard['k_range'][1] if split_k else k
                local_padded_k=math.ceil(local_k/128)*128
                f=2*(mt*32)*local_padded_k*width
                # Y = XW has no input C. The FP32 write and K reduction
                # below have separate SRAM events and dependencies.
                a_bytes = local_padded_k * (33 if packed_input else 64)
                traffic=mt*(shard['bytes']+a_bytes)
                parts.append((f,traffic));converted.append((mt*local_k*width*4,mt*(shard['bytes']+local_k*width*2)))
                # The draft Markov head adds its BF16 product to FP32 logits.
                add_logits = aligned and key=='dspark.markov'
                reductions.append((max(0,local_padded_k//128-1)*mt*32*width+add_logits*m*valid,
                                   mt*32*width*8+add_logits*m*valid*4))
            plan = mt,kp,split_k,parts,converted,reductions,valid_rows
            if cacheable:
                self.matrix_costs[cost_key] = plan
        mt,kp,split_k,parts,converted,reductions,valid_rows = plan
        if storage=='fp4':
            loaded=self.stage(card,name+'.fp4_unpack_scale',[loaded],0,0,cores=cores,per_core=converted,output_bytes=0,
                logical_dtype='fp4_packed+scale32',converted_dtype='bf16',scratch_max_bytes=2*128*64*2)
        compute_dtype=self.h['fp4_compute_dtype'] if storage=='fp4' else storage
        compute=self.stage(card,name,[loaded],0,0,unit='Cube',dtype=compute_dtype,cores=cores,per_core=parts,outputs=[count*4 for count in valid_rows],shape=[m,k,n],
                activation_dtype='mxfp8' if packed_input else 'bf16',accumulator_dtype='fp32',
                logical_FLOPs=2*m*k*n,padded_M=mt*32,padded_K=kp,tile=[32,128,64],weight_tensor=key,
                output_columns_by_lane=[x['columns'] for x in shards],group_id=next((g for g,v in enumerate(GROUPS) if tuple(cores)==v),-1))
        if result_bytes is None:
            fp32_result = aligned and (key in ('lm_head','dspark.markov') or name=='moe.router')
            result_bytes = 4 if split_k or fp32_result else 2
        if aligned and name=='attention.wo_a':
            # FP8 einsum epilogue. Quantize directly from the FP32 reduction
            # without a BF16 spill. Each output tile owns whole scale groups.
            assert all(count%32==0 for count in valid_rows)
            ops = self.h['routed_expert_fp8']['quant_ops_per_element']
            return self.stage(card,name+'.k_reduce_mxfp8_pack',[compute],0,0,cores=cores,
                per_core=[(work+ops*count,traffic) for (work,traffic),count in zip(reductions,valid_rows)],
                outputs=[count+count//32 for count in valid_rows],
                storage_dtype='e4m3+e8m0',scale_block_elements=32,accumulator_dtype='fp32')
        return self.stage(card,name+'.k_reduce',[compute],0,0,cores=cores,per_core=reductions,outputs=[count*result_bytes for count in valid_rows],
                          reduction='FP32 partial sum across K128 tiles; no free allreduce')

    def mhc_coefficients(self,card,dep,q,name,key):
        if not self.h.get('mhc_split_k',False):
            return self.gemm(card,name,key,q,[dep])
        s = self.s
        spec = self.weights[key]
        cores = MHC_CORES
        root = router(card,cores[0])
        k,n = spec['k'],spec['n']
        # MAIN keeps equal contiguous shares of the previous residual. Each
        # coefficient worker consumes eight consecutive shares along K.
        lane_bytes = q * (k//len(MAIN)) * 2
        contributions = q * n * 4
        scratch = max(lane_bytes * (len(MAIN)//len(cores)) + contributions,
                      contributions * (len(cores)+1))
        if scratch > self.h['core_workspace_bytes']:
            raise ValueError('mHC split-K operands exceed the reserved workspace')
        carried = self.h.get('mhc_carried_mix') and s.context['layer_id']<40
        projection = {c:self.mhc_overlap_scratch[c]['projection_base'] for c in cores} if carried else {}
        lease = self.mhc_projection_release.get(card) if carried else None
        inputs = [(router(card,core),router(card,cores[i//8]),lane_bytes)
                  for i,core in enumerate(MAIN) if core != cores[i//8]]
        input_reads = [s.memory(card,lane_bytes,[dep,lease] if lease is not None else [dep],
                               name+'.input_sram_read',hbm=False,core=c)
                       for i,c in enumerate(MAIN) if c != cores[i//8]]
        fetched = s.tree(inputs,input_reads,name+'.input_shards',collective=True)
        input_writes = [s.memory(card,7*lane_bytes,[fetched],name+'.input_sram_write',hbm=False,core=c,
                                 **({'staging_offset_bytes':projection[c]} if carried else {})) for c in cores]
        partial = self.gemm(card,name,key,q,input_writes)
        partial_reads = [s.memory(card,contributions,[partial],name+'.partial_sram_read',hbm=False,core=c,
                                  **({'staging_offset_bytes':projection[c]+8*lane_bytes} if carried else {}))
                         for c in cores[1:]]
        gathered = s.tree([(router(card,c),root,contributions) for c in cores[1:]],
                          partial_reads,name+'.partial_gather',collective=True)
        available = s.memory(card,contributions*(len(cores)-1),[gathered],
                             name+'.partial_sram_write',hbm=False,core=cores[0],
                             **({'staging_offset_bytes':projection[cores[0]]} if carried else {}))
        done = self.stage(card,name+'.partial_reduce',[available],q*n*(len(cores)-1),
                          contributions*len(cores),cores=(cores[0],),
                          output_bytes=contributions,accumulator_dtype='fp32')
        return done

    def carried_coefficients(self,card,name,first,layer):
        role = 'ffn' if 'ffn' in name else 'attn'
        version,done = self.mhc_wave_coefficients[card,role,first]
        if version != (self.iteration,layer):
            raise ValueError(f'stale mHC {role} coefficients on Card {card}, layer {layer}, row {first}')
        return done

    def carried_mhc_input(self,card,dep,rows,name,first,source,source_layer,*,output_bytes):
        deps = [dep]
        traffic = rows*5120*8
        meta = dict(coefficient_layer_id=source_layer,coefficient_role=source or 'identity')
        if source:
            deps.append(self.carried_coefficients(card,source,first,source_layer))
            traffic += len(MAIN)*rows*4*4
            meta['coefficient_row_offset_bytes'] = coefficient_row_offset(self.mhc_coefficient_layout,source,first,rows)
        if name=='mHC.attn_pre.mix' and self.s.context.get('decode_input_wave'):
            meta['staging_input_offsets'] = self.decode_residual_offsets(first)
        work = rows*5120*(7 if name=='target.hc_head.pre_mix' else 4*20)
        return self.stage(card,name,deps,work,traffic,cores=MAIN,output_bytes=output_bytes,**meta)

    def mhc(self,card,dep,q,name):
        suffix='mhc_ffn' if 'ffn' in name else 'mhc_attn';layer=self.s.context['layer_id']
        distributed_norm = (self.h.get('mhc_distributed_norm') and layer<40
                            and 'attention_buffer_bank' in self.s.context)
        distributed = ((self.h.get('moe_router_split_k') and layer<40 and name=='mHC.ffn_pre')
                       or (name=='mHC.attn_pre' and compression_split_enabled(self.h,self.m,layer)))
        output = q*5120*2 if distributed or self.h.get('deepinfer_precision') else None
        carried = self.h.get('mhc_carried_mix') and distributed_norm
        if carried:
            first = self.s.context['query_tile']*32
            role = 'ffn' if 'ffn' in name else 'attn'
            incoming = 'attn' if role=='ffn' else 'ffn' if layer else None
            incoming_layer = layer if role=='ffn' else layer-1
            mixed = self.carried_mhc_input(card,dep,q,name+'.mix',first,incoming,
                                           incoming_layer,output_bytes=output)
        coeff=self.mhc_coefficients(card,dep,q,name+'.coefficients',f'{layer}.{suffix}')
        if distributed_norm:
            norm, scale_offset = residual_rsqrt(self,card,dep,q,name)
            v, scale = normalize_coefficients(self,card,q,name,coeff,norm,scale_offset)
        else:
            coeff=self.s.tree([(router(card,GROUPS[0][0]),router(card,c),q*24*4) for c in AUX],[coeff],name+'.coefficient_delivery',broadcast=True)
            v=self.stage(card,name+'.sinkhorn_norm',[coeff],q*(20*16*12+5120*4*3),q*5120*8,cores=AUX)
        if carried:
            self.mhc_projection_release[card] = scale
            self.mhc_wave_coefficients[card,role,first] = ((self.iteration,layer),v)
            return mixed
        if distributed_norm:
            offset = coefficient_row_offset(self.mhc_coefficient_layout,name,self.s.context['query_tile']*32,q)
            return self.stage(card,name+'.mix',[v],q*5120*4*20,q*5120*8+len(MAIN)*q*4*4,
                              cores=MAIN,output_bytes=output,coefficient_row_offset_bytes=offset)
        return self.stage(card,name+'.mix',[v],q*5120*4*20,q*5120*8,cores=MAIN,output_bytes=output)

    def attention(self,card,dep,layer,q,draft):
        # Fixed M32 stream keeps complete broadcasts and quantized working sets
        # below explicitly reserved per-core buffers, at every batch point.
        s=self.s;chunks=[];chain=dep
        for first in range(0,q,32):
            rows=min(32,q-first);s.context['query_tile']=first//32
            pre=self.mhc(card,chain,rows,'mHC.attn_pre')
            qa=self.gemm(card,'attention.q_a',f'{layer}.q_a',rows,[pre])
            qa=self.collective(card,qa,rows*1280*2,'attention.q_a_allgather',MAIN)
            kv=self.gemm(card,'attention.kv',f'{layer}.kv',rows,[pre])
            kv=self.stage(card,'attention.kv_norm_rope_quant',[kv],rows*512*14,rows*512*8,cores=GROUPS[0])
            ratio=self.m['compress_ratios'][layer] if not draft else 0
            if not draft and layer in (2,8,14,20):
                comp=self.gemm(card,'kv.compression',f'{layer}.compress',rows,[pre])
                if ratio==2:
                    gate=self.gemm(card,'kv.compression_gate',f'{layer}.compress_gate',rows,[pre])
                    comp=self.stage(card,'kv.pool_norm_quant',[comp,gate],rows*512*24,rows*512*12,cores=GROUPS[0])
                comp=self.gemm(card,'index.key_projection',f'{layer}.index_k',rows//ratio,[comp])
                self.state[card,layer]=self.store_from(card,(rows//ratio)*356,[comp],'kv.packed_append',self.packed_kv_sources(rows//ratio),source_layer=layer,version=self.iteration+1,query_tile=first//32)
                kv=s.join('kv.append_visible',[kv,self.state[card,layer]])
            if not draft and layer in (2,8,14,20,24,28,32,36):
                src=max(x for x in (2,8,14,20) if x<=layer);length=131072//(2 if src<20 else 1)
                if layer>20:length=16384
                iq=self.gemm(card,'index.query_projection',f'{layer}.index_q',rows,[qa,kv])
                iw=self.gemm(card,'index.weight_projection',f'{layer}.index_weight',rows,[pre])
                prefix=min(length,126976//(2 if src<20 else 1)) if layer<=20 else 0
                ext=self.fetch_to(card,rows*(length-prefix)*68,[iq,iw],'index.private_or_candidate_read',MAIN)
                cache=s.tree([(router(card,AUX[i//16]),router(card,c),split(prefix*68,128,i)) for i,c in enumerate(MAIN)],[iq], 'index.prefix_cache_delivery')
                iq=self.stage(card,'index.query_key_dequant',[ext,cache],rows*length*128*2,rows*length*68,cores=MAIN)
                score=self.stage(card,'index.score',[iq],2*rows*32*128*length,rows*length*68,unit='Cube',dtype='bf16',cores=MAIN,shape=[rows,32,128,length])
                local=self.stage(card,'index.local_topk',[score],rows*length*12,rows*length*4,cores=MAIN)
                size=rows*128*min(512,math.ceil(length/128))*8
                merge=self.candidate_spool(card,size,[local])
                chosen=self.stage(card,'index.candidate_merge_topk',[merge],rows*128*512*12,size,cores=AUX)
                self.state[card,'index',first]=chosen
            selected=512 if ratio else 0
            selectdep=self.state.get((card,'index',first),kv)
            # Each group reads through its local die HBM interface. All eight
            # returned copies consume the SAME card-level HBM service budget.
            amount=rows*(selected*288+128*528)
            read_deps=[kv,selectdep]
            swa=self.store_from(card,rows*528,[kv],'attention.swa_append',self.swa_sources(rows),ring_size=128,query_tile=first//32)
            group_outputs=[]
            for g,cores in enumerate(GROUPS):
                query=self.gemm(card,'attention.q_b',f'{layer}.q_b.{g}',rows,[qa])
                query=self.stage(card,'attention.q_norm_rope',[query],rows*4096*14,rows*4096*4,cores=cores)
                query=self.collective(card,query,rows*4096*2,'attention.group_query_gather',cores)
                # Local-port stream fans out over this die mesh; no other SRAM
                # acts as an HBM relay. Long KV backing remains owner-local.
                delivery=self.attention_working_set(card,amount,read_deps,cores,g)
                dq=self.stage(card,'attention.kv_unpack_scale',[delivery],rows*(selected+128)*512*4,amount,cores=cores,converted_dtype='bf16')
                pos=128+selected+(3 if draft else 4)
                qk=self.stage(card,'attention.qk',[query,dq,swa],2*32*8*512*(math.ceil(pos/64)*64),rows*8*pos*4,unit='Cube',dtype='bf16',cores=cores,shape=[rows,8,pos,512],head_range=[g*8,(g+1)*8])
                soft=self.stage(card,'attention.softmax',[qk],rows*8*pos*12,rows*8*pos*4,cores=cores)
                av=self.stage(card,'attention.av',[soft],2*32*8*512*(math.ceil(pos/128)*128),rows*8*512*4,unit='Cube',dtype='bf16',cores=cores,head_range=[g*8,(g+1)*8])
                av=self.stage(card,'attention.av_k_reduce',[av],32*8*512*(math.ceil(pos/128)-1),32*8*512*8,cores=cores)
                av=self.collective(card,av,rows*4096*2,'attention.head_output_gather',cores)
                group_outputs.append(self.gemm(card,'attention.wo_a',f'{layer}.wo_a.{g}',rows,[av]))
            out=s.join('attention.eight_output_groups',group_outputs)
            out=self.collective(card,out,rows*8192*2,'attention.output_groups_allgather',MAIN)
            out=self.gemm(card,'attention.wo_b',f'{layer}.wo_b',rows,[out])
            out=self.collective(card,out,rows*5120*2,'attention.hidden_allgather',MAIN)
            chain=self.stage(card,'mHC.attn_post',[out],rows*5120*40,rows*5120*8,cores=MAIN)
            chunks.append(chain)
        s.context.pop('query_tile',None)
        return s.join('attention.query_tiles_complete',chunks)

    def engram(self,card,dep,q,layer):
        s=self.s;hashed=self.stage(card,'engram.hash',[dep],q*24*32,q*24*8,cores=AUX);responses=[]
        for dest in range(64):
            rows=split(q*24,64,dest)
            if not rows:continue
            responses.append(self.engram_lookup(card,dest,rows,[hashed]))
        x=self.gemm(card,'engram.key_value',f'{layer}.engram',q,self.engram_delivery(card,q,responses))
        return self.stage(card,'engram.gate_norm_residual',[x],q*5120*24,q*5120*4,cores=MAIN)

    def expert(self,card,slot,count,deps,layer,shared=False,input_jobs=None,tile_outputs=None):
        s=self.s;cores=GROUPS[slot];completed=[];chain=s.join('expert.inputs_ready',deps)
        initial=chain
        pipelined=self.pipeline_policy!='serial'
        banks=self.expert_banks.setdefault((card,slot),[None,None]) if pipelined else None
        for first in range(0,count,32):
            m=min(32,count-first);s.context['expert_tile']=first//32
            # Two independent staging banks. Future tiles wait for that bank's
            # previous output commit, not the immediately preceding tile.
            if pipelined:
                bank=(first//32)%2;previous=banks[bank]
                tile_deps=[initial]+([previous] if previous is not None else [])
                if input_jobs is not None:tile_deps+=input_jobs[first//32]['deps']
                acquired=max(d.end for d in tile_deps)
                active=sum(d is not None and d.end>acquired for d in banks)
                assert active<=1
                ps=self.pipeline_stats;ps['tiles']+=1;ps['reuses']+=previous is not None
                ps['max_inflight_tiles']=max(ps['max_inflight_tiles'],active+1)
                ps['overlapping_tile_starts']+=active>0
                s.context.update(expert_buffer_bank=bank,expert_group=slot,
                                 expert_buffer_relative_offset=bank*self.pipeline_layout['bank_stride_bytes'])
            else:tile_deps=[chain]
            # Full queued activations remain in owner HBM; only M32 enters group.
            inp=self.expert_input(card,slot,m,tile_deps,shared,input_row_offset=first,input_rows=m)
            def mat(which,k,n,deps):
                key=f'{layer}.shared.{which}' if shared else f'{layer}.slot{slot}.{which}'
                return self.gemm(card,'shared.'+which if shared else 'expert.'+which,key,m,deps,k=k,n=n,cores=cores,storage='fp8' if shared else 'fp4')
            packed_shared = shared and self.h.get('deepinfer_precision')
            if packed_shared:
                inp=self.pack_dense(card,'shared.input',[inp],cores,[m*5120]*len(cores))
            gate=mat('gate',5120,2304,[inp]);up=mat('up',5120,2304,[inp])
            intermediate_bytes=m*2304*2
            if packed_shared:
                widths=[sum(v for _,v,_ in spans) for spans in columns(2304,len(cores))]
                act=self.stage(card,'shared.swiglu',[gate,up],0,0,cores=cores,
                               per_core=[(m*n*18,m*n*4) for n in widths])
                act=self.pack_dense(card,'shared.swiglu',[act],cores,[m*n for n in widths])
                intermediate_bytes=packed(m,2304,'fp8')
            else:
                act=self.stage(card,'shared.swiglu' if shared else 'expert.swiglu',[gate,up],
                               m*2304*18,m*2304*8,cores=cores)
            act=self.collective(card,act,intermediate_bytes,'expert.local_intermediate',cores)
            down=mat('down',2304,5120,[act])
            chain=self.expert_output(card,slot,m,down,output_row_offset=first);completed.append(chain)
            if tile_outputs is not None:tile_outputs.append(chain)
            if pipelined:
                assert previous is None or previous.end<=acquired
                banks[bank]=chain
                if len(ps['lease_samples'])<64:
                    ps['lease_samples'].append({'card':card,'group':slot,'layer':layer,
                        'iteration':self.iteration,'tile':first//32,'rows':m,'bank':bank,
                        'acquire_tick':acquired,'previous_release_tick':previous.end if previous else None,
                        'release_tick':chain.end,'release_event_id':chain.id})
        s.context.pop('expert_tile',None)
        for field in ('expert_buffer_bank','expert_group','expert_buffer_relative_offset'):s.context.pop(field,None)
        return s.join('shared.complete' if shared else 'expert.complete',completed or deps)

    def schedule_ready_returns(self, pending):
        ready_returns = {}
        for _,key,count,deps,meta in sorted(pending,key=lambda job: job[:2]):
            owner,dest,slot = key[:3]
            ready_returns[key]=self.moe_return(dest,slot,owner,count,deps,**meta)
        return ready_returns

    def prepare_moe_inputs(self,inputs,q,draft,layer):
        routes=[];shared=[];source_spools=[]
        s=self.s
        # Attention has completed on the physical card before its MoE phase.
        for c,dep in enumerate(inputs):
            norm=self.mhc(c,dep,q,'mHC.ffn_pre')
            logits=self.gemm(c,'moe.router',f'{layer}.router',q,[norm])
            routes.append(self.stage(c,'moe.router_topk',[logits],q*(128 if draft else 384)*12,q*(128 if draft else 384)*4,cores=AUX))
            source=self.store_from(c,q*5120*2,[norm],'shared.input_spool_write',[(core,split(q*5120*2,len(MAIN),i)) for i,core in enumerate(MAIN)])
            source_spools.append(source)
            shared.append(self.expert(c,7,q,[source],layer,True))
        return routes,shared,source_spools

    def dispatch_moe_buckets(self,route,routes,source_spools,masks,row_offsets,draft):
        for owner,(dest,slot),count in self.dispatch_buckets(route,routes,source_spools):
            stored=self.moe_dispatch(owner,dest,slot,count,[routes[owner]],source_spools[owner],logical_expert=(dest+64*slot if slot<(2 if draft else 6) else (dest-32)%64),input_row_offset=row_offsets[owner,dest,slot])
            yield (owner,dest,slot),count,stored

    def before_moe_returns(self, layer, q, draft):
        """Allow independent traffic to reserve existing resources before returns."""

    def before_target_embedding(self, dependencies, q):
        """Reserve input-dependent work when draft verification tokens are known."""

    def moe_early_expert_slots(self, layer, draft):
        if draft or not self.h.get('moe_interleave_dispatch_return'):
            return None
        # The two replica groups and one of the five full-load groups per card.
        # Rotate the full-load group across cards/layers to spread Die traffic.
        return tuple(tuple(sorted((0,1+(card+layer)%5,6))) for card in range(64))

    def moe(self,inputs,q,draft):
        s=self.s;layer=s.context['layer_id'];top=3 if draft else 6;route=self.routing[self.route_cursor];totals=self.route_totals[self.route_cursor]
        tile_rows=self.h.get('combine_tile_rows',0)
        masks=self.route_group_masks[self.route_cursor] if tile_rows else None
        row_groups = self.route_row_groups[self.route_cursor] if self.route_row_groups else None
        single_wave_returns = not draft and self.h.get('moe_return_single_wave_packets')
        return_ids = self.return_row_ids[self.route_cursor] if self.return_row_ids else None
        self.route_cursor+=1
        routes,shared,source_spools=self.prepare_moe_inputs(inputs,q,draft,layer)
        inbox=defaultdict(list);buckets=defaultdict(list)
        # Static owner-major row layout, identical for serial and streaming.
        # It avoids introducing unmodeled compaction/gather traffic.
        row_offsets={};row_counts=defaultdict(int)
        for owner in sorted(route):
            for key,count in sorted(route[owner].items()):
                expert = key[:2]
                row_offsets[owner,*key]=row_counts[expert];row_counts[expert]+=count
        experts={};streamed={}
        interleave = not draft and self.h.get('moe_expert_wave_interleave',False)

        def execute_experts(slots_by_card):
            for c in range(64):
                pending_waves = []
                for slot in slots_by_card[c]:
                    if self.pipeline_policy=='expert_streaming':
                        from .pipeline import pack_arrivals
                        physical_offsets = append_claims = None
                        if not draft and self.h.get('moe_arrival_tiles',False):
                            physical_offsets = {key: row_offsets[key] for key,_,_ in buckets[c,slot]}
                        if not draft and self.h.get('moe_receiver_append',False):
                            append_claims = {key: self.expert_inbox_claims[key] for key,_,_ in buckets[c,slot]}
                        jobs,owners=pack_arrivals(buckets[c,slot],physical_offsets=physical_offsets,
                                                  append_claims=append_claims);outputs=[]
                        if append_claims is not None:
                            for key,rows,visible in buckets[c,slot]:
                                claim = append_claims[key]
                                assert claim.end <= visible.end
                                if s.capture:
                                    s.event('expert.inbox_append_address',None,[claim],
                                            owner_card=key[0],destination_card=c,physical_slot=slot,
                                            claim_event_id=claim.id,input_row_offset=owners[key]['row_offset'],
                                            reserved_rows=rows)
                            self.pipeline_stats['expert_inbox_append_tiles'] += len(jobs)
                        elif physical_offsets is None:
                            assert all(v['row_offset']==row_offsets[key] for key,v in owners.items())
                        assert sum(j['rows'] for j in jobs)==int(totals[c,slot])
                        if interleave:
                            waves = self.expert(c,slot,int(totals[c,slot]),[inputs[c]],layer,
                                                input_jobs=jobs,tile_outputs=outputs,yield_waves=True)
                            self._queue_expert_wave(pending_waves,experts,c,slot,waves)
                        else:
                            experts[c,slot]=self.expert(c,slot,int(totals[c,slot]),[inputs[c]],layer,
                                                        input_jobs=jobs,tile_outputs=outputs)
                        streamed[c,slot]=(owners,outputs)
                        all_ready=max((d.end for d in inbox[c,slot]),default=0)
                        self.pipeline_stats['early_input_tiles']+=sum(max([inputs[c].end]+[d.end for d in j['deps']])<all_ready for j in jobs)
                        self.pipeline_stats['contribution_rows']+=sum(j['rows'] for j in jobs)
                    else:
                        experts[c,slot]=self.expert(c,slot,int(totals[c,slot]),[inputs[c],*inbox[c,slot]],layer)
                prior_slot = None
                while pending_waves:
                    _,slot,waves = heappop(pending_waves)
                    self.pipeline_stats['expert_waves_issued'] += 1
                    self.pipeline_stats['expert_wave_group_switches'] += prior_slot is not None and slot != prior_slot
                    self._queue_expert_wave(pending_waves,experts,c,slot,waves)
                    prior_slot = slot

        def return_inputs(key,count):
            dest,slot = key[1:3]
            if self.pipeline_policy!='expert_streaming':
                return [experts[dest,slot]],{}
            owners,outputs=streamed[dest,slot];owner_rows=owners[key]
            assert owner_rows['rows']==count
            ready=[outputs[i] for i in owner_rows['tiles']]
            self.pipeline_stats['early_return_buckets']+=max(d.end for d in ready)<experts[dest,slot].end
            meta = dict(physical_slot=slot,output_row_offset=owner_rows['row_offset'],output_rows=count)
            if len(key) == 4:
                meta['dispatch_window'] = key[3]
            return ready,meta

        ready_returns={}
        fragments_by_owner = defaultdict(list) if row_groups is not None else None

        def issue_returns(slots_by_card):
            if not self.h.get('return_ready_order',False):
                return
            from .pipeline import return_fragment_key, stream_return_fragments
            pending=[]
            for owner,counts in route.items():
                cursor = 0
                for bucket,count in counts.items():
                    key = (owner,*bucket)
                    if bucket[1] not in slots_by_card[bucket[0]]:
                        cursor += count
                        continue
                    deps,meta=return_inputs(key,count)
                    if return_ids is not None:
                        meta['return_row_ids'] = tuple(return_ids[owner][bucket])
                        meta['return_map_first'] = cursor
                    ready=max(d.end for d in deps)
                    if fragments_by_owner is not None:
                        mask = masks[owner][bucket]
                        split_consumer = single_wave_returns and (mask & (mask-1))
                        if split_consumer or (len(deps)>1 and min(d.end for d in deps)<ready):
                            _,outputs=streamed[key[1:3]]
                            fragments = stream_return_fragments(
                                meta['output_row_offset'],row_groups[owner][cursor:cursor+count],outputs,
                                single_wave=single_wave_returns)
                            assert sum(n for _,n,_,_ in fragments)==count
                            if split_consumer:
                                ps = self.pipeline_stats
                                ps['single_wave_split_buckets'] = ps.get('single_wave_split_buckets',0)+1
                            self.pipeline_stats['stream_return_buckets'] += 1
                            self.pipeline_stats['stream_return_fragments'] += len(fragments)
                            for i,(offset,n,done,mask) in enumerate(fragments):
                                fragment=return_fragment_key(key,i)
                                info=dict(meta,output_row_offset=offset,output_rows=n,
                                          return_tile_fragment=i,token_group_mask=mask)
                                if return_ids is not None:
                                    start = offset-meta['output_row_offset']
                                    info['return_row_ids'] = meta['return_row_ids'][start:start+n]
                                    info['return_map_first'] = cursor+start
                                pending.append((done.end,fragment,n,[done],info))
                                fragments_by_owner[owner].append((fragment,mask))
                                if done.end<ready:
                                    self.pipeline_stats['stream_return_advanced_rows'] += n
                                    self.pipeline_stats['stream_return_lead_ticks'] += (ready-done.end)*n
                            cursor += count
                            continue
                        fragments_by_owner[owner].append((key,mask))
                        cursor += count
                    if self.h.get('moe_return_early_wave_priority') and not draft:
                        meta['token_group_mask'] = masks[owner][bucket]
                    pending.append((ready,key,count,deps,meta))
                if row_groups is not None:
                    assert cursor==len(row_groups[owner])
            if single_wave_returns:
                assert all(meta['token_group_mask'].bit_count()==1 for _,_,_,_,meta in pending)
            # Static output-ready timestamps are already known here. Reserve the
            # finite endpoints in release order, before unrelated late buckets
            # can lease their slots. Tie-break by stable bucket identity.
            ready_returns.update(self.schedule_ready_returns(pending))

        def start_early_returns(slots):
            execute_experts(slots)
            self.before_moe_returns(layer,q,draft)
            if self.h.get('moe_interleave_reserve_dispatch_slots'):
                with self.comm_release.reserve_first_half(AUX):
                    issue_returns(slots)
            else:
                issue_returns(slots)

        early_slots = self.moe_early_expert_slots(layer,draft)
        ready_expert_cut = not draft and self.h.get('moe_interleave_ready_experts')
        if ready_expert_cut:
            ready_slots = [[] for _ in range(64)]
            delivered_rows = defaultdict(int)
            early_expert_count = 0
            cut = (int((totals>0).sum())+7)//8
        for delivery in self.dispatch_moe_buckets(route,routes,source_spools,masks,row_offsets,draft):
            if delivery is None:
                assert early_slots is not None
                start_early_returns(early_slots)
                continue
            key,count,stored = delivery
            expert = key[1:3]
            inbox[expert].append(stored);buckets[expert].append((key,count,stored))
            if ready_expert_cut:
                delivered_rows[expert] += count
                if delivered_rows[expert]==totals[expert]:
                    card,slot = expert
                    ready_slots[card].append(slot)
                    early_expert_count += 1
                    if early_expert_count==cut:
                        early_slots = tuple(tuple(sorted(slots)) for slots in ready_slots)
                        start_early_returns(early_slots)
                        ready_expert_cut = False

        all_slots = range(3 if draft else 7)
        if early_slots is None:
            final_slots = (all_slots,)*64
        else:
            final_slots = tuple(tuple(slot for slot in all_slots if slot not in early)
                                for early in early_slots)
        execute_experts(final_slots)
        if early_slots is None:
            self.before_moe_returns(layer,q,draft)
        issue_returns(final_slots)

        result=[]
        for owner,counts in route.items():
            responses=[]
            marked=[]
            if fragments_by_owner is not None:
                marked=[(mask,ready_returns[key]) for key,mask in fragments_by_owner[owner]]
                responses=[done for _,done in marked]
            else:
                for bucket,count in sorted(counts.items()):
                    key = (owner,*bucket)
                    if ready_returns:
                        response=ready_returns[key]
                    else:
                        dest,slot = bucket[:2]
                        deps,meta=return_inputs(key,count)
                        response=self.moe_return(dest,slot,owner,count,deps,**meta)
                    responses.append(response)
                    if masks is not None:
                        marked.append((masks[owner][bucket],response))
            if tile_rows:
                shared_ready=self.shared_return_groups(owner,q,shared[owner],tile_rows)
                groups=route_ready_groups(marked,shared_ready,q,tile_rows)
                shared_items = shared_ready if isinstance(shared_ready,tuple) else (shared_ready,)
                latest=max(d.end for d in (*responses,*shared_items))
                completed=[]
                by_row = {} if self.decode_wave_layout is not None and not draft else None
                for group,deps in groups:
                    offset=group*tile_rows;rows=min(tile_rows,q-offset)
                    lead=latest-max(d.end for d in deps)
                    self.pipeline_stats['combine_groups']+=1
                    self.pipeline_stats['early_combine_groups']+=lead>0
                    self.pipeline_stats['combine_release_lead_ticks']+=lead
                    self.pipeline_stats['max_combine_release_lead_ticks']=max(lead,self.pipeline_stats['max_combine_release_lead_ticks'])
                    tile_meta=dict(owner_card=owner,token_offset=offset,token_rows=rows)
                    combine=self.stage(owner,'moe.weighted_combine',deps,rows*top*5120*2,rows*(top+1)*5120*2,cores=MAIN,**tile_meta)
                    if by_row is not None:
                        tile_meta.update(staging_output_offsets=self.decode_residual_offsets(offset),
                                         output_bytes=rows*5120*8)
                    done = self.stage(owner,'mHC.ffn_post',[combine],rows*5120*40,rows*5120*8,cores=MAIN,**tile_meta)
                    completed.append(done)
                    if by_row is not None:
                        by_row[group] = done
                owner_complete = s.join('moe.owner_chunks_complete',completed)
                if by_row is not None:
                    self.decode_owner_waves[owner] = ((self.iteration,layer),owner_complete,
                                                      tuple(by_row[i] for i in range(len(groups))))
                result.append(owner_complete)
                continue
            shared_ready=self.shared_return(owner,q,shared[owner])
            combine=self.stage(owner,'moe.weighted_combine',[shared_ready,*responses],q*top*5120*2,q*(top+1)*5120*2,cores=MAIN)
            result.append(self.stage(owner,'mHC.ffn_post',[combine],q*5120*40,q*5120*8,cores=MAIN))
        return result

    def _queue_expert_wave(self, queue, completed, card, slot, waves):
        try:
            ready = next(waves)
        except StopIteration as stop:
            completed[card,slot] = stop.value
        else:
            heappush(queue,(ready,slot,waves))

    def run(self, *, before_layer=None, after_layer=None):
        s=self.s;finished=[];ledgers=[];deps=[s.join('prefill.initial',[]) for _ in range(64)]
        warmups=self.h.get('warmup_iterations',1)
        if warmups not in (0,1):raise ValueError('warmup_iterations must be 0 or 1')
        for it in range(warmups+1):
            self.iteration=it;s.context={'iteration_id':it+1-warmups,'run_id':f'fixed-ep64-b{self.batch}'}
            for layer in [40,41,42,*range(40)]:
                frontier=self.decode_layer_frontier(deps,layer)
                if before_layer is not None:
                    before_layer(layer, frontier)
                s.advance_frontier(frontier)
                s.context['layer_id']=layer;draft=layer>=40;q=self.b*(3 if draft else 4)
                if layer==0:
                    self.before_target_embedding(deps,q)
                if self.h.get('progress') and layer in (40,0,10,20,30):print(f'B={self.batch} iteration={it} layer={layer}',flush=True)
                if layer in (40,0):deps=[self.stage(c,'draft.embedding' if draft else 'target.embedding',[d],q*5120*2,q*5120*2,cores=AUX) for c,d in enumerate(deps)]
                if layer in (1,14):deps=[self.engram(c,d,q,layer) for c,d in enumerate(deps)]
                deps=[self.attention(c,d,layer,q,draft) for c,d in enumerate(deps)]
                deps=self.moe(deps,q,draft)
                if layer==42:
                    ds=[]
                    for c,d in enumerate(deps):
                        head=self.gemm(c,'dspark.lm_head','lm_head',q,[d])
                        markov=self.gemm(c,'dspark.markov','dspark.markov',q,[head])
                        ds.append(self.stage(c,'dspark.confidence_sample',[markov],q*(129280*12+5376*2),q*129280*4,cores=AUX))
                    deps=ds
                if after_layer is not None:
                    after_layer(layer, max(d.end for d in deps))
            if before_layer is not None:
                before_layer(43, min(d.end for d in deps))
            s.advance_frontier(min(d.end for d in deps))
            s.context['layer_id']=43;done=[];q=self.b*4
            for c,d in enumerate(deps):
                if self.h.get('mhc_carried_mix'):
                    collapsed = [self.carried_mhc_input(c,d,min(32,q-first),'target.hc_head.pre_mix',
                                 first,'ffn',39,output_bytes=min(32,q-first)*5120*2)
                                 for first in range(0,q,32)]
                    d = s.join('target.hc_head.ready',collapsed)
                norm=self.stage(c,'target.output_norm',[d],q*5120*12,q*5120*4,cores=AUX)
                head=self.gemm(c,'target.lm_head','lm_head',q,[norm])
                sampled=self.stage(c,'target.verify_sample',[head],q*129280*14,q*129280*4,cores=AUX)
                feat=self.gemm(c,'dspark.features','dspark.feature',q,[sampled])
                main=self.gemm(c,'dspark.main_kv','dspark.main_kv',q,[feat])
                done.append(self.store_from(c,q*3*528,[main],'dspark.main_kv_append',self.main_kv_sources(q)))
            end=s.join('iteration.complete',done);finished.append(end.end);deps=[end]*64
            if after_layer is not None:
                after_layer(43, end.end)
            if s.native is not None and s.native.defer_counters:
                s.native.publish()
            assert max(s.free.values(),default=0)<=end.end, 'step finished with pending service'
            s.advance_frontier(end.end)
            ledgers.append({k:dict(v) for k,v in self.ledger.items()})
        return {'pipeline_policy':self.pipeline_policy,'pipeline_layout':self.pipeline_layout,'pipeline_stats':self.pipeline_stats,'scheduling_policy':s.scheduling_policy,'reservation_stats':s.reservations.summary() if s.reservations else {},'all_services_drained':max(s.free.values(),default=0)<=finished[-1],'model_ticks':finished[-1]-(finished[-2] if warmups else 0),'warmup_iterations':warmups,'iteration_end_ticks':finished,'batch_total':self.batch,'b_per_rank':self.b,'ep':64,'instances':1,'attention_dp_per_instance':64,'cp':1,'cross_card_tp':1,'pp':1,'enp':64,'tau':3.25,'optimized':True,'events':s.count,'memory':self.memory,'workload_ledger':dict(self.ledger),'measured_workload_ledger':{k:{f:v-(ledgers[0].get(k,{}).get(f,0) if warmups else 0) for f,v in row.items()} for k,row in ledgers[-1].items()},'estimate_mode':'fixed mapping analytical, synthetic balanced routing, BF16 Cube after explicit FP4 unpack','steady_state_policy':'one complete warm iteration then one measured iteration' if warmups else 'one cold iteration, no warmup'}
