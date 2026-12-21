"""Opt-in finite dataflow optimization; hardware and service coefficients unchanged."""
import math
from functools import lru_cache
from collections import Counter
from .workload import Workload as BaseWorkload
from .weight_cache import WeightCacheMixin
from .gemm_pipeline import GemmPipelineMixin, optimized_bank_layout
from .attention_dataflow import (row_partitions, projection_exchange, output_exchange, attention_bank_layout,
                                 full_scan_index_layout, multicast_qa, swa_verification_layout)
from .mapping import GROUPS, MAIN, AUX
from .mhc_normalization import allocate_branch_scratch, allocate_coefficients
from .attention_reductions import INDEX_TOP_K, hierarchical_index_merge, sharded_output_projection, wo_b_spool_layout
from .index_score import MX_KEY_BYTES, TILE as INDEX_SCORE_TILE
from .index_score import (load_candidate_keys, retain_candidate_ids, candidate_scores, decode_mx_query_tail, distribute_mx_query, prefetch_immutable_prefix,
                          score_index_span, shard_panels, tiled_index_scores)
from .compression_projection import compression_split_enabled, split_compression_projections
from .selected_kv_cache import PREFIX_BYTES, SELECTED_ROWS, CachedSelection
from wse_sim.engine.topology import router
from wse_sim.engine.scheduler import TreeMessages, split


@lru_cache(maxsize=4096)
def _attention_messages(card, cores, rows, output, packed=False):
    """Only cache immutable endpoints and byte counts, never service times."""
    nodes = tuple(router(card,core) for core in cores)
    exchange = output_exchange(rows,width=4224 if packed else 4096,lanes=len(cores),element_bytes=1 if packed else 2) if output else projection_exchange(rows)
    return TreeMessages((nodes[src],nodes[dst],n) for src,dst,n in exchange)


class OptimizedWorkload(WeightCacheMixin, GemmPipelineMixin, BaseWorkload):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.pipeline_policy != 'expert_streaming':
            raise ValueError('optimized dataflow requires expert_streaming')
        self.init_weight_cache()
        self.pipeline_layout=optimized_bank_layout(self.h['core_staging_bytes'])
        self.attention_layout=attention_bank_layout(self.pipeline_layout['bank_stride_bytes'])
        if self.h.get('mhc_distributed_norm'):
            self.mhc_coefficient_layout = allocate_coefficients(self)
            self.memory['mhc_coefficients'] = self.mhc_coefficient_layout
        if self.h.get('mhc_carried_mix'):
            if not (self.h.get('mhc_distributed_norm') and self.h.get('mhc_split_k')
                    and self.h.get('combine_tile_rows')==32):
                raise ValueError('carried mHC requires distributed coefficients and 32-row combine groups')
            self.mhc_overlap_scratch = allocate_branch_scratch(self)
            self.memory['mhc_overlap_scratch'] = self.mhc_overlap_scratch
            self.mhc_wave_coefficients = {}
            self.mhc_projection_release = {}
        self.attention_layout['workspace_policy']='index layers one wave uses 4MB; other layers two 2MB mHC workspaces (1.31MB residual each)'
        self.full_scan_layouts={}
        self.prefetched_index_prefix = {}
        if self.h.get('index_full_scan_two_banks',False):
            if not self.h.get('index_prefix_merge',False):
                raise ValueError('two index waves require shared-prefix placement')
            self.attention_layout['workspace_policy']='two indexed waves at full-scan sources, layer-local shared prefix'
        self.hierarchical_index = self.h.get('index_hierarchical_topk', False)
        self.index_score_bytes = Counter()
        self.selected_kv_cache = None
        if self.h.get('index_reuse_private_history') and (
                not self.h.get('index_full_scan_two_banks') or not self.h.get('index_prefix_merge')
                or self.h.get('index_score_keys')):
            raise ValueError('private index history reuse requires the banked aggregate shared-prefix index path')
        if self.h.get('index_score_keys') and (not self.hierarchical_index or 'ssm_vector' not in self.h):
            raise ValueError('tiled index score requires banked hierarchical index and calibrated Vec casts')
        if self.h.get('index_prefetch_immutable') and (
                not self.h.get('index_full_scan_two_banks') or self.h.get('index_score_keys')):
            raise ValueError('immutable prefix prefetch requires the banked aggregate index path')
        if self.h.get('index_early_prefix_score') and (
                not self.h.get('index_prefetch_immutable') or not self.h.get('index_query_overlap_compression')):
            raise ValueError('early prefix scoring requires prefix prefetch and query/compression overlap')
        if self.h.get('index_private_keys_from_append') and not (
                self.h.get('index_prefetch_immutable') and self.h.get('index_query_overlap_compression')
                and self.h.get('index_reuse_private_history')):
            raise ValueError('independent private index keys require banked prefix and per-request history')
        if self.h.get('index_mx_prefix') and (
                not self.h.get('index_keep_query_pairs') or self.h.get('ssm_vector',{}).get('pes')!=4
                or self.h.get('index_mx_query_window',4) not in (4,8)):
            raise ValueError('MX prefix scoring requires the retained-query path and the four-PE configuration')
        if self.h.get('nohbm_index_mx_tail') and not self.h.get('index_mx_prefix'):
            raise ValueError('packed index tail requires MX prefix scoring')
        self.swa_reuse = bool(self.h.get('swa_verify_reuse'))
        self.swa_reuse_stats = Counter()
        if self.h.get('swa_prefetch_history') and not self.swa_reuse:
            raise ValueError('SWA prefetch requires request-local history reuse')
        if self.h.get('attention_stream_kv_queries') and not self.h.get('swa_prefetch_history'):
            raise ValueError('per-query KV streaming requires the split history buffer')
        if self.swa_reuse and ((not self.h.get('no_hbm') and self.h.get('hbm_connection_model') != 'direct_per_core_sram') or 'ssm_vector' not in self.h):
            raise ValueError('SWA verification reuse requires direct SRAM access and vector calibration')
        self.wo_b_layout = None
        if self.hierarchical_index and not self.h.get('index_full_scan_two_banks', False):
            raise ValueError('hierarchical index requires the banked full-scan dataflow')
        if self.h.get('index_implicit_positions') and not self.hierarchical_index:
            raise ValueError('implicit index positions require hierarchical top-k')
        if self.hierarchical_index or self.h.get('attention_wo_b_split_k', False):
            if (not self.h.get('no_hbm') and self.h.get('hbm_connection_model') != 'direct_per_core_sram'):
                raise ValueError('attention reductions require direct SRAM endpoints')
        if self.h.get('attention_owner_projection', False) and not self.h.get('attention_wo_b_split_k', False):
            raise ValueError('owner projection requires split-K output projection')
        if self.h.get('attention_wo_b_split_k', False):
            self.wo_b_layout = wo_b_spool_layout()
            self.memory['attention_wo_b_spool_bytes'] = self.wo_b_layout['allocated_bytes']
            self.memory['hb_workspace_spool'] += self.wo_b_layout['allocated_bytes']
            self.memory['per_card_hbm_bytes'] += self.wo_b_layout['allocated_bytes']
            if not self.h.get('no_hbm') and self.memory['per_card_hbm_bytes'] > self.h['hbm_bytes_per_card']:
                raise ValueError('split-K output projection exceeds card HBM capacity')
        self.phase_events=[]

    def record_phase(self,card,name,deps,done):
        self.phase_events.append(dict(card=card,name=name,layer=self.s.context.get('layer_id'),iteration=self.iteration,
                                      ready_tick=max((d.end for d in deps),default=0),complete_tick=done.end))

    def moe(self,inputs,q,draft):
        done=super().moe(inputs,q,draft)
        for c,d in enumerate(done):self.record_phase(c,'MoE ready-to-complete',[inputs[c]],d)
        return done

    def gemm(self,card,name,key,m,deps,**kwargs):
        deps=tuple(deps)
        done=super().gemm(card,name,key,m,deps,**kwargs)
        if 'lm_head' in name:self.record_phase(card,name+' ready-to-complete',deps,done)
        return done

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['dataflow_policy']='local_pipeline'
        result['attention_layout']=self.attention_layout
        if self.full_scan_layouts:
            result['index_full_scan_layouts']=self.full_scan_layouts
        if self.index_score_bytes:
            result['index_score_bytes']=dict(self.index_score_bytes)
        if self.selected_kv_cache:
            result['selected_kv_cache_stats']=dict(self.selected_kv_cache.stats)
        result['weight_cache_stats']=self.weight_cache_stats
        result['gemm_pipeline_stats']=getattr(self,'gemm_pipeline_stats',{})
        result['network_schedule']='original_shared_tree_calendar'
        result['optimization_scope']='row-owned independent M8 attention, two attention banks, finite weight cache, N64 FP4 pipeline'
        result['phase_events']=self.phase_events
        if self.wo_b_layout:
            result['attention_wo_b_layout'] = self.wo_b_layout
        return result

    def release_attention_bank(self,card,layer,draft,first,rows,visible):
        return visible

    def attention_row_multicast(self, card, cores, rows, bank, available):
        """Give each Wo_a column shard all output rows directly from their owners."""
        s = self.s
        packed = self.h.get('deepinfer_precision',False)
        row_bytes = 4224 if packed else 8192
        fields = self.attention_layout['fields']
        bank_base = bank*self.attention_layout['bank_stride_bytes']
        source = fields['head_output_fp32']
        target = fields['projection_input_bf16']
        assert rows*row_bytes <= target['bytes']
        parts = row_partitions(rows,len(cores))
        local = {p['lane']:p['rows']*row_bytes for p in parts}
        assert max(local.values()) <= source['bytes']
        if packed:
            available = self.pack_dense(card,'attention.context',[available],
                tuple(cores[p['lane']] for p in parts),[p['rows']*4096 for p in parts])
        data_ready = {lane:s.memory(card,size,[available],'attention.row_multicast_source_read',
                                   hbm=False,core=cores[lane],staging_offset_bytes=bank_base+source['offset'])
                      for lane,size in local.items()}
        if self.h.get('attention_shifted_row_multicast'):
            targets = tuple(router(card,core) for core in cores)
            issue = sorted(local,key=lambda lane:(data_ready[lane].end,lane))
            moved = s.join('attention.row_multicast_all_sources',[
                s.shifted_collective_broadcast(targets[lane],targets,local[lane],[data_ready[lane]],
                                               'attention.row_multicast')
                for lane in issue])
        else:
            moved = s.tree(_attention_messages(card,tuple(cores),rows,True,packed),
                           data_ready.values(),'attention.row_multicast',broadcast=True,
                           collective=True,distinct_sources=True)
        field_base = bank_base+target['offset']
        visible = [s.memory(card,rows*row_bytes,[moved],'attention.row_multicast_projection_write',
                            hbm=False,core=core,staging_offset_bytes=field_base,
                            row_first=0,row_count=rows,local_bytes=local.get(lane,0))
                   for lane,core in enumerate(cores)]
        return s.join('attention.row_multicast_visible',visible)

    def compression_gate_handoff(self, card, bank, rows, ready):
        """Place FP32 gate columns beside their matching compression columns."""
        s = self.s
        size = rows*64*4
        field = self.attention_layout['fields']['projection_input_bf16']
        if size > field['bytes']:
            raise ValueError('compression gate columns exceed bank scratch')
        address = bank*self.attention_layout['bank_stride_bytes'] + field['offset']
        sources, targets = GROUPS[0][8:], GROUPS[0][:8]
        reads = [s.memory(card,size,[ready],'kv.compression_gate_shard_read',hbm=False,core=core)
                 for core in sources]
        moved = s.tree([(router(card,a),router(card,b),size) for a,b in zip(sources,targets)],
                       reads,'kv.compression_gate_shards')
        written = [s.memory(card,size,[moved],'kv.compression_gate_shard_write',hbm=False,core=core,
                            staging_offset_bytes=address) for core in targets]
        return s.join('kv.compression_gate_shards_visible',written)

    def unpack_attention_kv(self, card, cores, selected, swa_rows, deps, **meta):
        return self.stage(card,'attention.kv_unpack_scale',deps,0,0,cores=cores,
                          per_core=[((kv+swa)*512*4,kv*288+swa*528) for kv,swa in zip(selected,swa_rows)],
                          outputs=[(kv+swa)*512*2 for kv,swa in zip(selected,swa_rows)],
                          kv_formats=[(kv*512,swa*512) for kv,swa in zip(selected,swa_rows)]
                          if 'ssm_vector' in self.h else None,converted_dtype='bf16',**meta)

    def attention_scores(self, card, cores, active, positions, deps, **meta):
        padded = math.ceil(positions/64)*64
        work = 2*8*512*padded
        traffic = positions*512*2+8*512*2+8*positions*4
        return self.stage(card,'attention.qk',deps,0,0,unit='Cube',dtype='bf16',cores=cores,
                          per_core=[(work,traffic) if yes else (0,0) for yes in active],
                          outputs=[8*positions*4 if yes else 0 for yes in active],
                          shape=[8,positions,512],**meta)

    def current_attention_kv(self, card, cores, parts, row_counts, visible):
        return self.s.tree([(router(card,source),router(card,cores[p['lane']]),row_counts[p['lane']]*66)
                            for p in parts for source in GROUPS[0][:8]],
                           [visible],'attention.current_kv_rows')

    def index_source_layout(self, layer):
        ratio = self.m['compress_ratios'][layer]
        positions = 131072//ratio
        prefetch = bool(self.h.get('index_prefetch_immutable'))
        return full_scan_index_layout(
            self.attention_layout,self.h['core_workspace_bytes'],positions,126976//ratio,
            tiled_score=bool(self.h.get('index_score_keys')) and ratio==2,
            packed_prefix_staging=prefetch,mx_prefix=prefetch and ratio==2 and self.h.get('index_mx_prefix',False),
            implicit_positions=bool(self.h.get('index_implicit_positions')) and positions==len(MAIN)*INDEX_TOP_K,
            mx_tail=bool(self.h.get('nohbm_index_mx_tail')) and ratio==2)

    def index_fp4_query(self,card,layer,rows,query):
        # BF16 scanners consume the widened FP4 values, not the unrounded
        # BF16 projection. As in distribute_mx_query, charge RoPE on half.
        shards = self.weights[f'{layer}.index_q']['shards']
        active = [x for x in shards if x['columns']]
        counts = [rows*sum(n for _,n,_ in x['columns']) for x in active]
        rotated = [rows*sum(n for off,n,_ in x['columns'] if off%128==64) for x in active]
        return self.stage(card,'index.query_rope_fp4_to_bf16',[query],0,0,
            cores=tuple(x['core'] for x in active),
            per_core=[(n*14+r*3,n*2+r*2) for n,r in zip(counts,rotated)],
            outputs=[n*2 for n in counts],logical_dtype='mxfp4',
            converted_dtype='bf16',quant_block=32,scale_dtype='e8m0')

    def decode_private_index_keys(self, card, positions, loaded):
        if self.h.get('nohbm_index_mx_tail'):
            field = self.full_scan_layouts[self.s.context['layer_id']]['bank_fields']
            if 'query' not in field:
                offset = self.s.context['attention_buffer_bank']*self.attention_layout['bank_stride_bytes']
                assert positions*MX_KEY_BYTES <= field['private_keys']['valid_bytes']*len(MAIN)
                return self.stage(card,'index.private_fp4_widen',[loaded],positions*128*3,positions*68,
                                  cores=MAIN,output_bytes=positions*MX_KEY_BYTES,index_key_scope='private',
                                  staging_output_offset_bytes=offset+field['private_keys']['offset'],
                                  value_dtype='fp8_e4m3',scale_dtype='e8m0')
        return self.stage(card,'index.query_key_dequant',[loaded],
                          positions*128*2,positions*68,cores=MAIN,
                          output_bytes=positions*256,index_key_scope='private')

    def attention(self,card,dep,layer,q,draft):
        # Fixed M32 stream keeps complete broadcasts and quantized working sets
        # below explicitly reserved per-core buffers, at every batch point.
        s=self.s;chunks=[]
        reuse_index=self.h.get('index_prefix_merge',False)
        two_index_banks=(self.h.get('index_full_scan_two_banks',False)
                         and not draft and layer in (2,8,14,20))
        if two_index_banks and q>32 and q%4:
            raise ValueError('index waves must keep the four verification positions of each request together')
        refresh = self.h.get('refresh_kv_pipeline') and not draft and layer>=8 and layer in self.m['index_source_layers']
        history_late = (refresh or (not draft and layer in (3,4) and self.h.get('reuse_ring_late'))
                        or (draft and self.h.get('draft_ring_late')))
        candidate_banks = layer in (24,28,32,36) and self.h.get('candidate_banks')
        prefix_ready=None
        # Attention and MoE reuse the SAME two staging banks on each core.
        prior=[d for (c,g),bank in self.expert_banks.items() if c==card for d in bank if d is not None]
        owner_waves = self.decode_input_waves(card,dep,layer) if not draft else ()
        # Keep the three draft positions of a request in the same wave.
        # 30 is the largest multiple of three that fits the M32 bank.
        draft_ring = draft and self.h.get('draft_ring',False)
        wave_rows = 30 if draft_ring else 32
        order = list(range(0,q,wave_rows))
        phase_dep = dep
        if owner_waves:
            assert len(owner_waves)==len(order)
            order.sort(key=lambda first:(owner_waves[first//32].end,first))
            phase_dep = owner_waves[order[0]//32]
        initial=s.join('attention.phase_acquire',[phase_dep,*prior])
        prefetch_prefix = two_index_banks and self.h.get('index_prefetch_immutable')
        mx_prefix = False
        if prefetch_prefix:
            ratio=self.m['compress_ratios'][layer]
            mx_prefix = ratio==2 and self.h.get('index_mx_prefix',False)
            prefix=126976//ratio
            if layer not in self.full_scan_layouts:
                self.full_scan_layouts[layer] = self.index_source_layout(layer)
            index_layout = self.full_scan_layouts[layer]
            prefix_ready = self.prefetched_index_prefix.pop((self.iteration,card,layer),None)
            if prefix_ready is None:
                prefix_ready = prefetch_immutable_prefix(self,card,prefix,initial,index_layout)
            prefix_tail_ready = prefix_ready
            if mx_prefix:
                prefix_ready,prefix_tail_ready = prefix_ready
        banks=[initial,initial]
        if self.h.get('engram_wave_handoff') and not draft:
            held = self.engram_bank_holds.pop((card,layer),None)
            if held is not None:
                banks[0] = s.join('attention.engram_staging_released',[initial,held])
        kv_free = list(banks)
        overlap = self.h.get('kv_handoff') if not draft else None
        for first in order:
            rows=min(wave_rows,q-first);s.context['query_tile']=first//wave_rows
            serial_index=(not draft and layer in (2,8,14,20,24,28,32,36) and not two_index_banks
                          and not candidate_banks)
            bank=0 if serial_index else (first//wave_rows)%2
            fixed_bank = bank
            if owner_waves and not serial_index and self.h.get('decode_layer_wave_ready_bank'):
                ready = owner_waves[first//32].end
                bank = min(range(2),key=lambda i:(max(ready,banks[i].end),i!=fixed_bank))
            s.context['attention_buffer_bank']=bank
            acquired = banks[bank]
            if owner_waves:
                residual = owner_waves[first//32]
                acquired = s.join('attention.decode_residual_ready',[residual,acquired])
                self.decode_wave_profile.append(dict(card=card,layer=layer,first=first,rows=rows,bank=bank,
                    iteration=self.iteration,residual_tick=residual.end,residual_event_id=residual.id,
                    acquire_tick=acquired.end,acquire_event_id=acquired.id,owner_complete_tick=dep.end,
                    fixed_bank=fixed_bank,fixed_bank_acquire_tick=max(residual.end,banks[fixed_bank].end)))
                self.pipeline_stats['decode_attention_waves'] += 1
                self.pipeline_stats['decode_waves_before_owner_complete'] += acquired.end<dep.end
            prefetched = None
            if candidate_banks and self.h.get('candidate_prefetch'):
                # Index-K and sorted block IDs both belong to L20. No current
                # query is needed to fill the dedicated packed key staging.
                prefetched = load_candidate_keys(self,card,first,[acquired])
            ratio=self.m['compress_ratios'][layer] if not draft else 0
            parts=row_partitions(rows)
            local_rows={p['lane']:p['rows'] for p in parts}
            reuse_swa = draft_ring or (self.swa_reuse and not draft and q%4==0)
            die_swa = reuse_swa and layer < 5 and self.h.get('nohbm_die_swa')
            prefetch_swa = draft_ring or die_swa or (reuse_swa and ratio and self.h.get('swa_prefetch_history'))
            stream_kv_queries = (prefetch_swa and (two_index_banks or refresh)
                                 and self.h.get('attention_stream_kv_queries'))
            early_selected = None
            reuse_group = (layer in (3,4) or (self.h.get('reuse_index_groups') and
                           5<=layer<40 and layer not in self.m['index_source_layers']))
            reuse_queries = reuse_group and self.h.get('nohbm_reused_kv_query_pipeline',False)
            if reuse_swa:
                positions = 3 if draft_ring else 4
                reuse_layout = {p['lane']:swa_verification_layout(p,first,positions=positions) for p in parts}
                old_rows = {lane:sum(r[2] for r in origins) for lane,origins in reuse_layout.items()}
                if draft_ring:
                    old_rows = {lane:128*len(origins) for lane,origins in reuse_layout.items()}
                fresh_rows = {lane:positions*len(origins) for lane,origins in reuse_layout.items()}
            if prefetch_swa:
                history_start = kv_free[bank] if overlap in ('history','both') else acquired
                packed_start = kv_free[bank] if overlap in ('packed','both') else banks[bank]
                fields = self.attention_layout['fields']
                offset = bank*self.attention_layout['bank_stride_bytes']
                packed_base = offset+fields['kv_packed']['offset']
                widened_base = offset+fields['kv_bf16']['offset']
                history_capacity = self.attention_layout['max_queries_per_lane']*128
                expanded_swa = die_swa and self.h.get('nohbm_die_expand_swa')
                def read_history():
                    if draft_ring:
                        history_delivery = self.draft_history(card,first,layer,reuse_layout,acquired,packed_base)
                    elif expanded_swa:
                        history_delivery,history_visible = self.expand_die_swa_history(
                            card,first,layer,reuse_layout,acquired,widened_base)
                    elif die_swa:
                        history_delivery = self.die_swa_history(
                            card, first, layer, reuse_layout, history_start, staging_offset_bytes=packed_base)
                    elif self.h.get('ring_multicast'):
                        history_delivery = self.multicast_ring(card,first,layer,reuse_layout,history_start,packed_base)
                    else:
                        history_delivery = [s.direct_read(
                            card,[(cores[lane],count*528) for lane,count in old_rows.items()],[acquired],
                            'attention.swa_history_prefetch',group_id=g,staging_offset_bytes=packed_base)
                            for g,cores in enumerate(GROUPS)]
                    if not expanded_swa:
                        history_visible = [self.unpack_attention_kv(
                            card,cores,[0]*16,[old_rows.get(i,0) for i in range(16)],[history_delivery[g]],
                            kv_scope='swa_history',staging_output_offset_bytes=widened_base)
                            for g,cores in enumerate(GROUPS)]
                    return history_delivery,history_visible

                if not history_late:
                    history_delivery,history_visible = read_history()
                if (reuse_group and self.h.get('nohbm_early_selected_kv')
                        and first//32 in self.packed_selection_slots):
                    current_capacity = self.attention_layout['max_queries_per_lane']*4
                    selected_rows = [local_rows.get(i,0)*SELECTED_ROWS for i in range(16)]
                    assert (history_capacity+current_capacity+max(selected_rows))*1024 <= fields['kv_bf16']['bytes']
                    selected_offset = packed_base+history_capacity*528
                    packed_current_offset = selected_offset+max(selected_rows)*288
                    assert packed_current_offset+current_capacity*528 <= packed_base+fields['kv_packed']['bytes']
                    widened_selected = widened_base+(history_capacity+current_capacity)*1024
                    ready = self.selected_delivery(card,parts,first,layer,[packed_start],
                                                   staging_offset_bytes=selected_offset)
                    retained = (self.packed_selection_offsets(first)
                                if self.h.get('nohbm_read_retained_kv_in_place') else {})
                    early_selected = []
                    for g,cores in enumerate(GROUPS):
                        if reuse_queries:
                            by_query = []
                            for query,available in enumerate(ready[g]):
                                shift = query*SELECTED_ROWS
                                if cores[0] in retained:
                                    source = dict(staging_input_offsets={
                                        core:retained[core]+shift*288 for core in cores},
                                        kv_scope='retained_selected_in_place')
                                else:
                                    source = dict(staging_selected_offset_bytes=selected_offset+shift*288,
                                                  kv_scope='retained_selected_early')
                                by_query.append(self.unpack_attention_kv(
                                    card,cores,[SELECTED_ROWS if local_rows.get(i,0)>query else 0 for i in range(16)],
                                    [0]*16,[available],attention_local_query=query,
                                    staging_output_offset_bytes=widened_selected+shift*1024,**source))
                            early_selected.append(by_query)
                            continue
                        if cores[0] in retained:
                            source = dict(staging_input_offsets={core:retained[core] for core in cores},
                                          kv_scope='retained_selected_in_place')
                        else:
                            source = dict(staging_selected_offset_bytes=selected_offset,
                                          kv_scope='retained_selected_early')
                        early_selected.append(self.unpack_attention_kv(
                            card,cores,selected_rows,[0]*16,[ready[g]],
                            staging_output_offset_bytes=widened_selected,**source))
            if owner_waves:
                s.context['decode_input_wave'] = True
            pre=self.mhc(card,acquired,rows,'mHC.attn_pre')
            s.context.pop('decode_input_wave',None)
            aligned = self.h.get('deepinfer_precision')
            # The normalized input is common to Q-A and SWA KV. Pack once.
            qkv = self.pack_dense(card,'attention.qkv_input',[pre],MAIN[::4],
                                  [rows*160]*32) if aligned else pre
            qa=self.gemm(card,'attention.q_a',f'{layer}.q_a',rows,[qkv])
            if self.h.get('nohbm_qa_multicast') and not draft:
                qa = multicast_qa(self,card,layer,rows,qa)
            else:
                qa = self.collective(card,qa,rows*1280*2,'attention.q_a_allgather',MAIN)
            if aligned:
                # Each consumer already owns the complete gathered BF16 row.
                qa=self.pack_dense(card,'attention.q_b_input',[qa],MAIN,[rows*1280]*len(MAIN))
            kv=self.gemm(card,'attention.kv',f'{layer}.kv',rows,[qkv])
            kv=self.stage(card,'attention.kv_norm_rope_quant',[kv],rows*512*14,rows*512*8,cores=GROUPS[0])
            def project_query(g,cores):
                query=self.gemm(card,'attention.q_b',f'{layer}.q_b.{g}',rows,[qa])
                query=self.stage(card,'attention.q_norm_rope',[query],rows*4096*14,rows*4096*4,cores=cores)
                query=s.tree(_attention_messages(card,tuple(cores),rows,False),
                             [query],'attention.query_column_to_row',collective=True)
                return query

            # Q_b reads only the gathered Q_a. Its output lives in the current
            # bank's dedicated query field until both independent QK consumers.
            queries = None
            if self.h.get('early_qb') or (self.h.get('overlap_queries') and
                                         (candidate_banks or draft)):
                queries = [project_query(g,cores) for g,cores in enumerate(GROUPS)]
            early_current = None
            if layer==2 and not draft and self.h.get('nohbm_l2_early_current_kv'):
                assert prefetch_swa and self.selected_kv_cache and first//32 not in self.packed_selection_slots
                # This span belongs to the live attention bank. The L2 gather
                # writes the preceding packed span after the index is ready.
                current_start = packed_base+history_capacity*528+max(local_rows.values())*SELECTED_ROWS*288
                assert current_start+max(fresh_rows.values())*528 <= packed_base+fields['kv_packed']['bytes']
                early_current = []
                for cores in GROUPS:
                    current = self.current_attention_kv(card,cores,parts,fresh_rows,kv)
                    early_current.append(self.unpack_attention_kv(
                        card,cores,[0]*16,[fresh_rows.get(i,0) for i in range(16)],[current],
                        kv_scope='current_before_l2_index',staging_input_offset_bytes=current_start,
                        staging_output_offset_bytes=widened_base+history_capacity*1024))
            if not draft and layer in (2,8,14,20):
                if compression_split_enabled(self.h,self.m,layer):
                    comp,gate=split_compression_projections(self,card,layer,rows,pre)
                    comp=self.stage(card,'kv.pool_norm_quant',[comp,gate],rows*512*24,rows*512*12,
                                    cores=GROUPS[0][:8])
                else:
                    split_gate=ratio==2 and self.h.get('kv_split_compression_gate',False)
                    result_bytes=4 if split_gate or (aligned and ratio==2) else None
                    comp=self.gemm(card,'kv.compression',f'{layer}.compress',rows,[pre],result_bytes=result_bytes)
                    if ratio==2:
                        gate=self.gemm(card,'kv.compression_gate',f'{layer}.compress_gate',rows,[pre],
                                       result_bytes=result_bytes)
                        if split_gate:
                            gate=self.compression_gate_handoff(card,bank,rows,gate)
                        comp=self.stage(card,'kv.pool_norm_quant',[comp,gate],rows*512*24,rows*512*12,
                                        cores=GROUPS[0])
                comp=self.gemm(card,'index.key_projection',f'{layer}.index_k',rows//ratio,[comp])
                self.state[card,layer]=self.store_from(card,(rows//ratio)*356,[comp],'kv.packed_append',self.packed_kv_sources(rows//ratio),source_layer=layer,version=self.iteration+1,query_tile=first//32)
                kv=s.join('kv.append_visible',[kv,self.state[card,layer]])
            if candidate_banks:
                assert rows==32
                query=self.gemm(card,'index.query_projection',f'{layer}.index_q',rows,[qa,kv])
                weights=self.gemm(card,'index.weight_projection',f'{layer}.index_weight',rows,[pre])
                if aligned:
                    query = self.index_fp4_query(card, layer, rows, query)
                local = candidate_scores(self,card,layer,query,weights,first,prefetched)
                roots=tuple(GROUPS[i%8][i//8] for i in range(rows))
                self.state[card,'index',first] = hierarchical_index_merge(
                    self,card,rows,local,rows*16384*8,roots,candidates_per_shard=128)
            elif not draft and layer in (2,8,14,20,24,28,32,36):
                src=max(x for x in (2,8,14,20) if x<=layer);length=131072//(2 if src<20 else 1)
                if layer>20:length=16384
                short_merge = layer>20 and self.h.get('short_index_merge')
                query_overlap=two_index_banks and self.h.get('index_query_overlap_compression')
                prefix=min(length,126976//(2 if src<20 else 1)) if layer<=20 else 0
                private=rows*(length-prefix)
                if two_index_banks and self.h.get('index_reuse_private_history'):
                    if first%4 or rows%4:
                        raise ValueError('private history reuse requires complete four-position requests')
                    self.index_score_bytes['private_history_rows_saved'] += private*3//4
                    private//=4
                private_ready = None
                if ratio==2 and prefetch_prefix and self.h.get('index_private_keys_from_append'):
                    append = self.state[card,src]
                    loaded = self.fetch_to(card,private*68,[append],'index.private_or_candidate_read',MAIN)
                    private_ready = self.decode_private_index_keys(card,private,loaded)
                iq=self.gemm(card,'index.query_projection',f'{layer}.index_q',rows,
                             [qa] if query_overlap else [qa,kv])
                iw=self.gemm(card,'index.weight_projection',f'{layer}.index_weight',rows,[pre])
                tiled_score = bool(self.h.get('index_score_keys')) and two_index_banks and ratio==2
                if aligned and not mx_prefix:
                    iq = self.index_fp4_query(card, layer, rows, iq)
                query = iq
                early_score = None
                score_spans = ()
                if prefetch_prefix and self.h.get('index_early_prefix_score'):
                    panels = shard_panels(length,prefix)
                    # A tile straddling the immutable and private ranges
                    # belongs entirely to the late branch.
                    early_keys = sum(panels)*INDEX_SCORE_TILE
                    early_query = iq
                    if mx_prefix:
                        early_query = distribute_mx_query(self,card,layer,rows,iq,index_layout)
                    early_score = score_index_span(self,card,rows,index_layout,length,
                        0,early_keys,[prefix_ready,early_query,iw],'immutable_prefix_tiles')
                if private_ready is None:
                    key_wait=[iq,iw,kv] if query_overlap else [iq,iw]
                    ext=self.fetch_to(card,private*68,key_wait,'index.private_or_candidate_read',MAIN)
                if two_index_banks and layer not in self.full_scan_layouts:
                    self.full_scan_layouts[layer]=self.index_source_layout(layer)
                if two_index_banks and prefix_ready is not None:
                    cache=prefix_ready
                else:
                    cache=s.tree([(router(card,AUX[i//16]),router(card,c),split(prefix*68,128,i)) for i,c in enumerate(MAIN)],[iq], 'index.prefix_cache_delivery')
                if prefetch_prefix:
                    if private_ready is None:
                        private_ready=self.decode_private_index_keys(card,private,ext)
                    if mx_prefix:
                        iq = (early_query if 'query' not in index_layout['bank_fields'] else
                              decode_mx_query_tail(self,card,rows,early_query,index_layout))
                    iq=s.join('index.keys_and_queries_visible',[private_ready,prefix_tail_ready,iq,iw])
                elif reuse_index:
                    unique=private+(prefix if prefix_ready is None else 0)
                    key_deps=[ext,cache]
                    if prefix_ready is not None and cache is not prefix_ready:
                        key_deps.append(prefix_ready)
                    iq=self.stage(card,'index.query_key_dequant',key_deps,
                                  unique*128*2,unique*68,cores=MAIN,output_bytes=unique*256)
                    if prefix and prefix_ready is None:
                        prefix_ready=iq
                else:
                    iq=self.stage(card,'index.query_key_dequant',[ext,cache],rows*length*128*2,rows*length*68,cores=MAIN)
                if early_score is not None:
                    tail_keys = length//len(MAIN)-early_keys
                    late_score = score_index_span(self,card,rows,self.full_scan_layouts[layer],length,
                        early_keys,tail_keys,[iq],'private_tail_tiles')
                    score = s.join('index.score_full_span_visible',[early_score,late_score])
                    if self.h.get('nohbm_index_early_exchange') and index_layout['implicit_positions']:
                        score_spans = ((0,early_keys,early_score),(early_keys,tail_keys,late_score))
                elif tiled_score:
                    score = tiled_index_scores(self,card,layer,rows,length,prefix,query,iw,iq)
                else:
                    score_bytes=rows*length*(256 if reuse_index else 68)
                    score=self.stage(card,'index.score',[iq],2*rows*32*128*length,score_bytes,unit='Cube',dtype='bf16',cores=MAIN,shape=[rows,32,128,length],
                                     output_bytes=rows*length*4 if two_index_banks or short_merge else None)
                implicit_positions = two_index_banks and self.full_scan_layouts[layer]['implicit_positions']
                if implicit_positions:
                    size = rows*length*4
                    local = score
                else:
                    size=rows*128*min(512,math.ceil(length/128))*8
                    local=self.stage(card,'index.local_topk',[score],rows*length*12,rows*length*4,cores=MAIN,
                                     output_bytes=size if two_index_banks or short_merge else None)
                merge_cores=AUX
                if reuse_index:
                    # Conservatively retain row-major candidates, widened keys
                    # and the full mHC residual in the existing index workspace.
                    merge_cores=tuple(GROUPS[i%8][i//8] for i in range(rows))
                    scratch=math.ceil((prefix+private)*256/len(MAIN))+size//rows+rows*5120*8
                    if not two_index_banks and scratch>self.h['core_workspace_bytes']:
                        raise ValueError('index keys and merge buffers exceed local workspace')
                if short_merge:
                    # Every 128-entry shard survives. Reduce the 4,096 explicit
                    # (score, source position) records for each row on each die.
                    chosen=hierarchical_index_merge(self,card,rows,local,size,merge_cores,
                                                    candidates_per_shard=length//len(MAIN))
                elif self.hierarchical_index and two_index_banks:
                    chosen=hierarchical_index_merge(self,card,rows,local,size,merge_cores,
                                                    implicit_positions=implicit_positions,score_spans=score_spans)
                else:
                    merge=(self.candidate_spool(card,size,[local],merge_cores) if reuse_index
                           else self.candidate_spool(card,size,[local]))
                    chosen=self.stage(card,'index.candidate_merge_topk',[merge],rows*128*512*12,size,cores=merge_cores)
                if layer==20 and self.h.get('candidate_banks'):
                    chosen = s.join('index.selections_visible',
                                    [chosen,retain_candidate_ids(self,card,first,score,chosen)])
                self.state[card,'index',first]=chosen
            # Give index work first choice of resources. History can still
            # fill earlier holes using its original bank-release dependency.
            if prefetch_swa and history_late:
                history_delivery,history_visible = read_history()
            selected=512 if ratio else 0
            cache = self.selected_kv_cache if prefetch_swa and selected and (
                not self.h.get('no_hbm') or layer<8 or self.h.get('reuse_index_groups')) else None
            version = cache.version(self.iteration,layer,first) if cache else None
            slots = {}
            if version:
                for g in cache.groups:
                    tag = (card,first,g)
                    old = cache.entries.get(tag)
                    hit = old is not None and old.version==version
                    if hit or layer==version[2]:
                        slots[g] = (tag,old,hit)
            selectdep=self.state.get((card,'index',first),kv)
            # All eight head groups consume the SAME card-level HBM budget.
            # The selected connection policy supplies each row-owner SRAM.
            amount=rows*(selected*288+128*528)
            read_deps=[kv,selectdep]
            shared_selected = {}
            if (self.h.get('attention_share_selected_kv_on_die') and version
                    and layer==version[1]):
                selected_start = packed_base+history_capacity*528
                for g in range(0,len(GROUPS),2):
                    if g in slots and g+1 in slots and not slots[g][2] and not slots[g+1][2]:
                        shared_selected.update(cache.fill_die_pair(
                            self,card,g,first,parts,version,slots,read_deps,selected_start))
            if reuse_swa:
                delivery_meta = (dict(staging_offset_bytes=packed_base+history_capacity*528)
                                 if prefetch_swa else {})
                if self.h.get('no_hbm') and selected:
                    assert prefetch_swa
                    if len(slots) == len(GROUPS) and all(hit for _,_,hit in slots.values()):
                        # All head groups own this exact selected version.
                        # The current layer only supplies its fresh SWA rows.
                        self.kv_stats['cross_layer_selected_rows'] += rows*selected
                        self.kv_stats['expanded_selected_rows'] += rows*selected
                        deliveries = (None,)*len(GROUPS)
                    elif early_selected is not None:
                        deliveries = (None,)*len(GROUPS)
                    else:
                        deliveries = self.selected_delivery(card,parts,first,layer,read_deps,**delivery_meta)
                elif die_swa or draft_ring:
                    deliveries = [None]*len(GROUPS)
                else:
                    deliveries = [None if (g in shared_selected or g in slots and slots[g][2]) else
                              s.direct_read(card,[(cores[p['lane']],p['rows']*selected*288+
                                                   (0 if prefetch_swa else old_rows[p['lane']]*528))
                                                   for p in parts],read_deps,'attention.kv_working_set_read',
                                                   target_die=cores[0]//34,group_id=g,
                                                   placement='request_local_swa_snapshot',**delivery_meta)
                              for g,cores in enumerate(GROUPS)]
                self.swa_reuse_stats['history_rows'] += len(GROUPS)*sum(old_rows.values())
                self.swa_reuse_stats['current_rows'] += len(GROUPS)*sum(fresh_rows.values())
                self.swa_reuse_stats['unshared_history_rows'] += len(GROUPS)*rows*128
                self.swa_reuse_stats['unshared_current_rows'] += len(GROUPS)*rows*positions
            else:
                deliveries = None
            if (layer==2 and slots and self.h.get('nohbm_l2_share_expansion')
                    and first//32 not in self.packed_selection_slots):
                assert len(slots)==len(GROUPS) and not any(hit for _,_,hit in slots.values())
                for g in range(0,len(GROUPS),2):
                    shared_selected.update(cache.expand_l2_die_pair(
                        self,card,g,first,parts,version,slots,deliveries,delivery_meta['staging_offset_bytes']))
            # The old ring must be consumed before appending the verification
            # positions. Current projected KV also flows directly to the lanes.
            ring_reads = history_delivery if prefetch_swa else deliveries or []
            if draft_ring:
                swa=self.append_draft_ring(card,first,layer,rows,[kv,*ring_reads])
            else:
                swa=self.store_from(card,rows*528,[kv,*ring_reads],'attention.swa_append',
                                   self.swa_sources(rows),ring_size=128,query_tile=first//32)
            if die_swa:
                replicas = self.append_die_swa(card, first, layer, [kv, *ring_reads])
                swa = s.join('attention.swa_archive_and_replicas_visible', [swa, replicas])
            group_outputs=[]
            kv_readers = []
            for g,cores in enumerate(GROUPS):
                query = queries[g] if queries else project_query(g,cores)
                delivery=deliveries[g] if reuse_swa else self.attention_working_set(card,amount,read_deps,cores,g,parts=parts)
                pos=128+selected+(3 if draft else 4)
                current_rows = fresh_rows if reuse_swa else {i:n*(3 if draft else 4) for i,n in local_rows.items()}
                swa_rows = {i:old_rows[i]+current_rows[i] for i in local_rows} if reuse_swa else {
                    i:128*n+current_rows[i] for i,n in local_rows.items()}
                current = (None if early_current is not None else
                           self.current_attention_kv(card,cores,parts,current_rows,kv))
                ordered_selected = [local_rows.get(i,0)*selected for i in range(16)]
                cached = None
                split_delivery = ((layer==2 and self.h.get('nohbm_l2_query_pipeline') and selected>0)
                                  or (refresh and (layer!=20 or first//32 not in self.packed_selection_slots)))
                if g in slots:
                    tag,old,hit = slots[g]
                    prior_reader = [old.final_reader] if old is not None and old.final_reader is not None else []
                    engram = cache.wait_for_engram(card,layer,first)
                    prior_reader.extend(engram)
                    alias = dict(selected_kv_engram_alias=True) if engram else {}
                    on_sram = early_current[g] if early_current is not None else self.unpack_attention_kv(
                        card,cores,[0]*16,[current_rows.get(i,0) for i in range(16)],[current],
                        kv_scope='current_for_selected_cache',
                        staging_output_offset_bytes=widened_base+history_capacity*1024)
                    if hit:
                        cached = old
                        cache.stats['hit_kv_rows'] += rows*selected
                    elif g in shared_selected:
                        cached = shared_selected[g]
                    else:
                        selected_ready = []
                        for local_query in range(max(local_rows.values())):
                            s.context['attention_local_query']=local_query
                            packed_ready = delivery[local_query] if split_delivery else delivery
                            selected_ready.append(self.unpack_attention_kv(
                                card,cores,[selected if local_rows.get(i,0)>local_query else 0 for i in range(16)],
                                [0]*16,[packed_ready,*prior_reader],
                                kv_scope='selected_kv_cache_fill',selected_kv_version=version,
                                staging_selected_offset_bytes=packed_base+history_capacity*528+local_query*selected*288,
                                staging_output_offsets=cache.offsets(cores,first,local_query),**alias))
                        cached = CachedSelection(version,tuple(selected_ready))
                        cache.entries[tag] = cached
                        cache.stats['fill_kv_rows'] += rows*selected
                elif stream_kv_queries:
                    # The first query's slot includes the new SWA rows shared
                    # by the queries on each lane. The remaining selected rows
                    # have their own packed and widened storage.
                    current_capacity = self.attention_layout['max_queries_per_lane']*4
                    if (history_capacity+current_capacity+selected*max(local_rows.values()))*1024 > fields['kv_bf16']['bytes']:
                        raise ValueError('per-query KV buffers exceed the attention bank')
                    selected_visible = []
                    retained = (self.packed_selection_offsets(first)
                                if layer==2 and self.h.get('nohbm_l2_retained_in_place')
                                and first//32 in self.packed_selection_slots and g%2 else None)
                    for local_query in range(max(local_rows.values())):
                        s.context['attention_local_query']=local_query
                        start = 0 if local_query == 0 else current_capacity+local_query*selected
                        packed_ready = delivery[local_query] if split_delivery else delivery
                        packed_shift = local_query*selected*288
                        selected_input = (
                            dict(staging_selected_offsets={core:retained[core]+packed_shift for core in cores})
                            if retained else
                            dict(staging_selected_offset_bytes=packed_base+history_capacity*528+packed_shift))
                        late = self.unpack_attention_kv(
                            card,cores,[selected if local_rows.get(i,0)>local_query else 0 for i in range(16)],
                            [current_rows.get(i,0) if local_query == 0 else 0 for i in range(16)],
                            [packed_ready] if local_query else [packed_ready,current],
                            kv_scope='selected_query_and_shared_current' if local_query == 0 else 'selected_query',
                            staging_output_offset_bytes=widened_base+(history_capacity+start)*1024,
                            **selected_input)
                        selected_visible.append(late)
                elif early_selected is not None:
                    current_visible = self.unpack_attention_kv(
                        card,cores,[0]*16,[current_rows.get(i,0) for i in range(16)],[current],
                        kv_scope='current_after_early_selected',
                        staging_input_offset_bytes=packed_current_offset,
                        staging_output_offset_bytes=widened_base+history_capacity*1024)
                    if not reuse_queries:
                        dq = s.join('attention.swa_and_selected_visible',
                                    [history_visible[g],early_selected[g],current_visible])
                elif prefetch_swa:
                    late = self.unpack_attention_kv(
                        card,cores,ordered_selected,[current_rows.get(i,0) for i in range(16)],
                        [d for d in (delivery,current) if d is not None],kv_scope='selected_and_current',
                        staging_output_offset_bytes=widened_base+history_capacity*512*2)
                    dq = s.join('attention.swa_and_selected_visible',[history_visible[g],late])
                else:
                    dq = self.unpack_attention_kv(card,cores,ordered_selected,[swa_rows.get(i,0) for i in range(16)],
                                                  [delivery,current])
                outputs=[]
                # Each query has distinct KV: issue independent M8 (heads)
                # kernels, not a flattened M16/M32 matmul sharing one K matrix.
                for local_query in range(max(local_rows.values())):
                    active=[local_rows.get(i,0)>local_query for i in range(16)]
                    s.context['attention_local_query']=local_query
                    cache_meta = {}
                    split_scores = cached and layer==2 and self.h.get('nohbm_l2_split_qk')
                    score_inputs = {}
                    if split_scores:
                        # Both spans fill disjoint columns of the same FP32 score
                        # tensor. There is still one softmax across all positions.
                        swa_positions = pos-selected
                        score_stride = math.ceil(pos/64)*64*4
                        score_base = (offset+fields['scores_fp32']['offset']
                                      +local_query*8*score_stride)
                        assert (local_query+1)*8*score_stride <= fields['scores_fp32']['bytes']
                        score_inputs = dict(staging_input_offset_bytes=score_base,
                                            score_head_stride_bytes=score_stride)
                        swa_scores = self.attention_scores(
                            card,cores,active,swa_positions,[query,history_visible[g],on_sram],
                            qk_position_first=0,qk_position_count=swa_positions,
                            swa_history_offset_bytes=widened_base,
                            swa_current_offset_bytes=widened_base+history_capacity*1024,
                            staging_output_offset_bytes=score_base,score_head_stride_bytes=score_stride)
                    if cached:
                        # The first 128 positions live in the SWA workspace.
                        # Place the four current verification positions just
                        # before the retained selected rows. The next N64 or
                        # K128 tile can now read one contiguous ordered span.
                        waits = [history_visible[g],on_sram,cached.visible[local_query]]
                        offsets = cache.offsets(cores,first,local_query)
                        copies = []
                        for core,yes in zip(cores,active):
                            if not yes:
                                continue
                            read = s.memory(card,PREFIX_BYTES,[on_sram],'attention.kv_cache_prefix_read',
                                            hbm=False,core=core,selected_kv_version=version)
                            copies.append(s.memory(card,PREFIX_BYTES,[read,*prior_reader],
                                                   'attention.kv_cache_prefix_write',hbm=False,core=core,
                                                   staging_offset_bytes=offsets[core]-PREFIX_BYTES,
                                                   selected_kv_version=version,**alias))
                        cache.stats['prefix_copy_bytes'] += len(copies)*PREFIX_BYTES
                        dq = s.join('attention.selected_kv_cache_visible',
                                    [*waits,*copies])
                        cache_meta = dict(selected_kv_version=version,
                                          selected_kv_sram_offsets=offsets)
                    elif stream_kv_queries:
                        # Query 0's write also makes the shared current KV visible.
                        dq = s.join('attention.swa_and_selected_visible',[history_visible[g],*selected_visible[:local_query+1]])
                    elif early_selected is not None and reuse_queries:
                        dq = s.join('attention.swa_and_selected_visible',
                                    [history_visible[g],early_selected[g][local_query],current_visible])
                    if split_scores:
                        selected_scores = self.attention_scores(
                            card,cores,active,selected,[query,cached.visible[local_query]],
                            qk_position_first=swa_positions,qk_position_count=selected,
                            staging_output_offset_bytes=score_base+swa_positions*4,
                            score_head_stride_bytes=score_stride,**cache_meta)
                        scores = [swa_scores,selected_scores]
                    else:
                        scores = [self.attention_scores(card,cores,active,pos,
                                  [query,dq] if prefetch_swa else [query,dq,swa],**cache_meta)]
                    soft=self.stage(card,'attention.softmax',scores,0,0,cores=cores,
                                    per_core=[(8*pos*12,8*pos*4) if yes else (0,0) for yes in active],
                                    outputs=[8*pos*2 if yes else 0 for yes in active],**score_inputs)
                    av=self.stage(card,'attention.av',[soft,dq] if split_scores else [soft],0,0,
                                  unit='Cube',dtype='bf16',cores=cores,
                                  per_core=[(2*8*512*(math.ceil(pos/128)*128),pos*512*2+8*pos*2+8*512*4) if yes else (0,0) for yes in active],
                                  outputs=[8*512*4 if yes else 0 for yes in active],shape=[8,512,pos],
                                  **cache_meta)
                    if cached and (cached.final_reader is None or av.end>cached.final_reader.end):
                        cached.final_reader = av
                    av=self.stage(card,'attention.av_k_reduce',[av],0,0,cores=cores,
                                  per_core=[(8*512*(math.ceil(pos/128)-1),8*512*8) if yes else (0,0) for yes in active],
                                  outputs=[8*512*2 if yes else 0 for yes in active])
                    outputs.append(av)
                s.context.pop('attention_local_query',None)
                av=s.join('attention.row_outputs',outputs)
                if overlap:
                    kv_readers.append(av)
                if self.h.get('attention_row_multicast'):
                    av=self.attention_row_multicast(card,cores,rows,bank,av)
                else:
                    if aligned:
                        av = self.pack_dense(card,'attention.context',[av],
                            tuple(cores[p['lane']] for p in parts),[p['rows']*4096 for p in parts])
                    stride = 4224 if aligned else 8192
                    gathered=s.tree([(router(card,cores[p['lane']]),router(card,cores[0]),p['rows']*stride) for p in parts],
                                    [av],'attention.row_output_gather',collective=True)
                    av=s.tree([(router(card,cores[0]),router(card,c),rows*stride) for c in cores],
                              [gathered],'attention.row_output_broadcast',broadcast=True,collective=True)
                group_outputs.append(self.gemm(card,'attention.wo_a',f'{layer}.wo_a.{g}',rows,[av]))
            if overlap:
                # All AV reductions are complete. The projection, residual and
                # router still own the other fields of the same bank.
                kv_free[bank] = s.join('attention.kv_fields_released',kv_readers)
            if self.wo_b_layout:
                out=sharded_output_projection(self,card,layer,rows,group_outputs)
            else:
                out=s.join('attention.eight_output_groups',group_outputs)
                out=self.collective(card,out,rows*(8448 if aligned else 16384),'attention.output_groups_allgather',MAIN)
                out=self.gemm(card,'attention.wo_b',f'{layer}.wo_b',rows,[out])
                out=self.collective(card,out,rows*5120*2,'attention.hidden_allgather',MAIN)
            chain=self.stage(card,'mHC.attn_post',[out],rows*5120*40,rows*5120*8,cores=MAIN)
            if prefetch_swa:
                chain=s.join('attention.output_and_swa_committed',[chain,swa])
            banks[bank]=self.release_attention_bank(card,layer,draft,first,rows,chain)
            if (self.h.get('reuse_index_groups') and selected and first//32 in self.packed_selection_slots):
                last = self.packed_readers.get((card,first))
                if last is None or last.end < chain.end:
                    self.packed_readers[card,first] = chain
            chunks.append(chain)
        s.context.pop('query_tile',None)
        s.context.pop('attention_buffer_bank',None)
        done=s.join('attention.query_tiles_complete',chunks)
        self.record_phase(card,'Attention ready-to-complete',[phase_dep],done)
        return done
