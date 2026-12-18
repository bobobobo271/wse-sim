"""Start target-layer routing and dispatch from available attention waves."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush

from wse_sim.engine.scheduler import Done, split
from .comm_slots import CommSlots
from .dataflow import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW
from .index_score import prefetch_immutable_prefix
from .mapping import AUX, GROUPS, MAIN, align, columns
from .panel_gemm import compact_panel_fields, early_panel_layout, panel_sizes
from .peer_return import PeerReturnWorkload
from .router_projection import split_router_logits
from .selected_kv_cache import SelectedKVCache
from .server_dispatch import (CARDS_PER_SERVER, HEADER_BYTES, ROWS_PER_BURST,
                              WAVE_ROWS, multicast_dispatch, relay_dispatch, relay_endpoints, server_bursts)


@dataclass(frozen=True, slots=True)
class AttentionWave:
    routed: Done
    shared_input: Done
    packed_input: Done
    bank_released: Done


class AttentionMoEOverlapWorkload(PeerReturnWorkload):
    """Share the existing attention banks until each wave's frontend drains."""

    def __init__(self, h, m, batch, capture=False, scheduling_policy='gap_backfill',
                 pipeline_policy='expert_streaming'):
        if not h.get('fp8_dispatch') or h.get('combine_tile_rows') != 32:
            raise ValueError('attention-to-MoE overlap requires MXFP8 dispatch and 32-row combine groups')
        if h.get('moe_arrival_tiles', False) and h.get('expert_matmul','panel') == 'legacy':
            raise ValueError('arrival-ordered expert tiles require panel GEMM')
        if h.get('moe_split_dispatch') and not h.get('moe_receiver_append'):
            raise ValueError('split dispatch requires the receiver append layout')
        if (h.get('moe_interleave_dispatch_return') or h.get('moe_interleave_ready_experts')) and not (
                h.get('moe_receiver_append') and h.get('return_ready_order')
                and pipeline_policy=='expert_streaming'):
            raise ValueError('interleaved dispatch and return requires streaming experts with ordered returns')
        if h.get('moe_router_split_k') and not h.get('attention_owner_projection'):
            raise ValueError('split router requires column-owned normalized hidden states')
        if h.get('moe_shared_ready_combine') and not h.get('moe_shared_wave_overlap'):
            raise ValueError('ready shared combine requires independent shared expert waves')
        if h.get('engram_segment_wkv_input') and not h.get('engram_prefetch'):
            raise ValueError('segmented Engram input requires Engram prefetch')
        if h.get('engram_wave_handoff') and not (h.get('engram_prefetch') and h.get('decode_layer_wave_handoff')):
            raise ValueError('Engram wave handoff needs prefetched Engram and versioned decode residuals')
        if h.get('index_prefix_before_returns') and not (
                h.get('decode_layer_wave_handoff') and h.get('index_prefetch_immutable')
                and h.get('moe_shared_wave_overlap')):
            raise ValueError('previous-layer prefix prefetch needs disjoint workspace and shared expert staging')
        if h.get('moe_dispatch_pair_reads') and (not h.get('moe_stripe_endpoints')
                                               or h.get('moe_server_relay_dispatch') and not h.get('moe_relay_duplicate_rows')):
            raise ValueError('paired dispatch reads require striped non-relayed dispatch')
        if h.get('moe_relay_duplicate_rows') and not h.get('moe_server_relay_dispatch'):
            raise ValueError('duplicate-only relay requires the server relay path')
        if h.get('moe_dispatch_pair_stores') and not h.get('moe_dispatch_pair_reads'):
            raise ValueError('paired dispatch stores require paired dispatch reads')
        if h.get('moe_dispatch_four_way_reads') and (not h.get('moe_dispatch_pair_reads')
                                                  or h.get('moe_dispatch_pair_stores')):
            raise ValueError('four-way dispatch reads require the paired read layout without joint stores')
        super().__init__(h, m, batch, capture, scheduling_policy, pipeline_policy)
        if h.get('moe_server_relay_dispatch'):
            if not h.get('moe_receiver_append') or h['network_topology'] != 'server8_mesh_router':
                raise ValueError('server relay requires the eight-card server mesh and receiver append')
            if self.comm_release.stride < ROWS_PER_BURST*(MXFP8_HIDDEN_ROW+6*HEADER_BYTES):
                raise ValueError('server relay burst does not fit the communication slot')
            self.relay_dispatch_stats = dict(bursts=0, cross_server_contributions=0,
                                             unique_uplink_rows=0, uplink_payload_bytes=0,
                                             fanout_payload_bytes=0, server_mesh_fanout_payload_bytes=0)
        self.attention_waves = [[] for _ in range(h['cards'])]
        self.wave_bank_release = [None] * h['cards']
        self.attention_end_ticks = [0] * h['cards']
        self.wave_dispatch_profile = []
        if h.get('moe_dispatch_pair_reads'):
            self.pipeline_stats.update(dispatch_backing_read_pairs=0,dispatch_backing_read_max_extra_ticks=0)
        if h.get('moe_dispatch_four_way_reads'):
            self.pipeline_stats.update(dispatch_backing_read_triples=0,dispatch_backing_read_quads=0)
        if h.get('nohbm_direct_dispatch_window_rows'):
            self.pipeline_stats.update(direct_dispatch_window_buckets=0,direct_dispatch_window_rows=0)
        if h.get('moe_dispatch_pair_stores'):
            self.pipeline_stats.update(dispatch_backing_store_pairs=0,dispatch_backing_store_max_extra_ticks=0)
        self.router_weight_ready = [{} for _ in range(h['cards'])]
        self.pinned_router_weight_bytes = 0
        if h.get('moe_receiver_append', False):
            if h.get('moe_arrival_tiles', False):
                raise ValueError('receiver append and fixed-address arrival gathers are separate layouts')
            counter_offset = self.comm_release.count * self.comm_release.stride
            if counter_offset+8 > h['core_comm_bytes']:
                raise ValueError('receiver append counter must fit the reserved communication memory')
            self.inbox_counter_offset = counter_offset
            self.expert_inbox_claims = {}
            self.expert_inbox_resets = {}
            self.pipeline_stats.update(expert_inbox_append_tiles=0, expert_inbox_append_claims=0)
        if h.get('moe_arrival_tiles', False):
            self.pipeline_stats.update(arrival_gather_tiles=0, arrival_gather_runs=0,
                                       first_tiles_ready_before_bank_release=0)
        if h.get('moe_early_expert_tile'):
            if (not h.get('moe_receiver_append') or h.get('moe_expert_wave_interleave')
                    or (self.expert_mx and not self.packed_expert_rhs)
                    or h.get('expert_matmul','panel') != 'panel'):
                raise ValueError('early expert tile requires receiver append and a BF16 early tile')
            self.early_panel_layout = early_panel_layout(self.attention_layout, MXFP8_HIDDEN_ROW,
                                                         balanced=self.balance_expert_columns)
            self.early_panel_ready = [None] * h['cards']
            self.memory['moe_early_expert_tile'] = self.early_panel_layout
            self.pipeline_stats.update(early_tail_tiles=0, early_tail_inputs_before_attention_release=0,
                                       early_tail_outputs_before_attention_release=0)
        if h.get('moe_early_expert_index'):
            if self.early_panel_layout is None:
                raise ValueError('index-layer expert overlap requires early panel mode')
            self.allocate_early_index_staging()
            if (h.get('expert_up_panel_cache') and not h.get('attention_selected_kv_cache')
                    and not h.get('no_hbm')):
                self.allocate_up_panel_cache()
        if h.get('engram_prefetch'):
            self.allocate_engram_prefetch()
        if h.get('moe_shared_wave_overlap'):
            self.allocate_shared_wave_staging()
            self.pipeline_stats.update(shared_waves=0, shared_inputs_visible_before_frontend_release=0)
        if h.get('moe_separate_expert_staging'):
            self.allocate_routed_expert_staging()
        if h.get('decode_layer_wave_handoff'):
            self.allocate_decode_wave_handoff()
        if h.get('attention_selected_kv_cache'):
            if not h.get('attention_stream_kv_queries'):
                raise ValueError('selected KV cache requires per-query KV streaming')
            self.selected_kv_cache = SelectedKVCache(self)
            if h.get('expert_up_panel_cache') and not h.get('no_hbm'):
                # Keep the long-lived attention layout identical to the
                # layout without expert caching. Use only its remaining SRAM.
                self.allocate_up_panel_cache()

    def allocate_decode_wave_handoff(self):
        if not (self.h.get('mhc_carried_mix') and self.h.get('moe_receiver_append')
                and self.h.get('moe_return_sram_spill')):
            raise ValueError('decode wave handoff requires carried mHC, receiver append and retained expert output')
        rows = self.b*4
        residual_row_bytes = BF16_HIDDEN_ROW*4//len(MAIN)
        residual_size = align(rows*residual_row_bytes)
        combine_row_bytes = BF16_HIDDEN_ROW//len(MAIN)
        combine_bytes = rows*7*combine_row_bytes
        workspace = self.h['core_workspace_bytes']
        combine_offset = (workspace-combine_bytes)//4096*4096
        if combine_offset < 2*WAVE_ROWS*BF16_HIDDEN_ROW*4:
            raise ValueError('decode wave handoff requires a disjoint combine workspace')
        engram_waves = self.h.get('engram_wave_handoff')
        whole_layer = [] if engram_waves else [1,14]
        index_layers = (2,8,14,20) if engram_waves else (2,8,20)
        for layer in index_layers:
            if not self.h.get('index_full_scan_two_banks'):
                whole_layer.append(layer)
                continue
            index = self.index_source_layout(layer)
            if index['workspace_used'] > combine_offset:
                whole_layer.append(layer)
        residual_base = {}
        for core in MAIN:
            row = self.memory['per_core'][core]
            base = align(row['total'])
            end = base+residual_size
            if end>self.h['sram_bytes_per_core']:
                raise ValueError(f'decode wave residual exceeds Core {core} SRAM')
            self.allocations.append(dict(core=core,tensor='decode_wave_residual',category='reserved',
                                         offset=base,valid_bytes=rows*residual_row_bytes,allocated_bytes=residual_size))
            self.memory['per_card_sram_bytes'] += end-row['total']
            row['total'] = end
            residual_base[core] = base
        self.decode_wave_layout = dict(residual_rows=rows,residual_row_bytes=residual_row_bytes,
                                       residual_bytes_per_core=residual_size,residual_base=residual_base,
                                       combine_offset=combine_offset,combine_row_bytes=combine_row_bytes,
                                       shared_offset=combine_offset+rows*6*combine_row_bytes,
                                       combine_bytes_per_core=combine_bytes,whole_layer_attention=whole_layer)
        self.memory['decode_layer_wave_handoff'] = self.decode_wave_layout
        if not self.h.get('no_hbm'):
            self.memory['init_minimum_seconds'] = self.memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']
        self.decode_wave_profile = []
        self.pipeline_stats.update(decode_attention_waves=0,decode_waves_before_owner_complete=0)

    def allocate_routed_expert_staging(self):
        if (self.panel_cache_layout is None or not self.return_sram_spill
                or not self.h.get('moe_receiver_append') or self.expert_mx
                or self.h.get('expert_up_panel_cache')):
            raise ValueError('separate routed staging requires BF16 panels, receiver append, and SRAM return spill')
        layout = self.return_sram_layout
        fields,stride = compact_panel_fields(self.pipeline_layout)
        assert stride==self.panel_cache_layout['bank_bytes']
        assert WAVE_ROWS*MXFP8_HIDDEN_ROW<=fields['gate_fp32']['bytes']
        output_offset = align(self.panel_cache_layout['peak_bytes'])
        size = output_offset+align(layout['end']-layout['base'])
        bases = {}
        for row in self.memory['per_core']:
            if row['group'] not in range(7):
                continue
            core = row['core']
            base = align(row['total'])
            end = base+size
            if end>self.h['sram_bytes_per_core']:
                raise ValueError(f'separate routed expert staging exceeds Core {core} SRAM')
            bases[core] = base
            self.allocations.append(dict(core=core,tensor='routed_expert_staging',category='reserved',
                                         offset=base,valid_bytes=size,allocated_bytes=size))
            self.memory['per_card_sram_bytes'] += end-row['total']
            row['total'] = end
        self.routed_expert_region = dict(base_by_core=bases,bank_stride_bytes=stride,fields=fields,
                                         return_base_by_core={core:base+output_offset for core,base in bases.items()},
                                         return_bytes=layout['end']-layout['base'],bytes_per_core=size)
        self.memory['routed_expert_staging'] = self.routed_expert_region
        if not self.h.get('no_hbm'):
            self.memory['init_minimum_seconds'] = self.memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']
        self.return_sram_index_aliases.clear()
        self.pipeline_stats.update(separate_expert_early_inputs=0,separate_expert_early_outputs=0)

    def allocate_early_index_staging(self):
        # G0/G1/G2 have little headroom. G3–G6 retain fixed expert placement
        # and keep one separate M32 tile during the indexer's two-bank lease.
        memory = self.memory
        shallow = self.early_panel_layout
        stride = shallow['end']-shallow['base']
        double = self.h.get('moe_double_early_expert',False)
        size = stride*(1+double)
        groups = (3,4,5,6)
        region_by_core = {}
        fields = {name:dict(info,offset=info['offset']-shallow['base'])
                  for name,info in shallow['fields'].items()}
        for group in groups:
            for core in GROUPS[group]:
                row = memory['per_core'][core]
                base = align(row['total'])
                end = base+size
                if end > self.h['sram_bytes_per_core']:
                    raise ValueError(f'index-layer early expert tile exceeds Core {core} SRAM')
                region_by_core[core] = base
                self.allocations.append(dict(core=core,tensor='moe_early_index_expert_tile',
                                             category='reserved',offset=base,valid_bytes=size,
                                             allocated_bytes=size))
                memory['per_card_sram_bytes'] += end-row['total']
                row['total'] = end
        self.early_index_panel_layout = dict(base=0,end=size,fields=fields,groups=groups,
                                             bank_id=shallow['bank_id'],region_by_core=region_by_core)
        if double:
            self.early_index_panel_layout['bank_stride_bytes'] = stride
            self.pipeline_stats['second_early_expert_tiles'] = 0
        memory['moe_early_index_expert_tile'] = self.early_index_panel_layout
        self.pipeline_stats.update(early_index_tiles=0,early_index_inputs_before_release=0)
        if not self.h.get('no_hbm'):
            memory['init_minimum_seconds'] = memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']

    def allocate_engram_prefetch(self):
        rows = self.b*4
        packed = rows*24*264
        widened = rows*6144*2
        # Fully widened A is replicated for output-column sharding. Reserve
        # all local FP32 partials and BF16 results for one output N64 tile.
        tile_scratch = sum(panel_sizes().values()) + (6144//128)*32*64*4
        output_width = max(sum(valid for _,valid,_ in lane) for lane in columns(25600,128))
        output = rows*output_width*4
        sram_bytes = align(widened)+align(tile_scratch)+align(output)
        staging_end = (self.return_sram_layout['base'] if self.return_sram_layout
                       else self.h['core_staging_bytes'])
        wave_layout = None
        if self.h.get('engram_wave_handoff'):
            # Only Bank 0 is used. Recycle its A and tile scratch after the
            # preceding projection and retain disjoint C rows until each gate.
            projection = align(WAVE_ROWS*6144*2)+align(tile_scratch)
            stride = align(WAVE_ROWS*output_width*4)
            sram_bytes = projection + ((rows+WAVE_ROWS-1)//WAVE_ROWS)*stride
            staging_end = min(staging_end,self.attention_layout['bank_stride_bytes'])
            wave_layout = dict(projection_base=projection,projection_stride=stride)
        if sram_bytes > staging_end:
            raise ValueError('Engram prefetch exceeds SRAM below the retained expert outputs')
        offset = align(packed)
        size = offset+align(widened)
        memory = self.memory
        memory['hb_workspace_spool'] += size
        memory['per_card_hbm_bytes'] += size
        if not self.h.get('no_hbm') and memory['per_card_hbm_bytes'] > self.h['hbm_bytes_per_card']:
            raise ValueError('Engram prefetch spool exceeds HBM capacity')
        aux_rows = (rows*24+len(AUX)-1)//len(AUX)
        aux_size = align(aux_rows*264)+align(aux_rows*512)
        aux_offsets = {}
        for core in AUX:
            row = memory['per_core'][core]
            start = align(row['total'])
            end = start+aux_size
            if end > self.h['sram_bytes_per_core']:
                raise ValueError('Engram dequantization exceeds an auxiliary core SRAM')
            aux_offsets[core] = start
            self.allocations.append(dict(core=core,tensor='engram_prefetch_unpack',category='reserved',
                                         offset=start,valid_bytes=aux_size,allocated_bytes=aux_size))
            memory['per_card_sram_bytes'] += end-row['total']
            row['total'] = end
        if not self.h.get('no_hbm'):
            memory['init_minimum_seconds'] = memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']
        memory['engram_prefetch'] = dict(packed_offset=0, widened_offset=offset, bytes=size,
                                         sram_bytes=sram_bytes, sram_limit=staging_end,
                                         aux_staging_bytes=aux_size, aux_staging_offsets=aux_offsets)
        if wave_layout is not None:
            memory['engram_prefetch']['wave_layout'] = wave_layout
            self.engram_bank_holds = {}
        if self.h.get('engram_lookup_sram_slots'):
            count = self.h.get('comm_slots',1)
            stride = align(((rows*24+63)//64)*264)
            size = count*stride
            base = {}
            for core in AUX:
                row = memory['per_core'][core]
                start = align(row['total'])
                end = start+size
                if end>self.h['sram_bytes_per_core']:
                    raise ValueError('Engram lookup slots exceed auxiliary-core SRAM')
                base[core] = start
                self.allocations.append(dict(core=core,tensor='engram_lookup_sram_slots',category='reserved',
                                             offset=start,valid_bytes=size,allocated_bytes=size))
                memory['per_card_sram_bytes'] += end-row['total']
                row['total'] = end
            self.engram_comm_release = CommSlots(count,size)
            memory['engram_lookup_sram'] = dict(base_by_core=base,bytes_per_core=size)
            if not self.h.get('no_hbm'):
                memory['init_minimum_seconds'] = memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']
        self.engram_previous_inputs = [None] * self.h['cards']
        self.engram_pending = {}
        self.engram_prefetched_data = {}
        self.engram_prefetch_profile = []

    def reserve_next_engram_lookup(self, layer, q):
        if layer+1 not in (1,14):
            return
        s = self.s
        s.context['engram_consumer_layer'] = layer+1
        try:
            for card,dep in enumerate(self.engram_previous_inputs):
                self.engram_prefetched_data[card,layer+1] = self.prefetch_engram_data(card,dep,q)
        finally:
            s.context.pop('engram_consumer_layer')

    def before_moe_returns(self, layer, q, draft):
        if not draft and self.h.get('engram_lookup_before_returns'):
            self.reserve_next_engram_lookup(layer,q)
        if not draft and layer==0 and self.h.get('nohbm_engram_project_before_returns'):
            self.prefetch_next_engram(1,q)
        if not draft and self.h.get('index_prefix_before_returns'):
            self.prefetch_next_index_prefix(layer+1)

    def prefetch_next_index_prefix(self, layer):
        if (layer>getattr(self,'index_prefix_prefetch_last_layer',39)
                or layer not in self.m['index_source_layers'] or self.m['compress_ratios'][layer]!=2):
            return
        handoff = self.decode_wave_layout
        if layer in handoff['whole_layer_attention'] or layer in self.return_sram_index_aliases:
            return
        layout = self.index_source_layout(layer)
        assert layout['workspace_used']<=handoff['combine_offset']
        for card,release in enumerate(self.wave_bank_release):
            # The previous attention has released its workspace. The routed
            # and shared experts use staging, while combine uses the high
            # workspace range above the prefix and its packed input.
            assert release is not None
            key = self.iteration,card,layer
            self.prefetched_index_prefix[key] = prefetch_immutable_prefix(
                self,card,126976//2,release,layout)

    def prefetch_next_engram(self, layer, q):
        s = self.s
        s.context['engram_consumer_layer'] = layer
        try:
            for card,dep in enumerate(self.engram_previous_inputs):
                if (card,layer) not in self.engram_pending:
                    self.prefetch_engram(card,dep,q,layer)
        finally:
            s.context.pop('engram_consumer_layer')

    def moe(self, inputs, q, draft):
        result = super().moe(inputs,q,draft)
        layer = self.s.context['layer_id']
        if self.h.get('engram_prefetch') and not draft and layer+1 in (1,14):
            self.prefetch_next_engram(layer+1,q)
        return result

    def prefetch_engram_data(self, card, dep, q):
        s = self.s
        layout = self.memory['engram_prefetch']
        issue = self.stage(card,'engram.hash',[dep],q*24*32,q*24*8,cores=AUX)
        offset = 0
        responses = []
        for dest in range(self.h['cards']):
            rows = split(q*24,self.h['cards'],dest)
            if rows:
                responses.append(self.engram_lookup(card,dest,rows,[issue],spool_offset=offset))
                offset += rows*264
        assert offset==q*24*264 and offset<=layout['widened_offset']
        rows_by_core = [(core,split(q*24,len(AUX),i)) for i,core in enumerate(AUX)]
        packed = s.direct_read(card,[(core,rows*264) for core,rows in rows_by_core],
                               responses,'engram.prefetch_packed_load',spool_offset_bytes=0,
                               storage_order='table_shard_major')
        unpacked = self.stage(card,'engram.prefetch_unpack',[packed],0,0,cores=AUX,
                              per_core=[(rows*256*3, rows*264) for _,rows in rows_by_core],
                              outputs=[rows*512 for _,rows in rows_by_core],
                              kv_formats=[(0,rows*256) for _,rows in rows_by_core],
                              quant_block=32, logical_order='query_then_hash_column')
        stored = s.direct_write(card,[(core,rows*512) for core,rows in rows_by_core],[unpacked],
                                'engram.prefetch_widened_commit',spool_offset_bytes=layout['widened_offset'],
                                logical_order='query_then_hash_column')
        return packed,stored

    def prefetch_engram(self, card, dep, q, layer):
        s = self.s
        layout = self.memory['engram_prefetch']
        prepared = self.engram_prefetched_data.pop((card,layer),None)
        packed,stored = self.prefetch_engram_data(card,dep,q) if prepared is None else prepared
        key = f'{layer}.engram'
        weight = self.weights[key]
        if self.h.get('nohbm_engram_projection_sram'):
            # The retained outputs and single-wave scratch live outside both
            # Attention banks. Cube/SRAM/NoC contention still goes through
            # their ordinary resource schedulers.
            assert 'engram_projection_sram' in self.memory and isinstance(stored, tuple)
            acquire = [(packed, group) for group in range(len(GROUPS))]
        else:
            acquire = [(s.join('engram.prefetch_staging_acquire',
                               [self.wave_bank_release[card],*self.expert_banks.get((card,group),())]),group)
                       for group in range(len(GROUPS))]
        if self.h.get('nohbm_kv_reuse_engram_sram'):
            readers = self.selected_kv_cache.release_to_engram(card,self.iteration,layer)
            if readers:
                # Input writes (including input slot 1) can precede their GEMM
                # lease. Fence the sources, not just the projection kernels.
                stored = tuple(s.join('engram.previous_selection_consumed',[wave,*readers])
                               for wave in stored)
        ordered = sorted(acquire,key=lambda item: (item[0].end,item[1]))
        if 'wave_layout' in layout:
            waves = self.project_engram_waves(card,q,key,stored,ordered,layout)
            published = s.join('engram.prefetch_projection_visible',waves)
            self.engram_pending[card,layer] = waves
            self.engram_prefetch_profile.append(dict(card=card,layer=layer,issue_tick=dep.end,
                packed_tick=packed.end,widened_tick=max(d.end for d in stored) if isinstance(stored, tuple) else stored.end,
                acquire_tick=ordered[0][0].end,
                projected_tick=published.end,wave_projected_ticks=[d.end for d in waves]))
            return
        outputs = []
        load_rows = WAVE_ROWS if self.h.get('engram_segment_wkv_input') else q
        try:
            for scratch, group in ordered:
                cores = GROUPS[group]
                # The full input stays in the existing replicated A buffer.
                # Each disjoint row range can use a separate HBM/SRAM service window.
                loads = []
                for first in range(0,q,load_rows):
                    rows = min(load_rows,q-first)
                    offset = first*6144*2
                    loads.append(s.direct_read(card,[(core,rows*6144*2) for core in cores],
                        [stored,scratch],'engram.prefetch_wkv_input',group_id=group,
                        spool_offset_bytes=layout['widened_offset']+offset,
                        staging_offset_bytes=offset,row_first=first,row_count=rows))
                staged = loads[0] if len(loads)==1 else s.join('engram.prefetch_wkv_input_complete',loads)
                shards = [shard for shard in weight['shards'] if shard['core'] in cores]
                n = sum(valid for shard in shards for _,valid,_ in shard['columns'])
                self.weights[key] = dict(weight,n=n,shards=shards)
                outputs.append(self.gemm(card,'engram.key_value',key,q,[staged]))
        finally:
            self.weights[key] = weight
        projected = s.join('engram.prefetch_projection_visible',outputs)
        self.engram_pending[card,layer] = projected
        self.engram_prefetch_profile.append(dict(card=card,layer=layer,issue_tick=dep.end,
                                                 packed_tick=packed.end,widened_tick=stored.end,
                                                 acquire_tick=min(d.end for d,_ in acquire),
                                                 projected_tick=projected.end))

    def project_engram_waves(self, card, q, key, stored, groups, layout):
        s = self.s
        wave_layout = layout['wave_layout']
        projection_metadata = (dict(engram_projection_region='engram_projection_sram')
                               if self.h.get('nohbm_engram_projection_sram') else {})
        weight = self.weights[key]
        leases = {group:ready for ready,group in groups}
        coalesced_input = self.h.get('nohbm_engram_coalesced_input')
        input_slots = self.h.get('nohbm_engram_input_slots',1)
        if input_slots > 1:
            input_offsets = self.memory['engram_projection_sram']['input_offsets']
            input_release = [None]*input_slots
        weights = {}
        for _,group in groups:
            cores = GROUPS[group]
            shards = [shard for shard in weight['shards'] if shard['core'] in cores]
            n = sum(valid for shard in shards for _,valid,_ in shard['columns'])
            weights[group] = dict(weight,n=n,shards=shards)
        waves = []
        try:
            for wave,first in enumerate(range(0,q,WAVE_ROWS)):
                rows = min(WAVE_ROWS,q-first)
                output = wave_layout['projection_base']+wave*wave_layout['projection_stride']
                s.context.update(engram_row_first=first,engram_projection_offset=output,**projection_metadata)
                source = stored[wave] if isinstance(stored, tuple) else stored
                transfer = dict(spool_offset_bytes=layout['widened_offset']+first*6144*2,
                                staging_offset_bytes=0,row_first=first,row_count=rows)
                shared_input = None
                if coalesced_input:
                    # Keep the output and partial-sum scratch serial per group.
                    # Only the SRAM slots for widened activations may overlap.
                    if input_slots > 1:
                        slot = wave%input_slots
                        s.context['engram_input_offset'] = input_offsets[slot]
                        transfer['staging_offset_bytes'] = input_offsets[slot]
                        prior = (input_release[slot],)
                    else:
                        prior = leases.values()
                    shared_input = s.direct_read(card,[(core,rows*6144*2) for core in MAIN],
                        [source,*prior],'engram.prefetch_wkv_input',**transfer)
                projected = []
                for _,group in groups:
                    cores = GROUPS[group]
                    loaded = shared_input if coalesced_input else s.direct_read(
                        card,[(core,rows*6144*2) for core in cores],[source,leases[group]],
                        'engram.prefetch_wkv_input',group_id=group,**transfer)
                    self.weights[key] = weights[group]
                    deps = [loaded,leases[group]] if input_slots>1 else [loaded]
                    done = self.gemm(card,'engram.key_value',key,rows,deps)
                    leases[group] = done
                    projected.append(done)
                waves.append(s.join('engram.prefetch_projection_wave_visible',projected))
                if input_slots > 1:
                    input_release[slot] = waves[-1]
        finally:
            self.weights[key] = weight
            s.context.pop('engram_row_first',None)
            s.context.pop('engram_projection_offset',None)
            s.context.pop('engram_input_offset',None)
            if projection_metadata:
                s.context.pop('engram_projection_region',None)
        return tuple(waves)

    def engram(self, card, dep, q, layer):
        if not self.h.get('engram_prefetch'):
            return super().engram(card,dep,q,layer)
        projected = self.engram_pending.pop((card,layer))
        if self.h.get('engram_wave_handoff'):
            s = self.s
            waves = self.decode_input_waves(card,dep,layer)
            layout = self.memory['engram_prefetch']['wave_layout']
            separate = self.h.get('nohbm_engram_projection_sram')
            projection_metadata = dict(engram_projection_region='engram_projection_sram') if separate else {}
            updated = []
            for wave,(first,weight_rows) in enumerate(zip(range(0,q,WAVE_ROWS),projected,strict=True)):
                rows = min(WAVE_ROWS,q-first)
                offsets = self.decode_residual_offsets(first)
                output = layout['projection_base']+wave*layout['projection_stride']
                updated.append(self.stage(card,'engram.gate_norm_residual',
                    [waves[wave] if waves else dep,weight_rows],rows*5120*24,
                    rows*5120*4,cores=MAIN,engram_row_first=first,engram_projection_offset=output,
                    staging_input_offsets=offsets,staging_output_offsets=offsets,output_bytes=rows*5120*8,
                    **projection_metadata))
            complete = s.join('engram.residuals_visible',updated)
            self.decode_owner_waves[card] = ((self.iteration,layer-1),complete,tuple(updated))
            if layer in (1,14) and self.h.get('nohbm_kv_reuse_engram_sram'):
                self.selected_kv_cache.engram_release[card] = complete
                if self.h.get('reuse_index_groups'):
                    stats = self.selected_kv_cache.stats
                    stats['engram_alias_gate_releases'] = stats.get('engram_alias_gate_releases',0)+1
            if not separate:
                self.engram_bank_holds[card,layer] = complete
            return complete
        ready = self.s.join('engram.gate_input_ready',[dep,projected])
        return self.stage(card,'engram.gate_norm_residual',[ready],q*5120*24,q*5120*4,cores=MAIN)

    def allocate_shared_wave_staging(self):
        memory = self.memory
        layout = self.pipeline_layout
        size = layout['bank_stride_bytes'] + layout['bank_required_bytes']
        # G7 alone gets disjoint scratch. Place it after the existing weights
        # and buffers, so their locations and residency remain identical.
        rows = [row for row in memory['per_core'] if row['group'] == 7]
        base = align(max(row['total'] for row in rows))
        end = base + align(size)
        if end > self.h['sram_bytes_per_core']:
            raise ValueError('G7 has insufficient SRAM for overlapping shared expert waves')
        for row in rows:
            core = row['core']
            self.allocations.append(dict(core=core,tensor='shared_wave_staging',category='reserved',
                                         offset=base,valid_bytes=size,allocated_bytes=end-base))
            memory['per_card_sram_bytes'] += end-row['total']
            row['total'] = end
        memory['shared_wave_staging'] = dict(base=base,bytes=end-base,
                                              bank_stride_bytes=layout['bank_stride_bytes'])
        if not self.h.get('no_hbm'):
            memory['init_minimum_seconds'] = memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']

    def attention(self, card, dep, layer, q, draft):
        if self.h.get('engram_prefetch') and not draft and layer+1 in (1,14):
            self.engram_previous_inputs[card] = dep
        self.attention_waves[card].clear()
        if self.decode_wave_layout is not None and not draft:
            self.attention_waves[card].extend([None]*((q+WAVE_ROWS-1)//WAVE_ROWS))
        self.wave_bank_release[card] = None
        self.router_weight_ready[card].clear()
        if self.early_panel_layout is not None:
            self.early_panel_ready[card] = dep
        visible = super().attention(card, dep, layer, q, draft)
        if not draft:
            self.attention_end_ticks[card] = visible.end
            self.wave_bank_release[card] = self.s.join(
                'moe.attention_banks_released',
                [wave.bank_released for wave in self.attention_waves[card]],
            )
        return visible

    def release_attention_bank(self, card, layer, draft, first, rows, visible):
        if draft:
            return visible
        s = self.s
        waves = self.attention_waves[card]
        if self.decode_wave_layout is not None:
            assert first%WAVE_ROWS==0 and waves[first//WAVE_ROWS] is None
        elif first != len(waves) * 32:
            raise AssertionError('attention waves must keep the producer row offsets')
        bf16_bytes = rows * BF16_HIDDEN_ROW
        packed_bytes = rows * MXFP8_HIDDEN_ROW
        fields = self.attention_layout['fields']
        if (bf16_bytes > fields['hidden_input_bf16']['bytes']
                or packed_bytes > fields['hidden_output_bf16']['bytes']):
            raise ValueError('MoE frontend exceeds its attention bank')
        norm = self.mhc(card, visible, rows, 'mHC.ffn_pre')
        logits = self.router_logits(card, layer, rows, norm)
        topk_meta = {}
        if self.h.get('moe_router_split_k'):
            sizes = [split(rows,len(AUX),i)*384 for i in range(len(AUX))]
            topk_meta['per_core'] = [(n*12,n*4) for n in sizes]
        routed = self.stage(card, 'moe.router_topk', [logits],
                            rows*384*12, rows*384*4, cores=AUX, token_offset=first, **topk_meta)
        shared = self.store_from(card, bf16_bytes, [norm], 'shared.input_spool_write',
                                [(core,bf16_bytes//len(MAIN)) for core in MAIN],
                                token_offset=first, tensor_offset_bytes=first*BF16_HIDDEN_ROW)
        conversion_cores = MAIN[::4]
        cast = self.stage(card, 'moe.dispatch_mxfp8_cast', [norm], rows*5120*6, bf16_bytes,
                          cores=conversion_cores, output_bytes=packed_bytes,
                          storage_dtype='e4m3+e8m0', scale_block_elements=32, token_offset=first)
        packed = self.store_from(card, packed_bytes, [cast], 'moe.dispatch_mxfp8_spool',
                                [(core,packed_bytes//len(conversion_cores)) for core in conversion_cores],
                                token_offset=first, tensor_offset_bytes=first*MXFP8_HIDDEN_ROW)
        release_deps = [routed, shared, packed]
        if self.h.get('mhc_carried_mix'):
            release_deps.append(self.carried_coefficients(card,'ffn',first,layer))
        release = s.join('moe.frontend_bank_release', release_deps)
        wave = AttentionWave(routed, shared, packed, release)
        if self.decode_wave_layout is not None:
            waves[first//WAVE_ROWS] = wave
        else:
            waves.append(wave)
        return release

    def router_logits(self, card, layer, rows, norm):
        if layer < 40 and self.h.get('moe_router_split_k'):
            return split_router_logits(self,card,layer,rows,norm)
        return self.router_gemm(card,layer,f'{layer}.router',rows,norm,[norm])

    def router_gemm(self, card, layer, key, rows, norm, inputs, *, result_bytes=None):
        if not self.h.get('moe_router_bank_tail', False) or layer in self.m['index_source_layers']:
            return self.gemm(card,'moe.router',key,rows,inputs,result_bytes=result_bytes)

        bank_stride = self.attention_layout['bank_stride_bytes']
        tail_offset = self.attention_layout['bank_required_bytes']
        tail_capacity = bank_stride - tail_offset
        info = self.weights[key]
        # Each N shard's two K halves occupy the unused tail of the respective
        # bank. The banked attention path and wave frontend use lower addresses.
        pinned = [shard for shard in info['shards'] if not shard['resident'] and
                  0 < shard['bytes']//2 <= tail_capacity and shard['bytes']%2 == 0]
        if not pinned:
            return self.gemm(card,'moe.router',key,rows,inputs,result_bytes=result_bytes)

        ready = self.router_weight_ready[card].get(key)
        if ready is None:
            endpoints = [(shard['core'], shard['bytes']//2) for shard in pinned]
            fills = [
                self.s.direct_read(card, endpoints, [norm], 'moe.router_bank_tail_fill',
                                   tensor_id=key, k_half=bank, k_offset=bank*(info['k']//2),
                                   tensor_offset_bytes=bank*bank_stride+tail_offset)
                for bank in range(2)
            ]
            ready = self.s.join('moe.router_bank_tail_visible', fills)
            self.router_weight_ready[card][key] = ready
            self.pinned_router_weight_bytes += sum(shard['bytes'] for shard in pinned)

        pinned_cores = {shard['core'] for shard in pinned}
        self.weights[key] = dict(info, shards=[
            dict(shard, resident=True) if shard['core'] in pinned_cores else shard
            for shard in info['shards']
        ])
        try:
            return self.gemm(card,'moe.router',key,rows,[*inputs,ready],result_bytes=result_bytes)
        finally:
            self.weights[key] = info

    def prepare_moe_inputs(self, inputs, q, draft, layer):
        if draft:
            return super().prepare_moe_inputs(inputs, q, draft, layer)
        if self.h.get('engram_lookup_before_dispatch'):
            self.reserve_next_engram_lookup(layer,q)
        if self.h.get('moe_receiver_append', False):
            self.expert_inbox_claims.clear()
            self.expert_inbox_resets.clear()
        shared = []
        for card, waves in enumerate(self.attention_waves):
            if len(waves) != (q+31)//32:
                raise AssertionError('MoE is missing its attention producer waves')
            shared.append(self.schedule_shared(card, q, layer, waves))
        return None, shared, None

    def schedule_shared(self, card, q, layer, waves):
        if not self.h.get('moe_shared_wave_overlap'):
            available = self.s.join('moe.shared_input_all_waves', [w.shared_input for w in waves])
            return self.expert(card, 7, q, [available], layer, True)

        jobs = [{'deps': [wave.shared_input]} for wave in waves]
        self.pipeline_stats['shared_waves'] += len(jobs)
        outputs = [] if self.h.get('moe_shared_ready_combine') else None
        self.s.context['expert_buffer_region_base'] = self.memory['shared_wave_staging']['base']
        try:
            done = super().expert(card, 7, q, [], layer, True, input_jobs=jobs,tile_outputs=outputs)
        finally:
            self.s.context.pop('expert_buffer_region_base')
        return tuple(outputs) if outputs is not None else done

    def shared_return_groups(self, card, q, dep, tile_rows):
        if not isinstance(dep,tuple):
            return super().shared_return_groups(card,q,dep,tile_rows)
        release = self.wave_bank_release[card]
        shared_base = 0 if self.decode_wave_layout is None else self.decode_wave_layout['shared_offset']
        return tuple(self.fetch_to(card, min(tile_rows,q-offset)*BF16_HIDDEN_ROW,
                                   [done,release],'shared.combine_input_read',MAIN,
                                   token_offset=offset,token_rows=min(tile_rows,q-offset),
                                   spool_offset_bytes=offset*BF16_HIDDEN_ROW,
                                   workspace_offset_bytes=shared_base+offset*(BF16_HIDDEN_ROW//len(MAIN)))
                     for offset,done in zip(range(0,q,tile_rows),dep,strict=True))

    def expert_input(self, card, slot, rows, deps, shared, **meta):
        done = super().expert_input(card, slot, rows, deps, shared, **meta)
        if shared and self.s.context.get('expert_buffer_region_base') is not None:
            release = self.wave_bank_release[card]
            self.pipeline_stats['shared_inputs_visible_before_frontend_release'] += done.end < release.end
        return done

    def expert(self, card, slot, count, deps, layer, shared=False, input_jobs=None, tile_outputs=None,
               *, yield_waves=False):
        release = self.wave_bank_release[card]
        separate = self.routed_expert_region is not None and not shared and layer<40
        if separate:
            # Both banks share the invocation's decoded-weight cache.
            deps = [*deps,*(d for d in self.expert_banks.get((card,slot),()) if d is not None)]
        elif release is not None:
            deps = [*deps, release]
            if input_jobs and 'physical_input_ranges' in input_jobs[0]:
                self.pipeline_stats['arrival_gather_tiles'] += len(input_jobs)
                self.pipeline_stats['arrival_gather_runs'] += sum(len(x['physical_input_ranges']) for x in input_jobs)
                first_ready = max(d.end for d in input_jobs[0]['deps'])
                self.pipeline_stats['first_tiles_ready_before_bank_release'] += first_ready < release.end
        return super().expert(card,slot,count,deps,layer,shared,input_jobs,tile_outputs,yield_waves=yield_waves)

    def reserve_expert_inbox(self, owner, dest, slot, root, rows, arrival, window=None):
        """Allocate once per incoming bucket on the receiver's ordered MEM lane."""
        key = dest, slot
        s = self.s
        resource = f'System/Cards/Card {dest}/Die {root//34}/Core {root}/MEM'
        reset = self.expert_inbox_resets.get(key)
        if reset is None:
            previous = [d for d in self.expert_banks.get(key, ()) if d is not None]
            reset = s.event('expert.inbox_append_reset',resource,previous,ticks=40,nbytes=8,
                            not_before=s.context.get('reservation_frontier_tick',0),
                            physical_slot=slot,counter_offset_bytes=self.inbox_counter_offset)
            self.expert_inbox_resets[key] = reset
        fragment = {} if window is None else {'dispatch_window': window}
        claim = s.event('expert.inbox_append_reserve',resource,[arrival,reset],ticks=120,nbytes=16,
                        owner_card=owner,physical_slot=slot,reserved_rows=rows,
                        counter_offset_bytes=self.inbox_counter_offset,**fragment)
        key = (owner,dest,slot) if window is None else (owner,dest,slot,window)
        self.expert_inbox_claims[key] = claim
        self.pipeline_stats['expert_inbox_append_claims'] += 1
        return claim

    def dispatch_moe_buckets(self, route, routes, source_spools, masks, row_offsets, draft):
        if draft:
            yield from super().dispatch_moe_buckets(route,routes,source_spools,masks,row_offsets,draft)
            return

        def eligible(ready, owner, bucket):
            dest,slot = bucket[:2]
            if dest < 0:
                _,(send_core,relay,relay_core) = relays[owner,bucket]
                if multicast:
                    return max(ready,self.comm_release.next_release_tick((owner,send_core)))
                tx,rx = (owner,send_core),(relay,relay_core)
            else:
                tx = (owner, self._moe_aux_endpoint(dest, slot))
                rx = (dest, GROUPS[slot][0])
            return max(ready, self.comm_release.next_release_tick(tx),
                       self.comm_release.next_release_tick(rx))

        s = self.s
        use_relay = self.h.get('moe_server_relay_dispatch',False)
        selective_relay = self.h.get('moe_relay_duplicate_rows',False)
        multicast = self.h.get('moe_server_fabric_multicast',False)
        relays = {}
        queue = []
        first_arrival = [None] * len(route)
        last_arrival = [0] * len(route)
        early_eligible = [0] * len(route)
        early_visible = [0] * len(route)
        for owner, counts in route.items():
            for bucket, count in counts.items():
                dest,slot = bucket[:2]
                windowed_direct = len(bucket)==3 and bucket[2]<0
                if use_relay and owner//CARDS_PER_SERVER != dest//CARDS_PER_SERVER and (
                        not selective_relay or (len(bucket)==3 and not windowed_direct)):
                    continue
                if windowed_direct:
                    self.pipeline_stats['direct_dispatch_window_buckets'] += 1
                    self.pipeline_stats['direct_dispatch_window_rows'] += count
                mask = masks[owner][bucket]
                groups = [w for i,w in enumerate(self.attention_waves[owner]) if (mask >> i) & 1]
                routed = s.join('moe.dispatch_required_routes', [w.routed for w in groups])
                packed = s.join('moe.dispatch_required_packed_rows', [w.packed_input for w in groups])
                ready = max(routed.end, packed.end)
                if ready < self.attention_end_ticks[owner]:
                    early_eligible[owner] += count
                queue.append((eligible(ready,owner,bucket),ready,owner,bucket,count,routed,packed))
            if not use_relay:
                continue
            records = self.relay_row_records[self.route_cursor-1][owner]
            cross_rows = 0
            for (server,window), children in server_bursts(records).items():
                first_position = next(iter(children.values()))[0]
                wave = first_position//WAVE_ROWS
                producer = self.attention_waves[owner][wave]
                ready = max(producer.routed.end,producer.packed_input.end)
                count = sum(len(rows) for rows in children.values())
                for (dest,slot), rows in children.items():
                    assert len(rows) == counts[dest,slot,window]
                    assert all(row//WAVE_ROWS == wave for row in rows)
                cross_rows += count
                if ready < self.attention_end_ticks[owner]:
                    early_eligible[owner] += count
                bucket = (-server-1,window)
                endpoints = relay_endpoints(owner,server,children if selective_relay else None)
                relays[owner,bucket] = children,endpoints
                queue.append((eligible(ready,owner,bucket),ready,owner,bucket,count,
                              producer.routed,producer.packed_input))
            assert cross_rows == sum(count for bucket,count in counts.items()
                                     if owner//CARDS_PER_SERVER != bucket[0]//CARDS_PER_SERVER
                                     and (not selective_relay or (len(bucket)==3 and bucket[2]>=0)))
        early_slots = self.moe_early_expert_slots(s.context['layer_id'],draft)
        deferred = None
        if early_slots is not None:
            early_queue, deferred = [], []
            for entry in queue:
                owner,bucket = entry[2:4]
                dest,slot = bucket[:2]
                if dest >= 0:
                    early = slot in early_slots[dest]
                else:
                    children,_ = relays[owner,bucket]
                    early = any(group in early_slots[card] for card,group in children)
                (early_queue if early else deferred).append(entry)
            queue = early_queue
        heapify(queue)
        pair_reads = self.h.get('moe_dispatch_pair_reads')
        max_read_buckets = 4 if self.h.get('moe_dispatch_four_way_reads') else 2
        pair_stores = self.h.get('moe_dispatch_pair_stores')
        submitted = set()
        slot_rows = self.comm_release.stride//(MXFP8_HIDDEN_ROW+8)

        def index_reads():
            indexed, same_receiver = {}, {}
            if not pair_reads:
                return indexed,same_receiver
            for entry in queue:
                _,_,owner,bucket,count,_,_ = entry
                if bucket[0]>=0 and count<=slot_rows:
                    core = self._moe_aux_endpoint(*bucket[:2])
                    indexed.setdefault(owner,{}).setdefault(core,[]).append(entry)
                    if pair_stores:
                        same_receiver.setdefault((owner,bucket[0]),[]).append(entry)
            for queues in indexed.values():
                for entries in queues.values():
                    heapify(entries)
            return indexed,same_receiver

        indexed,same_receiver = index_reads()

        def packet(entry):
            _,_,owner,bucket,count,routed,packed = entry
            dest,slot = bucket[:2]
            key = (owner,*bucket)
            meta = dict(logical_expert=dest+64*slot if slot<6 else (dest-32)%64,
                        input_row_offset=row_offsets[key],source_wave_mask=masks[owner][bucket])
            if len(bucket)==3:
                meta['dispatch_window'] = bucket[2]
            return dest,slot,count,routed,packed,meta

        while queue or deferred is not None:
            if not queue:
                yield None  # Early expert inputs are complete in the schedule.
                queue,deferred = deferred,None
                heapify(queue)
                indexed,same_receiver = index_reads()
                continue
            entry = heappop(queue)
            tick, ready, owner, bucket, count, routed, packed = entry
            if (owner,bucket) in submitted:
                continue
            dest,slot = bucket[:2]
            earliest = eligible(ready,owner,bucket)
            if earliest > tick:
                heappush(queue, (earliest,ready,owner,bucket,count,routed,packed))
                continue
            if dest < 0:
                children,endpoints = relays.pop((owner,bucket))
                if multicast:
                    deliveries = multicast_dispatch(self,owner,slot,children,endpoints[0],routed,packed)
                else:
                    deliveries = relay_dispatch(self,owner,slot,children,endpoints,routed,packed)
            else:
                key = (owner,*bucket)
                batch = [entry]
                if pair_reads:
                    submitted.add((owner,bucket))
                    if count<=slot_rows:
                        while len(batch)<max_read_buckets:
                            partner = self.dispatch_read_partner(entry,indexed[owner],submitted,eligible,
                                                                 same_receiver.get((owner,dest),()),batch[1:])
                            if partner is None:
                                break
                            batch.append(partner)
                            submitted.add((owner,partner[3]))
                if len(batch)==1:
                    stored = self.moe_dispatch(owner,dest,slot,count,[routed],packed,packed_source=True,
                                               **packet(entry)[-1])
                    deliveries = [(key,count,stored)]
                else:
                    stat = ('dispatch_backing_read_pairs','dispatch_backing_read_triples',
                            'dispatch_backing_read_quads')[len(batch)-2]
                    self.pipeline_stats[stat] += 1
                    commits = self.moe_dispatch_source_batch(owner,tuple(map(packet,batch)))
                    deliveries = [((owner,*item[3]),item[4],done)
                                  for item,done in zip(batch,commits,strict=True)]
            for key,count,stored in deliveries:
                if stored.end < self.attention_end_ticks[owner]:
                    early_visible[owner] += count
                first = first_arrival[owner]
                first_arrival[owner] = stored.end if first is None else min(first, stored.end)
                last_arrival[owner] = max(last_arrival[owner], stored.end)
                yield key,count,stored
        for owner in route:
            self.wave_dispatch_profile.append(dict(
                card=owner, layer=s.context['layer_id'], iteration=self.iteration,
                attention_complete_tick=self.attention_end_ticks[owner],
                first_arrival_tick=first_arrival[owner], last_arrival_tick=last_arrival[owner],
                eligible_before_attention_finish=early_eligible[owner],
                visible_before_attention_finish=early_visible[owner],
            ))

    def dispatch_read_partner(self,entry,by_core,submitted,eligible,same_receiver=(),accepted=()):
        """Find a sender on the same card whose read fits the leader's HBM window."""
        tick,_,owner,bucket,count,_,_ = entry
        core = self._moe_aux_endpoint(*bucket[:2])
        source = (core,count*MXFP8_HIDDEN_ROW)
        _,single_end = self.backing.service_window(owner,[source],tick)
        guard = self.h['hbm_first_ticks']+self.h['sram_first_ticks']
        reads = [source]
        group_ready = tick
        for _,ready,_,other,other_count,_,_ in accepted:
            reads.append((self._moe_aux_endpoint(*other[:2]),other_count*MXFP8_HIDDEN_ROW))
            group_ready = max(group_ready,eligible(ready,owner,other))
        used = {endpoint for endpoint,_ in reads}
        best = None
        for candidate in same_receiver:
            _,ready,_,other,other_count,_,_ = candidate
            other_core = self._moe_aux_endpoint(*other[:2])
            if other_core in used or (owner,other) in submitted:
                continue
            now = eligible(ready,owner,other)
            if now<=single_end+guard:
                _,end = self.backing.service_window(owner,
                    [*reads,(other_core,other_count*MXFP8_HIDDEN_ROW)],max(group_ready,now))
                if end<=single_end+guard and (best is None or (end,other)<best[:2]):
                    best = end,other,candidate
        for other_core,queue in (() if best is not None else by_core.items()):
            if other_core in used:
                continue
            while queue:
                candidate = queue[0]
                prior,ready,_,other,other_count,_,_ = candidate
                if (owner,other) in submitted:
                    heappop(queue)
                    continue
                now = eligible(ready,owner,other)
                if now>prior:
                    heappop(queue)
                    heappush(queue,(now,*candidate[1:]))
                    continue
                if now<=single_end+guard:
                    _,end = self.backing.service_window(owner,
                        [*reads,(other_core,other_count*MXFP8_HIDDEN_ROW)],max(group_ready,now))
                    if end<=single_end+guard and (best is None or (end,other)<best[:2]):
                        best = end,other,candidate
                break
        if best is None:
            return None
        self.pipeline_stats['dispatch_backing_read_max_extra_ticks'] = max(
            self.pipeline_stats['dispatch_backing_read_max_extra_ticks'],best[0]-single_end)
        return best[2]

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['wave_dispatch_profile'] = self.wave_dispatch_profile
        result['pinned_router_weight_bytes'] = self.pinned_router_weight_bytes
        if self.h.get('moe_server_relay_dispatch'):
            result['server_dispatch_relay'] = dict(self.relay_dispatch_stats)
        return result
