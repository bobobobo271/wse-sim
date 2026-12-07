"""Start target-layer routing and dispatch from available attention waves."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush

from comparison.scheduler import Done
from .hbm_workload import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW
from .mapping import AUX, GROUPS, MAIN, align
from .peer_return import PeerReturnWorkload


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
        super().__init__(h, m, batch, capture, scheduling_policy, pipeline_policy)
        self.attention_waves = [[] for _ in range(h['cards'])]
        self.wave_bank_release = [None] * h['cards']
        self.attention_end_ticks = [0] * h['cards']
        self.wave_dispatch_profile = []
        self.router_weight_ready = [None] * h['cards']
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
        if h.get('moe_shared_wave_overlap'):
            self.allocate_shared_wave_staging()
            self.pipeline_stats.update(shared_waves=0, shared_inputs_visible_before_frontend_release=0)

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
        memory['init_minimum_seconds'] = memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']

    def attention(self, card, dep, layer, q, draft):
        self.attention_waves[card].clear()
        self.wave_bank_release[card] = None
        self.router_weight_ready[card] = None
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
        if first != len(waves) * 32:
            raise AssertionError('attention waves must keep the producer row offsets')
        bf16_bytes = rows * BF16_HIDDEN_ROW
        packed_bytes = rows * MXFP8_HIDDEN_ROW
        fields = self.attention_layout['fields']
        if (bf16_bytes > fields['hidden_input_bf16']['bytes']
                or packed_bytes > fields['hidden_output_bf16']['bytes']):
            raise ValueError('MoE frontend exceeds its attention bank')
        norm = self.mhc(card, visible, rows, 'mHC.ffn_pre')
        logits = self.router_logits(card, layer, rows, norm)
        routed = self.stage(card, 'moe.router_topk', [logits],
                            rows*384*12, rows*384*4, cores=AUX, token_offset=first)
        shared = self.hbm_store(card, bf16_bytes, [norm], 'shared.input_spool_write',
                                [(core,bf16_bytes//len(MAIN)) for core in MAIN],
                                token_offset=first, tensor_offset_bytes=first*BF16_HIDDEN_ROW)
        conversion_cores = MAIN[::4]
        cast = self.stage(card, 'moe.dispatch_mxfp8_cast', [norm], rows*5120*6, bf16_bytes,
                          cores=conversion_cores, output_bytes=packed_bytes,
                          storage_dtype='e4m3+e8m0', scale_block_elements=32, token_offset=first)
        packed = self.hbm_store(card, packed_bytes, [cast], 'moe.dispatch_mxfp8_spool',
                                [(core,packed_bytes//len(conversion_cores)) for core in conversion_cores],
                                token_offset=first, tensor_offset_bytes=first*MXFP8_HIDDEN_ROW)
        release = s.join('moe.frontend_bank_release', [routed, shared, packed])
        waves.append(AttentionWave(routed, shared, packed, release))
        return release

    def router_logits(self, card, layer, rows, norm):
        key = f'{layer}.router'
        if not self.h.get('moe_router_bank_tail', False) or layer in self.m['index_source_layers']:
            return self.gemm(card, 'moe.router', key, rows, [norm])

        bank_stride = self.attention_layout['bank_stride_bytes']
        tail_offset = self.attention_layout['bank_required_bytes']
        tail_capacity = bank_stride - tail_offset
        info = self.weights[key]
        # Each N shard's two K halves occupy the unused tail of the respective
        # bank. The banked attention path and wave frontend use lower addresses.
        pinned = [shard for shard in info['shards'] if not shard['resident'] and
                  0 < shard['bytes']//2 <= tail_capacity and shard['bytes']%2 == 0]
        if not pinned:
            return self.gemm(card, 'moe.router', key, rows, [norm])

        ready = self.router_weight_ready[card]
        if ready is None:
            endpoints = [(shard['core'], shard['bytes']//2) for shard in pinned]
            fills = [
                self.s.direct_read(card, endpoints, [norm], 'moe.router_bank_tail_fill',
                                   tensor_id=key, k_half=bank, k_offset=bank*(info['k']//2),
                                   tensor_offset_bytes=bank*bank_stride+tail_offset)
                for bank in range(2)
            ]
            ready = self.s.join('moe.router_bank_tail_visible', fills)
            self.router_weight_ready[card] = ready
            self.pinned_router_weight_bytes += sum(shard['bytes'] for shard in pinned)

        pinned_cores = {shard['core'] for shard in pinned}
        self.weights[key] = dict(info, shards=[
            dict(shard, resident=True) if shard['core'] in pinned_cores else shard
            for shard in info['shards']
        ])
        try:
            return self.gemm(card, 'moe.router', key, rows, [norm, ready])
        finally:
            self.weights[key] = info

    def prepare_moe_inputs(self, inputs, q, draft, layer):
        if draft:
            return super().prepare_moe_inputs(inputs, q, draft, layer)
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
        self.s.context['expert_buffer_region_base'] = self.memory['shared_wave_staging']['base']
        try:
            return super().expert(card, 7, q, [], layer, True, input_jobs=jobs)
        finally:
            self.s.context.pop('expert_buffer_region_base')

    def expert_input(self, card, slot, rows, deps, shared, **meta):
        done = super().expert_input(card, slot, rows, deps, shared, **meta)
        if shared and self.s.context.get('expert_buffer_region_base') is not None:
            release = self.wave_bank_release[card]
            self.pipeline_stats['shared_inputs_visible_before_frontend_release'] += done.end < release.end
        return done

    def expert(self, card, slot, count, deps, layer, shared=False, input_jobs=None, tile_outputs=None,
               *, yield_waves=False):
        release = self.wave_bank_release[card]
        if release is not None:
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

        def eligible(ready, owner, dest, slot):
            tx = (owner, self._moe_aux_endpoint(dest, slot))
            rx = (dest, GROUPS[slot][0])
            return max(ready, self.comm_release.next_release_tick(tx),
                       self.comm_release.next_release_tick(rx))

        s = self.s
        queue = []
        first_arrival = [None] * len(route)
        last_arrival = [0] * len(route)
        early_eligible = [0] * len(route)
        early_visible = [0] * len(route)
        for owner, counts in route.items():
            for bucket, count in counts.items():
                dest,slot = bucket[:2]
                mask = masks[owner][bucket]
                groups = [w for i,w in enumerate(self.attention_waves[owner]) if (mask >> i) & 1]
                routed = s.join('moe.dispatch_required_routes', [w.routed for w in groups])
                packed = s.join('moe.dispatch_required_packed_rows', [w.packed_input for w in groups])
                ready = max(routed.end, packed.end)
                if ready < self.attention_end_ticks[owner]:
                    early_eligible[owner] += count
                queue.append((eligible(ready,owner,dest,slot),ready,owner,bucket,count,routed,packed))
        heapify(queue)
        while queue:
            tick, ready, owner, bucket, count, routed, packed = heappop(queue)
            dest,slot = bucket[:2]
            earliest = eligible(ready,owner,dest,slot)
            if earliest > tick:
                heappush(queue, (earliest,ready,owner,bucket,count,routed,packed))
                continue
            key = (owner,*bucket)
            fragment = {'dispatch_window': bucket[2]} if len(bucket) == 3 else {}
            stored = self.moe_dispatch(owner,dest,slot,count,[routed],packed,packed_source=True,
                                       logical_expert=dest+64*slot if slot<6 else (dest-32)%64,
                                       input_row_offset=row_offsets[key],
                                       source_wave_mask=masks[owner][bucket],**fragment)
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

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['wave_dispatch_profile'] = self.wave_dispatch_profile
        result['pinned_router_weight_bytes'] = self.pinned_router_weight_bytes
        return result
