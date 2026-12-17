"""Commit peer expert returns to owner HBM, then gather ready token groups."""

from collections import defaultdict, deque
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import ceil

from comparison.scheduler import Done
from comparison.topology import router
from .attention_dataflow import full_scan_index_layout
from .hbm_workload import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW, DirectHBMWorkload
from .mapping import AUX, GROUPS, MAIN, align, columns
from .network import CARDS_PER_SERVER

RETURN_COLUMN_RUNS = tuple(tuple((first,n) for first,n,_ in lane) for lane in columns(5120))


@dataclass(frozen=True, slots=True)
class ReturnWrite:
    core: int
    size: int
    received: Done
    info: dict


class PeerReturnWorkload(DirectHBMWorkload):
    """Use the same endpoint slots, network and card-wide HBM arbitration."""

    def __init__(self, h, m, batch, capture=False, scheduling_policy='gap_backfill',
                 pipeline_policy='expert_streaming'):
        combine_rows = h.get('combine_tile_rows', 0)
        if pipeline_policy != 'expert_streaming' or not combine_rows:
            raise ValueError('HBM-backed peer returns require streaming and token-group combine')
        if h.get('direct_combine_receive'):
            raise ValueError('select a single MoE return destination layout')
        if h.get('moe_return_focus_wave') and not h.get('moe_return_ready_wave_priority'):
            raise ValueError('first-wave focus requires ready-wave return priority')
        if h.get('moe_return_pair_hbm') and (not h.get('moe_stripe_endpoints')
                                             or h.get('moe_coalesce_ready_returns')):
            raise ValueError('HBM return pairing requires striped endpoints and uncoalesced packets')
        self.return_dual_aux = bool(h.get('moe_return_dual_aux'))
        if self.return_dual_aux and (not h.get('moe_stripe_endpoints') or
                any(h.get(flag) for flag in ('moe_return_pair_hbm','moe_return_two_sram_senders'))):
            raise ValueError('dual AUX return requires striped, single-commit receive endpoints')
        self.return_two_sram_senders = bool(h.get('moe_return_two_sram_senders'))
        if self.return_two_sram_senders and (
                h.get('network_topology')!='server8_mesh_router' or not h.get('moe_return_source_sram')
                or any(h.get(flag) for flag in ('moe_return_pair_hbm','moe_coalesce_ready_returns'))):
            raise ValueError('two SRAM senders require the server mesh, retained SRAM output and unpaired returns')
        self.return_burst_payload = h.get('moe_return_burst_payload_bytes',0)
        self.return_head_gate = bool(h.get('moe_return_head_gate'))
        self.return_mxfp8 = bool(h.get('nohbm_return_mxfp8'))
        self.return_mxfp8_shards = bool(h.get('nohbm_return_mxfp8_shards'))
        self.return_route_flights = {} if self.return_head_gate else None
        if self.return_burst_payload < 0 or self.return_burst_payload % h['payload_flit_bytes']:
            raise ValueError('MoE return bursts must use whole payload flits')
        super().__init__(h, m, batch, capture, scheduling_policy, pipeline_policy)
        self.return_sender_cores = tuple(cores[0] for cores in GROUPS)
        if h.get('moe_return_egress_sender'):
            if h.get('network_topology') != 'server8_mesh_router':
                raise ValueError('egress sender selection requires per-Die mesh external ports')
            senders = []
            for cores in GROUPS:
                external = router(0,cores[0])//40*40+39
                senders.append(min(cores,key=lambda core: len(self.s.route(router(0,core),external))))
            self.return_sender_cores = tuple(senders)
        self.return_sender_alternates = None
        if h.get('moe_return_stripe_senders'):
            if h.get('network_topology') != 'server8_mesh_router':
                raise ValueError('striped senders require per-Die mesh external ports')
            alternates = []
            for cores,primary in zip(GROUPS,self.return_sender_cores):
                external = router(0,primary)//40*40+39
                alternates.append(min((core for core in cores if core!=primary),
                                      key=lambda core:(len(self.s.route(router(0,core),external)),core)))
            self.return_sender_alternates = tuple(alternates)
        rows_max, routed_top = 256 * 4, 6
        size = align(rows_max * routed_top * BF16_HIDDEN_ROW)
        self.memory['moe_peer_return_spool_bytes'] = size
        self.memory['hb_workspace_spool'] += size
        self.memory['per_card_hbm_bytes'] += size
        per_core = align(rows_max * (routed_top + 1) * BF16_HIDDEN_ROW // len(MAIN))
        if not h.get('no_hbm') and self.memory['per_card_hbm_bytes'] > h['hbm_bytes_per_card']:
            raise ValueError('MoE peer-return spool exceeds card HBM capacity')
        if per_core > h['core_workspace_bytes']:
            raise ValueError('MoE combine inputs exceed reserved core workspace')
        self.moe_peer_return_stats = dict(peer_rows=0, local_rows=0, peer_chunks=0,
                                         peer_payload_bytes=0, gather_bytes=0, credit_requeues=0)
        if self.return_mxfp8:
            self.moe_peer_return_stats.update(mxfp8_rows=0, mxfp8_payload_bytes=0)
        if self.return_mxfp8_shards:
            self.moe_peer_return_stats.update(mxfp8_shard_rows=0, mxfp8_shard_gather_bytes=0)
        if self.return_dual_aux:
            self.moe_peer_return_stats.update(alternate_receiver_chunks=0, alternate_receiver_rows=0)
        if h.get('moe_coalesce_ready_returns'):
            self.moe_peer_return_stats.update(coalesced_packets=0, coalesced_fragments=0)
        if h.get('moe_return_pair_hbm'):
            self.moe_peer_return_stats.update(hbm_commit_pairs=0,hbm_commit_paired_fragments=0,
                                             hbm_commit_max_extra_ticks=0)
        if h.get('moe_return_prefetch_before_rx') or h.get('moe_buffered_return_switch') or self.return_head_gate:
            self.moe_peer_return_stats.update(source_staged_before_receiver=0, prefetch_lead_ticks=0)
        if self.return_sender_alternates is not None:
            self.moe_peer_return_stats['alternate_sender_rows'] = 0
        self.owner_offsets = [0] * h['cards']
        self.return_top = 0
        self.return_sram_groups = {}
        self.return_sram_read_release = {}
        self.return_hbm_read_release = {}
        self.return_local_read_release = {}
        self.routed_expert_region = None
        self.return_sram_layout = None
        self.return_sram_index_aliases = set()
        self.return_sram_spill = h.get('moe_return_sram_spill', False)
        if self.return_sram_spill and not h.get('moe_return_source_sram'):
            raise ValueError('partial SRAM retention requires SRAM output return')
        if h.get('moe_return_source_sram'):
            if self.panel_cache_layout is None or not h.get('attention_moe_overlap'):
                raise ValueError('SRAM output return requires decoded panels and Attention bank release')
            row_bytes = tuple(sum(valid for _, valid, _ in lane)*2 for lane in columns(5120))
            attention = self.attention_layout
            bank_end = attention['bank_required_bytes']
            if h.get('moe_router_bank_tail'):
                # Keep the original unsplit N64 reservation when the optional
                # 40-layer router layout changes, so the return cache is fixed.
                router_tail = 5120*64*4//2 if h.get('moe_router_split_k') else max(
                    shard['bytes']//2 for name,weight in self.weights.items()
                    if name.endswith('.router') for shard in weight['shards'])
                bank_end += router_tail
            if h.get('index_full_scan_two_banks'):
                index = full_scan_index_layout(attention, h['core_workspace_bytes'], 65536, 63488)
                bank_end = max(bank_end, index['bank_need'])
            index_layouts = ({layer: self.index_source_layout(layer) for layer in (2,8,14,20)}
                             if h.get('index_full_scan_two_banks') else {})
            if h.get('nohbm_index_return_disjoint') or h.get('nohbm_index_mx_tail'):
                # The legacy sizing probe does not include the actual MX query
                # storage. Separate the return tail from the active 2:1 scans.
                for layer, layout in index_layouts.items():
                    if m['compress_ratios'][layer] == 2:
                        bank_end = max(bank_end, layout['bank_need'])
            base = align(max(self.panel_cache_layout['peak_bytes'],
                             self.pipeline_layout['bank_stride_bytes'] + self.pipeline_layout['bank_required_bytes'],
                             attention['bank_stride_bytes'] + bank_end))
            rows = (self.pipeline_layout['reserved_bytes'] - base) // max(row_bytes)
            if rows < 32:
                raise ValueError('expert staging has no SRAM tail for one output tile')
            self.return_sram_layout = dict(base=base, rows=rows, row_bytes=row_bytes,
                                           end=base+rows*max(row_bytes))
            self.memory['moe_return_source_sram'] = dict(self.return_sram_layout)
            for layer, index in index_layouts.items():
                if attention['bank_stride_bytes'] + index['bank_need'] > base:
                    self.return_sram_index_aliases.add(layer)
            self.moe_peer_return_stats.update(sram_output_rows=0, sram_peer_rows=0,
                                              sram_gather_local_bytes=0, sram_gather_noc_bytes=0)
        if self.return_two_sram_senders:
            self.return_stripes = []
            for cores in GROUPS:
                external = router(0,cores[0])//40*40+39
                stripes = []
                for first in (0,8):
                    lanes = range(first,first+8)
                    shards = tuple((cores[i],row_bytes[i]) for i in lanes)
                    root = min((core for core,_ in shards),
                               key=lambda core: (len(self.s.route(router(0,core),external)),core))
                    stripes.append((root,shards))
                self.return_stripes.append(tuple(stripes))
            self.moe_peer_return_stats.update(two_sender_rows=0,two_sender_chunks=0)

    def moe(self, inputs, q, draft):
        self.return_top = 3 if draft else 6
        self.return_sram_groups.clear()
        self.owner_offsets[:] = [0] * len(inputs)
        result = super().moe(inputs, q, draft)
        if any(offset != q * self.return_top * BF16_HIDDEN_ROW for offset in self.owner_offsets):
            raise AssertionError('MoE peer-return layout is missing a routed contribution')
        return result

    def attention(self, card, dep, layer, q, draft):
        if not draft and layer in self.return_sram_index_aliases:
            old = [self.return_sram_read_release[card, slot] for slot in range(7)
                   if (card, slot) in self.return_sram_read_release]
            if old:
                dep = self.s.join('attention.expert_return_staging_alias',[dep,*old])
        return super().attention(card, dep, layer, q, draft)

    def expert(self, card, slot, count, deps, layer, shared=False, input_jobs=None, tile_outputs=None,
               *, yield_waves=False):
        layout = self.return_sram_layout
        if (layout and not shared and layer < 40 and input_jobs
                and (count <= layout['rows'] or self.return_sram_spill)):
            # Retain the slot's cached columns until this layer has returned them.
            # A card may start its next layer while its expert outputs for other
            # owners are still in flight. Track the staging readers separately.
            local_rows = {}
            for tile, job in enumerate(input_jobs):
                local_rows[tile*32] = [(start, rows) for key, _, start, rows in job['segments']
                                       if key[0] == card]
            self.return_sram_groups[card, slot] = local_rows
        return super().expert(card,slot,count,deps,layer,shared,input_jobs,tile_outputs,yield_waves=yield_waves)

    def expert_output(self, card, slot, rows, dep, **meta):
        protect_hbm = self.routed_expert_region is not None or self.decode_wave_layout is not None
        spool_wait = [dep]
        if protect_hbm and slot<7:
            spool_wait.extend((self.return_hbm_read_release.get((card,slot)),
                               self.return_local_read_release.get(card)))
        group = self.return_sram_groups.get((card, slot))
        if group is None:
            ready = self.s.join('expert.return_hbm_overwrite_ready',spool_wait) if len(spool_wait)>1 else dep
            return super().expert_output(card, slot, rows, ready, **meta)
        s = self.s
        layout = self.return_sram_layout
        prior = self.return_sram_read_release.get((card, slot))
        overwrite_deps = [prior] if prior is not None else []
        offset = meta['output_row_offset']
        if offset >= layout['rows']:
            available = s.join('expert.return_hbm_overwrite_ready',spool_wait) if len(spool_wait)>1 else dep
            return super().expert_output(card, slot, rows, available, **meta)
        cached = min(rows, layout['rows']-offset)
        shards = tuple(zip(GROUPS[slot], layout['row_bytes']))
        output = []
        for core, width in shards:
            address = self._return_sram_base(core)+offset*width
            copy = dict(meta, physical_slot=slot, staging_offset_bytes=address)
            read = s.memory(card, cached*width, [dep], 'expert.return_sram_tile_read',
                            hbm=False, core=core, **copy)
            output.append(s.memory(card, cached*width, [read,*overwrite_deps], 'expert.return_sram_tile_write',
                                   hbm=False, core=core, **copy))
        # Local routes still use the owner HBM gather. Write each row once.
        hbm_ranges = [(start,min(n,cached-start)) for start,n in group[offset] if start < cached]
        if rows > cached:
            if hbm_ranges and sum(hbm_ranges[-1]) == cached:
                start, n = hbm_ranges[-1]
                hbm_ranges[-1] = start, n+rows-cached
            else:
                hbm_ranges.append((cached,rows-cached))
        for start, n in hbm_ranges:
            output.append(s.direct_write(card, [(core,n*width) for core,width in shards], spool_wait,
                          'expert.output_spool_write', physical_slot=slot,
                          output_row_offset=offset+start, output_rows=n, placement='N64_column_shards'))
        self.moe_peer_return_stats['sram_output_rows'] += cached
        return s.join('expert.return_sram_visible', output)

    def _return_sram_base(self, core):
        if self.routed_expert_region is not None:
            return self.routed_expert_region['return_base_by_core'][core]
        return self.return_sram_layout['base']

    def _read_return_hbm(self, dest, slot, send_core, rows, wait, info):
        done = self.s.direct_read(dest,[(send_core,rows*BF16_HIDDEN_ROW)],wait,
                                  'moe.peer_return_read',**info)
        if self.routed_expert_region is not None or self.decode_wave_layout is not None:
            current = self.return_hbm_read_release.get((dest,slot))
            if current is None or done.end>current.end:
                self.return_hbm_read_release[dest,slot] = done
        return done

    def gather_return_source(self, card, slot, root, rows, deps, info, *, segments=None, shards=None):
        s = self.s
        layout = self.return_sram_layout
        reads, messages, packets = [], [], []
        streaming = self.h.get('moe_return_stream_sram_shards') and segments is None
        stripe = shards is not None
        shards = tuple(zip(GROUPS[slot], layout['row_bytes'])) if shards is None else shards
        nbytes = rows*sum(width for _,width in shards)
        for core, width in shards:
            if segments is None:
                pieces = [(info['output_row_offset'],rows,info)]
            else:
                pieces = [(offset,count,dict(info,output_row_offset=offset,output_rows=count,
                                             slot_data_offset_bytes=byte_offset))
                          for offset,count,byte_offset in segments]
            for offset,count,details in pieces:
                base = self._return_sram_base(core)
                address = base+offset*width
                assert address+count*width <= base+(layout['end']-layout['base'])
                reads.append(s.memory(card, count*width, deps, 'moe.peer_return_sram_shard_read',
                                      hbm=False, core=core, staging_offset_bytes=address, **details))
            if streaming:
                read = reads[-1]
                packets.append((read.end,core,width,read))
            if core != root:
                messages.append((router(card,core),router(card,root),rows*width))
        if streaming:
            # The existing send slot holds the complete result. Its one SRAM
            # port accepts disjoint column ranges as their packet tails arrive.
            target = router(card,root)
            writes = []
            for _,core,width,read in sorted(packets,key=lambda item:item[:2]):
                column_runs = RETURN_COLUMN_RUNS[GROUPS[slot].index(core)]
                details = dict(info,source_shard_core=core,return_column_runs=column_runs,
                               return_row_stride_bytes=BF16_HIDDEN_ROW)
                tail = read if core==root else s.transfer(
                    router(card,core),target,rows*width,[read],'moe.peer_return_sram_gather',**details)
                writes.append(s.memory(card,rows*width,[tail],
                                       'moe.peer_return_sram_pack',hbm=False,core=root,**details))
            staged = s.join('moe.peer_return_sram_shards_packed',writes)
            stats = self.moe_peer_return_stats
            stats['sram_shard_packets'] = stats.get('sram_shard_packets',0)+len(messages)
        else:
            delivered = s.tree(messages, reads, 'moe.peer_return_sram_gather')
            staged = s.memory(card, nbytes, [delivered],
                              'moe.peer_return_sram_pack', hbm=False, core=root, **info)
        previous = self.return_sram_read_release.get((card, slot))
        if previous is None or staged.end > previous.end:
            self.return_sram_read_release[card, slot] = staged
        gathered = sum(size for _, _, size in messages)
        stats = self.moe_peer_return_stats
        if not stripe:
            stats['sram_peer_rows'] += rows
        stats['sram_gather_local_bytes'] += nbytes
        stats['sram_gather_noc_bytes'] += gathered
        return staged

    def return_sender_core(self, owner, slot):
        if self.return_sender_alternates is not None and (owner+slot)%2:
            return self.return_sender_alternates[slot]
        return self.return_sender_cores[slot]

    def gather_mxfp8_return(self, card, slot, root, rows, deps, info):
        """Convert complete MX blocks where the authoritative BF16 columns live."""
        s = self.s
        layout = self.return_sram_layout
        assert root in GROUPS[slot]
        if s.native is not None and not s.tracing_card(card):
            staged,nbytes = s.native.gather(self,card,root,rows,deps,GROUPS[slot],
                                            layout['row_bytes'],info['output_row_offset'])
        else:
            staged,nbytes = self._pack_return_shards(card,slot,root,rows,deps,info)
        previous = self.return_sram_read_release.get((card,slot))
        if previous is None or staged.end>previous.end:
            self.return_sram_read_release[card,slot] = staged
        stats = self.moe_peer_return_stats
        stats['sram_peer_rows'] += rows
        stats['mxfp8_shard_rows'] += rows
        stats['mxfp8_shard_gather_bytes'] += nbytes
        return staged

    def _pack_return_shards(self, card, slot, root, rows, deps, info):
        s = self.s
        layout = self.return_sram_layout
        packed_offset = rows*BF16_HIDDEN_ROW
        messages, reads = [], []
        remote_ranges = []
        root_ready = None
        for lane,(core,width) in enumerate(zip(GROUPS[slot],layout['row_bytes'],strict=True)):
            elements = width//2
            assert elements%32==0
            packed = rows*(elements+elements//32)
            key = card,core
            wait = deps if core==root else self._acquire(card,core,deps,packed)
            base = self._return_sram_base(core)
            source = base+info['output_row_offset']*width
            assert source+rows*width<=base+layout['rows']*width
            part = dict(info,return_source_slot=self.comm_release.selected[key],
                        return_core_columns=RETURN_COLUMN_RUNS[lane],
                        return_packed_offset_bytes=packed_offset)
            result = self.stage(card,'moe.return_mxfp8_pack',wait,rows*elements*6,rows*width,
                                cores=(core,),output_bytes=packed,staging_input_offset_bytes=source,
                                staging_output_offset_bytes=packed_offset if core==root else 0,
                                scale_block_elements=32,**part)
            if core!=root:
                result = s.memory(card,packed,[result],'moe.return_mxfp8_shard_read',
                                  hbm=False,core=core,staging_offset_bytes=0,**part)
            if core==root:
                root_ready = result
            else:
                reads.append((key,result))
                messages.append((router(card,core),router(card,root),packed))
                remote_ranges.append((packed_offset,packed))
            packed_offset += packed
        assert packed_offset==rows*(BF16_HIDDEN_ROW+MXFP8_HIDDEN_ROW)
        fn = 'moe.return_mxfp8_shard_gather'
        gathered = s.tree(messages,[read for _,read in reads],fn)
        for key,_ in reads:
            self.comm_release[key] = gathered
        nbytes = sum(size for _,_,size in messages)
        staged = s.memory(card,nbytes,[gathered,root_ready],fn+'.writeback',hbm=False,core=root,
                          return_slot=self.comm_release.selected[card,root],
                          return_packed_ranges=remote_ranges,**info)
        return staged,nbytes

    def return_stripe_receivers(self, dest, slot):
        first = self._moe_aux_endpoint(dest,slot)
        return first,AUX[(AUX.index(first)+2)%len(AUX)]

    def return_receiver_core(self, owner, dest, slot, ready):
        primary = self._moe_aux_endpoint(dest,slot)
        if not self.return_dual_aux:
            return primary
        alternate = primary+1  # Other reserved AUX core on this same Die.
        primary_ready = self.comm_release.next_release_tick((owner,primary))
        alternate_ready = self.comm_release.next_release_tick((owner,alternate))
        return alternate if primary_ready>max(ready,alternate_ready) else primary

    def returns_fit_sram(self, dest, slot, stop):
        return (self.return_two_sram_senders and (dest,slot) in self.return_sram_groups
                and stop<=self.return_sram_layout['rows'])

    def schedule_ready_returns(self, pending):
        # A new reservation can only postpone the earliest usable slot.
        # Refresh that bound before issue, with IDs breaking timestamp ties.
        def eligible(ready, owner, dest, slot, count=0, meta=None):
            if owner == dest:
                return ready
            if (meta is not None and 'source_row_ranges' not in meta
                    and self.returns_fit_sram(dest,slot,meta['output_row_offset']+count)):
                endpoints = [(dest,root) for root,_ in self.return_stripes[slot]]
                endpoints += [(owner,core) for core in self.return_stripe_receivers(dest,slot)]
                return max(ready,*(self.comm_release.next_release_tick(e) for e in endpoints))
            source = (dest,self.return_sender_core(owner,slot))
            if self.s.native is not None and not self.return_dual_aux and not self.return_head_gate:
                target = (owner,self.return_receiver_core(owner,dest,slot,ready))
                return self.s.native.eligible(self.comm_release,source,target,ready)
            available = max(ready,self.comm_release.next_release_tick(source))
            receiver = self.return_receiver_core(owner,dest,slot,available)
            rx_ready = self.comm_release.next_release_tick((owner,receiver))
            if self.return_head_gate and rx_ready>available and dest//CARDS_PER_SERVER!=owner//CARDS_PER_SERVER:
                endpoints = (router(*source),router(owner,receiver))
                ahead = self.return_route_flights.get(endpoints)
                if ahead is None:
                    hops = self.s.transfer_plan(*endpoints)[0]
                    ahead = self.return_route_flights[endpoints] = hops[-1][3]+hops[-1][4]
                rx_ready -= ahead
            return max(available,rx_ready)

        if self.h.get('moe_coalesce_ready_returns'):
            return self.schedule_coalesced_returns(pending, eligible)
        if self.h.get('moe_return_pair_hbm'):
            return self.schedule_paired_return_writes(pending,eligible)
        layer = self.s.context.get('layer_id',40)
        if (self.h.get('moe_return_early_wave_priority') and self.decode_wave_layout
                and 0<=layer<39 and layer+1 not in self.decode_wave_layout['whole_layer_attention']
                and layer+1 not in self.return_sram_index_aliases):
            return self.schedule_wave_priority_returns(pending,eligible)
        queue = [(eligible(ready, *key[:3],count,meta), ready, key, count, deps, meta)
                 for ready, key, count, deps, meta in pending]
        heapify(queue)
        issued = {}
        while queue:
            when, ready, key, count, deps, meta = heappop(queue)
            owner,dest,slot = key[:3]
            earliest = eligible(ready, owner, dest, slot,count,meta)
            if earliest > when:
                self.moe_peer_return_stats['credit_requeues'] += 1
                heappush(queue, (earliest, ready, key, count, deps, meta))
                continue
            issued[key] = self.moe_return(dest, slot, owner, count, deps, **meta)
        return issued

    def schedule_wave_priority_returns(self, pending, eligible):
        """Prefer two token groups inside one 4 µs endpoint-ready window."""
        window = 4*66_000
        queue = []
        waves = None
        focus = self.h.get('moe_return_focus_wave',False)
        first_waves = {}
        # Neither score construction nor tier assignment commits a lease.
        # Reuse this initial snapshot, then recheck on every queue pop.
        initial = [eligible(ready,*key[:3],count,meta) for ready,key,count,_,meta in pending]
        if self.h.get('moe_return_ready_wave_priority'):
            # With routes and producer completion estimates available, favor
            # the waves whose last packet can reach the send/receive queues first.
            # This predicts priority only; each packet still reserves its slots
            # and link path with their current availability.
            score = defaultdict(dict)
            for when,(ready,key,count,_,meta) in zip(initial,pending,strict=True):
                owner = key[0]
                if focus and owner!=key[1]:
                    _,dest,slot = key[:3]
                    source = router(dest,self.return_sender_core(owner,slot))
                    target = router(owner,self.return_receiver_core(owner,dest,slot,when))
                    hops,rate,_ = self.s.transfer_plan(source,target)
                    wire = self.return_estimated_wire_bytes(dest,owner,count)
                    when += ceil(wire*66e9/rate)+hops[-1][3]+hops[-1][4]
                mask = meta['token_group_mask']
                while mask:
                    bit = mask & -mask
                    last,rows = score[owner].get(bit,(0,0))
                    score[owner][bit] = (max(last,when),rows+count)
                    mask ^= bit
            ordered = {owner:sorted(groups,key=lambda bit:(groups[bit],bit))[:2]
                       for owner,groups in score.items()}
            waves = {owner:sum(bits) for owner,bits in ordered.items()}
            first_waves = {owner:bits[0] for owner,bits in ordered.items()}
            stats = self.moe_peer_return_stats
            stats['ready_wave_owner_layers'] = stats.get('ready_wave_owner_layers',0)+len(waves)
            stats['ready_wave_changed_owner_layers'] = stats.get('ready_wave_changed_owner_layers',0)+sum(
                mask!=0b11 for mask in waves.values())
        for when,(ready,key,count,deps,meta) in zip(initial,pending,strict=True):
            priority = 0b11 if waves is None else waves[key[0]]
            tier = int(not (meta['token_group_mask'] & priority))
            if focus:
                # Release one complete M32 residual before spreading service
                # across two groups. This affects priority, not eligibility.
                tier = 0 if meta['token_group_mask'] & first_waves[key[0]] else tier+1
            queue.append((when//window,tier,when,ready,key,count,deps,meta))
        if (self.s.native is not None and not self.return_dual_aux
                and not self.return_two_sram_senders and not self.return_head_gate):
            return self.s.native.issue_returns(self,queue,window)
        heapify(queue)
        issued = {}
        while queue:
            _,tier,when,ready,key,count,deps,meta = heappop(queue)
            earliest = eligible(ready,*key[:3],count,meta)
            if earliest > when:
                self.moe_peer_return_stats['credit_requeues'] += 1
                heappush(queue,(earliest//window,tier,earliest,ready,key,count,deps,meta))
                continue
            owner,dest,slot = key[:3]
            issued[key] = self.moe_return(dest,slot,owner,count,deps,**meta)
        return issued

    def return_wire_row_bytes(self, dest, owner):
        if self.return_mxfp8 and dest//CARDS_PER_SERVER!=owner//CARDS_PER_SERVER:
            return MXFP8_HIDDEN_ROW
        return BF16_HIDDEN_ROW

    def return_estimated_wire_bytes(self, dest, owner, count):
        """Apply the same slot and burst boundaries as the actual return path."""
        wire_row = self.return_wire_row_bytes(dest,owner)
        slot_row = BF16_HIDDEN_ROW+(wire_row if wire_row!=BF16_HIDDEN_ROW else 0)
        rows_per_slot = self.comm_release.stride//slot_row
        if not rows_per_slot:
            raise ValueError('MoE return buffer does not fit one BF16 hidden row')
        flit_payload = self.h['payload_flit_bytes']
        flits = 0
        for first in range(0,count,rows_per_slot):
            payload = min(rows_per_slot,count-first)*wire_row
            burst = self.return_burst_payload or payload
            whole,tail = divmod(payload,burst)
            flits += whole*((burst+flit_payload-1)//flit_payload)+(tail+flit_payload-1)//flit_payload
        return flits*self.h['wire_flit_bytes']

    def commit_striped_return(self, dest, slot, owner, rows, deps, info):
        """Stage disjoint N64 columns and publish the row after both stripes land."""
        receivers = self.return_stripe_receivers(dest,slot)
        pieces, arrivals = [],[]
        for stripe,((root,shards),receiver) in enumerate(zip(self.return_stripes[slot],receivers,strict=True)):
            width = sum(width for _,width in shards)
            nbytes = rows*width
            columns_by_lane = (stripe*8,8)
            meta = dict(info,return_column_lanes=columns_by_lane,return_row_stride_bytes=BF16_HIDDEN_ROW,
                        source_tensor='expert_output_sram_columns', destination_core=receiver)
            tx = self._acquire(dest,root,deps,nbytes)
            rx = self._acquire(owner,receiver,[],nbytes)
            staged = self.gather_return_source(dest,slot,root,rows,[*tx,*rx],meta,shards=shards)
            arrived = self._network(dest,root,owner,receiver,nbytes,[staged],'moe.peer_return_transfer',
                                    burst_payload_bytes=self.return_burst_payload,**meta)
            pieces.append((receiver,nbytes,columns_by_lane))
            arrivals.append(arrived)
        assert sum(nbytes for _,nbytes,_ in pieces)==rows*BF16_HIDDEN_ROW
        done = self.s.direct_write(owner,[(core,nbytes) for core,nbytes,_ in pieces],arrivals,
                                   'moe.peer_return_commit',return_column_stripes=pieces,**info)
        for receiver in receivers:
            self.comm_release[owner,receiver] = done
        self.moe_peer_return_stats['sram_peer_rows'] += rows
        self.moe_peer_return_stats['two_sender_rows'] += rows
        self.moe_peer_return_stats['two_sender_chunks'] += 1
        return done

    def schedule_paired_return_writes(self, pending, eligible):
        """Try a joint write for two received fragments on different local SRAM ports."""
        s,stats = self.s,self.moe_peer_return_stats
        guard = self.h['hbm_first_ticks']+self.h['sram_first_ticks']
        rows_per_slot = self.comm_release.stride//BF16_HIDDEN_ROW
        arrivals,expiry,issued = {},[],{}
        queue = [(eligible(ready,*key[:3]),ready,key,count,deps,meta)
                 for ready,key,count,deps,meta in pending]
        heapify(queue)

        def commit(owner,*fragments):
            sources = [(write.core,write.size) for _,write in fragments]
            if len(fragments)==1:
                metadata = fragments[0][1].info
            else:
                metadata = dict(owner_card=owner,destination_tensor='moe_peer_return_spool',
                    return_commit_ranges=tuple((write.core,write.info['source_card'],
                        write.info['physical_slot'],write.info['destination_offset_bytes'],write.size)
                        for _,write in fragments))
            done = s.direct_write(owner,sources,[write.received for _,write in fragments],
                                  'moe.peer_return_commit',**metadata)
            for key,write in fragments:
                self.comm_release[owner,write.core] = done
                issued[key] = s.join('moe.peer_return_visible',[done])

        def remember(owner,key,write):
            arrivals[owner] = key,write
            launch,_ = self.direct_hbm.service_window(owner,[(write.core,write.size)],write.received.end)
            heappush(expiry,(launch+guard,owner,key))

        while queue:
            when,ready,key,count,deps,meta = heappop(queue)
            while expiry and expiry[0][0] <= when:
                _,owner,old_key = heappop(expiry)
                if owner in arrivals and arrivals[owner][0]==old_key:
                    commit(owner,arrivals.pop(owner))
            owner,dest,slot = key[:3]
            receiver = self._moe_aux_endpoint(dest,slot)
            # CommSlots has one uncommitted acquisition per endpoint. Flush
            # before a same-endpoint transfer or an unbatched multi-slot write.
            if owner!=dest and owner in arrivals and (
                    arrivals[owner][1].core==receiver or count>rows_per_slot):
                commit(owner,arrivals.pop(owner))
            earliest = eligible(ready,owner,dest,slot)
            if earliest>when:
                stats['credit_requeues'] += 1
                heappush(queue,(earliest,ready,key,count,deps,meta))
                continue
            if owner==dest or count>rows_per_slot:
                issued[key] = self.moe_return(dest,slot,owner,count,deps,**meta)
                continue
            new = self.moe_return(dest,slot,owner,count,deps,defer_commit=True,**meta)
            if owner not in arrivals:
                remember(owner,key,new)
                continue
            first,second = sorted((arrivals.pop(owner),(key,new)),key=lambda x:(x[1].received.end,x[0]))
            a,b = first[1],second[1]
            _,single_end = self.direct_hbm.service_window(owner,[(a.core,a.size)],a.received.end)
            _,pair_end = self.direct_hbm.service_window(owner,[(a.core,a.size),(b.core,b.size)],b.received.end)
            if pair_end-single_end<=guard:
                commit(owner,first,second)
                stats['hbm_commit_pairs'] += 1
                stats['hbm_commit_paired_fragments'] += 2
                stats['hbm_commit_max_extra_ticks'] = max(stats['hbm_commit_max_extra_ticks'],pair_end-single_end)
            else:
                commit(owner,first)
                remember(owner,*second)
        for owner,item in sorted(arrivals.items(),key=lambda x:(x[1][1].received.end,x[0])):
            commit(owner,item)
        return issued

    def schedule_coalesced_returns(self, pending, eligible):
        """Pack ready fragments when both endpoint slots become available."""
        peers = defaultdict(deque)
        for entry in sorted(pending,key=lambda x:(x[0],x[1])):
            peers[entry[1][:3]].append(entry)
        queue = [(eligible(rows[0][0],*peer), rows[0][0], rows[0][1]) for peer,rows in peers.items()]
        heapify(queue)
        capacity = self.comm_release.stride
        if self.return_burst_payload:
            capacity = min(capacity,self.return_burst_payload)
        capacity //= BF16_HIDDEN_ROW
        stats = self.moe_peer_return_stats
        issued = {}
        while queue:
            when,ready,head = heappop(queue)
            owner,dest,slot = peer = head[:3]
            earliest = eligible(ready,*peer)
            if earliest > when:
                stats['credit_requeues'] += 1
                heappush(queue,(earliest,ready,head))
                continue

            rows = peers[peer]
            _,key,count,deps,meta = rows.popleft()
            if dest != owner and rows and rows[0][0] <= when and count+rows[0][2] <= capacity:
                fragments = [key]
                ranges = [(meta['output_row_offset'],count)]
                dependencies = dict.fromkeys(deps)
                while rows and rows[0][0] <= when and count+rows[0][2] <= capacity:
                    _,key,n,next_deps,info = rows.popleft()
                    fragments.append(key)
                    ranges.append((info['output_row_offset'],n))
                    dependencies.update(dict.fromkeys(next_deps))
                    count += n
                # Sorting by physical row joins adjacent ranges and keeps packet layout explicit.
                spans = []
                for offset,n in sorted(ranges):
                    if spans and sum(spans[-1]) == offset:
                        first,length = spans[-1]
                        spans[-1] = (first,length+n)
                    else:
                        assert not spans or sum(spans[-1]) < offset
                        spans.append((offset,n))
                done = self.moe_return(dest,slot,owner,count,list(dependencies),
                                       output_row_offset=spans[0][0],source_row_ranges=tuple(spans),
                                       coalesced_fragment_keys=tuple(fragments),packet_ready_tick=when)
                issued.update(dict.fromkeys(fragments,done))
                stats['coalesced_packets'] += 1
                stats['coalesced_fragments'] += len(fragments)
            else:
                issued[key] = self.moe_return(dest,slot,owner,count,deps,**meta)
            if rows:
                ready,key = rows[0][:2]
                heappush(queue,(eligible(ready,*peer),ready,key))
        return issued

    def gather_coalesced_return(self, dest, slot, root, wait, info):
        """Gather exact source ranges into one finite slot without reading holes."""
        s = self.s
        cached_limit = self.return_sram_layout['rows'] if (dest,slot) in self.return_sram_groups else 0
        sram, hbm = [], []
        index = 0
        for offset,rows in info['source_row_ranges']:
            cached = min(rows,max(0,cached_limit-offset))
            if cached:
                sram.append((offset,cached,index*BF16_HIDDEN_ROW))
            if cached < rows:
                hbm.append((offset+cached,rows-cached,(index+cached)*BF16_HIDDEN_ROW))
            index += rows
        assert index == info['output_rows']
        parts = []
        if sram:
            parts.append(self.gather_return_source(dest,slot,root,sum(rows for _,rows,_ in sram),wait,
                         dict(info,source_tensor='expert_output_sram_columns'),segments=sram))
        for offset,rows,byte_offset in hbm:
            parts.append(self._read_return_hbm(dest,slot,root,rows,wait,
                         dict(info,output_row_offset=offset,output_rows=rows,
                                slot_data_offset_bytes=byte_offset)))
        return s.join('moe.coalesced_return_staged',parts)

    def moe_return(self, dest, slot, owner, count, deps, *, defer_commit=False, **meta):
        s = self.s
        size = count * BF16_HIDDEN_ROW
        bucket_offset = self.owner_offsets[owner]
        self.owner_offsets[owner] += size
        if self.owner_offsets[owner] > self.memory['moe_peer_return_spool_bytes']:
            raise ValueError('MoE peer-return address exceeds the owner spool')

        if dest == owner:
            self.moe_peer_return_stats['local_rows'] += count
            return s.join('moe.local_expert_hbm_visible', deps)

        send_core = self.return_sender_core(owner,slot)
        compressed = self.return_wire_row_bytes(dest,owner)==MXFP8_HIDDEN_ROW
        # A leased slot holds disjoint BF16 and packed ranges on each end.
        row_bytes = BF16_HIDDEN_ROW + (MXFP8_HIDDEN_ROW if compressed else 0)
        rows_per_chunk = self.comm_release.stride // row_bytes
        if not rows_per_chunk:
            raise ValueError('MoE return buffer does not fit one BF16 hidden row')
        if defer_commit:
            assert 0<count<=rows_per_chunk
        arrivals = []
        for first in range(0, count, rows_per_chunk):
            rows = min(count - first, rows_per_chunk)
            chunk_bytes = rows * BF16_HIDDEN_ROW
            info = dict(meta, physical_slot=slot, output_rows=rows,
                        output_row_offset=meta['output_row_offset'] + first,
                        owner_card=owner, source_card=dest, source_tensor='expert_output_spool',
                        destination_tensor='moe_peer_return_spool',
                        destination_offset_bytes=bucket_offset + first * BF16_HIDDEN_ROW)
            if 'return_row_ids' in meta:
                info['return_row_ids'] = meta['return_row_ids'][first:first+rows]
                info['return_map_first'] = meta['return_map_first']+first
            if ('source_row_ranges' not in info and not defer_commit
                    and self.returns_fit_sram(dest,slot,info['output_row_offset']+rows)):
                arrivals.append(self.commit_striped_return(dest,slot,owner,rows,deps,info))
                continue
            receive_core = self.return_receiver_core(owner,dest,slot,0)
            if self.return_dual_aux:
                available = max(self.comm_release.next_release_tick((dest,send_core)),
                                max((d.end for d in deps),default=0))
                selected = self.return_receiver_core(owner,dest,slot,available)
                if selected != self._moe_aux_endpoint(dest,slot):
                    self.moe_peer_return_stats['alternate_receiver_chunks'] += 1
                    self.moe_peer_return_stats['alternate_receiver_rows'] += rows
                receive_core = selected
            source_wait = self._acquire(dest,send_core,deps,rows*row_bytes)
            receiver_wait = self._acquire(owner,receive_core,[],rows*row_bytes)
            prefetch = (self.h.get('moe_return_prefetch_before_rx')
                        or (self.h.get('moe_buffered_return_switch') or self.return_head_gate) and
                        dest//CARDS_PER_SERVER!=owner//CARDS_PER_SERVER)
            wait = source_wait if prefetch else [*source_wait,*receiver_wait]
            shard_pack = (compressed and self.return_mxfp8_shards
                          and (dest,slot) in self.return_sram_groups
                          and info['output_row_offset']+rows <= self.return_sram_layout['rows'])
            if shard_pack:
                staged = self.gather_mxfp8_return(dest,slot,send_core,rows,wait,info)
                info['return_wire_layout'] = 'expert-column-shard-major'
                info['return_column_runs_by_shard'] = RETURN_COLUMN_RUNS
            elif 'source_row_ranges' in info:
                assert not first and rows == count
                staged = self.gather_coalesced_return(dest,slot,send_core,wait,info)
                info['source_tensor'] = 'expert_output_segmented'
            else:
                staged = self.gather_contiguous_return(dest,slot,send_core,rows,wait,info)
            payload = chunk_bytes
            if compressed:
                payload = rows*MXFP8_HIDDEN_ROW
                if not shard_pack:
                    staged = self.return_cast(dest,send_core,rows,staged,True,info)
                info.update(return_wire_dtype='mxfp8', return_packed_offset_bytes=chunk_bytes)
                self.moe_peer_return_stats['mxfp8_rows'] += rows
                self.moe_peer_return_stats['mxfp8_payload_bytes'] += payload
            received = self._network(dest, send_core, owner, receive_core, payload, [staged],
                                     'moe.peer_return_transfer', burst_payload_bytes=self.return_burst_payload,
                                     launch_deps=receiver_wait if prefetch else (),**info)
            if prefetch and receiver_wait and staged.end < receiver_wait[0].end:
                self.moe_peer_return_stats['source_staged_before_receiver'] += 1
                self.moe_peer_return_stats['prefetch_lead_ticks'] += receiver_wait[0].end-staged.end
            if defer_commit:
                if compressed:
                    received = self.return_cast(owner,receive_core,rows,received,False,info)
                arrivals.append(ReturnWrite(receive_core,chunk_bytes,received,info))
            else:
                arrivals.append(self.commit_received_return(owner,receive_core,rows,received,info))
        stats = self.moe_peer_return_stats
        stats['peer_rows'] += count
        stats['peer_chunks'] += len(arrivals)
        stats['peer_payload_bytes'] += size
        if send_core != self.return_sender_cores[slot]:
            stats['alternate_sender_rows'] += count
        if defer_commit:
            return arrivals[0]
        return s.join('moe.peer_return_visible', arrivals)

    def commit_received_return(self, owner, core, rows, received, info):
        if info.get('return_wire_dtype')=='mxfp8':
            received = self.return_cast(owner,core,rows,received,False,info)
        committed = self.s.direct_write(owner,[(core,rows*BF16_HIDDEN_ROW)],[received],
                                        'moe.peer_return_commit',**info)
        self.comm_release[owner,core] = committed
        return committed

    def return_cast(self, card, core, rows, ready, packing, meta, *, input_offset=None, output_spans=None):
        elements = rows*5120
        raw, packed = rows*BF16_HIDDEN_ROW, rows*MXFP8_HIDDEN_ROW
        if packing:
            # Share the dispatch cast cost estimate and its E4M3/E8M0 format.
            return self.stage(card,'moe.return_mxfp8_pack',[ready],elements*6,raw,
                              cores=(core,),output_bytes=packed,staging_input_offset_bytes=0,
                              staging_output_offset_bytes=raw,scale_block_elements=32,**meta)
        target = (dict(staging_output_spans=output_spans) if output_spans else dict(staging_output_offset_bytes=0))
        return self.stage(card,'moe.return_mxfp8_unpack',[ready],3*elements,packed,
                          cores=(core,),output_bytes=raw,kv_formats=[(0,elements)],
                          staging_input_offset_bytes=raw if input_offset is None else input_offset,
                          **target,**meta)

    def gather_contiguous_return(self, dest, slot, send_core, rows, wait, info):
        s = self.s
        cached = (min(rows,max(0,self.return_sram_layout['rows']-info['output_row_offset']))
                  if (dest,slot) in self.return_sram_groups else 0)
        if not cached:
            return self._read_return_hbm(dest,slot,send_core,rows,wait,info)
        info['source_tensor'] = 'expert_output_sram_columns'
        staged = self.gather_return_source(dest,slot,send_core,cached,wait,
                                           dict(info,output_rows=cached,slot_data_offset_bytes=0))
        if cached < rows:
            info['source_tensor'] = 'expert_output_sram_and_hbm'
            spill = self._read_return_hbm(dest,slot,send_core,rows-cached,wait,
                                  dict(info,source_tensor='expert_output_spool',
                                         output_row_offset=info['output_row_offset']+cached,
                                         output_rows=rows-cached,slot_data_offset_bytes=cached*BF16_HIDDEN_ROW))
            staged = s.join('moe.peer_return_sram_hbm_ready',[staged,spill])
        return staged

    def shared_return(self, card, q, dep):
        if self.decode_wave_layout is not None and self.s.context['layer_id']<40:
            return self.fetch_to(card,q*BF16_HIDDEN_ROW,[dep],'shared.combine_input_read',MAIN,
                                 workspace_offset_bytes=self.decode_wave_layout['shared_offset'])
        return super().shared_return(card,q,dep)

    def stage(self, card, name, deps, flops, traffic, **meta):
        if name == 'moe.weighted_combine':
            # The parent sets dependencies from the token-group route masks.
            # Model the gather at the shared HBM port with one SRAM write per
            # output-column owner. Local rows are read from the expert spool.
            payload = meta['token_rows'] * self.return_top * BF16_HIDDEN_ROW
            per_core, tail = divmod(payload, len(MAIN))
            assert not tail
            if self.decode_wave_layout is not None and self.s.context['layer_id']<40:
                layout = self.decode_wave_layout
                meta['workspace_offset_bytes'] = (layout['combine_offset']
                    + meta['token_offset']*self.return_top*layout['combine_row_bytes'])
                meta['shared_workspace_offset_bytes'] = (layout['shared_offset']
                    + meta['token_offset']*layout['combine_row_bytes'])
            elif self.h.get('moe_shared_ready_combine') and self.s.context['layer_id']<40:
                meta['workspace_offset_bytes'] = (1024+meta['token_offset']*self.return_top)*(
                    BF16_HIDDEN_ROW//len(MAIN))
            fetched = self.s.direct_read(card, [(core, per_core) for core in MAIN], deps,
                                         'moe.peer_return_gather', **meta)
            if self.routed_expert_region is not None or self.decode_wave_layout is not None:
                previous = self.return_local_read_release.get(card)
                if previous is None or fetched.end>previous.end:
                    self.return_local_read_release[card] = fetched
            deps = [fetched]
            self.moe_peer_return_stats['gather_bytes'] += payload
        return super().stage(card, name, deps, flops, traffic, **meta)

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['moe_peer_return'] = dict(self.moe_peer_return_stats)
        return result
