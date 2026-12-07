"""Commit peer expert returns to owner HBM, then gather ready token groups."""

from heapq import heapify, heappop, heappush

from comparison.topology import router
from .attention_dataflow import full_scan_index_layout
from .hbm_workload import BF16_HIDDEN_ROW, DirectHBMWorkload
from .mapping import GROUPS, MAIN, align, columns


class PeerReturnWorkload(DirectHBMWorkload):
    """Use the same endpoint slots, network and card-wide HBM arbitration."""

    def __init__(self, h, m, batch, capture=False, scheduling_policy='gap_backfill',
                 pipeline_policy='expert_streaming'):
        combine_rows = h.get('combine_tile_rows', 0)
        if pipeline_policy != 'expert_streaming' or not combine_rows:
            raise ValueError('HBM-backed peer returns require streaming and token-group combine')
        if h.get('direct_combine_receive'):
            raise ValueError('select a single MoE return destination layout')
        self.return_burst_payload = h.get('moe_return_burst_payload_bytes',0)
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
        rows_max, routed_top = 256 * 4, 6
        size = align(rows_max * routed_top * BF16_HIDDEN_ROW)
        self.memory['moe_peer_return_spool_bytes'] = size
        self.memory['hb_workspace_spool'] += size
        self.memory['per_card_hbm_bytes'] += size
        per_core = align(rows_max * (routed_top + 1) * BF16_HIDDEN_ROW // len(MAIN))
        if self.memory['per_card_hbm_bytes'] > h['hbm_bytes_per_card']:
            raise ValueError('MoE peer-return spool exceeds card HBM capacity')
        if per_core > h['core_workspace_bytes']:
            raise ValueError('MoE combine inputs exceed reserved core workspace')
        self.moe_peer_return_stats = dict(peer_rows=0, local_rows=0, peer_chunks=0,
                                         peer_payload_bytes=0, gather_bytes=0, credit_requeues=0)
        self.owner_offsets = [0] * h['cards']
        self.return_top = 0
        self.return_sram_groups = {}
        self.return_sram_read_release = {}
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
                bank_end += max(shard['bytes']//2 for name, weight in self.weights.items()
                                if name.endswith('.router') for shard in weight['shards'])
            if h.get('index_full_scan_two_banks'):
                index = full_scan_index_layout(attention, h['core_workspace_bytes'], 65536, 63488)
                bank_end = max(bank_end, index['bank_need'])
            base = align(max(self.panel_cache_layout['peak_bytes'],
                             self.pipeline_layout['bank_stride_bytes'] + self.pipeline_layout['bank_required_bytes'],
                             attention['bank_stride_bytes'] + bank_end))
            rows = (self.pipeline_layout['reserved_bytes'] - base) // max(row_bytes)
            if rows < 32:
                raise ValueError('expert staging has no SRAM tail for one output tile')
            self.return_sram_layout = dict(base=base, rows=rows, row_bytes=row_bytes,
                                           end=base+rows*max(row_bytes))
            self.memory['moe_return_source_sram'] = dict(self.return_sram_layout)
            if h.get('index_full_scan_two_banks'):
                for layer in (2,8,14,20):
                    ratio = self.m['compress_ratios'][layer]
                    index = full_scan_index_layout(attention,h['core_workspace_bytes'],131072//ratio,126976//ratio,
                                                   tiled_score=bool(h.get('index_score_keys')) and ratio==2)
                    if attention['bank_stride_bytes'] + index['bank_need'] > base:
                        self.return_sram_index_aliases.add(layer)
            self.moe_peer_return_stats.update(sram_output_rows=0, sram_peer_rows=0,
                                              sram_gather_local_bytes=0, sram_gather_noc_bytes=0)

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
        group = self.return_sram_groups.get((card, slot))
        if group is None:
            return super().expert_output(card, slot, rows, dep, **meta)
        s = self.s
        layout = self.return_sram_layout
        prior = self.return_sram_read_release.get((card, slot))
        overwrite_deps = [prior] if prior is not None else []
        offset = meta['output_row_offset']
        if offset >= layout['rows']:
            return super().expert_output(card, slot, rows, dep, **meta)
        cached = min(rows, layout['rows']-offset)
        shards = tuple(zip(GROUPS[slot], layout['row_bytes']))
        output = []
        for core, width in shards:
            address = layout['base'] + offset*width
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
            output.append(s.direct_write(card, [(core,n*width) for core,width in shards], [dep],
                          'expert.output_spool_write', physical_slot=slot,
                          output_row_offset=offset+start, output_rows=n, placement='N64_column_shards'))
        self.moe_peer_return_stats['sram_output_rows'] += cached
        return s.join('expert.return_sram_visible', output)

    def gather_return_source(self, card, slot, root, rows, deps, info):
        s = self.s
        layout = self.return_sram_layout
        reads, messages = [], []
        for core, width in zip(GROUPS[slot], layout['row_bytes']):
            address = layout['base'] + info['output_row_offset']*width
            assert address+rows*width <= layout['end']
            reads.append(s.memory(card, rows*width, deps, 'moe.peer_return_sram_shard_read',
                                  hbm=False, core=core, staging_offset_bytes=address, **info))
            if core != root:
                messages.append((router(card,core),router(card,root),rows*width))
        delivered = s.tree(messages, reads, 'moe.peer_return_sram_gather')
        staged = s.memory(card, rows*BF16_HIDDEN_ROW, [delivered],
                          'moe.peer_return_sram_pack', hbm=False, core=root, **info)
        previous = self.return_sram_read_release.get((card, slot))
        if previous is None or staged.end > previous.end:
            self.return_sram_read_release[card, slot] = staged
        gathered = sum(size for _, _, size in messages)
        stats = self.moe_peer_return_stats
        stats['sram_peer_rows'] += rows
        stats['sram_gather_local_bytes'] += rows*BF16_HIDDEN_ROW
        stats['sram_gather_noc_bytes'] += gathered
        return staged

    def schedule_ready_returns(self, pending):
        # A new reservation can only postpone the earliest usable slot.
        # Refresh that bound before issue, with IDs breaking timestamp ties.
        def eligible(ready, owner, dest, slot):
            if owner == dest:
                return ready
            source = (dest, self.return_sender_cores[slot])
            receiver = (owner, self._moe_aux_endpoint(dest, slot))
            return max(ready, self.comm_release.next_release_tick(source),
                       self.comm_release.next_release_tick(receiver))

        queue = [(eligible(ready, *key[:3]), ready, key, count, deps, meta)
                 for ready, key, count, deps, meta in pending]
        heapify(queue)
        issued = {}
        while queue:
            when, ready, key, count, deps, meta = heappop(queue)
            owner,dest,slot = key[:3]
            earliest = eligible(ready, owner, dest, slot)
            if earliest > when:
                self.moe_peer_return_stats['credit_requeues'] += 1
                heappush(queue, (earliest, ready, key, count, deps, meta))
                continue
            issued[key] = self.moe_return(dest, slot, owner, count, deps, **meta)
        return issued

    def moe_return(self, dest, slot, owner, count, deps, **meta):
        s = self.s
        size = count * BF16_HIDDEN_ROW
        bucket_offset = self.owner_offsets[owner]
        self.owner_offsets[owner] += size
        if self.owner_offsets[owner] > self.memory['moe_peer_return_spool_bytes']:
            raise ValueError('MoE peer-return address exceeds the owner spool')

        if dest == owner:
            self.moe_peer_return_stats['local_rows'] += count
            return s.join('moe.local_expert_hbm_visible', deps)

        send_core = self.return_sender_cores[slot]
        receive_core = self._moe_aux_endpoint(dest, slot)
        rows_per_chunk = self.comm_release.stride // BF16_HIDDEN_ROW
        if not rows_per_chunk:
            raise ValueError('MoE return buffer does not fit one BF16 hidden row')
        arrivals = []
        for first in range(0, count, rows_per_chunk):
            rows = min(count - first, rows_per_chunk)
            chunk_bytes = rows * BF16_HIDDEN_ROW
            info = dict(meta, physical_slot=slot, output_rows=rows,
                        output_row_offset=meta['output_row_offset'] + first,
                        owner_card=owner, source_card=dest, source_tensor='expert_output_spool',
                        destination_tensor='moe_peer_return_spool',
                        destination_offset_bytes=bucket_offset + first * BF16_HIDDEN_ROW)
            wait = self._acquire(dest, send_core, deps, chunk_bytes)
            wait = self._acquire(owner, receive_core, wait, chunk_bytes)
            cached = (min(rows,max(0,self.return_sram_layout['rows']-info['output_row_offset']))
                      if (dest, slot) in self.return_sram_groups else 0)
            if cached:
                info['source_tensor'] = 'expert_output_sram_columns'
                staged = self.gather_return_source(dest, slot, send_core, cached, wait,
                                                   dict(info,output_rows=cached,slot_data_offset_bytes=0))
            if not cached:
                staged = s.direct_read(dest, [(send_core, chunk_bytes)], wait, 'moe.peer_return_read', **info)
            elif cached < rows:
                info['source_tensor'] = 'expert_output_sram_and_hbm'
                spill = s.direct_read(dest, [(send_core,(rows-cached)*BF16_HIDDEN_ROW)], wait,
                                      'moe.peer_return_read', **dict(info,source_tensor='expert_output_spool',
                                      output_row_offset=info['output_row_offset']+cached,output_rows=rows-cached,
                                      slot_data_offset_bytes=cached*BF16_HIDDEN_ROW))
                staged = s.join('moe.peer_return_sram_hbm_ready',[staged,spill])
            received = self._network(dest, send_core, owner, receive_core, chunk_bytes, [staged],
                                     'moe.peer_return_transfer', burst_payload_bytes=self.return_burst_payload, **info)
            committed = s.direct_write(owner, [(receive_core, chunk_bytes)], [received],
                                       'moe.peer_return_commit', **info)
            self.comm_release[owner, receive_core] = committed
            arrivals.append(committed)
        stats = self.moe_peer_return_stats
        stats['peer_rows'] += count
        stats['peer_chunks'] += len(arrivals)
        stats['peer_payload_bytes'] += size
        return s.join('moe.peer_return_visible', arrivals)

    def stage(self, card, name, deps, flops, traffic, **meta):
        if name == 'moe.weighted_combine':
            # The parent sets dependencies from the token-group route masks.
            # Model the gather at the shared HBM port with one SRAM write per
            # output-column owner. Local rows are read from the expert spool.
            payload = meta['token_rows'] * self.return_top * BF16_HIDDEN_ROW
            per_core, tail = divmod(payload, len(MAIN))
            assert not tail
            fetched = self.s.direct_read(card, [(core, per_core) for core in MAIN], deps,
                                         'moe.peer_return_gather', **meta)
            deps = [fetched]
            self.moe_peer_return_stats['gather_bytes'] += payload
        return super().stage(card, name, deps, flops, traffic, **meta)

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['moe_peer_return'] = dict(self.moe_peer_return_stats)
        return result
