"""Keep widened selected KV in the same query lanes across index consumers."""
from dataclasses import dataclass

from wse_sim.engine.topology import router
from .mapping import GROUPS, align


SELECTED_ROWS = 512
WIDENED_ROW_BYTES = 512*2
QUERY_BYTES = SELECTED_ROWS*WIDENED_ROW_BYTES
PREFIX_BYTES = 4*WIDENED_ROW_BYTES
QUERY_STRIDE = PREFIX_BYTES+QUERY_BYTES


@dataclass(slots=True)
class CachedSelection:
    version: tuple
    visible: tuple
    final_reader: object = None


class SelectedKVCache:
    def __init__(self, workload, *, groups=tuple(range(7)), max_waves=None, wave_ids=None):
        w = workload
        per_core = w.memory['per_core']
        self.groups = groups
        self.bytes_per_wave = w.attention_layout['max_queries_per_lane']*QUERY_STRIDE
        cores = [core for group in self.groups for core in GROUPS[group]]
        self.engram_wave = 0 if w.h.get('nohbm_kv_reuse_engram_sram') else None
        self.engram_release = {}
        if self.engram_wave is not None:
            projection = w.memory['engram_projection_sram']
            if self.bytes_per_wave > projection['bytes_per_core']:
                raise ValueError('Engram SRAM cannot hold one expanded KV wave')
            self.engram_bases = projection['offsets']
        total_waves = (w.b*4+31)//32
        waves_needed = total_waves
        if max_waves is not None:
            waves_needed = min(waves_needed,max_waves)
        remaining = min(w.h['sram_bytes_per_core']-align(per_core[core]['total']) for core in cores)
        self.waves = min(waves_needed,remaining//self.bytes_per_wave+int(self.engram_wave is not None))
        if not self.waves:
            raise ValueError('selected KV cache needs one complete wave on each selected core')
        retained = range(self.waves) if wave_ids is None else tuple(wave_ids)
        if (len(retained) != self.waves or len(set(retained)) != self.waves
                or not set(retained) <= set(range(total_waves))):
            raise ValueError('selected KV waves must have distinct valid query offsets')
        dedicated = [wave for wave in retained if wave!=self.engram_wave]
        self.wave_slots = {wave:slot for slot,wave in enumerate(dedicated)}
        if self.engram_wave is not None:
            assert self.engram_wave in retained
            self.wave_slots[self.engram_wave] = None
        self.bases = {}
        self.entries = {}
        self.stats = dict(fill_kv_rows=0,hit_kv_rows=0,prefix_copy_bytes=0)
        if w.h.get('attention_share_selected_kv_on_die'):
            self.stats.update(die_shared_converted_rows=0,die_shared_payload_bytes=0)
        self.reindex = w.h.get("reuse_index_groups", False)
        self.index_sources = tuple(w.m['index_source_layers'])
        self.kv_sources = tuple(w.m['kv_source_layers'])
        size = len(dedicated)*self.bytes_per_wave
        for core in cores:
            row = per_core[core]
            base = align(row['total'])
            self.bases[core] = base
            w.allocations.append(dict(core=core,tensor='selected_kv_bf16_cache',category='cache',
                                      offset=base,valid_bytes=size,allocated_bytes=size))
            w.memory['per_card_sram_bytes'] += base+size-row['total']
            row['total'] = base+size
        w.memory['selected_kv_cache'] = dict(waves=self.waves, bytes_per_core=size,
                                            groups=self.groups, base_by_core=self.bases,
                                            query_stride_bytes=QUERY_STRIDE,prefix_bytes=PREFIX_BYTES)
        if wave_ids is not None:
            w.memory['selected_kv_cache']['wave_ids'] = retained
        if self.engram_wave is not None:
            w.memory['selected_kv_cache']['engram_wave'] = self.engram_wave
            w.memory['selected_kv_cache']['engram_bytes_per_core'] = self.bytes_per_wave
        if not w.h.get('no_hbm'):
            w.memory['init_minimum_seconds'] = w.memory['per_card_sram_bytes']/w.h['hbm_Bps_per_card']

    def version(self, iteration, layer, first):
        if first//32 not in self.wave_slots or not self.kv_sources or layer<self.kv_sources[0] or layer>=40:
            return None
        index = max(source for source in self.index_sources if source<=layer)
        kv = max(source for source in self.kv_sources if source<=layer)
        # A new index over the same KV requires a fresh fill and a new tag.
        return (iteration,kv,index) if self.reindex or kv==index else None

    def offsets(self, cores, first, query):
        slot = self.wave_slots[first//32]
        offset = query*QUERY_STRIDE+PREFIX_BYTES
        assert offset+QUERY_BYTES<=self.bytes_per_wave
        if slot is None:
            return {core:self.engram_bases[core]+offset for core in cores}
        return {core:self.bases[core]+slot*self.bytes_per_wave+offset for core in cores}

    def release_to_engram(self, card, iteration, layer):
        """Wait for every head group that read the aliased wave before projection."""
        if self.engram_wave is None or (layer==1 and iteration==0):
            return ()
        if layer not in (1,14):
            raise ValueError('unexpected Engram consumer')
        previous = (iteration,13) if layer==14 else (iteration-1,39)
        first = self.engram_wave*32
        expected = self.version(*previous,first)
        readers = []
        for g in self.groups:
            entry = self.entries.get((card,first,g))
            if entry is None or entry.version!=expected or entry.final_reader is None:
                raise ValueError('missing last reader of the KV wave shared with Engram')
            readers.append(entry.final_reader)
        self.stats['engram_alias_readers'] = self.stats.get('engram_alias_readers',0)+len(readers)
        return tuple(readers)

    def wait_for_engram(self, card, layer, first):
        if layer in (2,14) and first//32==self.engram_wave:
            return [self.engram_release[card]]
        return []

    def fill_die_pair(self, w, card, group, first, parts, version, slots, deps, packed_start):
        """Materialize the same selected rows for two head groups on one Die."""
        assert group%2==0 and group in self.groups and group+1 in self.groups
        s = w.s
        cores = GROUPS[group:group+2]
        waits = [([old.final_reader] if old is not None and old.final_reader is not None else [])
                 for _,old,_ in (slots[g] for g in (group,group+1))]
        first_in_lane = {part['lane']:part['first'] for part in parts}
        selected = [[],[]]
        for query in range(max(part['rows'] for part in parts)):
            lanegroups = [[],[]]
            for part in parts:
                lane = part['lane']
                if query<part['rows']:
                    lanegroups[(lane+query)%2].append(lane)
            offsets = [self.offsets(group_cores,first,query) for group_cores in cores]
            packed = packed_start+query*SELECTED_ROWS*288
            local = [None,None]
            for side,lanes in enumerate(lanegroups):
                if not lanes:
                    continue
                subset = tuple(cores[side][i] for i in lanes)
                fetched = s.direct_read(card,[(core,SELECTED_ROWS*288) for core in subset],deps,
                                        'attention.selected_kv_die_pair_read',
                                        group_id=group+side,staging_offset_bytes=packed)
                local[side] = w.unpack_attention_kv(
                    card,subset,[SELECTED_ROWS]*len(subset),[0]*len(subset),[fetched,*waits[side]],
                    kv_scope='selected_kv_die_pair_fill',selected_kv_version=version,
                    staging_selected_offset_bytes=packed,staging_output_offsets=offsets[side])
                self.stats['die_shared_converted_rows'] += len(lanes)*SELECTED_ROWS
            for side,lanes in enumerate(lanegroups):
                peer = 1-side
                incoming = []
                for lane in lanes:
                    source, target = cores[side][lane], cores[peer][lane]
                    meta = dict(selected_kv_version=version,selected_query=first+first_in_lane[lane]+query,
                                selected_lane=lane,source_core=source,destination_core=target,
                                source_offset_bytes=offsets[side][source],
                                destination_offset_bytes=offsets[peer][target])
                    read = s.memory(card,QUERY_BYTES,[local[side]],'attention.selected_kv_die_pair_source',
                                    hbm=False,core=source,**meta)
                    routed = s.transfer(router(card,source),router(card,target),QUERY_BYTES,[read],
                                        'attention.selected_kv_die_pair_copy',**meta)
                    incoming.append(s.memory(card,QUERY_BYTES,[routed,*waits[peer]],'attention.selected_kv_die_pair_destination',
                                             hbm=False,core=target,**meta))
                    self.stats['die_shared_payload_bytes'] += QUERY_BYTES
                selected[peer].append(s.join('attention.selected_kv_die_pair_visible',
                                             [*incoming,*([local[peer]] if local[peer] else [])]))
        result = {}
        for side, g in enumerate((group,group+1)):
            entry = CachedSelection(version,tuple(selected[side]))
            self.entries[slots[g][0]] = entry
            result[g] = entry
        self.stats['fill_kv_rows'] += 2*sum(p['rows'] for p in parts)*SELECTED_ROWS
        return result

    def expand_l2_die_pair(self, w, card, group, first, parts, version, slots, packed_ready, packed_start):
        """Convert each query on its packed owner and copy its BF16 rows to the peer."""
        cores = GROUPS[group:group+2]
        s = w.s
        readers = [([old.final_reader] if old is not None and old.final_reader is not None else [])
                   for _,old,_ in (slots[group],slots[group+1])]
        engram = self.wait_for_engram(card,2,first)
        visible = [[],[]]
        for query in range(max(part['rows'] for part in parts)):
            source = query%2
            peer = 1-source
            assert packed_ready[group+source][query] is not None and packed_ready[group+peer][query] is None
            lanes = [part['lane'] for part in parts if query<part['rows']]
            senders = tuple(cores[source][lane] for lane in lanes)
            offsets = self.offsets(cores[source],first,query)
            destinations = self.offsets(cores[peer],first,query)
            meta = dict(attention_local_query=query,selected_kv_version=version,
                        group_id=group+source,query_first=first)
            if engram:
                meta['selected_kv_engram_alias'] = True
            chunk_rows = w.h.get('nohbm_l2_share_expansion_rows',SELECTED_ROWS)
            assert SELECTED_ROWS % chunk_rows == 0
            gathered = packed_ready[group+source][query]
            gather_rows = w.h.get('nohbm_l2_gather_rows',SELECTED_ROWS)
            if gather_rows!=SELECTED_ROWS:
                assert len(gathered)*gather_rows == SELECTED_ROWS and gather_rows%chunk_rows==0
            sends, receives = [], []
            for start in range(0,SELECTED_ROWS,chunk_rows):
                shift = start*WIDENED_ROW_BYTES
                source_offsets = {core:offsets[core]+shift for core in senders}
                target_offsets = {cores[peer][lane]:destinations[cores[peer][lane]]+shift for lane in lanes}
                ready = gathered if gather_rows==SELECTED_ROWS else gathered[start//gather_rows]
                expanded = w.unpack_attention_kv(
                    card,senders,[chunk_rows]*len(lanes),[0]*len(lanes),
                    [ready,*readers[source],*engram],
                    kv_scope='selected_kv_die_shared_expansion',
                    staging_selected_offset_bytes=packed_start+(query*SELECTED_ROWS+start)*288,
                    staging_output_offsets=source_offsets,**meta)
                copied = w.backing.copy(
                    card,[(cores[source][lane],cores[peer][lane],chunk_rows*WIDENED_ROW_BYTES)
                          for lane in lanes],
                    [expanded,*readers[peer],*engram],'attention.l2_shared_expansion','l2_shared_expansion',
                    source_offsets=source_offsets,destination_offsets=target_offsets,**meta)
                sends.append(expanded)
                receives.append(copied)
            visible[source].append(s.join('attention.l2_shared_expansion_local_ready',sends)
                                   if len(sends)>1 else sends[0])
            visible[peer].append(s.join('attention.l2_shared_expansion_peer_ready',receives)
                                 if len(receives)>1 else receives[0])
        self.stats['fill_kv_rows'] += 2*sum(part['rows'] for part in parts)*SELECTED_ROWS
        entries = {}
        for side, completions in enumerate(visible):
            owner = group+side
            entry = CachedSelection(version,tuple(completions))
            self.entries[slots[owner][0]] = entries[owner] = entry
        return entries
