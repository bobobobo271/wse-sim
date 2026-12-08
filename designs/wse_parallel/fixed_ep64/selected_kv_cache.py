"""Keep widened selected KV in the same query lanes across index consumers."""
from dataclasses import dataclass

from comparison.topology import router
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
    def __init__(self, workload):
        w = workload
        per_core = w.memory['per_core']
        self.groups = tuple(range(7))
        self.bytes_per_wave = w.attention_layout['max_queries_per_lane']*QUERY_STRIDE
        cores = [core for group in self.groups for core in GROUPS[group]]
        waves_needed = (w.b*4+31)//32
        remaining = min(w.h['sram_bytes_per_core']-align(per_core[core]['total']) for core in cores)
        self.waves = min(waves_needed,remaining//self.bytes_per_wave)
        if not self.waves:
            raise ValueError('selected KV cache needs one complete wave on each selected core')
        self.bases = {}
        self.entries = {}
        self.stats = dict(fill_kv_rows=0,hit_kv_rows=0,prefix_copy_bytes=0)
        if w.h.get('attention_share_selected_kv_on_die'):
            self.stats.update(die_shared_converted_rows=0,die_shared_payload_bytes=0)
        self.index_sources = tuple(w.m['index_source_layers'])
        self.kv_sources = tuple(w.m['kv_source_layers'])
        size = self.waves*self.bytes_per_wave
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
        w.memory['init_minimum_seconds'] = w.memory['per_card_sram_bytes']/w.h['hbm_Bps_per_card']

    def version(self, iteration, layer, first):
        if first//32>=self.waves or not self.kv_sources or layer<self.kv_sources[0] or layer>=40:
            return None
        index = max(source for source in self.index_sources if source<=layer)
        kv = max(source for source in self.kv_sources if source<=layer)
        # Later reindex-only layers choose a new selection over the same KV.
        # Keep this path on a pair published together by a full-scan source.
        return (iteration,kv,index) if kv==index else None

    def offsets(self, cores, first, query):
        offset = first//32*self.bytes_per_wave+query*QUERY_STRIDE+PREFIX_BYTES
        assert offset+QUERY_BYTES<=(first//32+1)*self.bytes_per_wave
        return {core:self.bases[core]+offset for core in cores}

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
