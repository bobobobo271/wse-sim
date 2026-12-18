"""Finite immutable-weight cache in previously unallocated per-core SRAM.

256KiB allocation blocks retain last-reader dependencies across eviction. No
hardware capacity or permanent tensor allocation is enlarged.
"""
import math
from collections import OrderedDict
from wse_sim.engine.scheduler import Done
from wse_sim.engine.topology import router
from .network import hbm_router

BLOCK = 256 * 1024


class WeightCacheMixin:
    def init_weight_cache(self):
        self.weight_caches = {}
        self.weight_cache_caps = {}
        self.weight_cache_stats = dict(hits=0, misses=0, evictions=0, refill_bytes=0, avoided_hbm_bytes=0)
        for row in self.memory['per_core']:
            core = row['core']
            start = (row['total'] + 4095) // 4096 * 4096
            cap = 0 if self.h.get('no_hbm') else max(
                0, min(4 * 1024**2, self.h['sram_bytes_per_core'] - start) // BLOCK * BLOCK)
            self.weight_cache_caps[core] = cap
            self.allocations.append(dict(core=core, tensor='temporary_weight_cache', category='cache', offset=start, valid_bytes=cap, allocated_bytes=cap))
            row['temporary_weight_cache'] = cap
            row['total'] = start + cap if cap else row['total']
        self.memory['per_card_sram_bytes'] = sum(x['total'] for x in self.memory['per_core'])
        self.memory['temporary_weight_cache_bytes'] = sum(self.weight_cache_caps.values())
        assert max(x['total'] for x in self.memory['per_core']) <= self.h['sram_bytes_per_core']

    def cache_slot(self, card, core, key, size):
        cap = self.weight_cache_caps[core]
        assert size <= cap
        cache = self.weight_caches.setdefault((card, core), {'entries': OrderedDict(), 'blocks': [None] * (cap // BLOCK), 'release': [Done(-1, 0)] * (cap // BLOCK)})
        entries = cache['entries']
        if key in entries:
            entries.move_to_end(key)
            self.weight_cache_stats['hits'] += 1
            self.weight_cache_stats['avoided_hbm_bytes'] += size
            return entries[key], False, []
        needed = math.ceil(size / BLOCK)
        def free_range():
            for first in range(len(cache['blocks']) - needed + 1):
                if all(x is None for x in cache['blocks'][first:first+needed]):
                    return first
        first = free_range()
        while first is None:
            old, entry = entries.popitem(last=False)
            for i in entry['blocks']:
                cache['blocks'][i] = None
                cache['release'][i] = entry['last_use']
            self.weight_cache_stats['evictions'] += 1
            first = free_range()
        blocks = list(range(first, first + needed))
        releases = [cache['release'][i] for i in blocks]
        entry = dict(blocks=blocks, offset=first * BLOCK, bytes=size, ready=Done(-1, 0), last_use=Done(-1, 0))
        for i in blocks:
            cache['blocks'][i] = key
        entries[key] = entry
        self.weight_cache_stats['misses'] += 1
        return entry, True, releases

    def cache_refill(self, card, fills, waits, name, key):
        size = sum(x['bytes'] for x, _ in fills)
        read = self.s.memory(card, size, waits, name+'.cache_refill', tensor_id=key)
        delivered = self.s.tree([(hbm_router(card,x['core']//34), router(card,x['core']), x['bytes']) for x,_ in fills], [read], name+'.cache_scatter')
        for shard, entry in fills:
            entry['ready'] = self.s.memory(card, shard['bytes'], [delivered], name+'.cache_store', hbm=False, core=shard['core'], tensor_id=key, cache_offset=entry['offset'])

    def gemm(self, card, name, key, m, deps, **kwargs):
        info = self.weights.get(key)
        if not info:
            return super().gemm(card, name, key, m, deps, **kwargs)
        missing = [x for x in info['shards'] if x['bytes'] and not x['resident']]
        # Oversized tensors retain the baseline streaming path; do not pretend
        # a full tensor fits the finite cache.
        if not missing or any(x['bytes'] > self.weight_cache_caps[x['core']] for x in missing):
            return super().gemm(card, name, key, m, deps, **kwargs)
        deps = list(deps)
        entries = []
        fills = []
        waits = list(deps)
        for shard in missing:
            entry, new, releases = self.cache_slot(card, shard['core'], key, shard['bytes'])
            entries.append(entry)
            if new:
                fills.append((shard, entry))
                waits.extend(releases)
            else:
                waits.append(entry['ready'])
        if fills:
            size = sum(x['bytes'] for x, _ in fills)
            self.weight_cache_stats['refill_bytes'] += size
            self.cache_refill(card, fills, waits, name, key)
        cloned = dict(info, shards=[dict(x, resident=True) for x in info['shards']])
        self.weights[key] = cloned
        try:
            result = super().gemm(card, name, key, m, [*deps, *[x['ready'] for x in entries]], **kwargs)
        finally:
            self.weights[key] = info
        for entry in entries:
            if result.end > entry['last_use'].end:
                entry['last_use'] = result
        return result
