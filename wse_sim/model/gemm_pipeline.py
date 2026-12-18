"""Finite N64 FP4 unpack/Cube/reduction pipeline for the event model.

Two BF16 Kx64 weight buffers overlap unpack with Cube. A single K-partial
buffer serializes Cube consumers until explicit Vec reduction releases it.
All resources use existing cost formulas; partial writes and repeated A reads
are charged, including traffic omitted by the old aggregate GEMM model.
This is a scheduling/data-layout model, not an ISA execution backend.
"""
import math
from .mapping import GROUPS, align, columns, packed
from .pipeline import bank_layout
from wse_sim.engine.scheduler import Done


def optimized_bank_layout(reserved_bytes):
    original = bank_layout(reserved_bytes)
    sizes = {name: value['bytes'] for name, value in original['fields'].items()}
    sizes['gate_up_weight_unpack_pingpong_bf16'] = 2 * 5120 * 64 * 2
    sizes['gate_up_partial_and_accumulator_fp32'] = (40 + 1) * 32 * 64 * 4
    fields = {}; offset = 0
    for name, size in sizes.items():
        offset = align(offset)
        fields[name] = {'offset': offset, 'bytes': size}
        offset += align(size)
    if offset > original['bank_stride_bytes']:
        raise ValueError('N64 double-buffer and partial storage exceed expert bank')
    return {**original, 'fields': fields, 'bank_required_bytes': offset,
            'gemm_pipeline': 'two Kx64 BF16 buffers, one K-partial array and accumulator',
            'scratch_shared_by': 'gate/up/down within one physical expert buffer bank'}


class GemmPipelineMixin:
    """Place before wse_sim.model.workload.Workload in an optimized subclass MRO."""

    def _gemm_service(self, card, core, name, deps, flops, traffic, *,
                      unit='Vec', dtype='bf16', written=0, **meta):
        s = self.s; h = self.h
        key = f'System/Cards/Card {card}/Die {core//34}/Core {core}'
        costs = (h['sram_first_ticks'] + math.ceil(traffic * 66e9 / h['sram_Bps_per_core']),
                 640 + math.ceil(flops * 66e9 / (h['cube_flops_per_s_per_core'][dtype] * h['cube_efficiency']))
                 if unit == 'Cube' else
                 320 + math.ceil(max(traffic, flops * 4) * 66e9 / (h.get('vec_bytes_per_cycle',256) * h['core_hz'] * h['vec_efficiency'])),
                 40 + math.ceil(written * 66e9 / h['sram_Bps_per_core']))
        row = self.ledger[name]
        row['FLOPs'] += flops; row['logical_bytes'] += traffic; row['calls'] += 1
        if not s.tracing_card(card) and not s.pe_mode:
            ready = max((d.end for d in deps), default=0)
            write_unit = 'SRAM' if h.get('no_hbm') else 'MEM'
            for suffix, duration, nb, f in zip(('SRAM', unit, write_unit), costs,
                                              (traffic, 0, written), (0, flops, 0)):
                start, end = s.allocate(key + '/' + suffix, ready, duration)
                stat = s.stats[key + '/' + suffix]
                stat['bytes'] += nb; stat['flops'] += f; stat['busy_ticks'] += duration
                stat['queue_ticks'] += start - ready; stat['events'] += 1
                ready = end
            s.count += 3
            return Done(s.count - 1, ready)
        read = s.event(name + '.read', key + '/SRAM', deps, ticks=costs[0], nbytes=traffic, **meta)
        task = s.event(name, key + '/' + unit, [read], ticks=costs[1], flops=flops,
                       dtype=dtype, estimate_source='existing per-core formula; bounded N64 subkernel', **meta)
        return s.event(name + '.writeback', key + '/MEM', [task], ticks=costs[2], nbytes=written, **meta)

    def gemm(self, card, name, key, m, deps, *, k=None, n=None, cores=None, storage=None, result_bytes=None):
        deps = tuple(deps)
        info = self.weights.get(key)
        if info:
            k, n, storage = info['k'], info['n'], info['dtype']
        # Scope is explicit: routed expert M32 kernels have an outer bank lease.
        bank = self.s.context.get('expert_buffer_bank')
        if storage != 'fp4' or not 0 < m <= 32 or bank not in (0, 1):
            return super().gemm(card, name, key, m, deps, k=k, n=n, cores=cores,
                                storage=storage, result_bytes=result_bytes)
        if result_bytes not in (None, 2):
            raise ValueError('FP4 expert pipeline writes two-byte results')
        if not 0 < k <= 5120:
            raise ValueError('FP4 N64 pipeline scratch supports K<=5120')
        layout = optimized_bank_layout(self.h['core_staging_bytes'])
        if info:
            shards = info['shards']; cores = tuple(x['core'] for x in shards)
        else:
            cores = tuple(cores)
            shards = [{'core': c, 'bytes': sum(packed(k, pad, storage) for _, _, pad in tiles),
                       'resident': True, 'columns': tiles}
                      for c, tiles in zip(cores, columns(n, len(cores)))]
        miss = sum(x['bytes'] for x in shards if not x['resident'])
        loaded = self.weight_refill(card, shards, deps, name, key) if miss else self.s.join(name + '.resident', deps)
        if not hasattr(self, '_gemm_leases'):
            self._gemm_leases = {}
            self.gemm_pipeline_stats = {'calls': 0, 'n64_chunks': 0, 'additional_sram_read_bytes': 0,
                                        'additional_partial_write_bytes': 0, 'bf16_materialization_write_bytes': 0,
                                        'max_bank_bytes': layout['bank_required_bytes']}
        stats = self.gemm_pipeline_stats; stats['calls'] += 1
        kp = math.ceil(k / 128) * 128; kt = kp // 128
        group = next((i for i, cs in enumerate(GROUPS) if tuple(cores) == cs), -1)
        finished = []
        for shard in shards:
            core = shard['core']; tiles = shard['columns']
            if not tiles:
                continue
            pool = self._gemm_leases.setdefault((card, core, bank), {'weights': [None, None], 'partial': None})
            # Full K-partials of ONE N64 chunk, not all N columns at once.
            partial_bytes = kt * 32 * 64 * 4
            assert partial_bytes + 32 * 64 * 4 <= layout['fields']['gate_up_partial_and_accumulator_fp32']['bytes']
            assert 2 * k * 64 * 2 <= layout['fields']['gate_up_weight_unpack_pingpong_bf16']['bytes']
            common = dict(weight_tensor=key, group_id=group, logical_dtype='fp4_packed+scale32',
                          converted_dtype=self.h['fp4_compute_dtype'], tile=[32, 128, 64],
                          scratch_bank_bytes=layout['bank_required_bytes'], physical_core=core)
            def unpack(index):
                start, valid, pad = tiles[index]; slot = index % 2
                ready = [loaded]
                if pool['weights'][slot] is not None:
                    ready.append(pool['weights'][slot])
                return self._gemm_service(card, core, name + '.fp4_unpack_scale', ready,
                    4 * k * pad, packed(k, pad, 'fp4'), written=2 * k * pad,
                    n_column_offset=start, valid_columns=valid, padded_columns=pad, n_chunk=index,
                    weight_buffer=slot, weight_buffer_bytes=k * pad * 2, **common)
            next_unpack = unpack(0)
            for index, (start, valid, pad) in enumerate(tiles):
                # Cube owns the one partial array through the following reduce.
                ready = [next_unpack]
                if pool['partial'] is not None:
                    ready.append(pool['partial'])
                meta = dict(common, n_column_offset=start, valid_columns=valid, padded_columns=pad,
                            n_chunk=index, weight_buffer=index % 2, partial_bytes=kt * 32 * pad * 4)
                compute = self._gemm_service(card, core, name, ready, 2 * 32 * kp * pad,
                    2 * k * pad + 32 * kp * 2 + m * pad * 4,
                    unit='Cube', dtype=self.h['fp4_compute_dtype'], written=kt * 32 * pad * 4,
                    shape=[m, k, valid], **meta)
                pool['weights'][index % 2] = compute
                # Submit the next unpack before reserving this reduction. This
                # permits useful overlap even when unpack is longer than Cube.
                if index + 1 < len(tiles):
                    next_unpack = unpack(index + 1)
                reduction = self._gemm_service(card, core, name + '.k_reduce', [compute],
                    (kt - 1) * 32 * pad, max(2, kt) * 32 * pad * 4,
                    written=m * valid * 2, reduction='explicit K128 FP32 partial accumulation', **meta)
                pool['partial'] = reduction
                finished.append(reduction); stats['n64_chunks'] += 1
                stats['additional_partial_write_bytes'] += kt * 32 * pad * 4 - m * valid * 4
                stats['additional_sram_read_bytes'] += max(0, kt - 2) * 32 * pad * 4
                # The old unpack stage charged packed+BF16 bytes as reads,
                # while old Cube charged packed bytes again. Explicit buffer
                # materialization replaces that with packed read, BF16 write,
                # then BF16 read: SRAM delta is therefore signed.
                stats['additional_sram_read_bytes'] -= packed(k, pad, 'fp4')
                stats['bf16_materialization_write_bytes'] += 2 * k * pad
            stats['additional_sram_read_bytes'] += max(0, len(tiles) - 1) * 32 * kp * 2
        return self.s.join(name + '.n64_pipeline_complete', finished or deps)
