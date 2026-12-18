"""Direct-HBM integration contracts on the unchanged 64-card hardware.

These small event-model fixtures retain full matrix dimensions and the normal
capacity layout. They exercise one card's layer2 source/index attention (q2),
layer24 re-index attention (q1), a 33-row expert tail, q1 Engram, and six routed
contributions across cards0/1/8. They are dependency/byte/capacity tests, not a
numerical checkpoint oracle or a replacement for the full B4096 decode run.
Legacy HBM service and HBM-router calls are forbidden while each fixture runs.
"""
import copy
from contextlib import ExitStack, contextmanager
from collections import defaultdict
import importlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from wse_sim.model.dataflow import DirectBaselineWorkload, PanelWorkload, MXFP8_HIDDEN_ROW
from .fixtures.memory_ports import install_direct_hbm
from wse_sim.model.mapping import AUX, GROUPS, MAIN, packed
from wse_sim.model.workload import MHC_CORES


ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT / 'tests/fixtures/hardware.json').read_text())
H['_backing_factory'] = install_direct_hbm
H['progress'] = False
M = json.loads((ROOT / 'wse_sim/data/model.json').read_text())
KINDS = (DirectBaselineWorkload, PanelWorkload)


def make(kind, capture=True):
    w = kind(copy.deepcopy(H), copy.deepcopy(M), 512, capture,
             'gap_backfill', 'expert_streaming')
    w.s.context = {'iteration_id': 1, 'layer_id': 2}
    return w


@contextmanager
def forbid_legacy_hbm(w):
    """Fail on the old aggregate-memory API or any endpoint through r37."""
    memory = w.s.memory

    def checked_memory(*args, **kwargs):
        if kwargs.get('hbm', True):
            raise AssertionError('legacy Scheduler.memory HBM call')
        return memory(*args, **kwargs)

    def forbidden_router(*args, **kwargs):
        raise AssertionError('legacy HBM router endpoint')

    with ExitStack() as stack:
        stack.enter_context(patch.object(w.s, 'memory', checked_memory))
        for module in ('workload', 'attention', 'weight_cache',
                       'dataflow', 'network'):
            target = importlib.import_module('wse_sim.model.' + module)
            stack.enter_context(patch.object(target, 'hbm_router', forbidden_router,
                                             create=True))
        yield


class HBMWorkload(unittest.TestCase):
    def assert_trace_valid(self, w, done):
        """All observed dependencies, physical resource intervals and drain."""
        s = w.s
        self.assertLessEqual(max(s.free.values(), default=0), done.end)
        ends = {}
        intervals = defaultdict(list)
        hbm_bytes = sram_bytes = 0
        for event in s.events:
            self.assertLessEqual(event['ready_tick'], event['start_tick'])
            self.assertLessEqual(event['start_tick'], event['end_tick'])
            for dep in event['dependency_ids']:
                self.assertIn(dep, ends)
                self.assertLessEqual(ends[dep], event['ready_tick'])
            ends[event['event_id']] = event['end_tick']
            key = event['resource']
            if key:
                intervals[key].append((event['start_tick'], event['end_tick']))
            if key and '/HBM/' in key:
                self.assertEqual(event.get('route'), 'direct_hbm_sram')
                hbm_bytes += event['bytes']
            if event.get('route') == 'direct_hbm_sram':
                self.assertEqual(event['noc_wire_bytes'], 0)
                self.assertEqual(event['visibility'], 'completion_only')
                self.assertFalse(key and ('/NoC/' in key or '/Interdie/' in key))
                if key and key.endswith('/SRAM'):
                    sram_bytes += event['bytes']
        for spans in intervals.values():
            spans.sort()
            self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
        self.assertEqual(hbm_bytes, sram_bytes)
        self.assertEqual(hbm_bytes, s.backing.stats['read_bytes'] +
                         s.backing.stats['write_bytes'])
        self.assertLessEqual(max(x['total'] for x in w.memory['per_core']), 100_000_000)
        self.assertLessEqual(w.memory['per_card_hbm_bytes'], 128_000_000_000)
        self.assertEqual(w.h['hbm_Bps_per_card'], 10_000_000_000_000)
        self.assertEqual(w.h['sram_Bps_per_core'], 1_000_000_000_000)

    @staticmethod
    def memory_events(w, prefix, direction=None):
        return [e for e in w.s.events
                if e['op_name'].startswith(prefix) and e['resource']
                and '/HBM/' in e['resource']
                and (direction is None or e.get('direction') == direction)]

    def test_attention_source_append_index_and_reindex_paths(self):
        for kind in KINDS:
            with self.subTest(kind=kind.__name__):
                w = make(kind)
                with forbid_legacy_hbm(w):
                    initial = w.s.join('initial', [])
                    first = w.attention(0, initial, 2, 2, False)
                    self.assert_trace_valid(w, first)
                    append = self.memory_events(w, 'kv.packed_append', 'write')
                    self.assertEqual(sum(e['bytes'] for e in append), 356)
                    self.assertTrue(self.memory_events(w, 'index.merge_workspace_write', 'write'))
                    self.assertTrue(self.memory_events(w, 'index.merge_workspace_read', 'read'))
                    self.assertLessEqual(w.state[0, 2].end, first.end)
                    self.assertLessEqual(w.state[0, 'index', 0].end, first.end)
                    w.s.context['layer_id'] = 24
                    second = w.attention(0, first, 24, 1, False)
                self.assertGreater(second.end, first.end)
                self.assertEqual(sum(e['bytes'] for e in self.memory_events(
                    w, 'kv.packed_append', 'write')), 356)
                self.assertTrue(any(e.get('layer_id') == 24 for e in self.memory_events(
                    w, 'index.private_or_candidate_read', 'read')))
                self.assert_trace_valid(w, second)

    def test_mhc_split_k_charges_data_movement_and_fp32_reduction(self):
        results = []
        for split_k in (False, True):
            hardware = dict(H, mhc_split_k=split_k)
            w = PanelWorkload(hardware, M, 512, True, 'gap_backfill', 'expert_streaming')
            w.s.context = {'iteration_id': 1, 'layer_id': 0}
            name = 'mHC.ffn_pre.coefficients'
            key = '0.mhc_ffn'
            q = 33
            with forbid_legacy_hbm(w):
                dep = w.s.join('fixture.residual_ready', [])
                done = w.mhc_coefficients(0, dep, q, name, key)
            self.assert_trace_valid(w, done)
            cube = [e for e in w.s.events if e['op_name'] == name]
            results.append((sum(e['FLOPs'] for e in cube), done.end))
            if split_k:
                ranges = [x['k_range'] for x in w.weights[key]['shards']]
                self.assertEqual(ranges, [(i*1280,1280) for i in range(16)])
                self.assertEqual({e['resource'] for e in cube},
                                 {f'System/Cards/Card 0/Die {c//34}/Core {c}/Cube'
                                  for c in MHC_CORES})
                expected = {'.input_sram_read': q*160*2*112, '.input_sram_write': q*160*2*112,
                            '.partial_sram_read': q*24*4*15, '.partial_sram_write': q*24*4*15}
                for op, size in expected.items():
                    self.assertEqual(sum(e['bytes'] for e in w.s.events
                                         if e['op_name'] == name+op), size)
                reduced = next(e for e in w.s.events if e['op_name'] == name+'.partial_reduce')
                self.assertEqual(reduced['accumulator_dtype'], 'fp32')
                self.assertEqual(reduced['FLOPs'], q*24*15)
        self.assertEqual(results[0][0], results[1][0])
        self.assertLess(results[1][1], results[0][1])

    def test_index_two_banks_keep_prefix_visible_and_bound_staging(self):
        vector = dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45)
        for layer in (2,20):
            samples=[]
            for overlap in (False,True):
                h=dict(H,mhc_split_k=True,index_prefix_merge=True,
                       index_full_scan_two_banks=overlap,ssm_vector=vector)
                w=PanelWorkload(h,M,512,True,'gap_backfill','expert_streaming')
                w.s.context={'iteration_id':1,'layer_id':layer}
                with forbid_legacy_hbm(w):
                    start=w.s.join('fixture.prefill_state',[])
                    done=w.attention(0,start,layer,68,False)
                self.assert_trace_valid(w,done)
                events=w.s.events
                prefix_waves={e['query_tile'] for e in events if e['op_name']=='index.prefix_cache_delivery'}
                self.assertEqual(prefix_waves,{0} if overlap else {0,1,2})
                if overlap:
                    first,= (e for e in events if e['op_name']=='index.query_key_dequant.all_shards'
                             and e['query_tile']==0)
                    later=[e for e in events if e['op_name']=='index.query_key_dequant.read'
                           and e['query_tile']>0]
                    self.assertTrue(all(first['event_id'] in e['dependency_ids'] for e in later))
                    self.assertTrue(all(e['ready_tick']>=first['end_tick'] for e in later))
                    for tile in range(3):
                        self.assertEqual({e['attention_buffer_bank'] for e in events
                                          if e.get('query_tile')==tile},{tile%2})
                    layout=w.full_scan_layouts[layer]
                    self.assertLessEqual(layout['workspace_used'],h['core_workspace_bytes'])
                    self.assertLessEqual(layout['bank_need'],layout['bank_capacity'])
                    self.assertLessEqual(layout['workspace_bank_offsets'][0],layout['workspace_bank_offsets'][1])
                samples.append((w.backing.stats,{k:v['FLOPs'] for k,v in w.ledger.items()},done.end))
            self.assertEqual(samples[0][:2],samples[1][:2])
            self.assertLess(samples[1][2],samples[0][2])

    def test_swa_snapshot_reads_before_append_and_reuses_only_the_same_request(self):
        h = dict(H,swa_verify_reuse=True,
                 ssm_vector=dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45))
        w = PanelWorkload(h,M,512,True,'gap_backfill','expert_streaming')
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        with forbid_legacy_hbm(w):
            done = w.attention(0,s.join('fixture.request_history',[]),0,32,False)
        self.assert_trace_valid(w,done)
        fetches = self.memory_events(w,'attention.kv_working_set_read','read')
        append, = self.memory_events(w,'attention.swa_append','write')
        self.assertEqual(len(fetches),8)
        self.assertLessEqual(max(e['end_tick'] for e in fetches),append['ready_tick'])
        self.assertEqual(sum(e['bytes'] for e in fetches),8*8*(128+126)*528)
        self.assertEqual(append['bytes'],32*528)
        self.assertEqual(w.swa_reuse_stats['current_rows'],8*16*4)

    def test_expert_tail_retains_unpack_and_spool_completion(self):
        for kind in KINDS:
            with self.subTest(kind=kind.__name__):
                w = make(kind)
                w.s.context['layer_id'] = 0
                with forbid_legacy_hbm(w):
                    done = w.expert(0, 0, 33, [w.s.join('initial', [])], 0)
                self.assert_trace_valid(w, done)
                # Each output-column shard needs the complete activation;
                # the direct implementation reads16physical SRAM copies.
                self.assertEqual(sum(e['bytes'] for e in self.memory_events(
                    w, 'expert.input', 'read')), 16 * 33 * 5120 * 2)
                self.assertEqual(sum(e['bytes'] for e in self.memory_events(
                    w, 'expert.output_spool_write', 'write')), 33 * 5120 * 2)
                self.assertTrue(any('fp4_unpack_scale' in e['op_name'] and
                                    e['FLOPs'] > 0 for e in w.s.events))
                self.assertEqual([x['rows'] for x in w.pipeline_stats['lease_samples']], [32, 1])
                writes = self.memory_events(w, 'expert.output_spool_write', 'write')
                self.assertTrue(all(e['end_tick'] <= done.end for e in writes))

    def test_native_mx_gate_up_counts_padded_rows_and_explicit_partials(self):
        vec = dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45)
        profile = dict(tile_shape=[32,32,512],clock_hz=1650000000,convert_elements=1024,
                       mx_cube_cycles=683,convert_fp4_fp8_cycles=19,vec_add_fp32_cycles=43)
        for mode in ('up','gate-up'):
            h = dict(H,fp8_dispatch=True,expert_matmul='panel',ssm_vector=vec,
                     expert_mx_profile=profile,expert_mx_ops=mode)
            w = PanelWorkload(h,M,512,True,'gap_backfill','expert_streaming')
            s = w.s
            s.context = dict(iteration_id=1,layer_id=0)
            ready = s.join('fixture.input',[])
            w.fp8_spools = {}
            with forbid_legacy_hbm(w):
                done = w.expert(0,0,19,[ready],0,input_jobs=[{'rows':19,'deps':[ready]}])
            self.assert_trace_valid(w,done)
            pad = [e for e in s.events if e['op_name']=='expert.mxfp8_zero_pad']
            self.assertEqual(sum(e['bytes'] for e in pad),16*13*MXFP8_HIDDEN_ROW)
            self.assertEqual(any(e['op_name']=='expert.mxfp8_unpack' for e in s.events),mode=='up')
            active = ('expert.up',) if mode=='up' else ('expert.gate','expert.up')
            for op in ('expert.gate','expert.up'):
                self.assertEqual(w.ledger[op+'.panel_accumulate']['FLOPs'],2*32*5120*2304)
                self.assertEqual(w.ledger[op+'.mx_acc_add']['calls'],(2304//32)*9 if op in active else 0)
            self.assertEqual(w.panel_stats['mx_cube_calls'],len(active)*(2304//32)*10)
            self.assertTrue(all(x['total'] <= h['sram_bytes_per_core'] for x in w.memory['per_core']))

    def test_decoded_expert_panels_reuse_within_a_layer(self):
        matrix_work = []
        unpack_work = []
        for enable_cache in (False, True):
            hardware = dict(H, expert_decoded_panels=enable_cache)
            w = PanelWorkload(hardware, M, 512, True, 'gap_backfill', 'expert_streaming')
            prior = []
            for layer in (0, 1):
                w.s.context = {'iteration_id': 1, 'layer_id': layer}
                jobs = [{'rows': rows, 'deps': [w.s.event('fixture.input', f'fixture/{tile}',
                                                         prior,ticks=1+1_320_000*tile)]}
                        for tile,rows in enumerate((32,32,32,32,1))]
                tiles = []
                with forbid_legacy_hbm(w):
                    done = w.expert(0,0,129,prior,layer,input_jobs=jobs,tile_outputs=tiles)
                self.assertEqual(len(tiles), 5)
                prior = [done]
            self.assert_trace_valid(w, done)
            self.assertEqual(w.backing.stats['read_bytes'], 2*16*129*5120*2)
            self.assertEqual(w.backing.stats['write_bytes'], 2*129*5120*2)
            matrix_work.append(sum(e['FLOPs'] for e in w.s.events
                                   if e['op_name'].endswith('.panel_accumulate')))
            unpack_work.append(sum(e['FLOPs'] for e in w.s.events
                                   if e['op_name'].endswith('.fp4_unpack_scale')))
            if enable_cache:
                layout = w.panel_cache_layout
                self.assertLessEqual(layout['peak_bytes'], hardware['core_staging_bytes'])
                writes = {e['event_id']:e for e in w.s.events
                          if e['op_name'].endswith('.panel_cache_write')}
                reads = [e for e in w.s.events if e['op_name'].endswith('.cached_panel_read')]
                self.assertEqual(len(writes), w.panel_stats['cache_fills'])
                self.assertGreater(len(reads), 0)
                self.assertEqual(sum(e['bytes'] for e in reads), w.panel_stats['cache_read_bytes'])
                self.assertEqual(sum(e['bytes'] for e in writes.values()), w.panel_stats['cache_write_bytes'])
                for event in reads:
                    source, = [writes[i] for i in event['dependency_ids'] if i in writes]
                    for field in ('layer_id','resource','weight_tensor','bytes','decoded_panel_offset'):
                        self.assertEqual(event[field], source[field])
                    self.assertGreaterEqual(event['decoded_panel_offset'], layout['cache_start'])
                    self.assertLessEqual(event['decoded_panel_offset'] + event['bytes'], layout['peak_bytes'])
        self.assertEqual(*matrix_work)
        self.assertLess(unpack_work[1], unpack_work[0])

    def test_balanced_expert_columns_match_resident_weights_and_cache_addresses(self):
        hardware = dict(H, expert_decoded_panels=True, expert_balanced_columns=True)
        w = PanelWorkload(hardware, M, 512, True, 'gap_backfill', 'expert_streaming')
        s = w.s
        s.context = dict(iteration_id=1, layer_id=0)
        ready = s.join('fixture.initial', [])
        jobs = [dict(rows=32, deps=[ready]) for _ in range(3)]
        done = w.expert(0, 0, 96, [ready], 0, input_jobs=jobs)
        self.assert_trace_valid(w, done)
        backing = {a['core']: a for a in w.allocations if a['tensor']=='0.slot0.gate'}
        for lane,core in enumerate(GROUPS[0]):
            self.assertEqual(backing[core]['valid_bytes'], packed(5120,144,'fp4'))
            track = f'System/Cards/Card 0/Die 0/Core {core}/SRAM'
            fills = [e for e in s.events if e['resource']==track
                     and e['op_name']=='expert.gate.panel_cache_write']
            columns = sorted({(e['n_offset'],e['n_size']) for e in fills})
            self.assertEqual(columns, [(lane*144,64),(lane*144+64,64),(lane*144+128,16)])
            intervals = sorted((e['decoded_panel_offset'], e['decoded_panel_offset']+e['bytes'])
                               for e in fills)
            layout = w.panel_cache_layout['offsets'][lane]
            self.assertEqual(intervals[0][0], layout['expert.gate'])
            self.assertTrue(all(a[1]==b[0] for a,b in zip(intervals,intervals[1:])))
            self.assertEqual(intervals[-1][1]-intervals[0][0], 5120*144*2)
            self.assertLessEqual(intervals[-1][1],layout['expert.down'])
        for op in ('expert.gate', 'expert.up'):
            self.assertEqual(w.ledger[op+'.panel_accumulate']['FLOPs'], 2*96*5120*2304)

    def test_weight_prefetch_keeps_bank_and_operand_dependencies(self):
        results = []
        for prefetch in (False, True):
            h = dict(H, expert_prefetch_panel_weights=prefetch)
            w = PanelWorkload(h, M, 512, True, 'gap_backfill', 'expert_streaming')
            s = w.s
            s.context = dict(iteration_id=1, layer_id=0)
            arrivals = s.event('fixture.inputs', 'fixture/dispatch', [], ticks=10000)
            bank_claim = s.event('fixture.bank', 'fixture/bank', [], ticks=20000)
            outputs = []
            done = w.expert(0, 0, 33, [bank_claim], 0,
                            input_jobs=[dict(rows=rows, deps=[arrivals]) for rows in (32, 1)],
                            tile_outputs=outputs)
            self.assert_trace_valid(w, done)
            first_gate = next(e for e in s.events if e['op_name'] == 'expert.gate.panel_packed_read')
            first_down = next(e for e in s.events if e['op_name'] == 'expert.down.panel_packed_read')
            a_load = next(e for e in s.events if e['op_name'] == 'expert.gate.panel_a_read')
            self.assertGreaterEqual(first_gate['start_tick'], bank_claim.end)
            self.assertGreaterEqual(first_down['start_tick'], bank_claim.end)
            self.assertEqual(first_gate['ready_tick'] < a_load['ready_tick'], prefetch)
            by_event_id = {e['event_id']: e for e in s.events}
            for event in s.events:
                if event['op_name'].endswith('.panel_accumulate'):
                    operand_ops = {by_event_id[i]['op_name'].rsplit('.', 1)[-1]
                                   for i in event['dependency_ids']}
                    self.assertEqual(operand_ops, {'panel_a_read', 'panel_b_ready'})
            self.assertEqual(len(outputs), 2)
            results.append((done.end, dict(w.ledger), dict(w.backing.stats)))
        self.assertLess(results[1][0], results[0][0])
        self.assertEqual(results[0][1], results[1][1])
        for key in ('read_bytes', 'write_bytes'):
            self.assertEqual(results[0][2][key], results[1][2][key])

    def test_up_cache_fits_tail_and_reuses_only_current_layer_panels(self):
        h = dict(H,expert_decoded_panels=True,expert_up_panel_cache=True)
        w = PanelWorkload(h,M,512,True,'gap_backfill','expert_streaming')
        s = w.s
        for core,cache in w.up_panel_cache.items():
            end = cache['base']+cache['bytes']
            self.assertLessEqual(end,h['sram_bytes_per_core'])
            self.assertTrue(all(a['offset']+a['allocated_bytes']<=cache['base']
                                for a in w.allocations if a['core']==core and
                                a['tensor']!='expert_up_decoded_panel_cache'))
        previous = []
        for layer in (0,1):
            s.context = dict(iteration_id=1,layer_id=layer)
            jobs = [{'rows':32,'deps':[s.event('fixture.input',f'fixture/input{i}',previous,ticks=1+i*1_320_000)]}
                    for i in range(4)]
            done = w.expert(0,5,128,previous,layer,input_jobs=jobs,tile_outputs=[])
            previous = [done]
        writes = {e['event_id']: e for e in s.events if e['op_name']=='expert.up.panel_cache_write'}
        hits = [e for e in s.events if e['op_name']=='expert.up.cached_panel_read']
        self.assertEqual({e['layer_id'] for e in hits},{0,1})
        for hit in hits:
            producer, = (writes[i] for i in hit['dependency_ids'] if i in writes)
            addr = 'decoded_panel_sram_address'
            self.assertEqual(hit[addr],producer[addr])
            self.assertEqual(hit['layer_id'],producer['layer_id'])
            self.assertEqual(hit['weight_tensor'],producer['weight_tensor'])
            self.assertLessEqual(producer['end_tick'],hit['start_tick'])
        self.assertEqual(w.backing.stats['read_bytes'],2*16*128*5120*2)
        self.assertEqual(w.backing.stats['write_bytes'],2*128*5120*2)
        self.assert_trace_valid(w,done)

    def test_engram_local_intraserver_and_interserver_queries(self):
        for kind in KINDS:
            with self.subTest(kind=kind.__name__):
                w = make(kind)
                w.s.context['layer_id'] = 1
                with forbid_legacy_hbm(w):
                    done = w.engram(0, w.s.join('initial', []), 1, 1)
                self.assert_trace_valid(w, done)
                reads = self.memory_events(w, 'engram.table_rows', 'read')
                self.assertEqual(len(reads), 24)
                self.assertEqual({e['card_id'] for e in reads}, set(range(24)))
                self.assertEqual(sum(e['bytes'] for e in reads), 24 * 264)
                self.assertTrue(any('engram.lookup_request' in e['op_name'] for e in w.s.events))
                self.assertTrue(any('engram.row_return' in e['op_name'] for e in w.s.events))

    def test_cache_miss_fills_each_sram_once_hit_has_no_hbm(self):
        w = make(PanelWorkload)
        w.s.context['layer_id'] = 20
        key = '20.q_b.0'
        shards = [x for x in w.weights[key]['shards'] if x['bytes'] and not x['resident']]
        self.assertTrue(shards)
        with forbid_legacy_hbm(w):
            first = w.gemm(0, 'cache_probe', key, 1, [w.s.join('initial', [])])
            before = dict(w.s.backing.stats)
            captured = len(w.s.events)
            second = w.gemm(0, 'cache_probe', key, 1, [first])
        self.assertEqual(w.s.backing.stats, before)
        fills = [e for e in w.s.events[:captured]
                 if e.get('route') == 'direct_hbm_sram' and e['resource'].endswith('/SRAM')]
        self.assertEqual(len(fills), len(shards))
        self.assertEqual(sum(e['bytes'] for e in fills), sum(x['bytes'] for x in shards))
        self.assertEqual({e['endpoint_core'] for e in fills}, {x['core'] for x in shards})
        self.assertTrue(all(e['access'] == 'write' for e in fills))
        self.assertFalse(any('.cache_store' in e['op_name'] for e in w.s.events))
        self.assertGreater(w.weight_cache_stats['hits'], 0)
        self.assertGreater(second.end, first.end)
        self.assert_trace_valid(w, second)

    def test_six_contributions_cross_server_no_early_return(self):
        # Partial-route fixture: owner0 has one top6 row; other owner route
        # maps are empty. All64 cards and their physical shared experts remain.
        # It deliberately tests message causality, not routing load balance.
        for kind in KINDS:
            with self.subTest(kind=kind.__name__):
                w = make(kind)
                w.s.context['layer_id'] = 0
                route = {owner: {} for owner in range(64)}
                destinations = ((0, 0), (0, 1), (1, 0), (1, 1), (8, 0), (8, 1))
                route[0] = {key: 1 for key in destinations}
                totals = np.zeros((64, 7), dtype=np.int64)
                for card, slot in destinations:
                    totals[card, slot] = 1
                w.routing = [route]
                w.route_totals = [totals]
                w.route_cursor = 0
                with forbid_legacy_hbm(w):
                    inputs = [w.s.join('initial', []) for _ in range(64)]
                    results = w.moe(inputs, 1, False)
                    done = w.s.join('all_owners_complete', results)
                self.assertEqual(len(results), 64)
                self.assertEqual(w.pipeline_stats['contribution_rows'], 6)
                dispatch = self.memory_events(w, 'moe.dispatch_spool_write', 'write')
                returned = self.memory_events(w, 'moe.return_spool_read', 'read')
                self.assertEqual(len(dispatch), 6)
                self.assertEqual(len(returned), 6)
                self.assertEqual(sum(e['bytes'] for e in dispatch), 6 * 5120 * 2)
                self.assertEqual(sum(e['bytes'] for e in returned), 6 * 5120 * 2)
                self.assert_trace_valid(w, done)

    def test_source_ready_returns_and_token_local_combine(self):
        # Two independent top-6 tokens. Delay one of token 1's expert cards
        # while preserving all message sizes, placements and finite buffers.
        hardware = dict(H, combine_tile_rows=1, return_ready_order=True)
        w = PanelWorkload(hardware, M, 512, True, 'gap_backfill', 'expert_streaming')
        w.s.context = {'iteration_id': 1, 'layer_id': 0}
        destinations = [(card, 0) for card in (0, 1, 2, 3, 8, 9, 4, 5, 6, 7, 10, 63)]
        route = {owner: {} for owner in range(64)}
        route[0] = dict.fromkeys(destinations, 1)
        totals = np.zeros((64, 7), dtype=np.int64)
        for card, slot in destinations:
            totals[card, slot] = 1
        w.routing = [route]
        w.route_totals = [totals]
        w.route_group_masks = [{**route, 0: {key: 1 << (i//6) for i, key in enumerate(destinations)}}]
        release_order = []
        moe_return = w.moe_return

        def record_return(dest, slot, owner, count, deps, **meta):
            release_order.append(max(d.end for d in deps))
            return moe_return(dest, slot, owner, count, deps, **meta)

        with patch.object(w, 'moe_return', record_return), forbid_legacy_hbm(w):
            inputs = [w.s.event('input', f'fixture/{card}', ticks=100_000_000 if card == 63 else 1)
                      for card in range(64)]
            done = w.s.join('all_owners_complete', w.moe(inputs, 2, False))
        self.assertEqual(len(release_order), 12)
        self.assertEqual(release_order, sorted(release_order))
        self.assertEqual(w.pipeline_stats['contribution_rows'], 12)
        first, last = (min(e['start_tick'] for e in w.s.events
                           if e['op_name'] == 'moe.weighted_combine' and
                           e.get('owner_card') == 0 and e.get('token_offset') == i)
                       for i in (0, 1))
        self.assertLess(first, inputs[63].end)
        self.assertGreater(last, inputs[63].end)
        self.assertEqual(sum(e['bytes'] for e in self.memory_events(w, 'moe.return_spool_read', 'read')),
                         12 * 5120 * 2)
        self.assert_trace_valid(w, done)

    def test_mxfp8_spool_stage_owns_samples_without_changing_combine_bytes(self):
        vector = dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45)
        w = PanelWorkload(dict(H, fp8_dispatch=True, moe_stripe_endpoints=True, ssm_vector=vector),
                              M, 512, True, 'gap_backfill', 'expert_streaming')
        destinations = [(0,0),(1,0),(8,2),(9,2),(8,0),(8,1)]
        route = {owner: {} for owner in range(64)}
        route[0] = dict.fromkeys(destinations,1)
        totals = np.zeros((64,7),dtype=np.int64)
        for c,slot in destinations:
            totals[c,slot] = 1
        w.routing = [route,route]
        w.route_totals = [totals,totals]
        for layer in (0,1):
            w.s.context = {'iteration_id':1,'layer_id':layer}
            with forbid_legacy_hbm(w):
                inputs = [w.s.join('fixture.attention_done',[])]*64 if layer==0 else outputs
                outputs = w.moe(inputs,1,False)
            self.assertIsNone(w.fp8_spools)
        done = w.s.join('fixture.done',outputs)
        q = MXFP8_HIDDEN_ROW
        self.assertEqual(w.pipeline_stats['contribution_rows'],12)
        self.assertEqual(w.ledger['moe.dispatch_mxfp8_cast']['calls'],2)
        for name,dir,count in (('moe.dispatch_mxfp8_spool','write',2),
                               ('moe.dispatch_spool_write','write',12),
                               ('expert.mxfp8_input','read',12*16)):
            self.assertEqual(sum(e['bytes'] for e in self.memory_events(w,name,dir)),count*q)
        self.assertEqual(sum(e['bytes'] for e in self.memory_events(
            w,'moe.return_spool_read','read')),12*10240)
        self.assertEqual(w.direct_staging_stats['network_payload_bytes'],12*(q+8+10240))
        used_cores={e['endpoint_core'] for e in w.s.events
                    if e['op_name']=='moe.dispatch_source_read.sram'}
        returned_cores={e['destination_core'] for e in w.s.events
                        if e['op_name']=='moe.combine_return.destination_sram_write'}
        self.assertEqual(used_cores, set(AUX[::2]))
        self.assertEqual(returned_cores, used_cores)
        self.assert_trace_valid(w, done)

    def test_dispatch_submission_rechecks_sender_credit(self):
        hardware = dict(H, comm_slots=1, dispatch_source_ready=True)
        w = PanelWorkload(hardware, M, 512, True, 'gap_backfill', 'expert_streaming')
        w.s.context = {'iteration_id': 1, 'layer_id': 0}
        routes = [w.s.event('fixture.routes', f'fixture/card{c}', ticks=t)
                  for c, t in enumerate((100, 100, 100_000_000))]
        pending = {c: {(8, 0): 1, (9, 0): 1} for c in range(3)}
        spools = [w.store_from(c, 10240, [route], 'fixture.input', [(0, 10240)])
                  for c, route in enumerate(routes)]
        issued = []
        ready = []
        for owner, (dest, slot), count in w.dispatch_buckets(pending, routes, spools):
            issued.append((owner, dest))
            ready.append(w.moe_dispatch(owner, dest, slot, count, [routes[owner]],
                                        spools[owner], logical_expert=dest,
                                        input_row_offset=owner))
        self.assertEqual(issued, [(0,8), (1,8), (0,9), (1,9), (2,8), (2,9)])
        self.assertTrue(ready[3].end < spools[2].end < ready[4].end)
        self.assertTrue(all((c, AUX[0]) in w.comm_release.pool for c in pending))
        self.assert_trace_valid(w, w.s.join('fixture.done', ready))

    def test_direct_combine_return_preserves_bytes_visibility_and_endpoints(self):
        hardware = dict(H, comm_slots=8, direct_combine_receive=True)
        w = PanelWorkload(hardware, M, 512, True, 'gap_backfill', 'expert_streaming')
        w.s.context = {'iteration_id': 1, 'layer_id': 0}
        rows = w.comm_release.stride // (5120 * 2) + 1
        with forbid_legacy_hbm(w):
            ready = w.s.event('fixture.output', 'fixture/delayed', ticks=80_000)
            # Exercise local, same-server and cross-server shared links.
            end = w.s.join('fixture.complete', [
                w.moe_return(src, 0, 0, rows, [ready], output_row_offset=0)
                for src in (0, 1, 8)
            ])
        expected = 3 * rows * 5120 * 2
        writes = [e for e in w.s.events if
                  e['op_name'] == 'moe.combine_direct.destination_sram_write']
        self.assertEqual({e['destination_core'] for e in writes}, set(MAIN))
        self.assertEqual(sum(e['bytes'] for e in writes), expected)
        self.assertEqual(sum(e['bytes'] for e in self.memory_events(
            w, 'moe.return_spool_read', 'read')), expected)
        self.assertEqual(w.direct_staging_stats['direct_combine_bytes'], expected)
        self.assertEqual(w.direct_staging_stats['scatter_bytes'], 0)
        self.assertEqual(len(w.comm_release.pool), 3)
        self.assertTrue(all(ready.end < e['start_tick'] < end.end for e in writes))
        interconnect = [e for e in w.s.events if e['op_name'] == 'moe.combine_direct'
                        and e['resource'].startswith('System/Interconnect/')]
        self.assertTrue(interconnect)
        self.assertTrue(all(e['calendar_window'] is None for e in interconnect))
        self.assert_trace_valid(w, end)

    def test_cross_server_bucket_chunks_reuse_finite_buffers(self):
        # One extra row beyond the existing 1MB communication buffer. The
        # hardware reservation is unchanged; neither direction may grow it.
        w = make(PanelWorkload)
        w.s.context['layer_id'] = 0
        rows = w.h['core_comm_bytes'] // (5120 * 2 + 8) + 1
        size = rows * 5120 * 2
        with forbid_legacy_hbm(w):
            initial = w.s.join('initial', [])
            spool = w.store_from(0, size, [initial], 'fixture.hidden_spool', [(0, size)])
            received = w.moe_dispatch(0, 8, 0, rows, [initial], spool, input_row_offset=0)
            computed = w.expert(8, 0, rows, [received], 0)
            returned = w.moe_return(8, 0, 0, rows, [computed], output_row_offset=0)
        dispatch = self.memory_events(w, 'moe.dispatch_spool_write', 'write')
        reads = self.memory_events(w, 'moe.return_spool_read', 'read')
        self.assertEqual(len(dispatch), math.ceil(rows/(w.comm_release.stride//(5120*2+8))))
        self.assertEqual(len(reads), math.ceil(rows/(w.comm_release.stride//(5120*2))))
        self.assertEqual(sum(e['bytes'] for e in dispatch), size)
        self.assertEqual(sum(e['bytes'] for e in reads), size)
        self.assertGreater(w.direct_staging_stats['buffer_reuses'], 0)
        self.assertLessEqual(w.direct_staging_stats['max_buffer_bytes'], w.h['core_comm_bytes'])
        self.assertTrue(all(e['start_tick'] >= computed.end for e in reads))
        self.assert_trace_valid(w, returned)


if __name__ == '__main__':
    unittest.main()
