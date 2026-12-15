"""Numeric invariants and event-level causality for the attention reductions."""

import json
import unittest

import numpy as np

from .mapping import GROUPS, MAIN
from .peer_return import PeerReturnWorkload
from .test_hbm_workload import H, M


def bf16_round(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


class AttentionReductionsTest(unittest.TestCase):
    def test_private_index_read_waits_for_append_and_tail_joins_query(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 index_reuse_private_history=True,index_hierarchical_topk=True,
                 index_implicit_positions=True,index_prefetch_immutable=True,
                 index_query_overlap_compression=True,index_early_prefix_score=True,
                 kv_compression_split_k=True)
        runs = []
        for early in (False,True):
            w = PeerReturnWorkload(dict(h,index_private_keys_from_append=early),M,512,True)
            s = w.s
            s.context = dict(layer_id=2,iteration_id=1)
            finish = w.attention(0,s.join('fixture.input',[]),2,32,False)
            events = {e['event_id']:e for e in s.events}
            def stage(name):
                return [e for e in events.values() if e['op_name']==name]
            def ancestors(event):
                pending = list(event['dependency_ids'])
                seen = set()
                while pending:
                    identity = pending.pop()
                    if identity not in seen:
                        seen.add(identity)
                        pending.extend(events[identity]['dependency_ids'])
                return seen
            append, = stage('kv.packed_append.hbm')
            private, = stage('index.private_or_candidate_read.hbm')
            tails = [e for e in stage('index.score') if e['index_score_scope']=='private_tail_tiles']
            queries = {e['event_id'] for e in stage('index.query_projection')}
            self.assertTrue(tails and queries)
            self.assertEqual(bool(ancestors(private) & queries),not early)
            self.assertIn(append['event_id'],ancestors(private))
            self.assertLessEqual(append['end_tick'],private['start_tick'])
            self.assertEqual(private['bytes'],8*2048*68)
            tail_ancestors = ancestors(tails[0])
            self.assertIn(private['event_id'],tail_ancestors)
            self.assertTrue(tail_ancestors & queries)
            self.assertLessEqual(max(s.free.values()),finish.end)
            runs.append((w,private['ready_tick']))
        (control,old),(trial,new) = runs
        self.assertLessEqual(new,old)
        for field in ('read_bytes','write_bytes'):
            self.assertEqual(trial.direct_hbm.stats[field],control.direct_hbm.stats[field])
        self.assertEqual(trial.ledger,control.ledger)

    def test_early_prefix_score_keeps_tile_ranges_and_topk_visibility(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 index_reuse_private_history=True,index_hierarchical_topk=True,
                 index_implicit_positions=True,index_prefetch_immutable=True,
                 index_query_overlap_compression=True)
        for layer,positions,expected in ((2,512,(448,64)),(20,1024,(960,64))):
            with self.subTest(layer=layer):
                runs = []
                for early in (False,True):
                    w = PeerReturnWorkload(dict(h,index_early_prefix_score=early),M,512,True)
                    s = w.s
                    s.context = dict(layer_id=layer,iteration_id=1)
                    done = w.attention(0,s.join('fixture.initial',[]),layer,32,False)
                    self.assertLessEqual(max(s.free.values()),done.end)
                    runs.append(w)
                control,w = runs
                events = w.s.events
                for counter in ('read_bytes','write_bytes'):
                    self.assertEqual(control.direct_hbm.stats[counter],w.direct_hbm.stats[counter])
                for op in ('index.score','index.final_merge_topk'):
                    for field in ('FLOPs','logical_bytes'):
                        self.assertEqual(control.ledger[op][field],w.ledger[op][field])
                by_id = {e['event_id']:e for e in events}

                def ancestors(e):
                    visited = set()
                    todo = list(e['dependency_ids'])
                    while todo:
                        event_id = todo.pop()
                        if event_id not in visited:
                            visited.add(event_id)
                            todo.extend(by_id[event_id]['dependency_ids'])
                    return visited

                score_parts = [e for e in events if e['op_name']=='index.score.writeback'
                               and e['resource'].endswith('/Core 0/MEM')]
                a,b = score_parts
                self.assertEqual((a['index_key_count_per_core'],b['index_key_count_per_core']),expected)
                self.assertEqual((a['index_key_first_per_core'],b['index_key_first_per_core']),(0,expected[0]))
                self.assertEqual(a['score_row_stride_bytes'],positions*4)
                self.assertEqual(b['staging_output_offset_bytes']-a['staging_output_offset_bytes'],expected[0]*4)
                append, = [e for e in events if e['op_name']=='kv.append_visible']
                self.assertNotIn(append['event_id'],ancestors(a))
                self.assertIn(append['event_id'],ancestors(b))
                merged = next(e for e in events if e['op_name']=='index.final_merge_topk.read')
                self.assertTrue({a['event_id'],b['event_id']}<=ancestors(merged))

    def test_prefix_tile_retention_only_changes_immutable_score_operand_reads(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 index_reuse_private_history=True,index_hierarchical_topk=True,
                 index_implicit_positions=True,index_prefetch_immutable=True,
                 index_query_overlap_compression=True,index_early_prefix_score=True)
        runs = []
        for keep,reuse in ((False,False),(True,False),(True,True)):
            w = PeerReturnWorkload(dict(h,index_keep_prefix_tile=keep,index_keep_query_pairs=reuse),
                                   M,512,True)
            w.s.context = dict(layer_id=2,iteration_id=1)
            w.attention(0,w.s.join('fixture.initial',[]),2,32,False)
            runs.append(w)
        control,candidate,paired = runs
        for counter in ('read_bytes','write_bytes'):
            self.assertEqual(control.direct_hbm.stats[counter],candidate.direct_hbm.stats[counter])
        read,tail = [e for e in candidate.s.events if e['op_name']=='index.score.read'
                     and e['resource'].endswith('/Core 0/SRAM')]
        key_bytes = 4*448*128*2
        query_bytes = 32*32*128*2*(448//64)
        self.assertEqual(read['index_key_loads_per_tile'],4)
        self.assertEqual(read['index_key_bytes_per_core'],key_bytes)
        self.assertEqual(read['index_query_bytes_per_core'],query_bytes)
        self.assertEqual(read['bytes'],key_bytes+query_bytes)
        self.assertEqual(tail['bytes'],32*64*128*2)
        self.assertNotIn('index_key_loads_per_tile',tail)
        self.assertEqual(control.ledger['index.score']['FLOPs'],
                         candidate.ledger['index.score']['FLOPs'])
        self.assertEqual(control.ledger['index.final_merge_topk'],
                         candidate.ledger['index.final_merge_topk'])
        pair_read,pair_tail = [e for e in paired.s.events if e['op_name']=='index.score.read'
                              and e['resource'].endswith('/Core 0/SRAM')]
        pair_q = 32*32*128*2*4
        self.assertEqual(pair_read['bytes'],key_bytes+pair_q)
        self.assertEqual(pair_read['index_query_cellreg_bytes'],229376)
        self.assertEqual(pair_tail['bytes'],tail['bytes'])
        self.assertNotIn('index_query_key_window',pair_tail)
        self.assertEqual(paired.index_score_bytes['retained_query_sram_saved'],(query_bytes-pair_q)*128)
        for counter in ('read_bytes','write_bytes'):
            self.assertEqual(candidate.direct_hbm.stats[counter],paired.direct_hbm.stats[counter])
        self.assertEqual(candidate.ledger['index.score']['FLOPs'],paired.ledger['index.score']['FLOPs'])
        self.assertEqual(candidate.ledger['index.final_merge_topk'],paired.ledger['index.final_merge_topk'])

    def test_mx_prefix_keeps_fp4_scales_and_leaves_mixed_tail_in_bf16(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 index_reuse_private_history=True,index_hierarchical_topk=True,
                 index_implicit_positions=True,index_prefetch_immutable=True,
                 index_query_overlap_compression=True,index_early_prefix_score=True,
                 index_keep_prefix_tile=True,index_keep_query_pairs=True,
                 ssm_vector=dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45))
        runs = []
        for enabled,mx_tail in ((False,False),(True,False),(True,True)):
            w = PeerReturnWorkload(dict(h,index_mx_prefix=enabled,nohbm_index_mx_tail=mx_tail),M,512,True)
            w.s.context = dict(layer_id=2,iteration_id=1)
            done = w.attention(0,w.s.join('fixture.initial',[]),2,32,False)
            self.assertLessEqual(max(w.s.free.values()),done.end)
            runs.append(w)
        base,mx,mx_all = runs
        events = mx.s.events
        by_id = {e['event_id']:e for e in events}

        def ancestors(event):
            visited = set()
            todo = list(event['dependency_ids'])
            while todo:
                eid = todo.pop()
                if eid not in visited:
                    visited.add(eid)
                    todo.extend(by_id[eid]['dependency_ids'])
            return visited

        early,tail = [e for e in events if e['op_name']=='index.score'
                      and e['resource'].endswith('/Core 0/Cube')]
        base_early = next(e for e in base.s.events if e['op_name']=='index.score'
                          and e['resource'].endswith('/Core 0/Cube'))
        self.assertEqual((early['dtype'],tail['dtype']),('mxfp8','bf16'))
        self.assertEqual((early['index_key_count_per_core'],tail['index_key_first_per_core']),(448,448))
        self.assertEqual(early['index_query_loads'],3)
        self.assertEqual(early['index_queries_per_pe_window'],4)
        self.assertEqual(early['index_query_cellreg_bytes'],140544)
        self.assertEqual(early['active_ticks']-1280,(base_early['active_ticks']-640+1)//2)
        read, = [by_id[i] for i in early['dependency_ids']]
        self.assertEqual(read['bytes'],8*448*132+32*32*132*3)
        mx_ready = next(e for e in events if e['op_name']=='index.mx_queries_visible')
        appended = next(e for e in events if e['op_name']=='kv.append_visible')
        self.assertIn(mx_ready['event_id'],ancestors(early))
        self.assertNotIn(appended['event_id'],ancestors(early))
        self.assertIn(appended['event_id'],ancestors(tail))
        self.assertEqual(mx.ledger['index.score']['FLOPs'],base.ledger['index.score']['FLOPs'])
        self.assertEqual(mx.ledger['index.final_merge_topk'],base.ledger['index.final_merge_topk'])
        for counter in ('read_bytes','write_bytes'):
            self.assertEqual(mx.direct_hbm.stats[counter],base.direct_hbm.stats[counter])

        all_events = mx_all.s.events
        self.assertNotIn('index.query_mx_to_bf16',mx_all.ledger)
        full_tail = next(e for e in all_events if e['op_name']=='index.score'
                         and e['index_score_scope']=='private_tail_tiles'
                         and e['resource'].endswith('/Core 0/Cube'))
        self.assertEqual(full_tail['dtype'],'mxfp8')
        self.assertEqual(full_tail['index_key_count_per_core'],64)
        self.assertGreaterEqual(full_tail['start_tick'],
                                max(e['end_tick'] for e in all_events if e['op_name'] in (
                                    'index.private_fp4_widen.writeback','index.prefix_tail_fp4_widen.writeback')))
        self.assertEqual(mx_all.ledger['index.score']['FLOPs'],mx.ledger['index.score']['FLOPs'])
        self.assertEqual(mx_all.ledger['index.final_merge_topk'],mx.ledger['index.final_merge_topk'])

    def test_streamed_kv_waits_for_only_the_selected_query_and_shared_history(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 swa_verify_reuse=True,swa_prefetch_history=True,
                 ssm_vector=dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45))
        runs = []
        for enabled in (False,True):
            w = PeerReturnWorkload(dict(h,attention_stream_kv_queries=enabled),M,512,True)
            s = w.s
            s.context = dict(layer_id=2,iteration_id=1)
            done = w.attention(0,s.join('fixture.initial',[]),2,32,False)
            self.assertLessEqual(max(s.free.values()),done.end)
            runs.append(w)
        base,streamed = runs
        self.assertEqual(base.direct_hbm.stats['read_bytes'],streamed.direct_hbm.stats['read_bytes'])
        for name in ('attention.qk','attention.av','attention.kv_unpack_scale','index.score'):
            for field in ('FLOPs','logical_bytes'):
                self.assertEqual(base.ledger[name][field],streamed.ledger[name][field])
        by_id = {e['event_id']:e for e in streamed.s.events}

        def ends(query):
            return {e['event_id'] for e in streamed.s.events
                    if e['op_name']=='attention.kv_unpack_scale.writeback'
                    and e.get('attention_local_query')==query}

        for q in (0,1):
            reads = [e for e in streamed.s.events if e['op_name']=='attention.qk.read'
                     and e.get('attention_local_query')==q]
            for e in reads:
                joined, = [by_id[i] for i in e['dependency_ids']
                           if by_id[i]['op_name']=='attention.swa_and_selected_visible']
                kv = [by_id[i] for i in joined['dependency_ids']
                      if by_id[i]['op_name']=='attention.kv_unpack_scale.all_shards']
                inputs = {i for dep in kv for i in dep['dependency_ids']}
                self.assertTrue(inputs & ends(0))
                self.assertEqual(bool(inputs & ends(1)),q==1)

    def test_mhc_sharded_fp32_square_sums_use_the_whole_residual(self):
        rng = np.random.default_rng(1017)
        x = bf16_round(rng.standard_normal((19,4*5120)).astype(np.float32))
        partials = [np.sum(a*a,axis=1,dtype=np.float32) for a in np.split(x,128,axis=1)]
        approx = 1/np.sqrt(np.sum(partials,axis=0,dtype=np.float32)/x.shape[1]+1e-6)
        expected = 1/np.sqrt(np.square(x,dtype=np.float64).mean(axis=1)+1e-6)
        np.testing.assert_allclose(approx,expected,rtol=3e-7,atol=0)

    def test_compression_projection_reduces_both_die_local_matrices_before_kv_append(self):
        settings = dict(H,combine_tile_rows=32,kv_compression_split_k=True,
                        index_prefix_merge=True,index_full_scan_two_banks=True,
                        index_query_overlap_compression=True)
        w = PeerReturnWorkload(settings,M,512,True)
        s = w.s
        s.context = dict(layer_id=2,iteration_id=1)
        finish = w.attention(0,s.join('start',[]),2,64,False)

        def stage(name, tile):
            return [e for e in s.events if e['op_name']==name and e.get('query_tile')==tile]

        for wave in range(2):
            inputs = stage('kv.compression.input_multicast',wave)
            self.assertEqual({e['modeled_link'][0]//40 for e in inputs},set(range(4)))
            self.assertTrue(all(a//40==b//40 for a,b in (e['modeled_link'] for e in inputs)))
            for name,parts in (('kv.compression',3),('kv.compression_gate',4)):
                matrices = stage(name,wave)
                self.assertEqual(len(matrices),32)
                self.assertEqual(sum(e['FLOPs'] for e in matrices),2*32*5120*512)
                writes = stage(name+'.partial_write',wave)
                self.assertEqual(sum(e['bytes'] for e in writes),parts*32*512*4)
                self.assertEqual(len({e['staging_offset_bytes'] for e in writes}),parts)
            reductions = stage('kv.compression.partial_reduce',wave)+stage('kv.compression_gate.partial_reduce',wave)
            self.assertEqual(sum(e['FLOPs'] for e in reductions),2*3*32*512)
            pool = stage('kv.pool_norm_quant',wave)
            write, = stage('kv.packed_append.hbm',wave)
            key_read, = stage('index.private_or_candidate_read.hbm',wave)
            self.assertEqual(len(pool),8)
            self.assertLessEqual(max(e['end_tick'] for e in reductions),min(e['start_tick'] for e in pool))
            self.assertLessEqual(max(e['end_tick'] for e in pool),write['start_tick'])
            self.assertEqual(write['bytes'],16*356)
            self.assertLessEqual(write['end_tick'],key_read['start_tick'])
        self.assertIn('20.compress',w.weights)
        self.assertLessEqual(max(s.free.values()),finish.end)

    def test_index_and_swa_prefetch_preserve_version_dependencies_and_byte_counts(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 index_hierarchical_topk=True,index_implicit_positions=True,swa_verify_reuse=True,
                 index_reuse_private_history=True,kv_split_compression_gate=True,
                 index_query_overlap_compression=True,
                 ssm_vector=dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45))

        def one_wave(layer, **flags):
            w = PeerReturnWorkload(dict(h,**flags),M,512,True)
            s = w.s
            s.context = dict(layer_id=layer,iteration_id=1)
            valid = s.event('fixture.previous_layer','fixture/previous',ticks=4000)
            done = w.attention(0,valid,layer,32,False)
            self.assertLessEqual(max(s.free.values()),done.end)
            return w

        def op(w, name):
            return [e for e in w.s.events if e['op_name']==name]

        for layer in (2,20):
            with self.subTest(layer=layer):
                base = one_wave(layer)
                work = one_wave(layer,index_prefetch_immutable=True,swa_prefetch_history=True)
                prefix = 126976//M['compress_ratios'][layer]
                layout = work.full_scan_layouts[layer]
                self.assertLessEqual(layout['workspace_used'],layout['workspace_capacity'])
                self.assertEqual(sum(e['bytes'] for e in op(work,'index.prefix_staging_write')),prefix*68)
                widen = [e for e in op(work,'index.query_key_dequant')
                         if e.get('index_key_scope')=='immutable_prefix']
                self.assertEqual(len(widen),128)
                self.assertLess(max(e['end_tick'] for e in widen),
                                max(e['end_tick'] for e in op(work,'index.query_projection')))
                kv_visible, = op(work,'kv.append_visible')
                private, = op(work,'index.private_or_candidate_read.hbm')
                self.assertGreaterEqual(private['start_tick'],kv_visible['end_tick'])
                self.assertIn(kv_visible['event_id'],private['dependency_ids'])
                old_reads = op(work,'attention.swa_history_prefetch.hbm')
                chosen = op(work,'index.final_merge_topk')
                selected = op(work,'attention.kv_working_set_read.hbm')
                self.assertEqual(len(old_reads),len(selected))
                self.assertLess(max(e['end_tick'] for e in old_reads),
                                min(e['start_tick'] for e in chosen))
                self.assertGreaterEqual(min(e['start_tick'] for e in selected),
                                        max(e['end_tick'] for e in chosen))
                swa, = op(work,'attention.swa_append.hbm')
                self.assertGreaterEqual(swa['start_tick'],max(e['end_tick'] for e in old_reads))
                for name in ('read_bytes','write_bytes'):
                    self.assertEqual(base.direct_hbm.stats[name],work.direct_hbm.stats[name])
                for name in ('index.score','index.final_merge_topk','index.query_key_dequant','attention.kv_unpack_scale'):
                    for count in ('FLOPs','logical_bytes'):
                        self.assertEqual(base.ledger[name][count],work.ledger[name][count])

    def test_hierarchical_topk_keeps_ties_and_unsigned_indices(self):
        rng = np.random.default_rng(1017)
        for positions in (65536, 131072):
            indices = np.arange(positions, dtype=np.uint32)
            for scores in (
                np.zeros(positions, dtype=np.float32),
                rng.integers(-8, 9, size=positions).astype(np.float32),
                rng.standard_normal(positions, dtype=np.float32),
            ):
                def topk(ids):
                    return ids[np.lexsort((ids, -scores[ids]))[:512]]

                per_core = np.array([topk(part) for part in np.split(indices, 128)])
                per_die = [topk(part.ravel()) for part in np.split(per_core, 4)]
                np.testing.assert_array_equal(topk(np.concatenate(per_die)), topk(indices))
                if positions == 65536:
                    # Each source shard has exactly k scores. Preserve natural
                    # score order, recovering positions at the Die reducer.
                    offsets = np.arange(512, dtype=np.uint32)
                    implicit = [topk((s[:,None]*512+offsets).ravel())
                                for s in np.split(np.arange(128,dtype=np.uint32),4)]
                    np.testing.assert_array_equal(implicit,per_die)

    def test_complete_index_shard_transports_scores_and_keeps_oversized_shard_topk(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 index_hierarchical_topk=True,index_implicit_positions=True)
        for layer,record_bytes in ((2,4),(20,8)):
            w = PeerReturnWorkload(h,M,512,True)
            s = w.s
            s.context = dict(layer_id=layer,iteration_id=1)
            finish = w.attention(0,s.join('initial',[]),layer,32,False)
            score = [e for e in s.events if e['op_name']=='index.score.writeback']
            local = [e for e in s.events if e['op_name']=='index.local_topk.writeback']
            stores = [e for e in s.events if e['op_name']=='index.merge_workspace_write.hbm']
            reducers = [e for e in s.events if e['op_name']=='index.die_merge_topk']
            self.assertTrue(score and reducers)
            self.assertEqual(bool(local),layer==20)
            self.assertEqual(sum(e['bytes'] for e in stores),32*128*512*record_bytes)
            self.assertTrue(all(e['input_record_bytes']==record_bytes for e in reducers))
            self.assertGreaterEqual(stores[0]['ready_tick'],max(e['end_tick'] for e in local or score))
            self.assertLessEqual(max(s.free.values()),finish.end)

    def test_private_history_reuse_and_gate_parallelism_preserve_kv_visibility(self):
        h = dict(H, combine_tile_rows=32, index_prefix_merge=True, index_full_scan_two_banks=True,
                 index_hierarchical_topk=True, index_implicit_positions=True)
        runs = []
        for optimized in (False, True):
            settings = dict(h, index_reuse_private_history=optimized,
                            kv_split_compression_gate=optimized,
                            index_query_overlap_compression=optimized)
            w = PeerReturnWorkload(settings, M, 512, True)
            s = w.s
            s.context = dict(layer_id=2, iteration_id=1)
            finish = w.attention(0, s.join('initial', []), 2, 32, False)
            self.assertLessEqual(max(s.free.values()), finish.end)
            runs.append(w)

        baseline, work = runs
        events = work.s.events
        by_id = {e['event_id']: e for e in events}

        def stage(name):
            return [e for e in events if e['op_name'] == name]

        def ancestors(event):
            stack = list(event['dependency_ids'])
            seen = set()
            while stack:
                event_id = stack.pop()
                if event_id not in seen:
                    seen.add(event_id)
                    stack.extend(by_id[event_id]['dependency_ids'])
            return seen

        append, = stage('kv.append_visible')
        query = stage('index.query_projection.read')
        private, = stage('index.private_or_candidate_read.hbm')
        self.assertTrue(query)
        self.assertNotIn(append['event_id'], ancestors(query[0]))
        self.assertIn(append['event_id'], ancestors(private))
        self.assertLessEqual(append['end_tick'], private['start_tick'])
        self.assertEqual(private['bytes'], 8 * 2048 * 68)
        self.assertEqual(work.index_score_bytes['private_history_rows_saved'], 24 * 2048)
        previous_private, = (e for e in baseline.s.events
                             if e['op_name'] == 'index.private_or_candidate_read.hbm')
        self.assertEqual(previous_private['bytes'] - private['bytes'], 24 * 2048 * 68)
        self.assertEqual(baseline.direct_hbm.stats['write_bytes'], work.direct_hbm.stats['write_bytes'])
        for name in ('kv.compression', 'kv.compression_gate', 'index.score', 'index.final_merge_topk'):
            self.assertEqual(baseline.ledger[name]['FLOPs'], work.ledger[name]['FLOPs'])

        self.assertEqual(tuple(x['core'] for x in work.weights['2.compress_gate']['shards']), GROUPS[0][8:])
        for name in ('kv.compression_gate.k_reduce.writeback', 'kv.compression_gate_shard_read',
                     'kv.compression_gate_shard_write'):
            self.assertEqual([e['bytes'] for e in stage(name)], [32 * 64 * 4] * 8)
        gate_ready, = stage('kv.compression_gate_shards_visible')
        pool = stage('kv.pool_norm_quant.read')
        self.assertTrue(pool)
        self.assertTrue(all(gate_ready['event_id'] in e['dependency_ids'] for e in pool))
        self.assertLessEqual(max(c['total'] for c in work.memory['per_core']), h['sram_bytes_per_core'])

    def test_output_k_shards_keep_all_products_and_one_final_bf16_round(self):
        rng = np.random.default_rng(1017)
        activations = bf16_round(rng.normal(size=(4, 8192)).astype(np.float32))
        # Finite, nonzero E4M3 values. Vary signs, mantissas and exponents.
        mantissa = 1 + rng.integers(0, 8, size=(8192, 96)).astype(np.float32) / 8
        weights = np.ldexp(mantissa, rng.integers(-5, 5, size=mantissa.shape, dtype=np.int32))
        weights *= rng.choice(np.array([-1, 1], dtype=np.float32), size=weights.shape)
        golden = activations.astype(np.float64) @ weights.astype(np.float64)
        sum_abs = np.abs(activations.astype(np.float64)) @ np.abs(weights.astype(np.float64))
        parts = [a @ b for a, b in zip(np.split(activations, 8, axis=1), np.split(weights, 8, axis=0))]
        # FP32 roundoff bound for a length-1024 subtotal and the final 8-term sum.
        u = 2.0**-24
        gamma = (1024+8) * u / (1-(1024+8)*u)
        for values in (parts, [parts[g]+parts[g+1] for g in range(0,8,2)]):
            reduced = np.sum(values, axis=0, dtype=np.float32)
            np.testing.assert_array_less(np.abs(reduced.astype(np.float64)-golden), gamma*sum_abs)
            result = bf16_round(reduced)
            half_bf16_ulp = np.ldexp(np.ones_like(golden), np.frexp(np.abs(reduced))[1]-9)
            np.testing.assert_array_less(np.abs(result.astype(np.float64)-golden),
                                         gamma*sum_abs + half_bf16_ulp + np.finfo(np.float32).tiny)

    def test_projection_reduces_at_each_residual_column_owner(self):
        h = dict(H, combine_tile_rows=32, attention_wo_b_split_k=True,
                 attention_owner_projection=True)
        work = PeerReturnWorkload(h, M, 512, True)
        work.s.context = {'iteration_id': 1, 'layer_id': 0}
        final = work.attention(0, work.s.join('initial', []), 0, 32, False)
        events = work.s.events

        def stage(name):
            return [e for e in events if e['op_name'] == name]

        writes = stage('attention.wo_b_partial_reduce.writeback')
        read = stage('attention.wo_b_partial_read.hbm')[0]
        self.assertEqual(read['endpoint_count'], 128)
        self.assertEqual(read['bytes'], 32*5120*8*4)
        self.assertEqual(len(writes), 128)
        self.assertTrue(all(e['bytes'] == 32*40*2 and e['owner_column_count'] == 40
                            for e in writes))
        self.assertEqual({int(e['resource'].split('/Core ')[1].split('/')[0]) for e in writes},
                         set(MAIN))
        self.assertFalse(any(e['op_name'].startswith('attention.hidden_allgather') for e in events))
        posts = stage('mHC.attn_post.read')
        self.assertTrue(posts)
        self.assertGreaterEqual(min(e['ready_tick'] for e in posts),max(e['end_tick'] for e in writes))
        self.assertLessEqual(max(work.s.free.values()),final.end)

    def test_two_reductions_model_real_producers_and_hbm_bytes(self):
        h = dict(H, combine_tile_rows=32, index_prefix_merge=True, index_full_scan_two_banks=True,
                 index_hierarchical_topk=True, attention_wo_b_split_k=True)
        w = PeerReturnWorkload(h, M, 512, True)
        s = w.s
        s.context = {'layer_id': 2, 'iteration_id': 1}
        done = w.attention(0, s.join('initial', []), 2, 32, False)
        def events(name):
            return [e for e in s.events if e['op_name'] == name]
        local = events('index.local_topk.writeback')
        self.assertEqual(sum(e['bytes'] for e in local), 32*128*512*8)
        self.assertEqual(len(events('index.die_merge_topk')), 128)
        final = events('index.final_merge_topk.writeback')
        self.assertEqual(sum(e['bytes'] for e in final), 32*512*8)
        self.assertFalse(events('index.candidate_merge_topk'))
        self.assertTrue(events('index.die_topk_gather'))
        self.assertEqual(len(events('attention.wo_b')), 128)
        self.assertFalse(events('attention.output_groups_allgather.gather'))
        projection = [w.weights[f'2.wo_b.{g}'] for g in range(8)]
        for g, group in enumerate(projection):
            self.assertEqual(tuple(s['core'] for s in group['shards']), GROUPS[g])
            self.assertEqual({s['k_range'] for s in group['shards']}, {(g*1024, 1024)})
            cols = [col for shard in group['shards'] for col, _, _ in shard['columns']]
            self.assertEqual(sorted(cols), list(range(0, 5120, 64)))
        for suffix in ('write.hbm', 'read.hbm'):
            wave = events('attention.wo_b_partial_' + suffix)
            self.assertEqual(len(wave), 1)
            self.assertEqual(wave[0]['bytes'], 32*5120*8*4)
            self.assertEqual(wave[0]['buffer_offset_bytes'], 0)
        self.assertEqual(sum(e['bytes'] for e in events('attention.wo_b_partial_reduce.writeback')),
                         32*5120*2)
        self.assertLessEqual(w.memory['per_card_hbm_bytes'], h['hbm_bytes_per_card'])
        self.assertLessEqual(max(c['total'] for c in w.memory['per_core']), h['sram_bytes_per_core'])
        self.assertLessEqual(max(s.free.values()), done.end)
        by_id = {}
        for e in s.events:
            self.assertLessEqual(e['ready_tick'], e['start_tick'])
            self.assertTrue(all(by_id[d] <= e['ready_tick'] for d in e['dependency_ids']))
            by_id[e['event_id']] = e['end_tick']
