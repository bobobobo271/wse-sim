"""Boundary tests for full-layout no-HBM placement and versioned reuse."""
from collections import Counter
import unittest

from wse_sim.engine.scheduler import Done
from wse_sim.model.attention_dataflow import (attention_bank_layout, swa_verification_layout,
    row_partitions, candidate_layout, full_scan_index_layout)
from wse_sim.model.storage import (BANKS, GROUPS, LayerWeights, NoHBMWorkload, SramBacking,
                              SWA_ROW_BYTES, SWA_RING_ROWS, PAGE, layer_scratch)
from wse_sim.model.selected_kv_cache import CachedSelection, SelectedKVCache
from wse_sim.model.attention_reductions import hierarchical_index_merge
from wse_sim.model.mapping import MAIN
from tests import test_nohbm_services as fixtures


class ReuseTest(unittest.TestCase):
    def fixture(self):
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s = fixtures.NoHBMServices().scheduler(True, ring_multicast=True,
              reuse_index_groups=True, nohbm_die_selected_kv=True)
        w.h,w.b,w.m,w.iteration = w.s.hw,64,fixtures.MODEL,0
        w.backing = SramBacking(w.s)
        w.s.direct_read = w.backing.read
        return w

    def test_scratch_growth(self):
        tensors = [(name,dict(shards=[dict(bytes=n*PAGE,core=0)]))
                   for name,n in (("5.a",2),("5.b",2),("5.c",1))]
        self.assertEqual(layer_scratch(tensors,[dict(total=0)],5*PAGE,{0:2*PAGE}),{0:2*PAGE})
        with self.assertRaises(ValueError):
            layer_scratch(tensors,[dict(total=0)],4*PAGE,{0:2*PAGE})

    def test_layer_weight_hit_and_last_reader(self):
        w = self.fixture()
        cache = LayerWeights(w.s,w.backing,{1:PAGE},{1:2*PAGE})
        def shard(offset):
            return [dict(core=1,storage_core=2,offset=offset,bytes=200)]
        a = cache.acquire(0,"5.a",shard(0),"a")
        cache.release(0,shard(0),Done(1,1000000))
        self.assertEqual(a,cache.acquire(0,"5.a",shard(0),"a"))
        cache.release(0,shard(0),Done(2,500000))
        cache.acquire(0,"5.b",shard(PAGE),"b")
        self.assertEqual(cache.blocks[0,1]["used"],2*PAGE)
        with self.assertRaises(ValueError):
            cache.acquire(0,"5.c",shard(2*PAGE),"c")
        self.assertGreater(cache.acquire(0,"6.a",shard(0),"a").end,1000000)
        self.assertEqual(w.backing.stats["dense_weights_read_bytes"],600)
        self.assertEqual(w.backing.stats["dense_weights_reused_bytes"],200)

    def test_prefetch_consumed_once_before_recycling(self):
        w = self.fixture()
        cache = LayerWeights(w.s,w.backing,{1:PAGE},{1:PAGE})
        shards = [dict(core=1,storage_core=2,offset=0,bytes=200)]
        done = cache.acquire(0,"5.a",shards,"a",prefetch=True)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            cache.acquire(0,"5.a",shards,"a",prefetch=True)
        with self.assertRaisesRegex(ValueError,"unconsumed"):
            cache.acquire(0,"6.a",shards,"a")
        for _ in range(2):
            self.assertEqual(cache.acquire(0,"5.a",shards,"a"),done)
        for counter in ("prefetch_bytes","prefetch_used_bytes","reused_bytes","read_bytes"):
            self.assertEqual(w.backing.stats["dense_weights_"+counter],200)

    def test_cached_attention_endpoints_match_lane_order(self):
        from wse_sim.model.attention import _attention_messages
        from wse_sim.model.attention_dataflow import output_exchange, projection_exchange
        from wse_sim.engine.topology import router
        for card in (0,17,63):
            for cores in (GROUPS[0],GROUPS[-1]):
                for rows in (12,30,32):
                    for output,exchange in ((False,projection_exchange),(True,output_exchange)):
                        expected = tuple((router(card,cores[a]),router(card,cores[b]),n)
                                         for a,b,n in exchange(rows))
                        self.assertEqual(_attention_messages(card,tuple(cores),rows,output),expected)

    def test_balanced_die_projection(self):
        from wse_sim.model.attention_reductions import die_projection_columns, die_projection_groups
        workers = die_projection_groups()
        self.assertEqual([len(group) for group in workers],[32]*4)
        self.assertCountEqual([core for group in workers for core in group],MAIN)
        for group in workers:
            self.assertEqual(len({core//34 for core in group}),1)
        columns = die_projection_columns()
        self.assertEqual(len(columns),32)
        self.assertEqual([sum(valid for _,valid,_ in spans) for spans in columns],[160]*32)
        self.assertEqual([col for spans in columns for first,n,width in spans
                          for col in range(first,first+n)],list(range(5120)))
        self.assertTrue(all(width==valid for spans in columns for _,valid,width in spans))

    def test_weight_packet_drain_is_local_only_in_late_layers(self):
        for layer in (5,25,41):
            w = self.fixture()
            w.h.update(weight_chunk_bytes=32768,independent_weight_packets=True)
            w.s.context['reservation_frontier_tick'] = 1000000
            cache = LayerWeights(w.s,w.backing,{1:PAGE,2:2*PAGE},{1:PAGE,2:PAGE})
            shards = [dict(core=i,storage_core=i+2,offset=0,bytes=PAGE) for i in (1,2)]
            cache.acquire(0,f'{layer-1}.a',shards,'prev')
            cache.release(0,shards[:1],Done(-1,2**33))
            cache.release(0,shards[1:],Done(-1,20000))
            copy, waits = w.backing.copy, {}
            def capture(card,moves,deps,name,region,**meta):
                waits[moves[0][1]] = max(d.end for d in deps)
                return copy(card,moves,deps,name,region,**meta)
            w.backing.copy = capture
            key = f'{layer}.b'
            ready = cache.acquire(0,key,shards,'next',prefetch=True)
            self.assertEqual(waits,{1:2**33,2:1000000 if layer==25 else 2**33})
            self.assertGreater(ready.end,2**33)
            with self.assertRaisesRegex(ValueError,'unconsumed'):
                cache.acquire(0,f'{layer+1}.a',shards,'bad')
            for _ in range(2):
                self.assertEqual(cache.acquire(0,key,shards,'consume').end,ready.end)
            self.assertTrue(all(not b['pending'] for b in cache.blocks.values()))
            for counter,volume in [('prefetch',2),('prefetch_used',2),('reused',2),('read',4)]:
                self.assertEqual(w.backing.stats[f'dense_weights_{counter}_bytes'],volume*PAGE)

    def test_weight_packet_tail_and_visibility(self):
        w = self.fixture()
        w.h['weight_chunk_bytes'] = 32768
        cache = LayerWeights(w.s,w.backing,{1:PAGE,2:2*PAGE},{1:131072,2:131072})
        shards = [dict(core=1,storage_core=3,offset=PAGE,bytes=70000),
                  dict(core=2,storage_core=4,offset=0,bytes=4096)]
        copy = w.backing.copy
        seen = []
        def capture(card,moves,deps,name,region,**meta):
            (src,dst,size), = moves
            done = copy(card,moves,deps,name,region,**meta)
            seen.append((dst,size,meta['source_offsets_by_destination'][dst],
                         meta['destination_offsets'][dst],done.end))
            return done
        w.backing.copy = capture
        ready = cache.acquire(0,"5.a",shards,"a")
        self.assertEqual([r[:4] for r in seen],[
            (1,32768,PAGE,PAGE),(2,4096,0,2*PAGE),
            (1,32768,PAGE+32768,PAGE+32768),(1,4464,PAGE+65536,PAGE+65536)])
        self.assertEqual(ready.end,max(r[-1] for r in seen))
        self.assertEqual(cache.acquire(0,"5.a",shards,"a").end,ready.end)
        self.assertEqual(w.backing.stats["dense_weights_read_bytes"],74096)
        cache.release(0,shards,Done(-1,2**33))
        cache.acquire(0,"6.a",shards,"a")
        self.assertEqual(len(seen),8)
        self.assertGreater(min(r[-1] for r in seen[4:]),2**33)

    def test_engram_handoff_all_groups_and_iterations(self):
        w = self.fixture()
        w.h['nohbm_kv_reuse_engram_sram'] = True
        w.attention_layout,w.allocations = attention_bank_layout(),[]
        w.memory = dict(per_core=[dict(total=0) for _ in range(136)],per_card_sram_bytes=0,
                        engram_projection_sram=dict(bytes_per_core=1622016,offsets={}))
        cache = SelectedKVCache(w,groups=tuple(range(8)),max_waves=3,wave_ids=(0,5,7))
        self.assertEqual(cache.release_to_engram(0,0,1),())
        for iteration,layer,prior in [(0,14,13),(1,1,39)]:
            with self.assertRaisesRegex(ValueError,'missing last reader'):
                cache.release_to_engram(0,iteration,layer)
            readers = tuple(Done(-1,10+g) for g in range(8))
            for g,done in enumerate(readers):
                cache.entries[0,0,g] = CachedSelection(cache.version(0,prior,0),(),done)
            self.assertEqual(cache.release_to_engram(0,iteration,layer),readers)
        cache.engram_release[0] = Done(-1,55)
        self.assertEqual(cache.wait_for_engram(0,14,0),[cache.engram_release[0]])
        self.assertEqual(cache.wait_for_engram(0,14,160),[])

    def test_swa_read_and_append(self):
        w = self.fixture()
        w.s.context["layer_id"] = 39
        w.backing.allocations["swa"] = dict.fromkeys(BANKS,43*4*SWA_RING_ROWS*SWA_ROW_BYTES)
        layout = {lane:swa_verification_layout(dict(first=2*lane,rows=2),224) for lane in range(16)}
        visible = w.multicast_ring(0,224,39,layout,Done(-1,0),0)
        stats = w.backing.stats
        self.assertEqual(stats["swa_read_bytes"],8*128*SWA_ROW_BYTES)
        written = 8*8*(126+128)*SWA_ROW_BYTES
        self.assertEqual(stats["swa_destination_write_bytes"],written)
        w.store_from(0,32*SWA_ROW_BYTES,visible,"attention.swa_append",w.swa_sources(32),query_tile=7)
        self.assertEqual(stats["swa_destination_write_bytes"],written+32*SWA_ROW_BYTES)
        self.assertEqual(len(set((bank,offset) for first in range(0,64,8)
                                   for bank,offset in w.ring_offsets(39,first).items())),64)

    def test_packed_handoff_waits_for_every_reader_on_the_reused_bank(self):
        from tests.test_attention_moe_overlap import make_workload
        w = make_workload(batch=2048,no_hbm=True,swa_verify_reuse=True,
                          swa_prefetch_history=True,kv_handoff='packed',
                          nohbm_early_selected_kv=True,expert_balanced_columns=True)
        w.packed_selection_slots = {i:i for i in range(3)}
        s = w.s
        s.context['layer_id'] = 3
        # Use real M32 attention and a fixed retained version. The separate
        # version test below checks the physical delivery and old readers.
        def select(card,parts,first,layer,deps,**meta):
            return (s.join('fixture.packed',deps),)*len(GROUPS)
        w.selected_delivery = select
        w.attention(0,s.join('fixture.initial',[]),3,96,False)
        releases = [e for e in s.events if e['op_name']=='attention.kv_fields_released']
        deliveries = [e for e in s.events if e['op_name']=='fixture.packed']
        self.assertEqual([e['attention_buffer_bank'] for e in releases],[0,1,0])
        self.assertEqual(len(deliveries),3)
        self.assertEqual(deliveries[2]['dependency_ids'],[releases[0]['event_id']])
        for wave,release in enumerate(releases):
            groups = [e for e in s.events if e['op_name']=='attention.row_outputs'
                      and e['query_tile']==wave]
            self.assertEqual(len(groups),8)
            self.assertEqual(release['dependency_ids'],[e['event_id'] for e in groups])
            self.assertEqual(release['end_tick'],max(e['end_tick'] for e in groups))

    def test_request_multicast_uses_disjoint_sources_only_on_reuse(self):
        layout = {lane:swa_verification_layout(dict(first=2*lane,rows=2),224) for lane in range(16)}
        for layer,expected in ((5,0),(8,0),(9,2),(36,0),(39,2)):
            w = self.fixture()
            w.h['request_rings'] = True
            w.backing.allocations['swa'] = dict.fromkeys(BANKS,43*4*SWA_RING_ROWS*SWA_ROW_BYTES)
            w.s.context['layer_id'] = layer
            w.multicast_ring(0,224,layer,layout,Done(-1,0),0)
            joins = [e for e in w.s.events if e['op_name'].endswith('.all_sources_ready')]
            self.assertEqual(len(joins),expected)
            for e in joins:
                self.assertEqual(len(set(e['dependency_ids'])),8)
            self.assertEqual(w.backing.stats['swa_read_bytes'],8*128*SWA_ROW_BYTES)
            self.assertEqual(w.backing.stats['swa_destination_write_bytes'],8*8*254*SWA_ROW_BYTES)

    def selection_fixture(self):
        w = self.fixture()
        w.kv_stats = Counter()
        w.selected_kv_banks = GROUPS[1::2]
        w.selected_kv_offsets = {c:0 for g in w.selected_kv_banks for c in g}
        w.selected_kv_waves,w.packed_readers,w.packed_versions = {},{},{}
        w.packed_selection_slots = {0:0}
        w.memory = dict(die_selected_kv=dict(waves=8,bytes_per_wave_per_core=2*512*288),
                        per_core=[dict(total=0) for _ in range(136)],per_card_sram_bytes=0)
        return w

    def test_refresh_commits_both_queries_before_reuse(self):
        size = 512*288
        for layer,first in ((8,0),(14,32),(20,0),(20,32),(24,0),(36,32)):
            w = self.selection_fixture()
            w.h.update(refresh_kv_pipeline=True,later_kv_fanout=True)
            w.s.context['layer_id'] = layer
            w.packed_readers[0,first] = Done(-1,2**33)
            parts = row_partitions(32)
            visible = w.selected_delivery(0,parts,first,layer,[Done(-1,0)],staging_offset_bytes=2048)
            events = [e for e in w.s.events if 'selected_query_slot' in e and
                      e['op_name'].endswith('.sram_write')]
            self.assertEqual(Counter(e['selected_query_slot'] for e in events),{0:len(events)//2,1:len(events)//2})
            for e in events:
                shift = e['selected_query_slot']*size
                if not first:
                    self.assertGreaterEqual(e['start_tick'],2**33)
                    self.assertEqual(set(e['selected_offsets'].values()),{shift})
                if layer!=20 or first:
                    self.assertEqual(e['staging_offset_bytes'],2048+shift)
            if not first:
                committed = w.selected_kv_waves[0,0,0][1]
                self.assertEqual(committed.end,max(e['end_tick'] for e in events))
                reused = w.selected_delivery(0,parts,0,layer+1,[Done(-1,0)])
                self.assertGreaterEqual(min(d.end for d in reused),committed.end)
            if layer!=20 or first:
                self.assertEqual([t.end for t in visible[0]],[
                    max(e['end_tick'] for e in events if e['selected_query_slot']==q) for q in range(2)])

    def test_in_place_reuse_keeps_owner_dependencies_and_peer_writes(self):
        for early in (False, True):
            w = self.selection_fixture()
            w.h.update(nohbm_early_selected_kv=early, nohbm_read_retained_kv_in_place=True,
                       nohbm_reused_kv_query_pipeline=True)
            w.s.context['layer_id'] = 20
            parts = row_partitions(32)
            w.selected_delivery(0,parts,0,20,[Done(-1,0)],staging_offset_bytes=2048)
            fill = w.selected_kv_waves[0,0,0][1]
            acquire = Done(-1,fill.end + 500)
            w.s.context['layer_id'] = 21
            mark = len(w.s.events)
            gates = w.selected_delivery(0,parts,0,21,[acquire],staging_offset_bytes=2048)
            self.assertEqual(len(gates),8)
            for group, pair in enumerate(gates):
                self.assertEqual(len(pair),2)
                for gate in pair:
                    if early and group % 2:
                        self.assertEqual(gate.end,acquire.end)
                    else:
                        self.assertGreater(gate.end,acquire.end)
            writes = [e for e in w.s.events[mark:]
                      if e['op_name']=='attention.packed_kv_read_die.sram_write']
            self.assertEqual(sum(e['bytes'] for e in writes), (4 if early else 8)*32*512*288)

    def test_packed_and_expanded_selection_versions(self):
        w = self.selection_fixture()
        parts = [dict(lane=i,rows=2) for i in range(16)]
        w.selected_delivery(0,parts,0,20,[Done(-1,0)])
        with self.assertRaisesRegex(ValueError,"stale"):
            w.selected_delivery(0,parts,0,25,[Done(-1,0)])
        w.packed_readers[0,0] = Done(-1,2**33)
        self.assertGreater(min(t.end for t in w.selected_delivery(0,parts,0,24,[Done(-1,0)])),2**33)
        w.selected_delivery(0,parts,0,25,[Done(-1,0)])
        self.assertEqual(w.packed_versions[0,0],(0,20,24))
        with self.assertRaisesRegex(ValueError,"stale"):
            w.selected_delivery(0,parts,0,29,[Done(-1,0)])
        w.attention_layout,w.allocations = attention_bank_layout(),[]
        cache = SelectedKVCache(w,max_waves=2,wave_ids=(6,7))
        for layer,index in ((20,20),(24,24),(25,24),(28,28),(39,36)):
            self.assertEqual(cache.version(0,layer,192),(0,20,index))
            self.assertEqual(cache.version(1,layer,224),(1,20,index))
            self.assertIsNone(cache.version(0,layer,0))

    def test_short_index_preserves_explicit_ids_and_sizes(self):
        w = self.fixture()
        w.h.update(nohbm_direct_index=True)
        w.s.context.update(layer_id=24,attention_buffer_bank=0)
        calls = {}
        def stage(card,name,deps,flops,traffic,**meta):
            calls[name] = flops,traffic,meta
            return w.s.event(name,'fixture/'+name,deps,ticks=100)
        w.stage = stage
        size = 32*16384*8
        def run():
            return hierarchical_index_merge(w,0,32,Done(-1,500),size,MAIN[:32],
                                            candidates_per_shard=128)
        self.assertGreater(run().end,500)
        work,traffic,meta = calls['index.die_merge_topk']
        self.assertEqual((work,traffic,meta['positions']),(32*16384*12,size,'explicit_uint32'))
        self.assertEqual(calls['index.final_merge_topk'][1],32*4*512*8)
        self.assertEqual(w.backing.stats['index_reduction_destination_write_bytes'],size)
        w.h['core_workspace_bytes'] = 2000000
        with self.assertRaisesRegex(ValueError,'workspace'):
            run()

    def test_draft_ring_complete_triplets_and_tail(self):
        w = self.fixture()
        w.s.context['layer_id'] = 42
        w.kv_stats = Counter()
        w.backing.allocations['swa'] = dict.fromkeys(BANKS,43*4*SWA_RING_ROWS*SWA_ROW_BYTES)
        self.assertEqual(swa_verification_layout(dict(first=2,rows=2),0,positions=3),
                         ((0,2,126),(1,0,128)))
        for first in range(0,192,30):
            rows = min(30,192-first)
            spans = {p['lane']:swa_verification_layout(p,first,positions=3) for p in row_partitions(rows)}
            visible = w.draft_history(0,first,42,spans,Done(-1,0),0)
            append = w.append_draft_ring(0,first,42,rows,list(visible))
            self.assertGreater(append.end,max(t.end for t in visible))
        self.assertEqual(w.kv_stats['draft_history_rows'],64*128)
        self.assertEqual(w.kv_stats['draft_append_rows'],192)
        self.assertEqual(w.kv_stats['draft_delivered_rows'],141312)
        # Same-core appends are direct writes. Count all destinations.
        self.assertEqual(w.backing.stats['swa_destination_write_bytes'],
                         (141312+192)*SWA_ROW_BYTES)

    def test_candidate_ranges_and_capacity(self):
        bank = attention_bank_layout()
        layout = candidate_layout(bank,3854336,7716864)
        for fields in (layout['fields'],layout['workspace']):
            end = 0
            for entry in fields.values():
                self.assertGreaterEqual(entry['offset'],end)
                end = entry['offset']+entry['bytes']
        self.assertEqual(layout['fields']['block_ids']['bytes'],32*16*4)
        self.assertEqual(layout['workspace']['widened']['bytes'],32*64*256)
        with self.assertRaisesRegex(ValueError,'combine'):
            candidate_layout(bank,2*layout['workspace_stride']-1,7716864)
        with self.assertRaisesRegex(ValueError,'staging'):
            candidate_layout(bank,3854336,bank['bank_stride_bytes']+layout['bank_end']-1)

    def test_replica_append_and_two_request_banks(self):
        from wse_sim.model.storage import candidate_replica_layout, append_candidate_keys, gather_candidate_keys
        w = self.fixture()
        layout = candidate_replica_layout()
        w.memory = dict(candidate_replicas=layout)
        self.assertEqual(layout['key_bytes'],(126976+64*4104)*17)
        self.assertEqual(layout['bank_bytes'],layout['request_base']+2*65536)
        self.assertLessEqual(layout['bank_bytes']*16+256*2048*4,256*136*512*8)
        calls = []
        original = w.backing.copy
        def capture(card,moves,deps,name,region,**meta):
            calls.append((name,moves,meta))
            return original(card,moves,deps,name,region,**meta)
        w.backing.copy = capture
        w.s.context.update(layer_id=20)
        for first in range(0,256,32):
            appended = append_candidate_keys(w,0,first,[Done(-1,100)])
        self.assertEqual(calls[-1][2]['replica_row_offsets'][-1],layout['key_bytes']-5*17)
        self.assertEqual(len(set(r for _,_,m in calls for r in m['replica_row_offsets'])),256)
        stats = w.backing.stats
        self.assertEqual(stats['candidate_append_read_bytes'],256*68)
        self.assertEqual(stats['candidate_append_destination_write_bytes'],4*256*68)
        calls.clear()
        for b in range(2):
            w.s.context.update(layer_id=24,attention_buffer_bank=b)
            keys = gather_candidate_keys(w,0,b*32,appended,3997696*b)
            self.assertGreater(keys.end,appended.end)
        self.assertEqual([m['request_offset_bytes'] for n,_,m in calls if n=='index.replica_lookup_ids'],
                         [layout['request_base'],layout['request_base']+65536])
        for _,moves,_ in calls:
            self.assertTrue(all(src//34==dst//34 for src,dst,_ in moves))
        self.assertEqual(stats['candidate_requests_read_bytes'],64*2048*4)
        self.assertEqual(stats['candidate_requests_destination_write_bytes'],4*64*2048*4)
        self.assertEqual(stats['candidate_key_shards_read_bytes'],64*16384*68)
        self.assertEqual(stats['candidate_key_shards_destination_write_bytes'],64*16384*68)
        with self.assertRaises(AssertionError):
            append_candidate_keys(w,0,256,[appended])

    def test_candidate_producer_and_two_consumers(self):
        from wse_sim.model.index_score import retain_candidate_ids, candidate_scores
        w = self.fixture()
        w.h.update(nohbm_direct_index=True,candidate_banks=True)
        w.attention_layout = bank = attention_bank_layout()
        w.memory = dict(candidate_layout=candidate_layout(bank,3854336,7716864))
        w.full_scan_layouts = {20:full_scan_index_layout(bank,4000000,131072,126976)}
        w.index_score_bytes,w.state = Counter(),{}
        w.backing.allocations['candidate_ids'] = dict.fromkeys(BANKS,131072)
        w.backing.allocations['kv_history'] = dict.fromkeys(GROUPS[0],4194304)
        w.weights = {'24.index_q':dict(shards=[dict(core=0,bytes=1,columns=[(0,4096,0)])]),
                     '24.index_weight':dict(shards=[dict(core=0,bytes=1,columns=[(0,32,0)])])}
        def stage(card,name,deps,flops,traffic,**meta):
            return w.s.event(name,'fixture/'+name,deps,ticks=100)
        w.stage = stage
        t = Done(-1,500)
        for b in range(2):
            w.s.context.update(layer_id=20,attention_buffer_bank=b)
            stored = retain_candidate_ids(w,0,b*32,t,t)
            w.s.context['layer_id'] = 24
            local = candidate_scores(w,0,24,t,t,b*32)
            self.assertGreater(local.end,stored.end)
            merged = hierarchical_index_merge(w,0,32,local,32*16384*8,MAIN[:32],
                                               candidates_per_shard=128)
            self.assertGreater(merged.end,local.end)
        self.assertEqual(w.index_score_bytes['candidate_rows'],64*16384)
        self.assertEqual(w.index_score_bytes['candidate_ids_written'],64*2048*4)
        self.assertEqual(w.index_score_bytes['candidate_ids_read'],64*2048*4)
        w.iteration += 1
        with self.assertRaises(AssertionError):
            candidate_scores(w,0,24,t,t,0)

    def test_early_up_preserves_matrix_work(self):
        from tests.test_attention_moe_overlap import make_workload
        runs = []
        for reuse in (False,True):
            w = make_workload(no_hbm=True,moe_early_expert_tile=True,moe_receiver_append=True,
                              expert_decoded_panels=True,expert_balanced_columns=True,early_up_reuse=reuse)
            w.up_panel_cache = {c:dict(base=0,bytes=5120*144*2) for c in GROUPS[1]}
            w.fp8_spools = {}
            w.early_panel_ready[0] = Done(-1,0)
            w.wave_bank_release[0] = release = Done(-1,40_000_000)
            jobs = [dict(rows=32,deps=[Done(-1,100)]) for _ in range(3)]
            w.expert(0,1,96,[release],0,input_jobs=jobs,tile_outputs=[])
            runs.append(w)
        old,new = runs
        self.assertEqual(new.panel_stats['early_up_tiles'],1)
        self.assertLess(new.ledger['expert.up.panel_packed_read']['logical_bytes'],
                        old.ledger['expert.up.panel_packed_read']['logical_bytes'])
        for name in ('gate','up','down'):
            key = 'expert.'+name+'.panel_accumulate'
            self.assertGreater(old.ledger[key]['FLOPs'],0)
            self.assertEqual(new.ledger[key]['FLOPs'],old.ledger[key]['FLOPs'])

    def test_streamed_input_waits_for_consumers_and_preserves_bytes(self):
        from tests.test_attention_moe_overlap import make_workload
        from wse_sim.model.dataflow import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW
        from wse_sim.model.panel_gemm import compact_panel_fields
        def exercise(stream, chunk):
            w = make_workload(no_hbm=True,moe_receiver_append=True,expert_decoded_panels=True,
                              expert_balanced_columns=True,expert_prefetch_panel_weights=True,
                              nohbm_expert_activation_multicast=True,stream_expert_inputs=stream,
                              expert_unpack_rows=chunk)
            w.fp8_spools = {}
            w.backing.expert_inboxes[1] = (GROUPS[1][0],0,115*MXFP8_HIDDEN_ROW)
            jobs = [dict(rows=n,deps=[Done(-1,100)]) for n in (32,32,32,19)]
            out = []
            w.expert(0,1,115,[Done(-1,0)],0,input_jobs=jobs,tile_outputs=out)
            return w,out
        ref,_ = exercise(False,0)
        w,out = exercise(True,16)
        self.assertEqual(w.backing.stats['expert_inbox_multicast_tiles'],4)
        self.assertEqual(w.backing.stats['expert_inbox_read_bytes'],115*MXFP8_HIDDEN_ROW)
        for key in ('expert.mxfp8_unpack','expert.gate.panel_accumulate',
                    'expert.up.panel_accumulate','expert.down.panel_accumulate'):
            for stat in ('logical_bytes','FLOPs'):
                self.assertEqual(w.ledger[key][stat],ref.ledger[key][stat])
        self.assertEqual(w.ledger['expert.mxfp8_unpack']['calls'],6)
        def events(name):
            return [e for e in w.s.events if e['op_name']==name]
        fields,stride = compact_panel_fields(w.pipeline_layout)
        ranges = events('expert.mxfp8_unpack')
        self.assertEqual(Counter((e['input_row_offset'],e['input_rows']) for e in ranges),
                         {pair:16 for pair in [(0,32),(32,32),(64,16),(80,16),(96,16),(112,3)]})
        for e in ranges:
            first = e['input_row_offset']
            base = first//32%2*stride
            for tag,field,size in [('packed_input_offset','gate_fp32',MXFP8_HIDDEN_ROW),
                                   ('bf16_input_offset','input_bf16',BF16_HIDDEN_ROW)]:
                self.assertEqual(e[tag],base+fields[field]['offset']+(first%32)*size)
        reads = events('expert.mxfp8_input.sram_read')
        joins = events('expert.input_and_output_ready')
        visible = events('expert.input_ranges_visible')
        self.assertEqual((len(reads),len(joins),len(visible)),(4,2,2))
        for bank,join in enumerate(joins):
            previous = [e['end_tick'] for e in events('expert.local_intermediate_multicast.sram_write')
                        if e['expert_buffer_bank']==bank][:16]
            self.assertEqual(len(previous),16)
            self.assertGreaterEqual(reads[2+bank]['start_tick'],max(previous))
            self.assertEqual(join['dependency_ids'],[visible[bank]['event_id'],out[bank].id])
            self.assertEqual(join['end_tick'],max(visible[bank]['end_tick'],out[bank].end))
        self.assertLess(reads[2]['start_tick'],out[0].end)
