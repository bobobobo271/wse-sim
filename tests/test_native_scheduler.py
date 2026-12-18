"""Compare exact integer event streams and gap bookkeeping, not host time."""
import os
import random
import unittest
from collections import defaultdict
from importlib.util import find_spec
from unittest.mock import patch

from wse_sim.engine.reservations import Reservations
from wse_sim.engine.scheduler import Done, Scheduler
from .test_network import H
from .test_attention_moe_overlap import make_workload


@unittest.skipUnless(find_spec('wse_sim.engine._native'), 'run python setup.py build_ext --inplace first')
class NativeSchedulerTest(unittest.TestCase):
    def test_native_tree_plans_match_every_field(self):
        from wse_sim.engine._native import mesh_plan
        s = Scheduler(H)
        rng = random.Random(1017)
        for base in (0,37*160,63*160):
            for broadcast,distinct in ((False,False),(True,False),(True,True)):
                for count in (0,1,16,128,4096):
                    messages = tuple((base+i%160,base+rng.randrange(160),
                                      52*(i%160)+1 if distinct else rng.randrange(513))
                                     for i in range(count))
                    self.assertEqual(mesh_plan(s,messages,broadcast,distinct),
                                     s._make_tree_plan(messages,broadcast,distinct))
        mixed = ((0,0,51),(0,161,52),(159,1600,53))
        self.assertEqual(mesh_plan(s,mixed,False,False),s._make_tree_plan(mixed,False,False))
        with self.assertRaises(ValueError):
            mesh_plan(s,((1,15,52),(1,20,53)),True,True)

    def test_all_card_relative_routes(self):
        from wse_sim.engine._native import mesh_plan
        s = Scheduler(H)
        for card in (0,63):
            start = card*160
            for a in range(start,start+160):
                messages = tuple((a,b,1+53*(b-start)) for b in range(start,start+160))
                self.assertEqual(mesh_plan(s,messages,False,False),
                                 s._make_tree_plan(messages,False,False))
        self.assertTrue(hasattr(s,'_mesh_routes'))

    def test_native_trace_signed_ids_and_fan_in(self):
        import json
        from wse_sim.engine._native import encode_trace
        for fan_in in (0,1,16,4096):
            row = (100,2**36,2**37,0,52,-2**34,16384,0,list(range(fan_in)))
            self.assertEqual(encode_trace(row),(json.dumps(row,separators=(',',':'))+'\n').encode())

    def test_compact_trace_preserves_rows_and_filter(self):
        import gzip
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from wse_sim.decode import Card0Capture
        def run(folder,compact):
            capture = Card0Capture(folder)
            capture.start_layer(0)
            s = Scheduler(dict(H,no_hbm=True),True,'gap_backfill')
            s.context = dict(iteration_id=1,source_router=0)
            s.capture_cards = (0,)
            s.capture_filter = capture.accepts
            s.sink = capture.record
            if compact:
                s.compact_sink = capture.write_row
            dep = s.event('base','System/Cards/Card 1/SRAM',ticks=10)
            d = s.event('test','System/Cards/Card 0/Die 0/Core 0/Vec',iter([dep,None]),ticks=34,
                        vec_worker_ticks=(34,3,0,17),selected_kv_engram_alias=True)
            s.event('transfer','System/Interconnect/test',[d],ticks=77,nbytes=211)
            s.event('excluded','System/Interconnect/test',[d],ticks=20,source_router=321)
            capture.finish('test')
            self.assertEqual(capture.counts,[5])
            self.assertIn('test.engram_alias',capture.ops)
            with gzip.open(folder/'layer_0.jsonl.gz') as source:
                return (source.read(),(folder/'manifest.json').read_bytes(),s.stats,s.count)
        with TemporaryDirectory() as tmp, patch.dict(os.environ,WSE_NATIVE_SCHEDULER='1'):
            self.assertEqual(run(Path(tmp)/'a',False),run(Path(tmp)/'b',True))

    def test_randomized_gaps(self):
        from wse_sim.engine._native import NativeReservations
        rng = random.Random(1017)
        ref, fast = (cls(defaultdict(int)) for cls in (Reservations,NativeReservations))
        for i in range(10000):
            if i % 500 == 0:
                for book in (ref,fast):
                    book.prune(i)
                self.assertEqual(ref.gaps,fast.gaps)
                self.assertEqual(ref.summary(),fast.summary())
            key = rng.randrange(6)
            ready,span = rng.randrange(i,30000+i),rng.randrange(1,120)
            end = (lambda t: t+span+t%7) if i%4==0 else None
            begin = ref.first_fit(key,ready,span,end)
            self.assertEqual(begin,fast.first_fit(key,ready,span,end))
            for book in (ref,fast):
                book.reserve(key,begin,end(begin) if end else begin+span)
        self.assertEqual(ref.tails,fast.tails)
        self.assertEqual(ref.gaps,fast.gaps)
        self.assertEqual(ref.summary(),fast.summary())
        for book in (ref,fast):
            with self.assertRaises(ValueError):
                book.reserve('bad',0,1)

    def test_repeated_port_probes_respect_new_bookings_and_retirement(self):
        from wse_sim.engine._native import NativeReservations
        book = NativeReservations(defaultdict(int))
        # Three equal TX routes share the first hop. The RX side starts
        # six ticks later. Recheck a previously vacant slot after filling it.
        tx = [(p,[('common',0,1,0,2),(f'tx{p}',1,2,2,4)]) for p in range(3)]
        rx = [(p,[(f'rx{p}',2,3,6,3)]) for p in range(3)]
        ports = book.bind_ports({0:(tx,rx)})
        book.reserve('common',30,80)
        for _ in range(2):
            self.assertEqual(book.port_pair(ports,10,20,100,True),(10,(0,0)))
        self.assertEqual(book.port_pair(ports,10,21,100,True),(80,(0,0)))
        book.reserve('common',10,22)
        book.reserve('tx0',24,45)
        book.reserve('rx0',28,47)
        self.assertEqual(book.port_pair(ports,10,8,100,True),(22,(1,1)))
        self.assertEqual(book.port_pair(ports,10,8,100,False),(80,(0,0)))
        book.prune(23)
        with self.assertRaises(ValueError):
            book.port_pair(ports,10,8,100,True)
        self.assertEqual(book.port_pair(ports,23,7,100,True),(23,(1,1)))

    def test_route_totals_for_unused_layers(self):
        # Changing packet construction must not change the random stream,
        # inbox maxima, or routed row order for the active layers.
        from numpy.testing import assert_array_equal
        options = dict(moe_receiver_append=True,moe_server_relay_dispatch=True,moe_relay_duplicate_rows=True,
                       moe_replica_owner_server=True,return_ready_order=True,moe_stream_return_tiles=True)
        reference = make_workload(**options)
        used = range(3,8)
        candidate = make_workload(**options,_driver_route_range=used)
        for i,(a,b) in enumerate(zip(reference.route_totals,candidate.route_totals,strict=True)):
            assert_array_equal(a,b)
            if i in used:
                for name in ('routing','route_group_masks','route_row_groups','relay_row_records'):
                    self.assertEqual(getattr(reference,name)[i],getattr(candidate,name)[i])
            else:
                self.assertFalse(candidate.routing[i])

    def test_network(self):
        def schedule(native, deferred=False):
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER=str(native)):
                s=Scheduler(dict(H,no_hbm=True,moe_adaptive_dispatch_path=True,
                                 moe_independent_server_ports=True),True,'gap_backfill')
            s.context={'iteration_id':1}
            if deferred:
                s.native.defer_counters = True
            s.capture_filter=lambda path,ctx,meta: bool(path and path.startswith('System/Cards/Card 0/'))
            s.capture_cards=(0,) if native else None
            rng=random.Random(1017)
            done=[]
            for i in range(120):
                ready = Done(-1,2**33+rng.randrange(200000))
                card = i%3
                root = 160*card+39
                done.append(s.tree([(root,root-2,211),(root,root-6,8192)],[ready],
                                   'copy',collective=i%2))
                done.append(s.transfer(root,160*32+1,1024+i*128,[ready],'moe.dispatch',
                                       source_retirement=True))
            if deferred:
                s.native.publish()
                s.native.publish()  # publishing the same boundary twice is idempotent
            return done,s.count,s.events,s.stats,s.free,s.reservations.summary(),s.adaptive_dispatch_paths
        ref = schedule(0)
        self.assertEqual(ref,schedule(1))
        self.assertEqual(ref,schedule(1,True))

    def test_matrix_costs_do_not_alias_engram_groups(self):
        from wse_sim.model.workload import Workload
        with patch.dict(os.environ,WSE_NATIVE_SCHEDULER='1'):
            w = make_workload(no_hbm=True)
        key = '1.engram'
        original = w.weights[key]
        for shard in original['shards']:
            shard['resident'] = True
        t = Done(-1,100)
        for first,count in ((0,128),(0,16),(112,16),(0,128)):
            shards = original['shards'][first:first+count]
            n = sum(v for x in shards for _,v,_ in x['columns'])
            w.weights[key] = original if count==128 else dict(original,n=n,shards=shards)
            before = w.ledger['probe']['FLOPs']
            t = Workload.gemm(w,1,'probe',key,32,[t])
            self.assertEqual(w.ledger['probe']['FLOPs']-before,2*32*6144*n)
        self.assertIn((key,32),w.matrix_costs)

    def test_two_banks_and_tail(self):
        self._check_two_banks(None)

    def test_fp8_panels_match_python_including_cache_hits_and_k_tail(self):
        self._check_two_banks(dict(convert_elements=1024,convert_cycles=19))

    def _check_two_banks(self,fp8):
        def schedule(native,prefetch,target=False,layer=0):
            w = make_workload(no_hbm=True,routed_expert_fp8=fp8,expert_balanced_columns=True,expert_decoded_panels=True,
                              nohbm_expert_a_prefetch=prefetch,target_expert_a_prefetch=target,
                              expert_bf16_m16_tail=True,nohbm_expert_down_m16_tail=True)
            s=w.s
            self.assertEqual(bool(s.native),bool(native))
            s.context.update(expert_group=0,layer_id=layer)
            s.capture_cards=(0,) if native else None
            s.capture_filter=lambda path,ctx,meta: False
            w.up_panel_cache={0:dict(base=0,bytes=65536)}
            decoded={}
            results=[]
            for i,rows in enumerate([(32,32),(32,16),(9,),(32,),(32,32)]):
                d=Done(-1,2**33+4000*(3-i))
                tiles=[(j,count,d) for j,count in enumerate(rows)]
                for op in ('expert.gate','expert.up','expert.down'):
                    results.extend(w._panel_gemm(1,op,'fixture',tiles,decoded,weights_ready=d))
                results.append(w.stage(1,'probe',results[-1:],50000,3000,cores=(0,1)))
            if fp8:
                for projection in ('gate','up','down'):
                    ledger = {k.split('.')[-1]:v for k,v in w.ledger.items()
                              if k.startswith('expert.'+projection+'.')}
                    self.assertNotIn('fp4_unpack_scale',ledger)
                    elements = ledger['fp4_to_fp8']['FLOPs']
                    self.assertEqual(ledger['panel_packed_read']['logical_bytes']*32,elements*17)
                    self.assertEqual(ledger['panel_b_ready']['logical_bytes'],
                                     elements*33//32+ledger['cached_panel_read']['logical_bytes'])
                    self.assertGreater(ledger['cached_panel_read']['logical_bytes'],0)
            return (results,s.count,w.ledger,w.panel_stats,w.panel_b_leases,w.panel_acc_leases,
                    decoded,s.stats,s.free,s.reservations.summary())
        for prefetch in (False,True):
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER='0'):
                reference = schedule(0,prefetch)
                if prefetch:
                    self.assertNotEqual(reference[0],baseline[0])
                else:
                    baseline = reference
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER='1'):
                self.assertEqual(reference,schedule(1,prefetch))
                self.assertEqual(reference,schedule(1,False,target=True,layer=39 if prefetch else 40))

    def test_shard_pack_and_receive(self):
        from wse_sim.model.peer_return import PeerReturnWorkload
        from .test_dataflow import M
        def run(native):
            h = dict(H,no_hbm=True,comm_slots=8,combine_tile_rows=32,unicast_flight_overlap=True,
                     attention_moe_overlap=True,expert_decoded_panels=True,moe_return_source_sram=True,
                     nohbm_return_mxfp8=True,nohbm_return_mxfp8_shards=True)
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER=str(native)):
                w = PeerReturnWorkload(h,M,512,True)
            s = w.s
            s.context = dict(iteration_id=1,layer_id=0)
            s.capture_cards = (0,) if native else None
            s.capture_filter = lambda path,ctx,meta: bool(path and path.startswith('System/Cards/Card 0/'))
            w.return_sram_groups[8,1] = {}
            end = w.moe_return(8,1,0,2,[Done(-1,500)],output_row_offset=7)
            cube = w.stage(8,'projection',[end],20013,513,unit='Cube',cores=(0,1,2),output_bytes=317)
            return (end,cube,s.events,s.count,s.stats,s.reservations.summary(),w.ledger,
                    w.comm_release.summary(),w.moe_peer_return_stats)
        self.assertEqual(run(0),run(1))

    def test_tree_keys_preserve_order_and_snapshot_mutable_messages(self):
        from wse_sim.engine.scheduler import TreeMessages
        triples = [(10,12,128),(10,13,128)]
        mutable = list(map(list,triples))
        key = TreeMessages(mutable)
        mutable[0][2] = 1
        self.assertEqual(key,tuple(triples))
        self.assertEqual(hash(key),hash(tuple(triples)))
        self.assertNotEqual(key,TreeMessages(reversed(triples)))
        s = Scheduler(dict(H,tree_plan_cache_entries=2),True,'gap_backfill')
        ready = Done(-1,500)
        a = s.tree(key,[ready],'copy')
        b = s.tree(triples,[ready],'copy')
        s.tree(mutable,[ready],'copy')
        self.assertGreater(b.end,a.end)
        self.assertEqual(s.tree_plan_cache.cache_info().hits,1)
        self.assertEqual(s.tree_plan_cache.cache_info().misses,2)

    def test_stage_ledger_sparse_lanes_and_join(self):
        def run(native):
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER=str(native)):
                w = make_workload(no_hbm=True)
            s = w.s
            s.capture_cards = (0,) if native else None
            s.capture_filter = lambda path,ctx,meta: False
            dep = [Done(-1,17),Done(-1,2**33),Done(-1,25)]
            parts = [(0,0),(65539,0),(0,332),(5,3)]
            for unit in ('Cube','Vec'):
                end = w.stage(1,'sparse',dep,0,0,unit=unit,cores=(0,1,2,3),per_core=parts)
                self.assertGreater(end.end,2**33)
            self.assertEqual(w.ledger['sparse']['FLOPs'],131088)
            self.assertEqual(w.ledger['sparse']['logical_bytes'],670)
            return end,s.count,s.stats,w.ledger,s.reservations.summary()
        self.assertEqual(run(0),run(1))

    def test_shared_routes_keep_each_receivers_flight_offsets(self):
        from wse_sim.model.network import SPINE
        s = Scheduler(H)
        for source in (0,39,160+39,77,63*160+5):
            for target in (20*160+2,28*160+79,24*160+1):
                groups = s._server_legs(source,target)
                for spine,(sending,receiving) in groups.items():
                    for tx,head in sending:
                        for rx,tail in receiving:
                            self.assertEqual(spine,SPINE+tx//4)
                            expected = s.transfer_plan(source,target,(tx,rx))[0]
                            self.assertEqual(head+tail,expected)
        self.assertEqual(len(s.tx_routes),5)
        self.assertGreater(len(s.rx_routes),3)
        self.assertLess(len(s.rx_routes),15)

    def test_single_packet_and_repeated_fanout(self):
        from wse_sim.model.storage import SramBacking
        def run(native):
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER=str(native)):
                s = Scheduler(dict(H,no_hbm=True,tree_plan_cache_entries=2),True,'gap_backfill')
            s.context = dict(iteration_id=1,layer_id=0)
            s.capture_cards = (0,) if native else None
            s.capture_filter = lambda path,ctx,meta: False
            backing = SramBacking(s)
            done = []
            for target in (0,1,83):
                for store in (False,True):
                    for copy_local in (False,True):
                        for t in (1000000,10):
                            done.append(backing.copy(1,[(0,target,8192)],[Done(-1,t)],'packet',
                                'fixture',store=store,copy_local=copy_local))
            for fanout in (16,96,96):
                moves = [[src,dst,52+src] for src in range(16) for dst in range(fanout)]
                for i in (0,1,0):
                    moves[0][2] = 52+i
                    done.append(backing.copy(1,moves,[Done(-1,1)],'fanout','fixture'))
            return done,s.count,s.stats,s.reservations.summary(),backing.stats,s.tree_plan_cache.cache_info()
        self.assertEqual(run(0),run(1))

    def test_multicast_barriers(self):
        from wse_sim.model.storage import SramBacking
        def run(native):
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER=str(native)):
                s = Scheduler(dict(H,no_hbm=True,tree_plan_cache_entries=16),True,'gap_backfill')
            s.context = dict(iteration_id=1,layer_id=0)
            s.capture_cards = (0,) if native else None
            s.capture_filter = lambda path,ctx,meta: False
            backing = SramBacking(s)
            moves = tuple((src,dst,512+src) for src in (0,4,75) for dst in (0,1,75,98))
            done = [backing.copy(1,moves,[Done(-1,t)],'fixture','output_projection_input',
                                 multicast=True,copy_local=True) for t in (20000,0,20000)]
            return done,s.count,s.stats,s.reservations.summary(),backing.stats,s.tree_plan_cache.cache_info()
        self.assertEqual(run(0),run(1))

    def test_cached_release_observes_extensions_and_reserved_slots(self):
        from wse_sim.model.comm_slots import CommSlots
        from wse_sim.engine._native import NativeReservations
        pool = CommSlots(4,1000000)
        engine = NativeReservations({})
        key = 0,32
        def check():
            for _ in range(2):
                self.assertEqual(engine.eligible(pool,key,key,0),pool.next_release_tick(key))
        for i in range(4):
            check()
            pool.get(key)
            pool[key] = Done(i,100+i)
        check()
        pool.get(key)
        pool[key] = Done(4,100)
        check()
        pool[key] = Done(5,200)
        check()
        with pool.reserve_first_half((32,)):
            check()
            pool.get(key)
            pool[key] = Done(6,201)
            check()
        check()

    def test_contended_return_queue(self):
        from wse_sim.model.peer_return import PeerReturnWorkload
        from .test_dataflow import M
        def run(native):
            h = dict(H,no_hbm=True,comm_slots=2,combine_tile_rows=32,unicast_flight_overlap=True,
                     moe_return_early_wave_priority=True,moe_return_ready_wave_priority=True,
                     attention_moe_overlap=True,expert_decoded_panels=True,moe_return_source_sram=True,
                     nohbm_return_mxfp8=True,nohbm_return_mxfp8_shards=True)
            with patch.dict(os.environ,WSE_NATIVE_SCHEDULER=str(native)):
                w = PeerReturnWorkload(h,M,512,True)
            s = w.s
            s.context = dict(iteration_id=1,layer_id=0)
            s.capture_cards = (0,) if native else None
            s.capture_filter = lambda path,ctx,meta: bool(path and path.startswith('System/Cards/Card 0/'))
            w.decode_wave_layout = {'whole_layer_attention':()}
            pending = []
            for i in range(70):
                dest = 8+i%4
                w.return_sram_groups[dest,1] = {}
                dep = Done(-1,2**33+(i%5)*100)
                pending.append((dep.end,(0,dest,1,i),1,[dep],
                                dict(output_row_offset=1,token_group_mask=1<<(i%4))))
            issued = w.schedule_ready_returns(pending)
            self.assertGreater(w.moe_peer_return_stats['credit_requeues'],0)
            return (list(issued.items()),s.events,s.count,s.stats,s.reservations.summary(),w.ledger,
                    w.comm_release.summary(),w.moe_peer_return_stats,w.direct_staging_stats)
        self.assertEqual(run(0),run(1))
