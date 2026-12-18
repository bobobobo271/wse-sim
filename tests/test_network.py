"""Same bytes/release times; vary only paths or capture mode, no decode sweep."""
import json,unittest
from pathlib import Path
from random import Random
from wse_sim.engine.scheduler import Scheduler,Done
from wse_sim.engine.topology import resources
from wse_sim.model.network import path,LEAF,GATE,SERVER_PORT,SPINE
H=json.loads((Path(__file__).resolve().parents[1]/'tests/fixtures/hardware.json').read_text())
class Network(unittest.TestCase):
    def scheduler(self,capture=False):
        s=Scheduler(H,capture);resources(s);s.context={'iteration_id':1,'layer_id':0};return s
    def test_mesh_and_router_paths(self):
        self.assertEqual(path(39,7*160+39),((39,GATE),(GATE,GATE+7),(GATE+7,7*160+39)))
        p=path(39,63*160+39);self.assertEqual(len(p),6)
        self.assertTrue(all(x[1]==y[0] for x,y in zip(p,p[1:])))
        self.assertEqual(len({n for edge in p for n in edge if n>=SERVER_PORT or SPINE<=n<GATE}),3)
    def test_bandwidths(self):
        s=self.scheduler();self.assertEqual(s.link(38,78)[1],10e12)
        self.assertEqual(s.link(GATE,SERVER_PORT)[1],56e9)
        self.assertEqual(s.link(SERVER_PORT,SPINE)[1],56e9)
        self.assertEqual(s.link(GATE,GATE+1)[1]*7,392e9)
    def test_capture_equivalence(self):
        a,b=self.scheduler(),self.scheduler(True)
        for src,dst,size in [(0,159,100003),(39,199,52),(39,63*160+39,1000003),(199,62*160+39,321123)]:
            self.assertEqual(a.transfer(src,dst,size,[Done(-1,777)],'probe',collective=True),b.transfer(src,dst,size,[Done(-1,777)],'probe',collective=True))
        self.assertEqual(dict(a.free),dict(b.free));self.assertEqual(dict(a.stats),dict(b.stats))
    def test_shifted_broadcast_preserves_wire_bytes_and_waits_for_tail(self):
        control, shifted, fast = (Scheduler(H,capture,'gap_backfill') for capture in (True,True,False))
        dependencies = {0:[Done(-1,777)],8:[Done(-1,981)]}
        targets, size = (5,13,18), 16384
        for s in (control,shifted,fast):
            resources(s)
            s.context = {'iteration_id':1}
        control.tree([(source,target,size) for source in dependencies for target in targets],
                     [dep for deps in dependencies.values() for dep in deps],'fixture.collective',
                     broadcast=True,collective=True,distinct_sources=True)
        finished = []
        for s in (shifted,fast):
            finished.append([s.shifted_collective_broadcast(source,targets,size,deps,'fixture.collective')
                             for source,deps in dependencies.items()])
        self.assertEqual(*finished)
        self.assertEqual(dict(shifted.stats),dict(fast.stats))
        self.assertEqual({key:row['bytes'] for key,row in control.stats.items()},
                         {key:row['bytes'] for key,row in shifted.stats.items()})
        by_link = {}
        for event in shifted.events:
            if event['resource']:
                by_link.setdefault(event['resource'],[]).append(event)
        for events in by_link.values():
            events.sort(key=lambda event:event['start_tick'])
            self.assertTrue(all(a['end_tick']<=b['start_tick'] for a,b in zip(events,events[1:])))
        for source,done in zip(dependencies,finished[0]):
            links = [event for events in by_link.values() for event in events if event['source_router']==source]
            self.assertEqual(done.end,max(event['tail_arrival_tick'] for event in links))
            self.assertTrue(all(event['start_tick']==event['head_arrival_tick']>=dependencies[source][0].end
                                for event in links))
            self.assertGreater(max(event['start_tick'] for event in links),min(event['start_tick'] for event in links))
    def test_shared_server_queue_and_disjoint_overlap(self):
        s=self.scheduler();a=s.transfer(39,8*160+39,10**6,[],'one');b=s.transfer(199,15*160+39,10**6,[],'same uplink');self.assertGreater(b.end,a.end)
        t=self.scheduler();c=t.transfer(39,8*160+39,10**6,[],'one');d=t.transfer(16*160+39,24*160+39,10**6,[],'other server');self.assertEqual(c.end,d.end)
    def test_adaptive_return_uses_existing_idle_shared_port(self):
        cases = {}
        for adaptive,capture in ((False,True),(True,True),(True,False)):
            hw = dict(H,moe_adaptive_return_path=adaptive,unicast_flight_overlap=True)
            s = Scheduler(hw,capture,'gap_backfill')
            resources(s)
            s.context = {'iteration_id':1}
            deps = [Done(-1,12345)]
            first = s.transfer(39,8*160+39,32760,deps,'moe.peer_return_transfer')
            second = s.transfer(199,15*160+39,32760,deps,'moe.peer_return_transfer')
            cases[adaptive,capture] = (s,first,second)
        baseline,first,queued = cases[False,True]
        adaptive,a,b = cases[True,True]
        fast,c,d = cases[True,False]
        self.assertGreater(queued.end,first.end)
        self.assertEqual(a.end,b.end)
        self.assertEqual((a,b),(c,d))
        self.assertEqual(adaptive.adaptive_return_paths['rerouted_transfers'],1)
        self.assertEqual(adaptive.adaptive_return_paths,fast.adaptive_return_paths)
        self.assertEqual(dict(adaptive.stats),dict(fast.stats))
        self.assertEqual(sum(r['bytes'] for r in baseline.stats.values()),
                         sum(r['bytes'] for r in adaptive.stats.values()))
        events = [e for e in adaptive.events if 'server_port' in e]
        self.assertEqual({e['server_port'] for e in events},{0,1})
        self.assertTrue(all(e['start_tick']>=12345 for e in events))
    def test_adaptive_dispatch_keeps_the_route_budget_and_other_traffic(self):
        control = Scheduler(dict(H,unicast_flight_overlap=True),True,'gap_backfill')
        route = Scheduler(dict(H,unicast_flight_overlap=True,moe_adaptive_dispatch_path=True),
                          True,'gap_backfill')
        fast = Scheduler(dict(H,unicast_flight_overlap=True,moe_adaptive_dispatch_path=True),
                         False,'gap_backfill')
        done = []
        for s in (control,route,fast):
            resources(s)
            s.context = {'iteration_id':1}
            deps = [Done(-1,12345)]
            done.append((
                s.transfer(39,8*160+39,32760,deps,'moe.dispatch'),
                s.transfer(199,15*160+39,32760,deps,'moe.dispatch'),
                s.transfer(39,7*160+39,32760,deps,'moe.dispatch'),
                s.transfer(39,16*160+39,32760,deps,'fixture.other'),
            ))
        self.assertLess(done[1][1].end,done[0][1].end)
        self.assertEqual(done[1],done[2])
        self.assertEqual(dict(route.stats),dict(fast.stats))
        counters = route.adaptive_dispatch_paths
        self.assertEqual(counters,fast.adaptive_dispatch_paths)
        self.assertEqual((counters['cross_server_transfers'],counters['rerouted_transfers']),(2,1))
        self.assertEqual(counters['base_wait_ticks']-counters['selected_wait_ticks'],
                         counters['earlier_launch_ticks'])
        self.assertEqual(counters['wire_bytes'],2*(32760//52)*64)
        self.assertEqual(sum(x['bytes'] for x in control.stats.values()),
                         sum(x['bytes'] for x in route.stats.values()))
        self.assertTrue(all('server_port' not in e for e in route.events
                           if e.get('source_router')==39 and e.get('target_router')==7*160+39
                           or e['op_name']=='fixture.other'))
    def test_independent_return_ports_use_only_the_same_existing_fabric_router(self):
        results = []
        for pair,capture in ((False,True),(True,True),(True,False)):
            h = dict(H,moe_adaptive_return_path=True,moe_return_pair_ports=pair,
                     unicast_flight_overlap=True)
            s = Scheduler(h,capture,'gap_backfill')
            resources(s)
            s.context = dict(iteration_id=1,layer_id=0)
            for port in range(8):
                r = SPINE+port//4
                if port!=0:
                    s.allocate(s.link(SERVER_PORT+port,r)[0],0,1000000)
                if port!=1:
                    s.allocate(s.link(r,SERVER_PORT+8+port)[0],0,1000000)
            results.append((s,s.transfer(39,8*160+39,32760,[Done(-1,1000)],
                                         'moe.peer_return_transfer')))

        baseline,before = results[0]
        paired,after = results[1]
        fast,after_fast = results[2]
        self.assertLess(after.end,before.end)
        self.assertEqual(after,after_fast)
        transfers = [e for e in paired.events if e['op_name']=='moe.peer_return_transfer']
        self.assertTrue(transfers)
        self.assertEqual({(e['server_port'],e['server_rx_port']) for e in transfers},{(0,1)})
        self.assertEqual({e['stream_launch_tick'] for e in transfers},{1000})
        self.assertEqual(paired.adaptive_return_paths['distinct_port_transfers'],1)
        self.assertEqual(dict(paired.stats),dict(fast.stats))
        self.assertEqual(sum(x['bytes'] for x in baseline.stats.values()),
                         sum(x['bytes'] for x in paired.stats.values()))
        with self.assertRaises(ValueError):
            path(39,8*160+39,(0,4))

    def test_independent_port_windows_match_all_valid_circuits(self):
        rng = Random(1017)
        source,target = 3,8*160+12
        for _ in range(12):
            s = Scheduler(dict(H,unicast_flight_overlap=True),False,'gap_backfill')
            routes = {pair:s.transfer_plan(source,target,pair) for spine in (0,4)
                      for tx in range(spine,spine+4) for rx in range(spine,spine+4)
                      for pair in ((tx,rx),)}
            for key in sorted({hop[0] for links,_,_ in routes.values() for hop in links}):
                for i in range(8):
                    if rng.randrange(3):
                        t = i*7000+rng.randrange(2000)
                        s.reservations.reserve(key,t,t+rng.randrange(10,4000))
            ready,active = rng.randrange(10000),rng.randrange(400,3000)
            expected = min(s.transfer_window(links,ready,active,None,overlap)[0]
                           for links,_,overlap in routes.values())
            links,rate,overlap = routes[0,0]
            original = s.transfer_window(links,ready,active,None,overlap)[0]
            actual,pair = s.server_port_pair(source,target,ready,active,original,rate,overlap)
            self.assertEqual(actual,expected)
            reservations = s.reservations.reservations
            if pair is None:
                self.assertEqual(actual,original)
            else:
                self.assertEqual(s.transfer_window(routes[pair][0],ready,active,None,overlap)[0],actual)
            self.assertEqual(s.reservations.reservations,reservations)

    def test_independent_dispatch_can_pair_idle_ports_on_second_router(self):
        results = []
        for independent,capture in ((False,True),(True,True),(True,False)):
            h = dict(H,moe_adaptive_dispatch_path=True,moe_independent_server_ports=independent,
                     unicast_flight_overlap=True)
            s = Scheduler(h,capture,'gap_backfill')
            resources(s)
            s.context = {'iteration_id':1}
            for port in range(8):
                r = SPINE+port//4
                if port!=5:
                    s.allocate(s.link(SERVER_PORT+port,r)[0],0,1000000)
                if port!=6:
                    s.allocate(s.link(r,SERVER_PORT+8+port)[0],0,1000000)
            results.append((s,s.transfer(39,8*160+39,32760,[Done(-1,1000)],'moe.dispatch')))
        baseline,before = results[0]
        paired,after = results[1]
        fast,after_fast = results[2]
        self.assertLess(after.end,before.end)
        self.assertEqual(after,after_fast)
        self.assertEqual({(e['server_port'],e['server_rx_port']) for e in paired.events
                          if e['op_name']=='moe.dispatch'},{(5,6)})
        self.assertEqual(dict(paired.stats),dict(fast.stats))
        self.assertEqual(sum(x['bytes'] for x in baseline.stats.values()),
                         sum(x['bytes'] for x in paired.stats.values()))

    def test_peer_return_fills_an_earlier_link_gap_without_extra_wire_bytes(self):
        cases = []
        origin,target,size = 3,8*160+39,32753
        for enabled,capture in ((False,True),(True,True),(True,False)):
            h = dict(H,unicast_flight_overlap=True,moe_adaptive_return_path=True,
                     moe_independent_server_ports=True,moe_return_fill_link_gaps=enabled)
            s = Scheduler(h,capture,'gap_backfill')
            resources(s)
            s.context = {'iteration_id':1}
            links,_,_ = s.transfer_plan(origin,target)
            s.reservations.reserve(links[0][0],30000,200000)
            split = s.transfer(origin,target,size,[Done(-1,1000)],'moe.peer_return_transfer',
                               source_retirement=True)
            # The first transfer leaves no usable gap after this release.
            whole = s.transfer(origin,target,size,[Done(-1,150000)],'moe.peer_return_transfer')
            cases.append((s,split,whole))

        control,(before,_),later = cases[0]
        candidate,(after,retired),next_after = cases[1]
        fast,done,next_fast = cases[2]
        self.assertLess(after.end,before.end)
        self.assertLessEqual(next_after.end,later.end)
        self.assertEqual((after,retired),done)
        self.assertEqual(next_after,next_fast)
        self.assertEqual(dict(candidate.stats),dict(fast.stats))
        self.assertEqual(candidate.adaptive_return_paths['gap_split_bursts'],1)
        tracks = {}
        for event in candidate.events:
            if 'return_gap_piece_offset' in event:
                tracks.setdefault(event['resource'],[]).append(event)
        self.assertEqual({r:candidate.stats[r]['bytes'] for r in tracks},
                         {r:control.stats[r]['bytes'] for r in tracks})
        self.assertTrue(tracks)
        for prefix,suffix in tracks.values():
            self.assertEqual(prefix['return_gap_piece_offset'],0)
            self.assertEqual(suffix['return_gap_piece_offset'],prefix['payload_bytes'])
            self.assertNotEqual(prefix['transfer_id'],suffix['transfer_id'])
            self.assertEqual(prefix['payload_bytes']+suffix['payload_bytes'],size)
            self.assertLessEqual(prefix['end_tick'],suffix['start_tick'])
        self.assertEqual(after.end,max(suffix['tail_arrival_tick'] for _,suffix in tracks.values()))
        self.assertLess(retired.end,after.end)

    def test_buffered_return_can_use_earlier_source_window(self):
        cases = []
        origin,target,size = 39,8*160+39,32760
        for enabled,capture in ((False,True),(True,True),(True,False)):
            h = dict(H,unicast_flight_overlap=True,moe_return_burst_payload_bytes=size,
                     moe_buffered_return_switch=enabled)
            s = Scheduler(h,capture,'gap_backfill')
            resources(s)
            s.context = {'iteration_id':1}
            links,_,_ = s.transfer_plan(origin,target)
            egress = next(link[0] for link in links if SPINE<=link[1]<GATE)
            s.reservations.reserve(links[0][0],80000,200000)
            s.reservations.reserve(egress,0,170000)
            cases.append((s,s.transfer(origin,target,size,[Done(-1,1000)],'moe.peer_return_transfer',
                                       source_retirement=True)))
        baseline,(before,_) = cases[0]
        candidate,(after,source_retired) = cases[1]
        fast,result = cases[2]
        self.assertLess(after.end,before.end)
        self.assertLess(source_retired.end,80000)
        self.assertEqual(result,(after,source_retired))
        self.assertEqual(dict(candidate.stats),dict(fast.stats))
        for link,*_ in baseline.transfer_plan(origin,target)[0]:
            self.assertEqual(candidate.stats[link]['bytes'],baseline.stats[link]['bytes'])
        lease, = [e for e in candidate.events if e['op_name']=='moe.peer_return_transfer.switch_ingress_lease']
        ingress = [e for e in candidate.events if e.get('switch_leg')=='ingress']
        outbound = [e for e in candidate.events if e.get('switch_leg')=='egress']
        self.assertGreaterEqual(min(e['start_tick'] for e in outbound),max(e['tail_arrival_tick'] for e in ingress))
        self.assertEqual(after.end,max(e['tail_arrival_tick'] for e in outbound))
        self.assertEqual(lease['bytes'],size//52*64)

    def test_buffered_return_waits_for_single_ingress_credit_partition(self):
        size = 32760
        h = dict(H,unicast_flight_overlap=True,moe_return_burst_payload_bytes=size,
                 router_credit_flits=size//52,moe_buffered_return_switch=True)
        s = Scheduler(h,True,'gap_backfill')
        resources(s)
        s.context = {'iteration_id':1}
        origin,target = 39,8*160+39
        route,_,_ = s.transfer_plan(origin,target)
        port = next(hop for hop in route if SPINE<=hop[2]<GATE)
        for _ in range(2):
            s.transfer(origin,target,size,[Done(-1,1000)],'moe.peer_return_transfer')
        ingress = [e for e in s.events if e['op_name']=='moe.peer_return_transfer' and e['resource']==port[0]]
        leases = [e for e in s.events if e['op_name']=='moe.peer_return_transfer.switch_ingress_lease']
        self.assertEqual(len(leases),2)
        self.assertEqual({e['switch_credit_slot'] for e in leases},{0})
        self.assertGreaterEqual(ingress[1]['start_tick'],leases[0]['end_tick']+port[-1])
        self.assertLessEqual(leases[0]['end_tick'],leases[1]['start_tick'])
        self.assertEqual(len(s.return_switch_credits[port[0]]),1)

    def test_elastic_return_drains_from_head_without_growing_credit(self):
        origin,target,size = 39,8*160+38,32760
        outcomes = []
        for enabled,capture in ((False,True),(True,True),(True,False)):
            h = dict(H,unicast_flight_overlap=True,moe_return_burst_payload_bytes=size,
                     moe_adaptive_return_path=True,moe_elastic_return_switch=enabled,
                     router_credit_flits=1506)
            s = Scheduler(h,capture,'gap_backfill')
            resources(s)
            s.context = {'iteration_id':1}
            links,_,overlap = s.transfer_plan(origin,target)
            self.assertTrue(overlap)
            # Shared source gap closes before the target can receive a full
            # circuit. The target gap starts halfway through ingress at the switch.
            s.reservations.reserve(links[0][0],80000,220000)
            s.reservations.reserve(links[-1][0],0,120000)
            done = s.transfer(origin,target,size,[Done(-1,1000)],'moe.peer_return_transfer',
                              source_retirement=True)
            outcomes.append((s,done,links))
        _,(before,_),_ = outcomes[0]
        candidate,(after,retired),links = outcomes[1]
        uncaptured,result,_ = outcomes[2]
        self.assertLess(after.end,before.end)
        self.assertLess(retired.end,80000)
        self.assertEqual(result,(after,retired))
        self.assertEqual(dict(uncaptured.stats),dict(candidate.stats))
        incoming = [e for e in candidate.events if e.get('switch_leg')=='ingress']
        outgoing = [e for e in candidate.events if e.get('switch_leg')=='egress']
        self.assertTrue(incoming and outgoing)
        head, = [e for e in candidate.events if e['op_name'].endswith('.switch_head_visible')]
        self.assertLessEqual(head['end_tick'],min(e['start_tick'] for e in outgoing))
        self.assertLess(min(e['start_tick'] for e in outgoing),max(e['tail_arrival_tick'] for e in incoming))
        lease, = [e for e in candidate.events if e['op_name'].endswith('.switch_ingress_lease')]
        self.assertEqual(lease['bytes'],size//52*64)
        ingress = next(hop for hop in links if SPINE<=hop[2]<GATE)
        self.assertEqual(len(candidate.return_switch_credits[ingress[0]]),1)
        for key,*_ in links:
            self.assertEqual(candidate.stats[key]['bytes'],size//52*64)

    def test_cross_server_receiver_slot_gates_head_arrival_on_both_paths(self):
        origin,target,size = 39,8*160+38,32760
        for elastic in (False,True):
            with self.subTest(elastic=elastic):
                h = dict(H,unicast_flight_overlap=True,moe_return_burst_payload_bytes=size,
                         moe_adaptive_return_path=True,moe_elastic_return_switch=elastic,
                         moe_return_head_gate=True)
                s = Scheduler(h,True,'gap_backfill')
                resources(s)
                s.context = {'iteration_id':1}
                links,_,_ = s.transfer_plan(origin,target)
                if elastic:
                    s.reservations.reserve(links[0][0],80000,220000)
                receiver = s.event('fixture.receiver_slot','fixture/rx',[],ticks=120033)
                done = s.transfer(origin,target,size,[Done(-1,1000)],'moe.peer_return_transfer',
                                  destination_deps=[receiver])
                traffic = [e for e in s.events if e['op_name']=='moe.peer_return_transfer']
                src, = [e for e in traffic if e['resource']==links[0][0]]
                dst, = [e for e in traffic if e['resource']==links[-1][0]]
                self.assertEqual(bool(dst.get('switch_leg')),elastic)
                head = dst['tail_arrival_tick']-(dst['end_tick']-dst['start_tick'])
                self.assertEqual(head,receiver.end)
                self.assertLess(src['start_tick'],receiver.end)
                self.assertGreaterEqual(done.end,dst['tail_arrival_tick'])
                completion, = [e for e in s.events if e['event_id']==done.id]
                self.assertIn(receiver.id,completion['dependency_ids'])

    def test_native_nanosecond_conversion_is_monotone(self):
        for edge in [0,1,32,33,39,40,65,66,67,10**12+33]:
            for gap in [0,1,32,33,40,66,1000]:
                self.assertLessEqual(edge//66,(edge+gap)//66)
                self.assertLess(abs((edge+gap)//66-edge//66-gap/66),1)
    def test_tree_equivalence(self):
        a,b=self.scheduler(),self.scheduler(True)
        for s in [a,b]:s.tree([(39,199,521),(39,63*160+39,1053)],[Done(-1,333)],'tree',collective=True)
        self.assertEqual(dict(a.free),dict(b.free));self.assertEqual(dict(a.stats),dict(b.stats))


class DirectDieIO(unittest.TestCase):
    def scheduler(self):
        from wse_sim.model.network import enable_die_io
        hw = dict(H,no_hbm=True,sram_Bps_per_core=220_000_000_000_000//136)
        enable_die_io(hw)
        return Scheduler(hw,False,'gap_backfill')

    def test_all_core_routes_and_unchanged_external_network(self):
        from wse_sim.engine.topology import router
        from wse_sim.model.network import DIE_IO
        s = self.scheduler()
        for card in (0,63):
            for i in range(136):
                src = router(card,i)
                for j in range(136):
                    dst = router(card,j)
                    if i//34==j//34:
                        self.assertEqual(s.route(src,dst),path(src,dst))
                    else:
                        a,b = DIE_IO+src//40,DIE_IO+dst//40
                        self.assertEqual(s.route(src,dst),((src,a),(a,b),(b,dst)))
                for target in (card^1,card^32):
                    dst = router(target,135-i)
                    self.assertEqual(s.route(src,dst),path(src,dst))
        self.assertEqual(s.transfer_plan(0,121)[1],220_000_000_000_000//136)

    def test_concurrent_pairs_and_shared_link(self):
        from wse_sim.model.network import DIE_IO
        s = self.scheduler()
        self.assertEqual(s.link(DIE_IO,DIE_IO+3)[1:],(10**13,264))
        for src,dst in ((0,120),(1,121),(2,80),(122,3)):
            s.transfer(src,dst,520000,[],'test')
        stats = s.stats
        base = 'System/Cards/Card 0/Interdie/'
        pair = stats[base+'Die 0 to Die 3']
        self.assertEqual(pair['bytes'],2*640000)
        # Queue counters include the source-to-interface flight.
        access=s.hw['die_io_link_ticks']
        self.assertGreater(pair['queue_ticks'],2*access)
        for other in ('Die 0 to Die 2','Die 3 to Die 0'):
            self.assertEqual(stats[base+other]['queue_ticks'],access)
        self.assertFalse(any('/NoC/' in key for key in stats))

    def test_distinct_sources_share_one_directed_edge(self):
        s = self.scheduler()
        messages = [(k,120+j,520000) for k in range(16) for j in range(2)]
        links,span,payload,_,_ = s._make_tree_plan(messages,True,True)
        self.assertEqual(len(links),19)
        self.assertEqual(payload,16*520000)
        edge, = [r for r in links if ' to Die ' in r[0]]
        self.assertEqual(edge[4],16*640000)
        from math import ceil
        self.assertEqual(edge[5],ceil(16*640000*66e9/10e12))
        self.assertEqual(span, max(r[5] for r in links)+330)

    def test_native_equivalence_and_pair_saturation(self):
        from importlib.util import find_spec
        if not find_spec('wse_sim.engine._native'):
            self.skipTest('native scheduler not built')
        from wse_sim.engine._native import mesh_plan
        s = self.scheduler()
        for card in (0,31,63):
            base = card*160
            pairs = [(base+40*d+i,base+40*e+j,52*(i+1))
                     for d in range(4) for e in range(4)
                     for i in range(34) for j in (0,16,33)]
            for mode in ((False,False),(True,False),(True,True)):
                self.assertEqual(mesh_plan(s,pairs,*mode),s._make_tree_plan(pairs,*mode))
        messages = [(k,120+k,520000) for k in range(16)]
        _,span,_,_,_ = mesh_plan(s,messages,False,False)
        self.assertEqual(span,67584+330)

    def test_one_core_shares_access_across_destinations(self):
        s = self.scheduler()
        a = s.transfer(7,40,52000,[],'first')
        b = s.transfer(7,80,52000,[],'second')
        c = s.transfer(8,120,52000,[],'third')
        self.assertGreater(b.end,a.end)
        self.assertEqual(c.end,a.end)
        rx = self.scheduler()
        a = rx.transfer(40,7,52000,[],'first')
        b = rx.transfer(80,7,52000,[],'second')
        c = rx.transfer(120,8,52000,[],'third')
        self.assertGreater(b.end,a.end)
        self.assertEqual(c.end,a.end)


if __name__=='__main__':
    unittest.main()
