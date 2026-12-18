"""Exercise local, server-mesh and uplink return paths on the fixed hardware."""

import math
import unittest
from unittest.mock import patch

from wse_sim.model.dataflow import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW, PanelWorkload
from wse_sim.model.mapping import GROUPS, MAIN
from wse_sim.model.peer_return import PeerReturnWorkload
from wse_sim.model.pipeline import return_fragment_key, route_ready_groups, stream_return_fragments
from .test_dataflow import H, M, forbid_legacy_hbm


class PeerReturnTest(unittest.TestCase):
    def test_wave_priority_is_bounded_by_endpoint_ready_windows(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_return_early_wave_priority=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=2)
        w.decode_wave_layout = {'whole_layer_attention':()}
        # Equal-size rows contend at one receive endpoint. The ready high
        # group can overtake inside the first window, but a later window
        # cannot overtake low-priority rows in the earlier one.
        packets = [((0,1,0),500,4),((0,2,0),800,1),((0,3,0),500_000,1)]
        pending = []
        for key,tick,mask in packets:
            dep = s.event('fixture.ready',f'fixture/producer/{key[1]}',ticks=tick)
            pending.append((dep.end,key,1,[dep],dict(output_row_offset=0,token_group_mask=mask)))
        delivered = w.schedule_ready_returns(pending)
        self.assertEqual(list(delivered),[packets[1][0],packets[0][0],packets[2][0]])
        self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],3*BF16_HIDDEN_ROW)
        for key,tick,_ in packets:
            self.assertGreater(delivered[key].end,tick)
        self.assertFalse(w.comm_release.pending)

    def test_ready_wave_priority_can_choose_later_groups(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_return_early_wave_priority=True,
                 moe_return_ready_wave_priority=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=2)
        w.decode_wave_layout = {'whole_layer_attention':()}
        # Groups 0 and 1 each have a late producer. Groups 2 and 3 can drain
        # first, even though group 0 has the very first produced contribution.
        packets = [(1,500,1),(2,800,4),(3,900,8),(4,500_000,1),(5,550_000,2)]
        pending = []
        for destination,tick,mask in packets:
            dep = s.event('fixture.ready',f'fixture/producer/{destination}',ticks=tick)
            pending.append((dep.end,(0,destination,0),1,[dep],
                            dict(output_row_offset=0,token_group_mask=mask)))
        delivered = w.schedule_ready_returns(pending)
        self.assertEqual([key[1] for key in delivered],[2,3,1,4,5])
        self.assertEqual(w.moe_peer_return_stats['ready_wave_changed_owner_layers'],1)
        self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],len(pending)*BF16_HIDDEN_ROW)
        for ready,key,_,_,_ in pending:
            self.assertGreater(delivered[key].end,ready)
        self.assertFalse(w.comm_release.pending)

    def test_direct_return_fragment_cannot_alias_a_relay_window(self):
        peer=(1,8,3)
        relay=(*peer,0)
        keys={peer,relay,return_fragment_key(peer,0),return_fragment_key(relay,0)}
        self.assertEqual(len(keys),4)
        self.assertTrue(all(key[:3]==peer for key in keys))

    def test_single_wave_packets_keep_producer_and_consumer_boundaries(self):
        # Start two rows before the producer tile boundary. The first consumer
        # crosses it, and the second consumer starts inside the next tile.
        groups = bytes((0,0,0,1,1,2))
        outputs = ('tile0','tile1')
        self.assertEqual(stream_return_fragments(30,groups,outputs),[
            (30,2,'tile0',0b001),(32,4,'tile1',0b111)])
        self.assertEqual(stream_return_fragments(30,groups,outputs,single_wave=True),[
            (30,2,'tile0',0b001),(32,1,'tile1',0b001),
            (33,2,'tile1',0b010),(35,1,'tile1',0b100)])

    def test_return_focus_uses_wire_tail_to_choose_first_residual(self):
        for focus in (False,True):
            h = dict(H,comm_slots=8,combine_tile_rows=32,moe_return_early_wave_priority=True,
                     moe_return_ready_wave_priority=True,moe_return_focus_wave=focus)
            w = PeerReturnWorkload(h,M,512,True)
            s = w.s
            s.context = dict(iteration_id=1,layer_id=2)
            w.decode_wave_layout = {'whole_layer_attention':()}
            pending = []
            for peer,tick,mask,rows in ((8,500,1,8),(1,1300,2,1),(2,500_000,2,1)):
                dep = s.event('fixture.ready',f'fixture/producer/{peer}',ticks=tick)
                # Both first packets share a release window; the last one
                # represents another residual and sits in a later window.
                mask = 4 if peer==2 else mask
                pending.append((dep.end,(0,peer,0),rows,[dep],
                                dict(output_row_offset=0,token_group_mask=mask)))
            delivered = w.schedule_ready_returns(pending)
            self.assertEqual([key[1] for key in delivered],[1,8,2] if focus else [8,1,2])
            self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],10*BF16_HIDDEN_ROW)
            self.assertTrue(all(delivered[key].end>tick for tick,key,*_ in pending))
            self.assertFalse(w.comm_release.pending)

    def test_return_focus_estimates_actual_format_and_slot_chunks(self):
        w = PeerReturnWorkload(dict(H,comm_slots=16,combine_tile_rows=32,
                                   nohbm_return_mxfp8=True,moe_return_burst_payload_bytes=32760),M,512,True)
        self.assertLess(w.return_estimated_wire_bytes(8,0,1),w.return_estimated_wire_bytes(1,0,1))
        for dest,row in ((1,BF16_HIDDEN_ROW),(8,MXFP8_HIDDEN_ROW)):
            slot_row = BF16_HIDDEN_ROW+(0 if dest==1 else MXFP8_HIDDEN_ROW)
            rows_per_slot = w.comm_release.stride//slot_row
            count = rows_per_slot+1
            # Include a final partial slot. Each full slot may require a
            # full-size burst and a short tail, each padded to a whole flit.
            expected = sum(math.ceil(min(32760,chunk-offset)/H['payload_flit_bytes'])*H['wire_flit_bytes']
                           for chunk in (rows_per_slot*row,row) for offset in range(0,chunk,32760))
            self.assertEqual(w.return_estimated_wire_bytes(dest,0,count),expected)

    def test_return_selects_other_aux_only_when_it_avails_earlier(self):
        finishes = []
        for alternate in (False,True):
            h = dict(H,comm_slots=1,combine_tile_rows=32,moe_stripe_endpoints=True,
                     moe_return_dual_aux=alternate)
            w = PeerReturnWorkload(h,M,512,True)
            s = w.s
            s.context = dict(iteration_id=1,layer_id=2)
            owner,dest,slot = 0,17,3
            primary = w._moe_aux_endpoint(dest,slot)
            initial = s.join('fixture.ready',[])
            self.assertEqual(w.return_receiver_core(owner,dest,slot,initial.end),primary)
            for core,hold in ((primary,500_000),(primary+1,50_000)):
                w.comm_release.get((owner,core))
                done = s.event('fixture.aux_busy',f'fixture/aux/{core}',ticks=hold)
                w.comm_release[owner,core] = done
            key = (owner,dest,slot)
            result = w.schedule_ready_returns([
                (initial.end,key,1,[initial],dict(output_row_offset=0))
            ])
            received, = [e for e in s.events if
                         e['op_name']=='moe.peer_return_transfer.destination_sram_write']
            core = primary+int(alternate)
            self.assertIn(f'/Core {core}/SRAM',received['resource'])
            self.assertGreaterEqual(received['start_tick'],50_000 if alternate else 500_000)
            self.assertEqual(w.comm_release.next_release_tick((owner,core)),result[key].end)
            self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],BF16_HIDDEN_ROW)
            self.assertFalse(w.comm_release.pending)
            finishes.append(result[key].end)
        self.assertLess(finishes[1],finishes[0])

    def test_source_slot_retires_after_first_hop_of_every_burst(self):
        cases = {}
        for early,capture in ((False,True),(True,True),(True,False)):
            h = dict(H,comm_slots=1,combine_tile_rows=32,moe_return_source_retirement=early,
                     moe_return_burst_payload_bytes=5_200,unicast_flight_overlap=True)
            w = PeerReturnWorkload(h,M,512,capture)
            s = w.s
            s.context = dict(iteration_id=1,layer_id=0)
            owner,dest,slot = 0,17,3
            ready = s.event('fixture.produced','fixture/output',ticks=500)
            visible = w.moe_return(dest,slot,owner,2,[ready],output_row_offset=0)
            sender = w.return_sender_core(owner,slot)
            receiver = w._moe_aux_endpoint(dest,slot)
            source_release = w.comm_release.next_release_tick((dest,sender))
            self.assertEqual(w.comm_release.next_release_tick((owner,receiver)),visible.end)
            self.assertFalse(w.comm_release.pending)
            cases[early,capture] = (s,visible,source_release)
        original,base_visible,base_release = cases[False,True]
        traced,visible,retired = cases[True,True]
        fast,fast_visible,fast_retired = cases[True,False]
        self.assertEqual((visible,retired),(fast_visible,fast_retired))
        self.assertEqual(base_visible.end,visible.end)
        self.assertLess(retired,base_release)
        self.assertEqual(dict(original.stats),dict(traced.stats))
        self.assertEqual(dict(traced.stats),dict(fast.stats))
        bursts = {}
        for e in traced.events:
            if e['op_name']=='moe.peer_return_transfer':
                bursts.setdefault(e['transfer_id'],[]).append(e)
        self.assertEqual(len(bursts),4)
        first_hops = [min(events,key=lambda e:e['head_arrival_tick']) for events in bursts.values()]
        self.assertEqual(retired,max(e['end_tick'] for e in first_hops))
        write, = [e for e in traced.events if e['op_name']=='moe.peer_return_transfer.destination_sram_write']
        self.assertGreaterEqual(write['start_tick'],
                                max(e['tail_arrival_tick'] for events in bursts.values() for e in events))

    def test_two_senders_commit_all_columns_and_release_both_slots(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_stripe_endpoints=True,
                 attention_moe_overlap=True,expert_decoded_panels=True,
                 moe_return_source_sram=True,moe_return_sram_spill=True,
                 moe_return_two_sram_senders=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        dest,slot,owner = 17,3,0
        w.return_sram_groups[dest,slot] = {}
        ready = s.event('fixture.output','fixture/output',ticks=500)
        receivers = w.return_stripe_receivers(dest,slot)
        blocked = s.event('fixture.old_receive','fixture/old_receive',ticks=100_000)
        w.comm_release.get((owner,receivers[1]))
        w.comm_release[owner,receivers[1]] = blocked
        first=w.moe_return(dest,slot,owner,2,[ready],output_row_offset=7)
        last=w.moe_return(dest,slot,owner,1,[ready],output_row_offset=w.return_sram_layout['rows'])
        joined,fallback=[e for e in s.events if e['op_name']=='moe.peer_return_commit.hbm']
        self.assertEqual(first.end,joined['end_tick'])
        self.assertEqual(last.end,fallback['end_tick'])
        self.assertGreaterEqual(joined['start_tick'],blocked.end)
        self.assertEqual(joined['return_column_stripes'],[(receivers[0],10240,(0,8)),(receivers[1],10240,(8,8))])
        self.assertEqual(joined['endpoint_count'],2)
        self.assertEqual(joined['bytes'],2*BF16_HIDDEN_ROW)
        self.assertEqual(fallback['endpoint_count'],1)
        arrivals=[e for e in s.events if e['event_id'] in joined['dependency_ids']]
        self.assertEqual(len(arrivals),2)
        self.assertTrue(all(e['op_name']=='moe.peer_return_transfer.destination_sram_write'
                            and e['end_tick']<=joined['start_tick'] for e in arrivals))
        reads = [e for e in s.events if e['op_name']=='moe.peer_return_sram_shard_read']
        self.assertEqual(len(reads),16)
        self.assertEqual(sum(e['bytes'] for e in reads),2*BF16_HIDDEN_ROW)
        self.assertEqual(w.moe_peer_return_stats['two_sender_rows'],2)
        self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],3*BF16_HIDDEN_ROW)
        self.assertFalse(w.comm_release.pending)

    def test_hbm_pair_holds_both_receive_slots_until_joint_visibility(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_stripe_endpoints=True,
                 moe_return_pair_hbm=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        owner,slot = 0,0
        ready = s.event('fixture.produced','fixture/output',ticks=500)
        s.event('fixture.occupied','System/Cards/Card 0/HBM/Aggregate port',ticks=100000)
        # 1 and 5 share the same receive core. The third fragment must
        # wait for the first pair's HBM write to release that core's slot.
        keys = [(owner,1,slot),(owner,2,slot),(owner,5,slot)]
        done = w.schedule_ready_returns([(ready.end,key,1,[ready],dict(output_row_offset=0))
                                         for key in keys])
        commits = [e for e in s.events if e['op_name']=='moe.peer_return_commit.hbm']
        first,tail = commits
        ranges = first['return_commit_ranges']
        self.assertEqual({(r[1],r[3],r[4]) for r in ranges},
                         {(1,0,BF16_HIDDEN_ROW),(2,BF16_HIDDEN_ROW,BF16_HIDDEN_ROW)})
        self.assertEqual(first['endpoint_count'],2)
        self.assertEqual(len(first['dependency_ids']),2)
        for key in keys[:2]:
            self.assertEqual(done[key].end,first['end_tick'])
        other = [e for e in s.events if e['op_name']=='moe.peer_return_transfer'
                 and e['source_card']==5]
        self.assertGreaterEqual(min(e['stream_launch_tick'] for e in other),first['end_tick'])
        self.assertEqual(done[keys[-1]].end,tail['end_tick'])
        self.assertEqual(w.owner_offsets[owner],3*BF16_HIDDEN_ROW)
        self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],3*BF16_HIDDEN_ROW)
        self.assertEqual(w.moe_peer_return_stats['hbm_commit_pairs'],1)
        self.assertFalse(w.comm_release.pending)

    def test_hbm_pair_flushes_before_late_fragment(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_stripe_endpoints=True,
                 moe_return_pair_hbm=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        a = s.event('fixture.early','fixture/output',ticks=500)
        b = s.event('fixture.late','fixture/output',ticks=200000)
        keys = [(0,1,0),(0,2,0)]
        done = w.schedule_ready_returns([(ready.end,key,1,[ready],dict(output_row_offset=0))
                                         for key,ready in zip(keys,(a,b),strict=True)])
        self.assertLess(done[keys[0]].end,b.end)
        self.assertGreater(done[keys[1]].end,b.end)
        self.assertEqual(w.moe_peer_return_stats['hbm_commit_pairs'],0)
        self.assertEqual(w.backing.stats['write_bytes'],2*BF16_HIDDEN_ROW)
        self.assertFalse(w.comm_release.pending)

    def test_striped_returns_use_two_independent_existing_sender_slots(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_return_stripe_senders=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        dest,slot = 10,5
        a,b = (23,dest,slot),(24,dest,slot)
        original = w.return_sender_cores[slot]
        alternate = w.return_sender_alternates[slot]
        self.assertNotEqual(original,alternate)
        self.assertEqual(original//34,alternate//34)
        ready = s.event('fixture.produced','fixture/output',ticks=500)
        unlock = s.event('fixture.stale','fixture/primary_slot',ticks=200000)
        w.comm_release.get((dest,original))
        w.comm_release[dest,original] = unlock
        results = w.schedule_ready_returns([(ready.end,key,1,[ready],dict(output_row_offset=i))
                                            for i,key in enumerate((a,b))])
        self.assertLess(results[b].end,unlock.end)
        self.assertGreater(results[a].end,unlock.end)
        reads = [e for e in s.events if e['op_name']=='moe.peer_return_read.sram']
        self.assertEqual([(e['owner_card'],e['endpoint_core']) for e in reads],[(24,alternate),(23,original)])
        self.assertEqual(w.moe_peer_return_stats['alternate_sender_rows'],1)
        self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],2*BF16_HIDDEN_ROW)
        self.assertFalse(w.comm_release.pending)

    def test_source_prefetch_waits_for_source_slot_but_injection_waits_for_receiver(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_return_prefetch_before_rx=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        source = 10,w.return_sender_cores[5]
        receiver = 23,w._moe_aux_endpoint(10,5)
        producer = s.event('fixture.output','fixture/output',ticks=500)
        source_unlocked = s.event('fixture.old_tx','fixture/tx_slot',ticks=8000)
        receiver_unlocked = s.event('fixture.old_rx','fixture/rx_slot',ticks=60000)
        w.comm_release.get(source)
        w.comm_release[source] = source_unlocked
        w.comm_release.get(receiver)
        w.comm_release[receiver] = receiver_unlocked
        done = w.moe_return(10,5,23,2,[producer],output_row_offset=0)
        read, = [e for e in s.events if e['op_name']=='moe.peer_return_read.hbm']
        links = [e for e in s.events if e['op_name']=='moe.peer_return_transfer']
        commit, = [e for e in s.events if e['op_name']=='moe.peer_return_commit.hbm']
        self.assertGreaterEqual(read['start_tick'],source_unlocked.end)
        self.assertLess(read['end_tick'],receiver_unlocked.end)
        self.assertEqual({e['stream_launch_tick'] for e in links},{receiver_unlocked.end})
        self.assertGreaterEqual(commit['start_tick'],max(e['tail_arrival_tick'] for e in links))
        self.assertLessEqual(commit['end_tick'],done.end)
        self.assertEqual(w.moe_peer_return_stats['source_staged_before_receiver'],1)
        self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],2*BF16_HIDDEN_ROW)
        self.assertFalse(w.comm_release.pending)

    def test_cross_server_mxfp8_uses_both_slot_ranges_then_commits_bf16(self):
        h = dict(H,no_hbm=True,comm_slots=8,combine_tile_rows=32,unicast_flight_overlap=True,
                 moe_return_burst_payload_bytes=32760,nohbm_return_mxfp8=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        producer = s.event('fixture.output','fixture/producer',ticks=500)
        chunk = w.comm_release.stride//(BF16_HIDDEN_ROW+MXFP8_HIDDEN_ROW)
        rows = chunk+1
        done = w.moe_return(8,0,0,rows,[producer],output_row_offset=0)
        events = lambda name: [e for e in s.events if e['op_name']==name]
        pack = events('moe.return_mxfp8_pack.writeback')
        wire = events('moe.peer_return_transfer.destination_sram_write')
        unpack = events('moe.return_mxfp8_unpack.writeback')
        self.assertEqual([e['bytes'] for e in wire],[chunk*MXFP8_HIDDEN_ROW,MXFP8_HIDDEN_ROW])
        for n,p,b,u in zip((chunk,1),pack,wire,unpack,strict=True):
            self.assertEqual(p['staging_output_offset_bytes'],n*BF16_HIDDEN_ROW)
            self.assertEqual(p['bytes'],b['bytes'])
            self.assertEqual(u['staging_input_offset_bytes'],p['staging_output_offset_bytes'])
            self.assertEqual(u['bytes'],n*BF16_HIDDEN_ROW)
            self.assertLessEqual(p['end_tick'],b['start_tick'])
            self.assertLessEqual(b['end_tick'],u['start_tick'])
        commit = events('moe.peer_return_commit.sram_write')
        self.assertEqual(sum(e['bytes'] for e in commit),rows*BF16_HIDDEN_ROW)
        for last, write in zip(unpack,commit,strict=True):
            self.assertLessEqual(last['end_tick'],write['start_tick'])
        self.assertEqual(done.end,max(e['end_tick'] for e in commit))
        w.moe_return(1,0,0,1,[producer],output_row_offset=0)
        self.assertEqual(events('moe.peer_return_transfer.destination_sram_write')[-1]['bytes'],BF16_HIDDEN_ROW)
        self.assertEqual(w.moe_peer_return_stats['mxfp8_rows'],rows)
        self.assertFalse(w.comm_release.pending)

    def test_mxfp8_producers_pack_columns_instead_of_gathering_bf16(self):
        for distributed in (False, True):
            h = dict(H,no_hbm=True,comm_slots=8,combine_tile_rows=32,unicast_flight_overlap=True,
                     attention_moe_overlap=True,expert_decoded_panels=True,moe_return_source_sram=True,
                     nohbm_return_mxfp8=True,nohbm_return_mxfp8_shards=distributed)
            w = PeerReturnWorkload(h,M,512,True)
            s = w.s
            s.context = dict(iteration_id=1,layer_id=0)
            owner,expert,slot,rows = 0,8,1,2
            w.return_sram_groups[expert,slot] = {}
            produced = s.event('fixture.output','fixture/producer',ticks=500)
            finished = w.moe_return(expert,slot,owner,rows,[produced],output_row_offset=7)
            events = lambda name: [e for e in s.events if e['op_name']==name]
            pack = events('moe.return_mxfp8_pack.writeback')
            wire, = events('moe.peer_return_transfer.destination_sram_write')
            unpack, = events('moe.return_mxfp8_unpack.writeback')
            commit, = events('moe.peer_return_commit.sram_write')
            self.assertEqual(len(pack),16 if distributed else 1)
            self.assertEqual(sum(e['bytes'] for e in pack),wire['bytes'])
            self.assertEqual(wire['bytes'],rows*MXFP8_HIDDEN_ROW)
            self.assertEqual(unpack['bytes'],commit['bytes'])
            self.assertEqual(commit['bytes'],rows*BF16_HIDDEN_ROW)
            self.assertLessEqual(wire['end_tick'],unpack['start_tick'])
            self.assertLessEqual(unpack['end_tick'],commit['start_tick'])
            self.assertEqual(finished.end,commit['end_tick'])
            self.assertFalse(w.comm_release.pending)
            if distributed:
                root, = [e for e in pack if e['staging_output_offset_bytes']]
                gathered, = events('moe.return_mxfp8_shard_gather.writeback')
                self.assertEqual(root['bytes']+gathered['bytes'],wire['bytes'])
                self.assertEqual(gathered['bytes'],sum(n for _,n in gathered['return_packed_ranges']))
                self.assertEqual(sum(e['bytes'] for e in events('moe.return_mxfp8_shard_read')),gathered['bytes'])
                self.assertFalse(events('moe.peer_return_sram_shard_read'))
                self.assertLessEqual(gathered['end_tick'],wire['start_tick'])

    def test_streamed_sram_shards_pack_disjoint_columns_before_slowest_read(self):
        cases = {}
        owner, expert_card, slot, rows = 0, 17, 3, 4
        slow_core, sender = GROUPS[slot][-1], GROUPS[slot][0]
        for streaming,capture in ((False,True),(True,True),(True,False)):
            h = dict(H,comm_slots=1,combine_tile_rows=32,expert_decoded_panels=True,
                     attention_moe_overlap=True,moe_return_source_sram=True,
                     moe_return_stream_sram_shards=streaming,unicast_flight_overlap=True)
            w = PeerReturnWorkload(h,M,512,capture)
            s = w.s
            s.context = dict(iteration_id=1,layer_id=0)
            w.return_sram_groups[expert_card,slot] = {}
            s.memory(expert_card,100000000,[],'fixture.pause',hbm=False,core=slow_core)
            done = w.moe_return(expert_card,slot,owner,rows,[],output_row_offset=11)
            self.assertFalse(w.comm_release.pending)
            self.assertEqual(w.moe_peer_return_stats['peer_payload_bytes'],rows*BF16_HIDDEN_ROW)
            cases[streaming,capture] = (w,done)
        base,before = cases[False,True]
        stream,after = cases[True,True]
        fast,after_fast = cases[True,False]
        self.assertLess(after.end,before.end)
        self.assertEqual(after,after_fast)
        self.assertEqual(dict(stream.s.stats),dict(fast.s.stats))
        reads = [e for e in stream.s.events if e['op_name']=='moe.peer_return_sram_shard_read']
        packs = [e for e in stream.s.events if e['op_name']=='moe.peer_return_sram_pack']
        self.assertEqual(len(reads),len(packs))
        self.assertEqual(len(packs),len(GROUPS[slot]))
        self.assertLess(min(e['start_tick'] for e in packs),max(e['end_tick'] for e in reads))
        covered = [i for e in packs for first,n in e['return_column_runs'] for i in range(first,first+n)]
        self.assertEqual(sorted(covered),list(range(5120)))
        self.assertEqual(sum(e['bytes'] for e in packs),rows*BF16_HIDDEN_ROW)
        self.assertTrue(all(e['resource'].endswith(f'/Core {sender}/SRAM') for e in packs))
        sends = [e for e in stream.s.events if e['op_name']=='moe.peer_return_transfer.source_sram_read']
        self.assertEqual(len(sends),1)
        self.assertGreaterEqual(sends[0]['start_tick'],max(e['end_tick'] for e in packs))
        self.assertEqual(stream.moe_peer_return_stats['sram_gather_noc_bytes'],
                         base.moe_peer_return_stats['sram_gather_noc_bytes'])
        self.assertEqual(stream.backing.stats['write_bytes'],base.backing.stats['write_bytes'])

    def test_switch_ingress_can_stage_while_owner_receive_slot_is_held(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_buffered_return_switch=True,
                 unicast_flight_overlap=True,moe_return_burst_payload_bytes=32760)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        expert,owner,slot = 17,0,3
        receiver = owner,w._moe_aux_endpoint(expert,slot)
        blocked = s.event('fixture.completed','fixture/old_rx',ticks=200000)
        w.comm_release.get(receiver)
        w.comm_release[receiver] = blocked
        done = w.moe_return(expert,slot,owner,4,[],output_row_offset=9)
        ingress = [e for e in s.events if e.get('switch_leg')=='ingress']
        egress = [e for e in s.events if e.get('switch_leg')=='egress']
        received, = [e for e in s.events if e['op_name']=='moe.peer_return_transfer.destination_sram_write']
        self.assertEqual(len({e['transfer_id'] for e in ingress}),2)
        self.assertLess(max(e['tail_arrival_tick'] for e in ingress),blocked.end)
        self.assertGreaterEqual(min(e['start_tick'] for e in egress),blocked.end)
        self.assertGreaterEqual(received['start_tick'],max(e['tail_arrival_tick'] for e in egress))
        self.assertEqual(w.comm_release.next_release_tick(receiver),done.end)
        self.assertFalse(w.comm_release.pending)

    def test_slot_wait_only_packs_already_ready_disjoint_fragments(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_return_burst_payload_bytes=32760,
                 moe_coalesce_ready_returns=True,expert_decoded_panels=True,
                 attention_moe_overlap=True,moe_return_source_sram=True,moe_return_sram_spill=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        w.return_sram_groups[10,5] = {}
        limit = w.return_sram_layout['rows']
        source,owner = (10,w.return_sender_cores[5]),23
        busy = s.event('fixture.occupied','fixture/slot',ticks=80000)
        w.comm_release.get(source)
        w.comm_release[source] = busy
        early = s.event('fixture.output','fixture/early',ticks=1000)
        second = s.event('fixture.output','fixture/second',ticks=40000)
        late = s.event('fixture.output','fixture/late',ticks=1000000)
        keys = [(owner,10,5,i) for i in range(3)]
        work = [(d.end,key,n,[d],dict(output_row_offset=offset))
                for d,key,n,offset in zip((early,second,late),keys,(1,2,1),(2,limit+2,4))]
        visible = w.schedule_ready_returns(work)

        self.assertEqual(visible[keys[0]],visible[keys[1]])
        self.assertLess(visible[keys[0]].end,late.end)
        self.assertGreater(visible[keys[2]].end,late.end)
        self.assertEqual(w.moe_peer_return_stats['peer_chunks'],2)
        self.assertEqual(w.moe_peer_return_stats['coalesced_packets'],1)
        self.assertEqual(w.moe_peer_return_stats['coalesced_fragments'],2)
        self.assertEqual(w.owner_offsets[owner],4*BF16_HIDDEN_ROW)
        commits = [e for e in s.events if e['op_name']=='moe.peer_return_commit.hbm']
        packed,plain = commits
        self.assertEqual(packed['source_row_ranges'],((2,1),(limit+2,2)))
        self.assertEqual(packed['coalesced_fragment_keys'],tuple(keys[:2]))
        self.assertEqual(packed['packet_ready_tick'],busy.end)
        self.assertEqual([packed['bytes'],plain['bytes']],[3*BF16_HIDDEN_ROW,BF16_HIDDEN_ROW])
        spill, = [e for e in s.events if e['op_name']=='moe.peer_return_read.hbm']
        self.assertEqual(spill['output_row_offset'],limit+2)
        self.assertEqual(spill['slot_data_offset_bytes'],BF16_HIDDEN_ROW)
        self.assertEqual(spill['bytes'],2*BF16_HIDDEN_ROW)
        shards = [e for e in s.events if e['op_name']=='moe.peer_return_sram_shard_read']
        self.assertEqual({e['output_row_offset'] for e in shards},{2,4})
        self.assertEqual(sum(e['bytes'] for e in shards),2*BF16_HIDDEN_ROW)
        self.assertTrue(all(e['start_tick']>=busy.end for e in shards))
        self.assertEqual(w.direct_staging_stats['network_payload_bytes'],4*BF16_HIDDEN_ROW)
        self.assertFalse(w.comm_release.pending)
        self.assertLessEqual(max(s.free.values()),visible[keys[2]].end)

    def test_large_index_workspace_waits_for_the_previous_sram_reader(self):
        h = dict(H, comm_slots=8, combine_tile_rows=32, expert_decoded_panels=True,
                 attention_moe_overlap=True, moe_return_source_sram=True,
                 index_prefix_merge=True, index_full_scan_two_banks=True)
        w = PeerReturnWorkload(h,M,512)
        s = w.s
        initial = s.join('fixture.input',[])
        drain = s.event('fixture.pack','fixture/return',ticks=100)
        w.return_sram_read_release[0,5] = drain
        with patch.object(PanelWorkload,'attention',side_effect=lambda card,dep,*_:dep):
            self.assertEqual(w.attention(0,initial,2,32,False),initial)
            self.assertEqual(w.attention(0,initial,20,32,False).end,drain.end)
            self.assertEqual(w.attention(1,initial,20,32,False),initial)

    def test_sram_spill_uses_one_network_message_for_a_split_row_range(self):
        h = dict(H, comm_slots=8, combine_tile_rows=32, expert_decoded_panels=True,
                 attention_moe_overlap=True, moe_return_source_sram=True, moe_return_sram_spill=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        start = w.return_sram_layout['rows']-4
        w.return_sram_groups[10,5] = {start: []}
        ready = s.event('fixture.produced','fixture/output',ticks=1000)
        tile = w.expert_output(10,5,8,ready,output_row_offset=start)
        w.moe_return(10,5,23,8,[tile],output_row_offset=start)
        spill = next(e for e in s.events if e['op_name']=='moe.peer_return_read.hbm')
        self.assertEqual(spill['output_row_offset'],start+4)
        self.assertEqual(spill['bytes'],4*BF16_HIDDEN_ROW)
        self.assertEqual(spill['slot_data_offset_bytes'],4*BF16_HIDDEN_ROW)
        self.assertEqual(w.backing.stats['write_bytes'],12*BF16_HIDDEN_ROW)
        links = [e for e in s.events if e['op_name']=='moe.peer_return_transfer']
        self.assertEqual(len({e['transfer_id'] for e in links}),1)
        self.assertEqual({e['bytes'] for e in links},{math.ceil(8*BF16_HIDDEN_ROW/52)*64})
        self.assertEqual(w.moe_peer_return_stats['sram_peer_rows'],4)
        self.assertEqual(w.direct_staging_stats['network_payload_bytes'],8*BF16_HIDDEN_ROW)
        self.assertFalse(w.comm_release.pending)

    def test_sram_output_retains_columns_until_sender_packs_them(self):
        h = dict(H, comm_slots=8, combine_tile_rows=32, expert_decoded_panels=True,
                 attention_moe_overlap=True, moe_return_source_sram=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1, layer_id=0)
        w.return_sram_groups[10,5] = {0: [(0,1)]}
        output = s.event('fixture.produced','fixture/output',ticks=1000)
        tile = w.expert_output(10,5,8,output,output_row_offset=0)
        received = w.moe_return(10,5,23,7,[tile],output_row_offset=1)
        packed = next(e for e in s.events if e['op_name']=='moe.peer_return_sram_pack')
        first_new_event = len(s.events)
        s.context['layer_id'] = 1
        w.expert_output(10,5,8,output,output_row_offset=0)
        new_writes = [e for e in s.events[first_new_event:] if e['op_name']=='expert.return_sram_tile_write']
        self.assertEqual(len(new_writes),len(GROUPS[5]))
        self.assertTrue(all(e['ready_tick'] >= packed['end_tick'] for e in new_writes))
        self.assertEqual(w.backing.stats['read_bytes'],0)
        self.assertEqual(w.backing.stats['write_bytes'],9*BF16_HIDDEN_ROW)
        self.assertEqual(w.direct_staging_stats['network_payload_bytes'],7*BF16_HIDDEN_ROW)
        shards = [e for e in s.events if e['op_name']=='moe.peer_return_sram_shard_read']
        self.assertEqual(sum(e['bytes'] for e in shards),7*BF16_HIDDEN_ROW)
        self.assertLessEqual(packed['end_tick'],received.end)
        self.assertFalse(w.comm_release.pending)

    def test_sender_next_to_egress_reuses_existing_ports_and_slot(self):
        h = dict(H,comm_slots=1,combine_tile_rows=32,moe_return_egress_sender=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        self.assertEqual(w.return_sender_cores[5],99)
        occupied = s.event('fixture.source_slot','fixture/old_packet',ticks=80000)
        ready = s.event('fixture.produced','fixture/input',ticks=1000)
        w.comm_release.get((10,99))
        w.comm_release[10,99] = occupied
        result = w.schedule_ready_returns([(ready.end,(23,10,5),1,[ready],{'output_row_offset':0})])
        read = next(e for e in s.events if e['op_name']=='moe.peer_return_read.sram')
        self.assertEqual(read['endpoint_core'],99)
        self.assertEqual(read['ready_tick'],occupied.end)
        self.assertEqual(w.backing.stats['read_bytes'],BF16_HIDDEN_ROW)
        self.assertEqual(w.backing.stats['write_bytes'],BF16_HIDDEN_ROW)
        self.assertLessEqual(max(s.free.values()),result[23,10,5].end)
        self.assertFalse(w.comm_release.pending)

    def test_return_bursts_preserve_transaction_and_wire_bytes(self):
        h = dict(H,comm_slots=8,combine_tile_rows=32,moe_return_burst_payload_bytes=32760)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        ready = s.event('fixture.produced','fixture/input',ticks=1000)
        result = w.moe_return(10,5,23,7,[ready],output_row_offset=1)
        data = 7*BF16_HIDDEN_ROW
        events = s.events
        reads = [e for e in events if e['op_name']=='moe.peer_return_read.hbm']
        commits = [e for e in events if e['op_name']=='moe.peer_return_commit.hbm']
        links = [e for e in events if e['op_name']=='moe.peer_return_transfer']
        wires = {}
        for e in links:
            key = tuple(e['modeled_link'])
            wires[key] = wires.get(key,0)+e['bytes']
        self.assertTrue(wires)
        self.assertEqual(set(wires.values()),{math.ceil(data/52)*64})
        bursts = sorted({(e['return_burst_offset'],e['return_burst_bytes']) for e in links})
        self.assertEqual(bursts,[(0,32760),(32760,32760),(65520,data-65520)])
        self.assertEqual([e['bytes'] for e in reads],[data])
        self.assertEqual([e['bytes'] for e in commits],[data])
        self.assertGreaterEqual(commits[0]['start_tick'],max(e['tail_arrival_tick'] for e in links))
        self.assertEqual(w.direct_staging_stats['network_payload_bytes'],data)
        self.assertEqual(w.comm_release.summary()['max_message_bytes'],data)
        self.assertLessEqual(max(s.free.values()),result.end)

    def test_routed_rows_commit_before_combine_and_fit_existing_slots(self):
        h = dict(H, comm_slots=8, combine_tile_rows=32, moe_stripe_endpoints=True)
        work = PeerReturnWorkload(h, M, 512, True)
        work.return_top = 6
        s = work.s
        s.context = {'iteration_id': 1, 'layer_id': 0}
        rows = work.comm_release.stride // BF16_HIDDEN_ROW + 1
        half = rows // 2
        with forbid_legacy_hbm(work):
            slow = s.event('fixture.expert_output', 'fixture/producer0', ticks=80000)
            fast = s.event('fixture.expert_output', 'fixture/producer1', ticks=20000)
            local = work.moe_return(0, 0, 0, rows, [fast], output_row_offset=0)
            same_server = work.moe_return(1, 0, 0, rows, [fast], output_row_offset=rows)
            inter_server = work.moe_return(8, 1, 0, rows, [slow], output_row_offset=2 * rows)
            early = work.stage(0, 'moe.weighted_combine', [local, same_server],
                               1, 1, cores=MAIN, token_rows=half, token_offset=0)
            late = work.stage(0, 'moe.weighted_combine', [local, same_server, inter_server],
                              1, 1, cores=MAIN, token_rows=half, token_offset=half)
        events = s.events
        data_events = [e for e in events if e['op_name'] == 'moe.peer_return_commit.hbm']
        gathers = [e for e in events if e['op_name'] == 'moe.peer_return_gather.hbm']
        self.assertEqual(local.end, fast.end)
        self.assertEqual(len(data_events), 4)
        self.assertEqual(sum(e['bytes'] for e in data_events), 2 * rows * BF16_HIDDEN_ROW)
        self.assertLessEqual(max(e['bytes'] for e in data_events), work.comm_release.stride)
        self.assertEqual({e['source_card'] for e in data_events}, {1, 8})
        self.assertEqual({e['card_id'] for e in data_events}, {0})
        for previous, current in zip(data_events, data_events[1:]):
            self.assertEqual(previous['destination_offset_bytes'] + previous['bytes'],
                             current['destination_offset_bytes'])
        self.assertEqual(work.owner_offsets[0], 3 * rows * BF16_HIDDEN_ROW)
        self.assertLessEqual(work.owner_offsets[0], work.memory['moe_peer_return_spool_bytes'])
        self.assertLessEqual(work.memory['per_card_hbm_bytes'], h['hbm_bytes_per_card'])
        self.assertEqual(gathers[0]['ready_tick'], same_server.end)
        self.assertEqual(gathers[1]['ready_tick'], inter_server.end)
        self.assertLess(gathers[0]['start_tick'], inter_server.end)
        self.assertEqual(sum(e['bytes'] for e in gathers), 2 * half * 6 * BF16_HIDDEN_ROW)
        self.assertTrue(all(e['endpoint_count'] == len(MAIN) for e in gathers))
        self.assertTrue(any(e.get('source_card') == 1 and '/Mesh/' in (e['resource'] or '')
                            for e in events))
        self.assertTrue(any(e.get('source_card') == 8 and 'Shared Port' in (e['resource'] or '')
                            for e in events))
        seen = {}
        for e in events:
            self.assertLessEqual(e['ready_tick'], e['start_tick'])
            self.assertTrue(all(seen[i] <= e['ready_tick'] for i in e['dependency_ids']))
            seen[e['event_id']] = e['end_tick']
        self.assertFalse(work.comm_release.pending)
        self.assertGreater(late.end, early.end)
        self.assertLessEqual(max(s.free.values()), late.end)

    def test_spanning_bucket_can_return_and_unlock_only_its_ready_rows(self):
        h = dict(H,comm_slots=8,combine_tile_rows=32,return_ready_order=True,
                 moe_stream_return_tiles=True)
        w = PeerReturnWorkload(h,M,512,True)
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        shared = s.event('fixture.shared','fixture/shared',ticks=100)
        first = s.event('fixture.first','fixture/first',ticks=1000)
        second = s.event('fixture.second','fixture/second',ticks=400_000)
        parts = stream_return_fragments(31,bytes([0,1,1]),[first,second])
        self.assertEqual(parts,[(31,1,first,1),(32,2,second,2)])
        jobs = [(done.end,(0,8,1,i),rows,[done],dict(output_row_offset=offset,token_group_mask=mask))
                for i,(offset,rows,done,mask) in enumerate(parts)]
        receipts = w.schedule_ready_returns(jobs)
        phases = route_ready_groups([(mask,receipts[0,8,1,i])
                                     for i,(_,_,_,mask) in enumerate(parts)],shared,64,32)
        self.assertEqual(phases,[(0,[shared,receipts[0,8,1,0]]),(1,[shared,receipts[0,8,1,1]])])
        commits = [e for e in s.events if e['op_name']=='moe.peer_return_commit.hbm']
        self.assertEqual([e['output_row_offset'] for e in commits],[31,32])
        self.assertEqual([e['destination_offset_bytes'] for e in commits],[0,BF16_HIDDEN_ROW])
        self.assertEqual([e['token_group_mask'] for e in commits],[1,2])
        self.assertEqual(sum(e['bytes'] for e in commits),3*BF16_HIDDEN_ROW)
        self.assertLess(commits[0]['end_tick'],second.end)
        self.assertGreaterEqual(commits[1]['start_tick'],second.end)
        self.assertFalse(w.comm_release.pending)
        self.assertLessEqual(max(s.free.values()),receipts[0,8,1,1].end)

    def test_ready_order_rechecks_receiver_slot_after_another_issue(self):
        h = dict(H, comm_slots=1, combine_tile_rows=32, moe_stripe_endpoints=True)
        work = PeerReturnWorkload(h, M, 512, True)
        s = work.s
        s.context = {'iteration_id': 1, 'layer_id': 0}
        jobs = []
        for dest, delay in ((5, 20), (2, 100), (1, 10)):
            done = s.event('fixture.expert_output', f'fixture/producer{dest}', ticks=delay)
            jobs.append((done.end, (0, dest, 0), 1, [done], {'output_row_offset': 0}))
        # Cards 1 and 5 use the same receiver. Card 2 can pass while it is busy.
        with patch.object(work, 'moe_return', wraps=work.moe_return) as returned:
            done = work.schedule_ready_returns(jobs)
        self.assertEqual([call.args[0] for call in returned.call_args_list], [1, 2, 5])
        self.assertEqual(set(done), {(0, 1, 0), (0, 2, 0), (0, 5, 0)})
        self.assertEqual(work.moe_peer_return_stats['credit_requeues'], 1)
        transfer_read = next(e for e in s.events if e['op_name'] == 'moe.peer_return_read.hbm'
                             and e['source_card'] == 5)
        self.assertGreaterEqual(transfer_read['ready_tick'], done[0, 1, 0].end)
        self.assertFalse(work.comm_release.pending)

    def test_rejects_unstreamed_or_conflicting_layout(self):
        with self.assertRaisesRegex(ValueError, 'require streaming'):
            PeerReturnWorkload(dict(H, combine_tile_rows=32), M, 512,
                               pipeline_policy='serial')
        with self.assertRaisesRegex(ValueError, 'single MoE return'):
            PeerReturnWorkload(dict(H, combine_tile_rows=32, direct_combine_receive=True),
                               M, 512)
