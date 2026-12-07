"""Exercise local, server-mesh and uplink return paths on the fixed hardware."""

import math
import unittest
from unittest.mock import patch

from .hbm_workload import BF16_HIDDEN_ROW, DirectHBMWorkload
from .mapping import GROUPS, MAIN
from .peer_return import PeerReturnWorkload
from .test_hbm_workload import H, M, forbid_legacy_hbm


class PeerReturnTest(unittest.TestCase):
    def test_large_index_workspace_waits_for_the_previous_sram_reader(self):
        h = dict(H, comm_slots=8, combine_tile_rows=32, expert_decoded_panels=True,
                 attention_moe_overlap=True, moe_return_source_sram=True,
                 index_prefix_merge=True, index_full_scan_two_banks=True)
        w = PeerReturnWorkload(h,M,512)
        s = w.s
        initial = s.join('fixture.input',[])
        drain = s.event('fixture.pack','fixture/return',ticks=100)
        w.return_sram_read_release[0,5] = drain
        with patch.object(DirectHBMWorkload,'attention',side_effect=lambda card,dep,*_:dep):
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
        self.assertEqual(w.direct_hbm.stats['write_bytes'],12*BF16_HIDDEN_ROW)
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
        self.assertEqual(w.direct_hbm.stats['read_bytes'],0)
        self.assertEqual(w.direct_hbm.stats['write_bytes'],9*BF16_HIDDEN_ROW)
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
        self.assertEqual(w.direct_hbm.stats['read_bytes'],BF16_HIDDEN_ROW)
        self.assertEqual(w.direct_hbm.stats['write_bytes'],BF16_HIDDEN_ROW)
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
