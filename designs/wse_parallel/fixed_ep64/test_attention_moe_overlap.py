"""Causal and byte-count checks for streamed attention-to-MoE handoff."""
import unittest

from .attention_moe_overlap import AttentionMoEOverlapWorkload, AttentionWave
from .hbm_workload import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW
from .pipeline import pack_arrivals, route_ready_groups
from .test_hbm_workload import H, M


def make_workload(**config):
    h = dict(H, combine_tile_rows=32, comm_slots=8, fp8_dispatch=True,
             moe_stripe_endpoints=True, mhc_split_k=True)
    h.update(config)
    # Conversion costs are irrelevant to these lifetime assertions. Reuse the
    # serial/batched event paths with the actual vector probe tile geometry.
    h['ssm_vector'] = dict(pes=4, tile_elements=1024, fp4_cycles=80, fp8_cycles=80, cast_cycles=40)
    result = AttentionMoEOverlapWorkload(h, M, 512, True)
    result.s.context = dict(iteration_id=1, layer_id=0)
    return result


class AttentionMoEOverlapTest(unittest.TestCase):
    def test_shared_expert_tiles_use_separate_finite_staging_and_wait_for_each_wave(self):
        w = make_workload(moe_shared_wave_overlap=True)
        s = w.s
        producers = [s.event('fixture.shared_input',f'fixture/wave/{i}',ticks=ticks)
                     for i,ticks in enumerate((20,20_000_000,40_000_000))]
        w.wave_bank_release[0] = producers[-1]
        waves = [AttentionWave(d,d,d,d) for d in producers]
        done = w.schedule_shared(0,65,0,waves)
        reads = [e for e in s.events if e['op_name'] == 'shared.input.hbm']
        writes = [e for e in s.events if e['op_name'] == 'expert.output_spool_write.hbm']
        self.assertEqual([e['input_row_offset'] for e in reads],[0,32,64])
        self.assertEqual([e['output_row_offset'] for e in writes],[0,32,64])
        self.assertEqual([e['bytes'] for e in reads],[r*16*BF16_HIDDEN_ROW for r in (32,32,1)])
        self.assertLess(reads[0]['end_tick'],producers[-1].end)
        self.assertGreaterEqual(reads[2]['start_tick'],writes[0]['end_tick'])
        self.assertEqual(w.pipeline_stats['shared_inputs_visible_before_frontend_release'],2)
        arena = w.memory['shared_wave_staging']
        for i,e in enumerate(reads):
            self.assertGreaterEqual(e['start_tick'],producers[i].end)
            self.assertEqual(e['expert_buffer_region_base'],arena['base'])
            self.assertEqual(e['expert_buffer_relative_offset'],(i%2)*arena['bank_stride_bytes'])
        for row in w.memory['per_core']:
            if row['group'] == 7:
                self.assertEqual(row['total'],arena['base']+arena['bytes'])
            self.assertLessEqual(row['total'],w.h['sram_bytes_per_core'])
        self.assertLessEqual(max(s.free.values()),done.end)

    def test_attention_cannot_reuse_a_bank_until_its_frontend_drains(self):
        w = make_workload()
        s = w.s
        visible = w.attention(0, s.join('initial', []), 0, 96, False)
        waves = w.attention_waves[0]
        self.assertEqual(len(waves), 3)
        self.assertEqual(visible.end, w.attention_end_ticks[0])
        self.assertGreaterEqual(w.wave_bank_release[0].end, visible.end)
        for i, wave in enumerate(waves):
            self.assertGreaterEqual(wave.bank_released.end, max(wave.shared_input.end,
                                                               wave.packed_input.end, wave.routed.end))
            self.assertTrue(any(e['op_name'] == 'moe.frontend_bank_release' and
                                e['query_tile'] == i and e['event_id'] == wave.bank_released.id
                                for e in s.events))
        reused = [e for e in s.events if e['op_name'] == 'mHC.attn_pre.coefficients.input_sram_read'
                  and e.get('query_tile') == 2]
        self.assertTrue(reused)
        self.assertTrue(all(e['ready_tick'] >= waves[0].bank_released.end for e in reused))
        for op, row in (('shared.input_spool_write', BF16_HIDDEN_ROW),
                        ('moe.dispatch_mxfp8_spool', MXFP8_HIDDEN_ROW)):
            writes = [e for e in s.events if e['op_name'] == op+'.hbm']
            self.assertEqual([e['tensor_offset_bytes'] for e in writes], [0,32*row,64*row])
            self.assertEqual(sum(e['bytes'] for e in writes), 96*row)
        self.assertFalse(any(e['op_name'].startswith('moe.dispatch_bf16_read') for e in s.events))
        self.assertLessEqual(max(s.free.values()), w.wave_bank_release[0].end)

    def test_packet_waits_for_its_exact_producer_mask(self):
        w = make_workload()
        s = w.s
        def timed(name, ticks):
            return s.event(name, 'fixture/'+name, ticks=ticks)
        first_route, first_pack = timed('route0', 5000), timed('pack0', 11000)
        last_route, last_pack = timed('route1', 1100000), timed('pack1', 1200000)
        w.attention_waves[0] = [AttentionWave(first_route,first_pack,first_pack,first_pack),
                                AttentionWave(last_route,last_pack,last_pack,last_pack)]
        w.attention_end_ticks[0] = 1000000
        w.fp8_spools = {}
        route = {0: {(1,0): 1, (8,0): 2}}
        masks = {0: {(1,0): 0b01, (8,0): 0b11}}
        offsets = {(0,1,0): 0, (0,8,0): 2}
        results = list(w.dispatch_moe_buckets(route,None,None,masks,offsets,False))
        self.assertEqual([key[1] for key,_,_ in results],[1,8])
        a, b = [result[-1] for result in results]
        self.assertLess(a.end, w.attention_end_ticks[0])
        self.assertGreater(b.end, last_pack.end)
        rows = [e for e in s.events if e['op_name']=='moe.dispatch_source_read.hbm']
        self.assertEqual([(e['source_wave_mask'],e['input_row_offset']) for e in rows],[(1,0),(3,2)])
        self.assertGreaterEqual(rows[0]['ready_tick'],first_pack.end)
        self.assertLess(rows[0]['start_tick'],last_route.end)
        self.assertGreaterEqual(rows[1]['ready_tick'],last_pack.end)
        self.assertEqual(sum(e['bytes'] for e in rows),3*MXFP8_HIDDEN_ROW)
        self.assertEqual(w.direct_staging_stats['network_payload_bytes'],3*(MXFP8_HIDDEN_ROW+8))
        self.assertEqual(w.wave_dispatch_profile[0]['visible_before_attention_finish'],1)
        self.assertFalse(w.comm_release.pending)
        self.assertLessEqual(max(s.free.values()),b.end)

    def test_split_dispatch_uses_distinct_claims_tiles_and_returns_for_the_same_peer(self):
        w = make_workload(moe_receiver_append=True,moe_split_dispatch=True)
        s = w.s
        w.fp8_spools = {}
        first = s.event('fixture.first_window','fixture/first',ticks=10)
        last = s.event('fixture.last_window','fixture/last',ticks=1_000_000)
        producers = [first]*4 + [last]
        w.attention_waves[0] = [AttentionWave(d,d,d,d) for d in producers]
        w.attention_end_ticks[0] = last.end
        route = {0: {(8,0,0): 32, (8,0,1): 1}}
        masks = {0: {(8,0,0): 0b00001, (8,0,1): 0b10000}}
        first_key,last_key = (0,8,0,0),(0,8,0,1)
        fragments = list(w.dispatch_moe_buckets(route,None,None,masks,{first_key:0,last_key:32},False))
        self.assertEqual([r[0] for r in fragments],[first_key,last_key])
        self.assertLess(fragments[0][2].end,last.end)
        self.assertGreater(fragments[1][2].end,last.end)
        self.assertEqual(set(w.expert_inbox_claims),{first_key,last_key})
        jobs,rows = pack_arrivals(fragments,append_claims=w.expert_inbox_claims)
        self.assertEqual([j['rows'] for j in jobs],[32,1])
        self.assertEqual([rows[k]['row_offset'] for k in (first_key,last_key)],[0,32])
        self.assertEqual([rows[k]['tiles'] for k in (first_key,last_key)],[[0],[1]])
        ready = w.schedule_ready_returns([(d.end,key,n,[d],{
            'output_row_offset':rows[key]['row_offset'],'dispatch_window':key[3],
        }) for key,n,d in fragments])
        self.assertEqual(set(ready),{first_key,last_key})
        groups = dict(route_ready_groups([(1,ready[first_key]),(16,ready[last_key])],first,160,32))
        self.assertEqual(groups[0],[first,ready[first_key]])
        self.assertEqual(groups[4],[first,ready[last_key]])
        self.assertEqual(w.owner_offsets[0],33*BF16_HIDDEN_ROW)
        self.assertFalse(w.comm_release.pending)
        self.assertLessEqual(max(s.free.values()),max(d.end for d in ready.values()))

    def test_router_weight_tails_are_disjoint_and_fill_once_per_card_layer(self):
        w = make_workload(moe_router_bank_tail=True)
        s = w.s
        shard = w.weights['0.router']['shards'][0]
        # Exercise a specific nonresident shard regardless of the fixture's
        # resident weight budget. Two actual attention waves consume it.
        shard['resident'] = False
        w.attention(0,s.join('first_layer',[]),0,64,False)
        fills = [e for e in s.events if e['op_name']=='moe.router_bank_tail_fill.hbm']
        self.assertEqual(len(fills),2)
        self.assertEqual(w.pinned_router_weight_bytes,shard['bytes'])
        stride = w.attention_layout['bank_stride_bytes']
        used = w.attention_layout['bank_required_bytes']
        for bank,f in enumerate(fills):
            self.assertEqual(f['tensor_offset_bytes'],bank*stride+used)
            self.assertEqual(f['bytes'],shard['bytes']//2)
            self.assertLessEqual(f['tensor_offset_bytes']+f['bytes'],(bank+1)*stride)
            self.assertEqual(f['k_offset'],bank*2560)
        consumers = [e for e in s.events if e['op_name']=='moe.router']
        self.assertTrue(consumers)
        self.assertEqual({e['query_tile'] for e in consumers},{0,1})
        self.assertGreaterEqual(min(e['start_tick'] for e in consumers),max(f['end_tick'] for f in fills))
        self.assertFalse(shard['resident'])
        s.context['layer_id'] = 2
        w.router_logits(0,2,32,w.wave_bank_release[0])
        self.assertEqual(len([e for e in s.events if e['op_name']=='moe.router_bank_tail_fill.hbm']),2)

    def test_expert_hbm_gather_charges_each_range_and_preserves_dense_tile_offsets(self):
        w = make_workload(moe_arrival_tiles=True)
        w.fp8_spools = {}
        s = w.s
        ready = s.event('fixture.gather_source','fixture/source',ticks=5000)
        done = w.expert_input(8,2,8,[ready],False,input_row_offset=0,input_rows=8,
                              input_ranges=[(40,3),(0,5)])
        reads = [e for e in s.events if e['op_name']=='expert.mxfp8_input_gather.hbm']
        self.assertEqual([(e['source_row_offset'],e['input_rows'],e['destination_buffer_row_offset'])
                          for e in reads],[(40,3,0),(0,5,3)])
        self.assertEqual(sum(e['bytes'] for e in reads),16*8*MXFP8_HIDDEN_ROW)
        self.assertTrue(all(e['ready_tick']>=ready.end for e in reads))
        unpack = [e for e in s.events if e['op_name']=='expert.mxfp8_unpack.read']
        self.assertEqual(len(unpack),16)
        self.assertTrue(all(e['ready_tick']>=max(r['end_tick'] for r in reads) for e in unpack))
        self.assertLessEqual(max(s.free.values()),done.end)

    def test_receiver_append_reuses_one_claim_and_waits_for_prior_layer_bank(self):
        w = make_workload(moe_receiver_append=True)
        s = w.s
        w.fp8_spools = {}
        previous = s.event('fixture.previous_expert','fixture/previous',ticks=1_000_000)
        w.expert_banks[8,0] = [previous,None]
        frontier = previous.end+400
        s.advance_frontier(frontier)
        ready = s.event('fixture.current_packet_source','fixture/current',ticks=1,not_before=frontier)
        count = w.comm_release.stride//(MXFP8_HIDDEN_ROW+8)+1
        visible = w.moe_dispatch(0,8,0,count,[ready],ready,packed_source=True,input_row_offset=77)
        records = s.events
        reset = [e for e in records if e['op_name']=='expert.inbox_append_reset']
        reservations = [e for e in records if e['op_name']=='expert.inbox_append_reserve']
        commits = [e for e in records if e['op_name']=='moe.dispatch_spool_write.hbm']
        self.assertEqual(len(reset),1)
        self.assertEqual(len(reservations),1)
        self.assertEqual(reset[0]['ready_tick'],previous.end)
        self.assertEqual(reset[0]['start_tick'],frontier)
        self.assertGreaterEqual(reservations[0]['ready_tick'],reset[0]['end_tick'])
        self.assertEqual(reservations[0]['reserved_rows'],count)
        self.assertEqual(len(commits),2)
        self.assertEqual({e['append_claim_id'] for e in commits},{reservations[0]['event_id']})
        self.assertTrue(all('input_row_offset' not in e for e in commits))
        self.assertGreaterEqual(min(e['ready_tick'] for e in commits),reservations[0]['end_tick'])
        self.assertEqual(sum(e['bytes'] for e in commits),count*MXFP8_HIDDEN_ROW)
        self.assertLessEqual(reset[0]['counter_offset_bytes']+8,w.h['core_comm_bytes'])
        self.assertLessEqual(max(s.free.values()),visible.end)
        self.assertFalse(w.comm_release.pending)

    def test_draft_uses_the_original_attention_boundary(self):
        w = make_workload()
        w.s.context['layer_id'] = 40
        w.attention(0, w.s.join('initial', []), 40, 24, True)
        self.assertFalse(w.attention_waves[0])
        self.assertIsNone(w.wave_bank_release[0])
        self.assertFalse(any(e['op_name'].startswith('moe.router') for e in w.s.events))
