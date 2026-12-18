"""Causal and byte-count checks for streamed attention-to-MoE handoff."""
import unittest
from types import SimpleNamespace

from wse_sim.model.attention_moe_overlap import AttentionMoEOverlapWorkload, AttentionWave
from wse_sim.model.dataflow import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW
from wse_sim.model.mapping import AUX, MAIN, ROUTER_K_CORES, align
from wse_sim.model.pipeline import pack_arrivals, route_ready_groups
from wse_sim.model.server_dispatch import HEADER_BYTES, RELAY_ROW, dispatch_window, relay_dispatch, relay_endpoints
from .test_dataflow import H, M


def make_workload(*,batch=512,**config):
    h = dict(H, combine_tile_rows=32, comm_slots=8, fp8_dispatch=True,
             moe_stripe_endpoints=True, mhc_split_k=True)
    h.update(config)
    # Conversion costs are irrelevant to these lifetime assertions. Reuse the
    # serial/batched event paths with the actual vector probe tile geometry.
    h['ssm_vector'] = dict(pes=4, tile_elements=1024, fp4_cycles=80, fp8_cycles=80, cast_cycles=40)
    result = AttentionMoEOverlapWorkload(h, M, batch, True)
    result.s.context = dict(iteration_id=1, layer_id=0)
    return result


class AttentionMoEOverlapTest(unittest.TestCase):
    def test_fp8_routed_cube_work_rate_and_scaled_operands(self):
        import math
        w = make_workload(expert_balanced_columns=True,expert_bf16_m16_tail=True,
                          nohbm_expert_down_m16_tail=True,
                          routed_expert_fp8=dict(convert_elements=1024,convert_cycles=19))
        w.s.context['expert_group'] = 0
        ready = w.s.event('fixture.activation',None)
        for op in ('expert.gate','expert.up','expert.down'):
            w._panel_gemm(0,op,'fixture',[(0,32,ready),(1,15,ready)])
        rate = w.h['cube_flops_per_s_per_core']['fp8']*w.h['cube_efficiency']
        spans,widths,observed = set(),set(),set()
        for event in w.s.events:
            if event['op_name'].endswith('.panel_accumulate'):
                k,n = event['k_size'],event['n_size']
                m = event.get('physical_m_rows',32)
                spans.add(k)
                widths.add(n)
                observed.add(event['op_name'])
                self.assertEqual((event['lhs_dtype'],event['rhs_dtype'],event['accumulator_dtype']),
                                 ('e4m3+e8m0','e4m3+e8m0','fp32'))
                self.assertEqual(event['FLOPs'],2*m*k*n)
                self.assertEqual(event['end_tick']-event['start_tick'],
                                 640*(k//128)+math.ceil(2*m*k*n*66e9/rate))
            elif event['op_name'].endswith('.panel_a_read'):
                self.assertEqual(event['bytes'],event.get('physical_m_rows',32)*event['k_size']*33//32)
            elif event['op_name'].endswith('.panel_b_ready'):
                self.assertEqual(event['bytes'],event['n_size']*event['k_size']*33//32)
        self.assertEqual(spans,{256,512})
        self.assertEqual(widths,{16,64})
        self.assertEqual(len(observed),3)

    def test_bf16_activation_prefetch_releases_two_operand_slots_in_order(self):
        runs = []
        for enabled in (False,True):
            w = make_workload(expert_balanced_columns=True,nohbm_expert_a_prefetch=enabled)
            w.s.context['expert_group'] = 0
            ready = w.s.event('fixture.activation',None)
            done, = w._panel_gemm(0,'expert.gate','fixture.gate',[(0,32,ready)])
            runs.append((w,done.end))
        (baseline,old_ticks),(trial,new_ticks) = runs
        self.assertEqual(trial.ledger,baseline.ledger)
        self.assertLess(new_ticks,old_ticks)
        events = {row['event_id']:row for row in trial.s.events}
        cubes = [row for row in events.values() if row['op_name']=='expert.gate.panel_accumulate'
                 and '/Core 0/' in row['resource']]
        self.assertEqual(len(cubes),30)
        overlapping = 0
        for index,cube in enumerate(cubes):
            read, = [events[dep] for dep in cube['dependency_ids']
                     if events[dep]['op_name']=='expert.gate.panel_a_read']
            slot = index%2
            self.assertEqual(read['activation_panel_slot'],slot)
            self.assertEqual(cube['activation_panel_slot'],slot)
            self.assertLessEqual(read['end_tick'],cube['start_tick'])
            if index>=2:
                self.assertIn(cubes[index-2]['event_id'],read['dependency_ids'])
                self.assertLessEqual(cubes[index-2]['end_tick'],read['start_tick'])
            if index:
                if index%10:
                    self.assertIn(cubes[index-1]['event_id'],cube['dependency_ids'])
                else:
                    self.assertTrue(any(events[dep]['op_name']=='expert.gate.output_write'
                                        for dep in cube['dependency_ids']))
                self.assertLessEqual(cubes[index-1]['end_tick'],cube['start_tick'])
                overlapping += read['start_tick']<cubes[index-1]['end_tick']
        self.assertGreater(overlapping,0)

    def test_short_bf16_tail_preserves_weights_and_charges_each_accumulator_access(self):
        def paired_gate(short):
            w = make_workload(expert_balanced_columns=True,expert_bf16_m16_tail=short)
            w.s.context['expert_group'] = 0
            ready = w.s.join('fixture.ready',[])
            w._panel_gemm(0,'expert.gate','fixture.gate',[(0,19,ready),(1,16,ready)])
            return w

        old,new = paired_gate(False),paired_gate(True)
        prefix = 'expert.gate.'
        self.assertEqual(old.ledger[prefix+'panel_packed_read'],new.ledger[prefix+'panel_packed_read'])
        self.assertEqual(old.ledger[prefix+'output_write'],new.ledger[prefix+'output_write'])
        self.assertEqual(old.ledger[prefix+'panel_accumulate']['FLOPs']
                         -new.ledger[prefix+'panel_accumulate']['FLOPs'],2*16*5120*2304)
        by_id = {e['event_id']:e for e in new.s.events}
        scratch = new.pipeline_layout['fields']['gate_up_partial_and_accumulator_fp32']
        writes = [e for e in new.s.events if e['op_name'] in
                  (prefix+'m16_partial_write',prefix+'m16_acc_write')]
        self.assertEqual(len(writes),16*3*(10+9))
        for e in writes:
            self.assertEqual(e['expert_buffer_bank'],1)
            self.assertTrue(e['resource'].endswith('/SRAM'))
            address = e['accumulator_offset_in_bank']
            self.assertGreaterEqual(address,scratch['offset'])
            self.assertLessEqual(address+e['bytes'],scratch['offset']+scratch['bytes'])
        final = [e for e in new.s.events if e['op_name']==prefix+'m16_final_read']
        self.assertEqual(len(final),16*3)
        for e in final:
            write, = (by_id[i] for i in e['dependency_ids'])
            self.assertEqual(write['op_name'],prefix+'m16_acc_write')
            self.assertEqual(write['accumulator_offset_in_bank'],e['accumulator_offset_in_bank'])
            self.assertLessEqual(write['end_tick'],e['start_tick'])

    def test_short_down_tail_keeps_the_final_k256_panel_and_accumulator(self):
        runs = []
        for enabled in (False,True):
            w = make_workload(expert_balanced_columns=True, expert_bf16_m16_tail=True,
                              nohbm_expert_down_m16_tail=enabled)
            w.s.context['expert_group'] = 0
            ready = w.s.join('fixture.ready',[])
            w._panel_gemm(0,'expert.down','fixture.down',[(0,16,ready)])
            runs.append(w)
        old,new = runs
        prefix = 'expert.down.'
        for op in ('panel_packed_read','output_write'):
            self.assertEqual(old.ledger[prefix+op],new.ledger[prefix+op])
        self.assertEqual(old.ledger[prefix+'panel_accumulate']['FLOPs']
                         -new.ledger[prefix+'panel_accumulate']['FLOPs'],2*16*2304*5120)
        by_id = {e['event_id']:e for e in new.s.events}
        core_events = [e for e in new.s.events if '/Core 0/' in (e['resource'] or '')
                       and e.get('n_offset')==0]
        cube = [e for e in core_events if e['op_name']==prefix+'panel_accumulate']
        self.assertEqual([(e['physical_m_rows'],e['k_size']) for e in cube],[(16,512)]*4+[(16,256)])
        final, = [e for e in core_events if e['op_name']==prefix+'m16_final_read']
        last, = [by_id[i] for i in final['dependency_ids']]
        self.assertEqual(last['op_name'],prefix+'m16_acc_write')
        self.assertEqual(last['k_size'],256)
        self.assertEqual(last['accumulator_offset_in_bank'],final['accumulator_offset_in_bank'])
        self.assertLessEqual(last['end_tick'],final['start_tick'])

    def test_packed_mx_gate_uses_native_tail_and_operand_dependencies(self):
        w = make_workload(expert_balanced_columns=True,expert_decoded_panels=True,
                          moe_receiver_append=True,moe_early_expert_tile=True,
                          expert_mx_ops='gate-up',expert_mx_profile=dict(
                              operand_format='packed_e2m1_n8',clock_hz=H['core_hz'],
                              accumulator='explicit_vec_fp32',
                              widths={str(n):dict(shape=[32,n,512],cube_cycles=n+200,
                                                  vec_add_cycles=n+10,a_fill_cycles=600,
                                                  b_fill_cycles=n+20) for n in (16,32,64)}))
        s = w.s
        s.context['expert_group'] = 0
        both = s.join('fixture.ready',[])
        w._panel_gemm(0,'expert.gate','fixture.gate',[(0,32,both),(1,19,both)],{})
        events = {e['event_id']:e for e in s.events}
        cube = [e for e in events.values() if e['op_name']=='expert.gate.panel_accumulate']
        self.assertEqual(len(cube),16*3*10*2)
        self.assertEqual({e['n_size'] for e in cube},{16,64})
        for e in cube:
            n = e['n_size']
            a,b = (events[i] for i in e['dependency_ids'])
            self.assertEqual(a['op_name'],'expert.gate.packed_a_fill')
            self.assertEqual(b['op_name'],'expert.gate.packed_b_fill')
            self.assertEqual(a['bytes'],32*512*33//32)
            self.assertEqual(b['bytes'],512*n*17//32)
            self.assertEqual(a['active_ticks'],600*40)
            self.assertEqual(b['active_ticks'],(n+20)*40)
            self.assertEqual(e['active_ticks'],(n+200)*40)
            for fill in (a,b):
                read, = (events[i] for i in fill['dependency_ids'])
                self.assertTrue(read['resource'].endswith('/SRAM'))
                self.assertLessEqual(read['end_tick'],fill['start_tick'])
            self.assertLessEqual(max(a['end_tick'],b['end_tick']),e['start_tick'])
        adds = [e for e in events.values() if e['op_name']=='expert.gate.mx_acc_add']
        self.assertEqual(len(adds),16*3*9*2)
        self.assertTrue(all(e['active_ticks']==40*(e['n_size']+10) for e in adds))
        self.assertEqual(w.ledger['expert.gate.panel_packed_read']['calls'],len(cube)//2)
        self.assertFalse({'expert.gate.fp4_unpack_scale','expert.gate.fp4_to_fp8'} & w.ledger.keys())

    def test_packed_mx_cell_retains_partial_without_vec_or_sram_traffic(self):
        w = make_workload(expert_balanced_columns=True,expert_mx_ops='gate-up',expert_mx_profile=dict(
            operand_format='packed_e2m1_n8',clock_hz=H['core_hz'],accumulator='cube_cell_fp32',
            cellreg_bytes_per_pe=256*1024,
            widths={str(n):dict(shape=[32,n,512],cube_cycles=600,cube_accumulate_cycles=650,
                                a_fill_cycles=400,b_fill_cycles=120) for n in (16,32,64)}))
        s = w.s
        s.context['expert_group'] = 0
        ready = s.join('fixture.ready',[])
        w._panel_gemm(0,'expert.gate','fixture.gate',[(0,32,ready),(1,19,ready)])
        traces = [e for e in s.events if e['op_name']=='expert.gate.panel_accumulate']
        self.assertEqual([e['active_ticks'] for e in traces].count(600*40),16*3*2)
        self.assertEqual([e['active_ticks'] for e in traces].count(650*40),16*3*2*9)
        self.assertEqual(w.panel_stats['mx_cellreg_peak_bytes'],101_376)
        self.assertEqual(w.panel_stats['mx_partial_write_bytes'],0)
        results = [e for e in s.events if e['op_name']=='expert.gate.mx_final_read']
        self.assertEqual(len(results),16*3*2)
        self.assertTrue(all(e['resource'].endswith('/MEM') for e in results))
        self.assertFalse({'expert.gate.mx_acc_add','expert.gate.mx_acc_read'} & w.ledger.keys())

    def test_packed_mx_gate_and_up_share_one_activation_load(self):
        w = make_workload(expert_balanced_columns=True,expert_mx_ops='gate-up',expert_mx_profile=dict(
            operand_format='packed_e2m1_n8',clock_hz=H['core_hz'],accumulator='cube_cell_fp32',
            cellreg_bytes_per_pe=256*1024,gate_up_shared_a=True,
            widths={str(n):dict(shape=[32,n,512],cube_cycles=600,cube_accumulate_cycles=650,
                                a_fill_cycles=400,b_fill_cycles=120) for n in (16,32,64)}))
        s = w.s
        ready = s.join('fixture.a',[])
        gate,up = w._shared_a_gate_up(0,0,'fixture',[(0,32,ready),(1,19,ready)],None)
        self.assertEqual(len(gate),2)
        self.assertEqual(len(up),2)
        by_id = {e['event_id']:e for e in s.events}
        reads = {e['event_id']:set() for e in s.events if e['op_name']=='expert.gate_up.packed_a_fill'}
        self.assertEqual(len(reads),16*3*10*2)
        for e in s.events:
            if e['op_name'] in ('expert.gate.panel_accumulate','expert.up.panel_accumulate'):
                a,b,_ = (by_id[i] for i in e['dependency_ids'])
                self.assertIn(a['event_id'],reads)
                self.assertEqual(b['op_name'],e['op_name'].replace('panel_accumulate','packed_b_fill'))
                self.assertLessEqual(max(a['end_tick'],b['end_tick']),e['start_tick'])
                reads[a['event_id']].add(e['op_name'])
        self.assertTrue(all(len(ops)==2 for ops in reads.values()))
        self.assertEqual(w.panel_stats['mx_shared_a_bytes_saved'],len(reads)*32*512*33//32)
        self.assertEqual(w.panel_stats['mx_cellreg_peak_bytes'],168_960)

    def test_selected_kv_cache_reuses_only_the_published_selection_version(self):
        w = make_workload(index_prefix_merge=True,index_full_scan_two_banks=True,
                          swa_verify_reuse=True,swa_prefetch_history=True,
                          attention_stream_kv_queries=True,attention_selected_kv_cache=True,
                          expert_balanced_columns=True)
        s = w.s
        done = s.join('fixture.initial',[])
        for layer in (2,3,8):
            if layer==8:
                last_reader = w.selected_kv_cache.entries[0,0,0].final_reader
            s.context['layer_id'] = layer
            done = w.attention(0,done,layer,32,False)
        cache = w.selected_kv_cache
        by_id = {e['event_id']:e for e in s.events}

        def ancestors(event):
            todo = list(event['dependency_ids'])
            found = set()
            while todo:
                key = todo.pop()
                if key not in found:
                    found.add(key)
                    todo.extend(by_id[key]['dependency_ids'])
            return found

        def cache_write(layer):
            return next(e for e in s.events if e.get('layer_id')==layer
                        and e.get('kv_scope')=='selected_kv_cache_fill'
                        and e['op_name']=='attention.kv_unpack_scale.writeback'
                        and e['resource'].endswith('/Core 0/MEM'))

        source,refill = (cache_write(layer) for layer in (2,8))
        hit = next(e for e in s.events if e.get('layer_id')==3 and e['op_name']=='attention.qk'
                   and e['resource'].endswith('/Core 0/Cube'))
        self.assertEqual(source['selected_kv_version'],(0,2,2))
        self.assertEqual(hit['selected_kv_version'],source['selected_kv_version'])
        self.assertEqual(refill['selected_kv_version'],(0,8,8))
        self.assertEqual(hit['selected_kv_sram_offsets'][0],source['staging_output_offset_bytes'])
        self.assertEqual(refill['staging_output_offset_bytes'],source['staging_output_offset_bytes'])
        self.assertIn(source['event_id'],ancestors(hit))
        refill_compute, = [by_id[key] for key in refill['dependency_ids']]
        refill_input, = [by_id[key] for key in refill_compute['dependency_ids']]
        self.assertIn(last_reader.id,refill_input['dependency_ids'])
        reads = [e for e in s.events if e.get('layer_id')==3 and e['op_name']=='attention.kv_working_set_read.hbm']
        self.assertEqual([(e['group_id'],e['bytes']) for e in reads],[(7,32*512*288)])
        self.assertEqual(cache.stats,dict(fill_kv_rows=2*7*32*512,hit_kv_rows=7*32*512,
                                          prefix_copy_bytes=3*7*32*4*1024))
        boundary = next(e for e in s.events if e.get('layer_id')==3
                        and e['op_name']=='attention.kv_cache_prefix_write'
                        and e['resource'].endswith('/Core 0/SRAM'))
        self.assertIn(boundary['event_id'],ancestors(hit))
        self.assertEqual(boundary['staging_offset_bytes']+4*1024,source['staging_output_offset_bytes'])
        self.assertIsNone(cache.version(0,24,0))
        self.assertLessEqual(max(r['total'] for r in w.memory['per_core']),100_000_000)

    def test_die_local_selected_kv_fill_preserves_each_query_and_cache_version(self):
        w = make_workload(index_prefix_merge=True,index_full_scan_two_banks=True,
                          swa_verify_reuse=True,swa_prefetch_history=True,
                          attention_stream_kv_queries=True,attention_selected_kv_cache=True,
                          attention_share_selected_kv_on_die=True,expert_balanced_columns=True)
        s = w.s
        done = s.join('fixture.initial',[])
        for layer in (2,3,8):
            s.context['layer_id'] = layer
            done = w.attention(0,done,layer,20,False)
        events = {e['event_id']:e for e in s.events}
        destinations = [e for e in events.values()
                        if e['op_name']=='attention.selected_kv_die_pair_destination']
        reads = [e for e in events.values() if e['op_name']=='attention.selected_kv_die_pair_read.hbm']
        self.assertEqual(len(destinations),2*3*20)
        self.assertEqual(sum(r['bytes'] for r in reads),2*3*20*512*288)
        self.assertEqual({e['layer_id'] for e in destinations},{2,8})
        for layer in (2,8):
            layer_events = [e for e in destinations if e['layer_id']==layer]
            for die in range(3):
                writes = [e for e in layer_events if e['destination_core']//34==die]
                self.assertEqual(sorted(e['selected_query'] for e in writes),list(range(20)))
            for e in layer_events:
                source,target = e['source_core'],e['destination_core']
                self.assertEqual(source//34,target//34)
                self.assertEqual(abs(source-target),16)
                self.assertEqual(e['bytes'],512*1024)
                self.assertEqual(e['selected_kv_version'],(0,layer,layer))
                received = events[e['dependency_ids'][0]]
                self.assertLessEqual(received['end_tick'],e['start_tick'])
                if layer==8:
                    reader = events[e['dependency_ids'][1]]
                    self.assertEqual(reader['layer_id'],3)
                    self.assertLessEqual(reader['end_tick'],e['start_tick'])
                base = w.selected_kv_cache.bases[target]
                end = base+w.memory['selected_kv_cache']['bytes_per_core']
                self.assertLessEqual(base,e['destination_offset_bytes'])
                self.assertLessEqual(e['destination_offset_bytes']+e['bytes'],end)
        self.assertEqual(w.selected_kv_cache.stats['die_shared_converted_rows'],2*3*20*512)
        self.assertEqual(w.selected_kv_cache.stats['die_shared_payload_bytes'],2*3*20*512*1024)
        self.assertLessEqual(max(e['end_tick'] for e in destinations),done.end)
        self.assertLessEqual(max(r['total'] for r in w.memory['per_core']),100_000_000)

    def test_decode_handoff_claims_either_bank_without_changing_row_ordering(self):
        w = make_workload(batch=2048,decode_layer_wave_handoff=True,decode_layer_wave_ready_bank=True,
                          mhc_carried_mix=True,mhc_distributed_norm=True,attention_moe_overlap=True,
                          moe_receiver_append=True,expert_decoded_panels=True,expert_balanced_columns=True,
                          moe_return_source_sram=True,moe_return_sram_spill=True)
        s=w.s
        waves=[s.event(f'fixture.row_{i}',f'fixture/row_{i}',ticks=t)
               for i,t in enumerate((65_000_000,10_000,66_000_000,11_000))]
        owner=s.join('fixture.owner',waves)
        w.decode_owner_waves[0]=((0,2),owner,tuple(waves))
        for i,wave in enumerate(waves):
            w.mhc_wave_coefficients[0,'ffn',i*32]=((0,2),wave)
        s.context['layer_id']=3
        w.attention(0,owner,3,128,False)
        first,second,*tail=w.decode_wave_profile
        self.assertEqual((first['first'],first['bank']),(32,1))
        self.assertEqual((second['first'],second['bank'],second['fixed_bank']),(96,0,1))
        self.assertEqual(second['acquire_tick'],waves[3].end)
        self.assertGreater(second['fixed_bank_acquire_tick'],second['acquire_tick'])
        self.assertEqual([wave['first'] for wave in tail],[0,64])
        self.assertEqual(len(w.attention_waves[0]),len(waves))
        self.assertTrue(all(wave is not None for wave in w.attention_waves[0]))

    def test_decode_handoff_uses_ready_row_and_keeps_old_bank_fence(self):
        w = make_workload(batch=1024,decode_layer_wave_handoff=True,mhc_carried_mix=True,
                          mhc_distributed_norm=True,attention_moe_overlap=True,
                          moe_receiver_append=True,expert_decoded_panels=True,expert_balanced_columns=True,
                          moe_return_source_sram=True,moe_return_sram_spill=True)
        s = w.s
        early = s.event('fixture.rows_32_to_63','fixture/early',ticks=10_000)
        prior_bank = s.event('fixture.prior_bank','fixture/bank',ticks=25_000)
        late = s.event('fixture.rows_0_to_31','fixture/late',ticks=65_000_000)
        owner = s.join('fixture.owner',[late,early])
        w.decode_owner_waves[0] = ((w.iteration,2),owner,(late,early))
        w.mhc_wave_coefficients[0,'ffn',0] = ((w.iteration,2),late)
        w.mhc_wave_coefficients[0,'ffn',32] = ((w.iteration,2),early)
        w.expert_banks[0,0] = [prior_bank,None]
        self.assertEqual(w.decode_layer_frontier([owner],3),early.end)
        self.assertEqual(w.decode_input_waves(0,owner,4),())
        s.context['layer_id'] = 3
        s.advance_frontier(early.end)
        w.attention(0,owner,3,64,False)
        first, second = w.decode_wave_profile
        self.assertEqual((first['first'],first['bank'],first['residual_event_id']),(32,1,early.id))
        self.assertEqual(first['acquire_tick'],prior_bank.end)
        self.assertEqual((second['first'],second['bank'],second['acquire_tick']),(0,0,late.end))
        self.assertLess(w.attention_waves[0][1].routed.end,w.attention_waves[0][0].routed.end)
        reads = [e for e in s.events if e['op_name']=='mHC.attn_pre.mix.read'
                 and e['resource'].endswith('/Core 0/SRAM')]
        self.assertEqual([e['staging_input_offset_bytes'] for e in reads],
                         [w.decode_residual_offsets(first)[0] for first in (32,0)])
        self.assertEqual([e['query_tile'] for e in reads],[1,0])
        self.assertTrue(all(e['ready_tick']>=p['acquire_tick'] for e,p in zip(reads,(first,second))))
        self.assertEqual(w.pipeline_stats['decode_waves_before_owner_complete'],1)
        self.assertLessEqual(max(r['total'] for r in w.memory['per_core']),100_000_000)

    def test_mx_index_layout_checks_live_return_alias_with_and_without_candidates(self):
        settings = dict(attention_moe_overlap=True,moe_receiver_append=True,
                        moe_return_source_sram=True,moe_return_sram_spill=True,
                        expert_decoded_panels=True,moe_router_bank_tail=True,moe_router_split_k=True,
                        attention_wo_b_split_k=True,attention_owner_projection=True,
                        index_prefix_merge=True,index_full_scan_two_banks=True,
                        index_hierarchical_topk=True,index_prefetch_immutable=True,
                        index_keep_query_pairs=True,index_mx_prefix=True)
        explicit = make_workload(**settings)
        implicit = make_workload(**settings,index_implicit_positions=True)
        disjoint = make_workload(**settings,nohbm_index_return_disjoint=True)
        compact = make_workload(**settings,nohbm_index_mx_tail=True)
        a,b = explicit.index_source_layout(2),implicit.index_source_layout(2)
        stride = implicit.attention_layout['bank_stride_bytes']
        self.assertEqual(a['workspace_used'],b['workspace_used'])
        self.assertEqual(a['bank_need']-b['bank_need'],131072)
        self.assertIn('local_candidates',a['bank_fields'])
        self.assertNotIn('local_candidates',b['bank_fields'])
        self.assertGreater(stride+a['bank_need'],explicit.return_sram_layout['base'])
        self.assertLessEqual(stride+b['bank_need'],implicit.return_sram_layout['base'])
        self.assertEqual(explicit.return_sram_layout,implicit.return_sram_layout)
        self.assertIn(2,explicit.return_sram_index_aliases)
        self.assertNotIn(2,implicit.return_sram_index_aliases)
        self.assertFalse(implicit.index_source_layout(20)['implicit_positions'])
        tail = disjoint.return_sram_layout
        self.assertLessEqual(stride+a['bank_need'],tail['base'])
        self.assertLessEqual(tail['end'],disjoint.h['core_staging_bytes'])
        self.assertGreaterEqual(tail['rows'],32)
        self.assertLess(tail['rows'],explicit.return_sram_layout['rows'])
        self.assertNotIn(2,disjoint.return_sram_index_aliases)
        packed = compact.index_source_layout(2)
        self.assertNotIn('query',packed['bank_fields'])
        self.assertEqual(packed['bank_fields']['private_keys']['valid_bytes'],32*16*132)
        saved = align(32*32*128*2)+align(32*16*256)-align(32*16*132)
        self.assertEqual(a['bank_need']-packed['bank_need'],saved)
        self.assertEqual(a['workspace_used'],packed['workspace_used'])
        self.assertEqual(compact.return_sram_layout,explicit.return_sram_layout)
        self.assertLessEqual(stride+packed['bank_need'],compact.return_sram_layout['base'])
        self.assertNotIn(2,compact.return_sram_index_aliases)

    def test_next_index_prefix_waits_for_previous_workspace_and_is_consumed_once(self):
        w = make_workload(batch=512,decode_layer_wave_handoff=True,mhc_carried_mix=True,
                          mhc_distributed_norm=True,attention_moe_overlap=True,
                          moe_receiver_append=True,expert_decoded_panels=True,expert_balanced_columns=True,
                          moe_return_source_sram=True,moe_return_sram_spill=True,
                          moe_shared_wave_overlap=True,index_prefix_before_returns=True,
                          index_prefix_merge=True,index_full_scan_two_banks=True,
                          index_prefetch_immutable=True,index_hierarchical_topk=True,
                          index_implicit_positions=True)
        s = w.s
        s.context['layer_id'] = 1
        old = s.event('fixture.workspace_release','fixture/old',ticks=5000)
        wave = s.event('fixture.consume','fixture/next',ticks=5_000_000)
        w.wave_bank_release[0] = old
        w.wave_bank_release[:] = [old]  # One card's real buffer and communication.
        w.index_prefix_prefetch_last_layer = 1
        w.before_moe_returns(1,32,False)
        self.assertFalse(w.prefetched_index_prefix)
        w.index_prefix_prefetch_last_layer = 2
        w.before_moe_returns(1,32,False)
        key = w.iteration,0,2
        ready = w.prefetched_index_prefix[key]
        reads = [e for e in s.events if e['op_name']=='index.prefix_source_read']
        self.assertEqual(len(reads),8)
        self.assertTrue(all(e['ready_tick']>=old.end for e in reads))
        self.assertLess(ready.end,wave.end)
        w.wave_bank_release[:] = [old]*64
        w.decode_owner_waves[0] = ((w.iteration,1),wave,(wave,))
        w.mhc_wave_coefficients[0,'ffn',0] = ((w.iteration,1),wave)
        s.context['layer_id'] = 2
        w.attention(0,wave,2,32,False)
        self.assertNotIn(key,w.prefetched_index_prefix)
        self.assertEqual(sum(e['op_name']=='index.prefix_source_read' for e in s.events),8)

    def test_separate_expert_staging_releases_both_tiles_before_attention(self):
        w = make_workload(moe_separate_expert_staging=True,moe_receiver_append=True,
                          expert_decoded_panels=True,expert_balanced_columns=True,
                          moe_return_source_sram=True,moe_return_sram_spill=True,
                          attention_moe_overlap=True)
        w.fp8_spools = {}
        s = w.s
        s.context['layer_id'] = 2
        attention = s.event('fixture.attention','fixture/attention',ticks=40_000_000)
        token = s.event('fixture.input','fixture/input',ticks=10_000)
        old_a = s.event('fixture.old_bank_a','fixture/bank_a',ticks=20_000)
        old_b = s.event('fixture.old_bank_b','fixture/bank_b',ticks=40_000)
        old_read = s.event('fixture.old_spool','fixture/spool',ticks=10_000_000)
        w.wave_bank_release[0] = attention
        w.expert_banks[0,0] = [old_a,old_b]
        w.return_hbm_read_release[0,0] = old_read
        w.return_local_read_release[0] = old_b
        jobs = [dict(rows=n,deps=[token],segments=[((0,0,0),n,0,n)]) for n in (32,17)]
        outs = []
        w.expert(0,0,49,[],2,input_jobs=jobs,tile_outputs=outs)
        reads = [e for e in s.events if e['op_name']=='expert.mxfp8_input.hbm']
        self.assertEqual([e['input_row_offset'] for e in reads],[0,32])
        self.assertTrue(all(old_b.end<=e['start_tick']<attention.end for e in reads))
        self.assertEqual(w.pipeline_stats['separate_expert_early_inputs'],2)
        stored = [e for e in s.events if e['op_name']=='expert.output_spool_write.hbm']
        self.assertTrue(all(e['start_tick']>=old_read.end for e in stored))
        local = w.routed_expert_region
        sri = next(e for e in s.events if e['op_name']=='expert.return_sram_tile_write'
                   and e['resource'].endswith('/Core 0/SRAM'))
        self.assertEqual(sri['staging_offset_bytes'],local['return_base_by_core'][0])
        self.assertGreaterEqual(sri['staging_offset_bytes'],
                                local['base_by_core'][0]+w.panel_cache_layout['peak_bytes'])
        self.assertLessEqual(max(row['total'] for row in w.memory['per_core']),100_000_000)
        self.assertEqual(len(outs),2)

    def test_dispatch_pair_stores_preserve_separate_claims_and_common_visibility(self):
        w = make_workload(moe_dispatch_pair_reads=True,moe_dispatch_pair_stores=True,
                          moe_receiver_append=True)
        w.fp8_spools = {}
        s = w.s
        ready = s.event('fixture.ready','fixture/input',ticks=500)
        s.event('fixture.read_port_busy','System/Cards/Card 0/HBM/Aggregate port',ticks=100_000)
        s.event('fixture.write_port_busy','System/Cards/Card 1/HBM/Aggregate port',ticks=240_000)
        w.attention_waves[0] = [AttentionWave(ready,ready,ready,ready)]
        keys = ((1,0),(1,1),(2,0))
        route = {0:{keys[0]:1,keys[1]:2,keys[2]:1}}
        masks = {0:dict.fromkeys(keys,1)}
        offsets = {(0,*key):0 for key in keys}
        results = {(key[1],key[2]):done for key,_,done in
                   w.dispatch_moe_buckets(route,None,None,masks,offsets,False)}
        writes = [e for e in s.events if e['op_name']=='moe.dispatch_spool_write.hbm']
        pair, = [e for e in writes if e['endpoint_count']==2]
        self.assertEqual(len(writes),2)
        self.assertEqual(pair['card_id'],1)
        self.assertEqual(pair['bytes'],3*MXFP8_HIDDEN_ROW)
        self.assertEqual({entry[3] for entry in pair['dispatch_store_ranges']},
                         {w.expert_inbox_claims[0,*key].id for key in keys[:2]})
        self.assertTrue(all(entry[3] in pair['dependency_ids'] for entry in pair['dispatch_store_ranges']))
        for key in keys[:2]:
            self.assertEqual(results[key].end,pair['end_tick'])
        self.assertEqual(w.pipeline_stats['dispatch_backing_store_pairs'],1)
        self.assertFalse(w.comm_release.pending)

    def test_dispatch_four_way_read_leaves_late_bucket_for_its_producer(self):
        w = make_workload(moe_dispatch_pair_reads=True,moe_dispatch_four_way_reads=True,
                          moe_receiver_append=True)
        w.fp8_spools = {}
        s = w.s
        ready = s.event('fixture.ready','fixture/input',ticks=500)
        late = s.event('fixture.late','fixture/future',ticks=200_000)
        s.event('fixture.occupied','System/Cards/Card 0/HBM/Aggregate port',ticks=100_000)
        w.attention_waves[0] = [AttentionWave(d,d,d,d) for d in (ready,late)]
        keys = ((1,0),(2,0),(3,0),(4,0),(5,0))
        route = {0:{key:i+1 for i,key in enumerate(keys)}}
        masks = {0:dict(zip(keys,(1,1,1,1,2),strict=True))}
        offsets = {(0,*key):0 for key in keys}
        delivered = dict((key,done) for key,_,done in
                         w.dispatch_moe_buckets(route,None,None,masks,offsets,False))
        bulk,tail = [e for e in s.events if e['op_name']=='moe.dispatch_source_read.hbm']
        self.assertEqual(bulk['endpoint_count'],4)
        self.assertEqual(bulk['bytes'],10*MXFP8_HIDDEN_ROW)
        self.assertEqual({item[0] for item in bulk['dispatch_read_ranges']},{1,2,3,4})
        self.assertEqual(tail['bytes'],5*MXFP8_HIDDEN_ROW)
        self.assertGreaterEqual(tail['start_tick'],late.end)
        stores = [e for e in s.events if e['op_name']=='moe.dispatch_spool_write.hbm']
        for dest,slot in keys:
            store, = [e for e in stores if e['card_id']==dest]
            self.assertEqual(delivered[0,dest,slot].end,store['end_tick'])
            self.assertIn(w.expert_inbox_claims[0,dest,slot].id,store['dependency_ids'])
        self.assertFalse(w.comm_release.pending)
        self.assertEqual(w.pipeline_stats['dispatch_backing_read_quads'],1)

    def test_dispatch_backing_pair_preserves_per_bucket_visibility_and_claim(self):
        w = make_workload(moe_dispatch_pair_reads=True,moe_receiver_append=True)
        w.fp8_spools = {}
        s = w.s
        card = 0
        ready = s.event('fixture.ready','fixture/input',ticks=500)
        future = s.event('fixture.late','fixture/future',ticks=200_000)
        s.event('fixture.occupied','System/Cards/Card 0/HBM/Aggregate port',ticks=100_000)
        w.attention_waves[card] = [AttentionWave(d,d,d,d) for d in (ready,future)]
        w.attention_end_ticks[card] = future.end
        route = {card:{(1,0):1,(2,0):2,(5,0):1}}
        masks = {card:{(1,0):1,(2,0):1,(5,0):2}}
        offsets = {(card,*bucket):0 for bucket in route[card]}
        delivered = list(w.dispatch_moe_buckets(route,None,None,masks,offsets,False))
        reads = [e for e in s.events if e['op_name']=='moe.dispatch_source_read.hbm']
        self.assertEqual([e['bytes'] for e in reads],[3*MXFP8_HIDDEN_ROW,MXFP8_HIDDEN_ROW])
        self.assertEqual(reads[0]['endpoint_count'],2)
        self.assertEqual(tuple(row[0] for row in reads[0]['dispatch_read_ranges']),(1,2))
        self.assertGreaterEqual(reads[1]['start_tick'],future.end)
        writes = {e['card_id']:e for e in s.events if e['op_name']=='moe.dispatch_spool_write.hbm'}
        self.assertEqual({key:n for key,n,_ in delivered},
                         {(card,1,0):1,(card,2,0):2,(card,5,0):1})
        for key,n,visible in delivered:
            write = writes[key[1]]
            self.assertEqual(visible.end,write['end_tick'])
            self.assertEqual(write['bytes'],n*MXFP8_HIDDEN_ROW)
            self.assertIn(w.expert_inbox_claims[key].id,write['dependency_ids'])
        self.assertEqual(w.pipeline_stats['dispatch_backing_read_pairs'],1)
        self.assertFalse(w.comm_release.pending)

    def test_carried_mhc_keeps_pre_mix_versions_and_current_post_dependencies(self):
        w = make_workload(mhc_distributed_norm=True,mhc_carried_mix=True,
                          expert_balanced_columns=True)
        s = w.s
        init = s.join('fixture.embedding',[])
        output = w.attention(0,init,0,32,False)
        s.context['token_offset'] = 0
        merged = s.join('fixture.combine',[output,w.attention_waves[0][0].routed])
        post = w.stage(0,'mHC.ffn_post',[merged],32*5120*40,32*5120*8,cores=MAIN)
        s.context.pop('token_offset')
        previous_ffn = w.carried_coefficients(0,'ffn',0,0)
        s.context['layer_id'] = 1
        finish = w.attention(0,post,1,32,False)
        self.assertGreaterEqual(finish.end,post.end)
        by_id = {e['event_id']:e for e in s.events}

        def first(name, layer):
            return next(e for e in s.events if e['op_name']==name and e['layer_id']==layer)

        def names(e):
            return {by_id[id]['op_name'] for id in e['dependency_ids']}

        initial_mix = first('mHC.attn_pre.mix.read',0)
        self.assertEqual(initial_mix['coefficient_role'],'identity')
        self.assertTrue(all('mHC.' not in by_id[i]['op_name'] for i in initial_mix['dependency_ids']))
        for layer in (0,1):
            ffn_mix = first('mHC.ffn_pre.mix.read',layer)
            self.assertIn('mHC.attn_pre.mix_coefficients_visible',names(ffn_mix))
            self.assertNotIn('mHC.ffn_pre.mix_coefficients_visible',names(ffn_mix))
            attn_post = first('mHC.attn_post.read',layer)
            self.assertIn('mHC.attn_pre.mix_coefficients_visible',names(attn_post))
            self.assertIn('mHC.ffn_pre.mix_coefficients_visible',
                          names(first('moe.frontend_bank_release',layer)))
        next_mix = first('mHC.attn_pre.mix.read',1)
        self.assertEqual(next_mix['coefficient_layer_id'],0)
        self.assertIn(previous_ffn.id,next_mix['dependency_ids'])
        self.assertIn('mHC.ffn_pre.mix_coefficients_visible',names(first('mHC.ffn_post.read',0)))
        for core, scratch in w.mhc_overlap_scratch.items():
            self.assertGreaterEqual(scratch['norm_base'],scratch['projection_base']+scratch['projection_bytes'])
            self.assertLessEqual(scratch['norm_base']+2*scratch['norm_stride'],w.memory['per_core'][core]['total'])
        self.assertLessEqual(max(row['total'] for row in w.memory['per_core']),w.h['sram_bytes_per_core'])

    def test_distributed_mhc_norm_parallel_inputs_and_persistent_coefficients(self):
        w = make_workload(batch=1024,mhc_distributed_norm=True,expert_balanced_columns=True)
        s = w.s
        w.attention(0,s.join('fixture.initial',[]),0,64,False)
        layout = w.mhc_coefficient_layout
        self.assertEqual(layout['bytes_per_core'],2*layout['role_stride'])
        for wave in (0,1):
            def events(name):
                return [e for e in s.events if e['op_name']==name and e.get('query_tile')==wave]

            for phase in ('attn','ffn'):
                op = f'mHC.{phase}_pre'
                shard = events(op+'.norm_shard')
                self.assertEqual(len(shard),128)
                self.assertEqual(sum(e['FLOPs'] for e in shard),32*128*(3*160-1))
                self.assertLess(min(e['start_tick'] for e in shard),
                                max(e['end_tick'] for e in events(op+'.coefficients')))
                norm, = events(op+'.norm_reduce.all_shards')
                scale, = events(op+'.scale_coefficients.read')
                self.assertIn(norm['event_id'],scale['dependency_ids'])
                self.assertLessEqual(norm['end_tick'],scale['start_tick'])
                committed = events(op+'.mix_coefficients_commit')
                self.assertEqual(sum(e['bytes'] for e in committed),32*24*4*128)
                row_offset = wave*32*24*4+(layout['role_stride'] if phase=='ffn' else 0)
                for e in committed:
                    core = int(e['resource'].split('/')[4].split()[1])
                    self.assertEqual(e['staging_offset_bytes'],layout['bases'][core]+row_offset)
                self.assertTrue(all(e['coefficient_row_offset_bytes']==row_offset
                                    for e in events(op+'.mix.read')))
            self.assertTrue(all(e['coefficient_row_offset_bytes']==wave*32*24*4
                                for e in events('mHC.attn_post.read')))
        self.assertLessEqual(max(r['total'] for r in w.memory['per_core']),w.h['sram_bytes_per_core'])

    def test_optional_up_cache_preserves_early_index_staging(self):
        config = dict(moe_receiver_append=True,moe_early_expert_tile=True,
                      moe_early_expert_index=True,expert_decoded_panels=True,
                      expert_balanced_columns=True)
        control = make_workload(**config)
        candidate = make_workload(**config,expert_up_panel_cache=True)
        self.assertEqual(candidate.early_index_panel_layout,control.early_index_panel_layout)
        self.assertTrue(candidate.up_panel_cache)
        for core, region in candidate.up_panel_cache.items():
            previous = control.memory['per_core'][core]['total']
            end = region['base']+region['bytes']
            self.assertGreaterEqual(region['base'],previous)
            self.assertEqual(candidate.memory['per_core'][core]['total'],end)
            self.assertLessEqual(end,candidate.h['sram_bytes_per_core'])

    def test_up_cache_uses_only_sram_left_after_the_selected_kv_cache(self):
        config = dict(
            batch=4096, moe_receiver_append=True, moe_early_expert_tile=True,
            moe_early_expert_index=True, expert_decoded_panels=True, expert_balanced_columns=True,
            index_prefix_merge=True, index_full_scan_two_banks=True, swa_verify_reuse=True,
            swa_prefetch_history=True, attention_stream_kv_queries=True, attention_selected_kv_cache=True,
        )
        control = make_workload(**config)
        candidate = make_workload(**config,expert_up_panel_cache=True)
        self.assertEqual(candidate.memory['selected_kv_cache'],control.memory['selected_kv_cache'])
        self.assertEqual(candidate.early_index_panel_layout,control.early_index_panel_layout)
        self.assertTrue(candidate.up_panel_cache)
        for before,after in zip(control.memory['per_core'],candidate.memory['per_core'],strict=True):
            region = candidate.up_panel_cache.get(before['core'])
            if region is None:
                self.assertEqual(before,after)
                continue
            self.assertGreaterEqual(region['base'],before['total'])
            self.assertEqual(region['base']+region['bytes'],after['total'])
            self.assertLessEqual(after['total'],candidate.h['sram_bytes_per_core'])

    def test_server_relay_commits_every_selected_row_and_drains_finite_slots(self):
        from collections import defaultdict

        w = make_workload(moe_receiver_append=True,moe_server_relay_dispatch=True)
        s = w.s
        windows = defaultdict(list)
        self.assertEqual([dispatch_window(row,1,windows) for row in range(33)],
                         [0]*20+[1]*12+[2])
        self.assertEqual(dispatch_window(32,1,windows),2)

        w.route_cursor = 4
        records = [(1,8,2,0),(1,9,4,0),(2,8,2,0)]
        w.relay_row_records[3] = {0:b''.join(RELAY_ROW.pack(*row) for row in records)}
        ready = s.event('fixture.packed','fixture/activation',ticks=1000)
        w.attention_waves[0] = [AttentionWave(ready,ready,ready,ready)]
        buckets = {(8,2,0):2,(9,4,0):1}
        commits = list(w.dispatch_moe_buckets({0:buckets},None,None,None,None,False))
        self.assertEqual([(key,count) for key,count,_ in commits],
                         [((0,8,2,0),2),((0,9,4,0),1)])

        sent, = [e for e in s.events if e['op_name']=='moe.relay_uplink.destination_sram_write']
        source, = [e for e in s.events if e['op_name']=='moe.relay_source_read.hbm']
        self.assertEqual(source['token_positions'],[1,2])
        self.assertGreaterEqual(source['start_tick'],ready.end)
        self.assertEqual(sent['bytes'],2*MXFP8_HIDDEN_ROW+3*HEADER_BYTES)
        fanout = [e for e in s.events if e['op_name']=='moe.relay_fanout_receive']
        writes = [e for e in s.events if e['op_name']=='moe.dispatch_spool_write.hbm']
        self.assertEqual([e['token_positions'] for e in fanout],[[1,2],[1]])
        for arrival,write in zip(fanout,writes,strict=True):
            self.assertGreaterEqual(arrival['start_tick'],sent['end_tick'])
            self.assertGreaterEqual(write['start_tick'],arrival['end_tick'])
        release, = [e for e in s.events if e['op_name']=='moe.relay_slot_drained']
        _,relay,core = relay_endpoints(0,1)
        self.assertEqual(w.comm_release.pool[relay,core][0].end,release['end_tick'])
        self.assertEqual(w.relay_dispatch_stats['cross_server_contributions'],3)
        self.assertEqual(w.relay_dispatch_stats['unique_uplink_rows'],2)
        slots = w.comm_release.summary()
        self.assertLessEqual(slots['max_message_bytes'],slots['slot_stride_bytes'])
        self.assertLessEqual(max(s.free.values()),max(commit.end for _,_,commit in commits))

    def test_duplicate_only_relay_and_direct_pairs_share_finite_slots(self):
        w = make_workload(moe_receiver_append=True,moe_server_relay_dispatch=True,
                          moe_relay_duplicate_rows=True,moe_dispatch_pair_reads=True)
        w.fp8_spools={}
        s=w.s
        w.route_cursor=4
        records=[(1,8,0,0),(1,9,0,0),(2,9,0,0),(2,9,1,0)]
        w.relay_row_records[3]={0:b''.join(RELAY_ROW.pack(*row) for row in records)}
        early=s.event('fixture.ready','fixture/source',ticks=500)
        late=s.event('fixture.late','fixture/source_late',ticks=200_000)
        w.attention_waves[0]=[AttentionWave(d,d,d,d) for d in (early,late)]
        direct={(10,0):2,(11,0):1}
        relay={(8,0,0):1,(9,0,0):2,(9,1,0):1}
        buckets=direct|relay
        masks={0:dict.fromkeys(direct,2)}
        offsets={(0,*bucket):0 for bucket in direct}
        commits=list(w.dispatch_moe_buckets({0:buckets},None,None,masks,offsets,False))
        self.assertEqual({key[1:]:n for key,n,_ in commits},buckets)
        read,=[e for e in s.events if e['op_name']=='moe.relay_source_read.hbm']
        self.assertEqual((read['token_positions'],read['relay_card']),([1,2],9))
        self.assertEqual(read['bytes'],2*MXFP8_HIDDEN_ROW)
        batch,=[e for e in s.events if e['op_name']=='moe.dispatch_source_read.hbm']
        self.assertEqual((batch['bytes'],batch['endpoint_count']),(3*MXFP8_HIDDEN_ROW,2))
        self.assertGreaterEqual(batch['start_tick'],late.end)
        self.assertEqual(w.relay_dispatch_stats['cross_server_contributions'],4)
        self.assertEqual(w.relay_dispatch_stats['server_mesh_fanout_payload_bytes'],
                         MXFP8_HIDDEN_ROW+HEADER_BYTES)
        self.assertFalse(w.comm_release.pending)

    def test_nohbm_direct_windows_keep_relay_records_and_release_first_wave(self):
        config = dict(no_hbm=True,moe_receiver_append=True,moe_server_relay_dispatch=True,
                      moe_relay_duplicate_rows=True,return_ready_order=True,
                      moe_stream_return_tiles=True,nohbm_return_inbox=True)
        baseline = make_workload(batch=1024,**config)
        w = make_workload(batch=1024,nohbm_direct_dispatch_window_rows=32,**config)
        cursor = 3
        self.assertEqual(baseline.relay_row_records[cursor],w.relay_row_records[cursor])
        cross_buckets = 0
        for owner, buckets in w.routing[cursor].items():
            joined = {}
            for bucket, count in buckets.items():
                if len(bucket)==3 and bucket[2]<0:
                    cross_buckets += 1
                    window = bucket[2]+2
                    self.assertEqual(w.route_group_masks[cursor][owner][bucket],1<<window)
                    key = bucket[:2]
                else:
                    key = bucket
                joined.setdefault(key,[]).extend(w.return_row_ids[cursor][owner][bucket])
                self.assertEqual(len(w.return_row_ids[cursor][owner][bucket]),count)
            self.assertEqual({key:sorted(rows) for key,rows in joined.items()},
                             {key:list(rows) for key,rows in baseline.return_row_ids[cursor][owner].items()})
        self.assertGreater(cross_buckets,0)
        w.route_cursor = cursor+1
        w.relay_row_records[cursor] = {0:RELAY_ROW.pack(2,8,0,0)+RELAY_ROW.pack(2,9,1,0)}
        s = w.s
        w.fp8_spools = {}
        early = s.event('fixture.early','fixture/early',ticks=10)
        late = s.event('fixture.late','fixture/late',ticks=1_000_000)
        w.attention_waves[0] = [AttentionWave(d,d,d,d) for d in (early,late)]
        w.attention_end_ticks[0] = late.end
        direct = {(8,0,-2):32,(8,0,-1):1}
        relay = {(8,0,0):1,(9,1,0):1}
        buckets = direct|relay
        masks = {0:{(8,0,-2):1,(8,0,-1):2}}
        offsets = {(0,*key):0 for key in direct}
        commits = list(w.dispatch_moe_buckets({0:buckets},None,None,masks,offsets,False))
        by_bucket = {key[1:]:(count,done) for key,count,done in commits}
        self.assertEqual({key:count for key,(count,_) in by_bucket.items()},buckets)
        self.assertEqual(set(w.expert_inbox_claims),{(0,*key) for key in buckets})
        self.assertLess(by_bucket[8,0,-2][1].end,late.end)
        self.assertGreater(by_bucket[8,0,-1][1].end,late.end)
        self.assertEqual(w.pipeline_stats['direct_dispatch_window_buckets'],2)
        self.assertEqual(w.pipeline_stats['direct_dispatch_window_rows'],33)
        self.assertEqual(w.relay_dispatch_stats['cross_server_contributions'],2)
        self.assertFalse(w.comm_release.pending)

    def test_fabric_multicast_sends_one_copy_to_the_shared_ingress(self):
        w = make_workload(moe_receiver_append=True,moe_server_relay_dispatch=True,
                          moe_relay_duplicate_rows=True,moe_server_fabric_multicast=True,
                          unicast_flight_overlap=True)
        s = w.s
        w.route_cursor = 4
        records = [(1,8,0,0),(1,9,1,0),(2,8,0,0),(2,8,2,0)]
        w.relay_row_records[3] = {0:b''.join(RELAY_ROW.pack(*row) for row in records)}
        dependency = s.event('fixture.ready','fixture/source',ticks=500)
        w.attention_waves[0] = [AttentionWave(dependency,dependency,dependency,dependency)]
        buckets = {(8,0,0):2,(9,1,0):1,(8,2,0):1}
        commits = list(w.dispatch_moe_buckets({0:buckets},None,None,{},None,False))
        self.assertEqual({key[1:]:n for key,n,_ in commits},buckets)
        network = [e for e in s.events if e['op_name']=='moe.dispatch_multicast']
        for row in (1,2):
            hops = [e for e in network if e['token_positions']==(row,)]
            shared = [e for e in hops if 'Shared Port' in e['resource']]
            self.assertEqual(len(shared),2)
            self.assertEqual(len({e['transfer_id'] for e in hops}),1)
            self.assertEqual(len({e['bytes'] for e in hops}),1)
            incoming, = [e for e in shared if e['resource'].endswith('RX')]
            self.assertEqual(incoming['payload_bytes'],MXFP8_HIDDEN_ROW+2*HEADER_BYTES)
            self.assertEqual(len(incoming['target_routers']),2)
        received = [e for e in s.events if e['op_name']=='moe.multicast_destination_write']
        self.assertEqual(len(received),4)
        for e in received:
            message_end = max(p['tail_arrival_tick'] for p in network
                              if p['token_positions']==e['token_positions'])
            self.assertGreaterEqual(e['start_tick'],message_end)
        for e in s.events:
            if e['op_name']=='moe.dispatch_spool_write.hbm':
                self.assertGreaterEqual(e['start_tick'],max(x['end_tick'] for x in received
                    if x['physical_slot']==e['physical_slot']))
        stats = w.relay_dispatch_stats
        self.assertEqual(stats['unique_uplink_rows'],2)
        self.assertEqual(stats['cross_server_contributions'],4)
        self.assertEqual(stats['server_mesh_fanout_payload_bytes'],0)
        self.assertLessEqual(w.comm_release.summary()['max_message_bytes'],w.comm_release.stride)

    def test_interleaved_dispatch_returns_only_ready_expert_groups(self):
        self.check_interleaved_dispatch('moe_interleave_dispatch_return')

    def test_dispatch_can_continue_after_naturally_ready_experts(self):
        self.check_interleaved_dispatch('moe_interleave_ready_experts')

    def check_interleaved_dispatch(self,mode):
        w = make_workload(moe_receiver_append=True,return_ready_order=True,
                          unicast_flight_overlap=True,moe_interleave_reserve_dispatch_slots=True,
                          **{mode:True})
        s = w.s
        w.route_cursor = 3
        ready = s.event('fixture.activations','fixture/input',ticks=500)
        for card in range(64):
            w.attention_waves[card] = [AttentionWave(ready,ready,ready,ready)]
            w.wave_bank_release[card] = ready
        route = {owner:{((owner+8)%64,slot):1 for slot in range(6)} for owner in range(64)}
        w.routing[3] = route
        w.route_totals[3][:] = 0
        for counts in route.values():
            for card,slot in counts:
                w.route_totals[3][card,slot] += 1
        w.route_group_masks[3] = {owner:dict.fromkeys(counts,1) for owner,counts in route.items()}

        def expert(card,slot,count,deps,layer,shared=False,input_jobs=None,tile_outputs=None):
            if shared or not count:
                return s.join('fixture.inactive_or_shared',deps)
            writes = [s.event('fixture.expert_tile',f'fixture/{card}/{slot}',
                              [*deps,*job['deps']],ticks=5000,expert_card=card,physical_slot=slot)
                      for job in input_jobs]
            tile_outputs.extend(writes)
            return s.join('fixture.expert_done',writes)

        w.expert = expert
        result = w.moe([ready]*64,1,False)
        early = w.moe_early_expert_slots(0,False)
        transfers = [e for e in s.events if e['op_name']=='moe.peer_return_transfer']
        direct = [e for e in s.events if e['op_name']=='moe.dispatch_spool_write.hbm']
        if early is None:
            last_dispatch = max(e['event_id'] for e in direct)
            advanced = {(e['source_card'],e['physical_slot']) for e in transfers
                        if e['event_id'] < last_dispatch}
            self.assertEqual(len(advanced),48)
        else:
            early_return = [e for e in transfers if e['physical_slot'] in early[e['source_card']]]
            deferred = [e for e in direct
                        if e['physical_slot'] not in early[(e['owner_card']+8)%64]]
            self.assertTrue(early_return and deferred)
            self.assertLess(max(e['event_id'] for e in early_return),min(e['event_id'] for e in deferred))
        tiles = {(e['expert_card'],e['physical_slot']):e['end_tick']
                 for e in s.events if e['op_name']=='fixture.expert_tile'}
        self.assertTrue(all(e['start_tick']>=tiles[e['source_card'],e['physical_slot']] for e in transfers))
        self.assertEqual(w.pipeline_stats['contribution_rows'],384)
        self.assertEqual(w.moe_peer_return_stats['peer_rows'],384)
        self.assertEqual(w.owner_offsets,[6*BF16_HIDDEN_ROW]*64)
        self.assertTrue(all(x.end>=ready.end for x in result))
        self.assertFalse(w.comm_release.pending)

    def test_bounded_pair_wait_preserves_first_block_and_partial_tail(self):
        def run(wait,mate_rows):
            w = make_workload(expert_pair_wait_ticks=wait)
            s = w.s
            pairs = []
            def compute(card,slot,layer,wave,decoded,**meta):
                pairs.append(len(wave))
                return [s.event('fixture.compute',f'fixture/compute/{bank}',[dep],ticks=300)
                        for bank,_,dep in wave]
            w._expert_panel_compute = compute
            w.expert_input = lambda card,slot,rows,deps,shared,**meta: s.event(
                'fixture.input',f"fixture/input/{meta['input_row_offset']}",deps,ticks=200)
            w.expert_output = lambda card,slot,rows,dep,**meta: dep
            start = s.event('fixture.a','fixture/data_a',ticks=30)
            second = s.event('fixture.b','fixture/data_b',ticks=3300)
            late = s.event('fixture.c','fixture/data_c',ticks=3900)
            jobs = [{'deps':[dep],'rows':rows}
                    for dep,rows in ((start,32),(start,32),(second,32),(late,mate_rows))]
            outputs = []
            list(w._expert_panel_waves(0,0,[start],0,jobs,outputs))
            return pairs,[d.end for d in outputs],w.panel_stats
        baseline,first,_ = run(0,32)
        paired,second,stats = run(500,32)
        tail,_,_ = run(500,17)
        self.assertEqual(baseline,[2,1,1])
        self.assertEqual(paired,[2,2])
        self.assertEqual(tail,[2,1,1])
        self.assertEqual(first[:2],second[:2])
        self.assertEqual(stats['waited_full_pairs'],1)
        self.assertEqual(stats['max_pair_wait_ticks'],400)

    def test_dispatch_sender_retires_at_first_link_without_advancing_receiver(self):
        outcomes = []
        for early in (False,True):
            w = make_workload(moe_receiver_append=True,unicast_flight_overlap=True,
                              moe_dispatch_source_retirement=early)
            w.fp8_spools = {}
            s = w.s
            ready = s.event('fixture.ready','fixture/source',ticks=500)
            visible = w.moe_dispatch(0,8,0,3,[ready],ready,packed_source=True,input_row_offset=0)
            transfer = [e for e in s.events if e['op_name']=='moe.dispatch']
            sender = w._moe_aux_endpoint(8,0)
            lease = w.comm_release.pool[0,sender][0]
            self.assertFalse(w.comm_release.pending)
            self.assertGreater(visible.end,lease.end)
            outcomes.append((visible.end,lease.end,transfer[0]['end_tick'],
                             max(e['tail_arrival_tick'] for e in transfer)))
        (before,slow,_,tail),(after,fast,first,_) = outcomes
        self.assertEqual(before,after)
        self.assertEqual(slow,tail)
        self.assertEqual(fast,first)
        self.assertLess(fast,slow)

    def test_software_relay_retires_after_local_and_remote_fanout_sources(self):
        outcomes = []
        children = {(8,0):[1,2],(9,1):[1],(10,2):[2]}
        routes = relay_endpoints(0,1,children)
        send_core,relay,relay_core = routes
        for early in (False,True):
            w = make_workload(moe_receiver_append=True,unicast_flight_overlap=True,
                              moe_server_relay_dispatch=True,moe_dispatch_source_retirement=early)
            s = w.s
            ready = s.event('fixture.ready','fixture/source',ticks=500)
            commits = relay_dispatch(w,0,0,children,routes,ready,ready)
            uplink = [e for e in s.events if e['op_name']=='moe.relay_uplink']
            all_fanout = [e for e in s.events if e['op_name']=='moe.relay_fanout_transfer']
            groups = {identity:[e for e in all_fanout if e['transfer_id']==identity]
                      for identity in {e['transfer_id'] for e in all_fanout}}
            self.assertEqual(len(groups),3)
            uplink_end = uplink[0]['end_tick'] if early else max(e['tail_arrival_tick'] for e in uplink)
            relay_end = max(events[0]['end_tick'] if early else max(e['tail_arrival_tick'] for e in events)
                            for events in groups.values())
            self.assertEqual(w.comm_release.pool[0,send_core][0].end,uplink_end)
            self.assertEqual(w.comm_release.pool[relay,relay_core][0].end,relay_end)
            self.assertFalse(w.comm_release.pending)
            self.assertEqual(sum(rows for _,rows,_ in commits),4)
            self.assertTrue(all(done.end>=max(e['tail_arrival_tick'] for e in all_fanout
                                              if e['physical_slot']==key[2])
                                for key,_,done in commits))
            outcomes.append((uplink_end,relay_end,[done.end for _,_,done in commits]))
        self.assertLess(outcomes[1][0],outcomes[0][0])
        self.assertLess(outcomes[1][1],outcomes[0][1])
        self.assertEqual(outcomes[1][2],outcomes[0][2])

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

    def test_shared_return_releases_only_the_completed_token_group(self):
        w = make_workload(moe_shared_wave_overlap=True,moe_shared_ready_combine=True)
        s = w.s
        one = s.event('fixture.shared_input','fixture/wave0',ticks=20)
        two = s.event('fixture.shared_input','fixture/wave1',ticks=100_000_000)
        release = s.event('fixture.attention_release','fixture/attention',ticks=50_000)
        w.wave_bank_release[0] = release
        waves = [AttentionWave(d,d,d,d) for d in (one,two)]
        outputs = w.schedule_shared(0,51,0,waves)
        self.assertEqual(len(outputs),2)
        arrived = w.shared_return_groups(0,51,outputs,32)
        self.assertLess(arrived[0].end,two.end)
        reads = [e for e in s.events if e['op_name']=='shared.combine_input_read.hbm']
        self.assertEqual([e['spool_offset_bytes'] for e in reads],[0,32*BF16_HIDDEN_ROW])
        self.assertEqual([e['bytes'] for e in reads],[32*BF16_HIDDEN_ROW,19*BF16_HIDDEN_ROW])
        for event,source in zip(reads,outputs):
            self.assertIn(source.id,event['dependency_ids'])
            self.assertIn(release.id,event['dependency_ids'])
        ready = dict(route_ready_groups([(1,one),(2,two)],arrived,51,32))
        self.assertEqual(ready,{0:[arrived[0],one],1:[arrived[1],two]})
        self.assertLessEqual(max(s.free.values()),arrived[-1].end)

    def test_first_routed_tile_uses_attention_tail_until_its_output_is_visible(self):
        cases = ((0,3,True,False),(0,0,False,False),(2,3,False,False),(2,3,True,True),(2,2,False,True))
        for layer,slot,early,index in cases:
            with self.subTest(layer=layer,slot=slot,index=index):
                w = make_workload(moe_early_expert_tile=True,moe_receiver_append=True,
                                  moe_early_expert_index=index)
                w.fp8_spools = {}
                s = w.s
                s.context['layer_id'] = layer
                incoming = s.event('fixture.receiver_visible','fixture/receiver',ticks=8000)
                attention = s.event('fixture.attention_release','fixture/attention',ticks=40_000_000)
                w.wave_bank_release[0] = attention
                acquire = s.event('fixture.local_layer_start','fixture/prior',ticks=16_000)
                w.early_panel_ready[0] = acquire
                jobs = [dict(rows=32,deps=[incoming]),dict(rows=1,deps=[incoming])]
                outputs = []
                w.expert(0,slot,33,[attention],layer,input_jobs=jobs,tile_outputs=outputs)
                events = s.events
                reads = [e for e in events if e['op_name']=='expert.mxfp8_input.hbm']
                self.assertEqual([e['input_row_offset'] for e in reads],[0,32])
                self.assertEqual([e['bytes'] for e in reads],[r*16*MXFP8_HIDDEN_ROW for r in (32,1)])
                self.assertGreaterEqual(reads[0]['start_tick'],incoming.end)
                self.assertGreaterEqual(reads[1]['start_tick'],attention.end)
                if early:
                    if index:
                        layout = w.memory['moe_early_index_expert_tile']
                        self.assertEqual(layout['base'],0)
                        self.assertEqual(reads[0]['expert_buffer_region'],'moe_early_index_expert_tile')
                        for row in w.memory['per_core']:
                            if row['group']==slot:
                                self.assertEqual(row['total'],layout['region_by_core'][row['core']]+layout['end'])
                        reserved = [a for a in w.allocations if a['tensor']=='moe_early_index_expert_tile']
                        self.assertEqual(len(reserved),64)
                        self.assertTrue(all(a['offset']+a['allocated_bytes']<=w.h['sram_bytes_per_core']
                                            for a in reserved))
                    else:
                        layout = w.memory['moe_early_expert_tile']
                        self.assertEqual(layout['base'],w.attention_layout['bank_required_bytes'])
                        self.assertLessEqual(layout['end'],w.attention_layout['bank_stride_bytes'])
                    self.assertEqual(reads[0]['expert_buffer_relative_offset'],layout['base'])
                    self.assertGreaterEqual(reads[0]['ready_tick'],acquire.end)
                    packed = layout['fields']['input_mxfp8']
                    widened = layout['fields']['input_bf16']
                    self.assertEqual(reads[0]['packed_input_offset'],packed['offset'])
                    self.assertEqual(packed['bytes'],32*MXFP8_HIDDEN_ROW)
                    self.assertLessEqual(packed['offset']+packed['bytes'],widened['offset'])
                    self.assertLess(reads[0]['end_tick'],attention.end)
                    self.assertGreaterEqual(reads[1]['ready_tick'],outputs[0].end)
                else:
                    self.assertGreaterEqual(reads[0]['ready_tick'],attention.end)
                self.assertEqual(w.pipeline_stats['early_tail_tiles'],int(early))
                self.assertEqual(w.expert_banks[0,slot],outputs)

    def test_engram_prefetch_sram_slots_can_bypass_an_occupied_dispatch_pool(self):
        completed = []
        for dedicated in (False,True):
            with self.subTest(dedicated=dedicated):
                w = make_workload(engram_prefetch=True,engram_lookup_sram_slots=dedicated)
                s = w.s
                ready = s.event('fixture.valid_tokens','fixture/tokens',ticks=80)
                busy = s.event('fixture.dispatch_slot_drains','fixture/dispatch',ticks=50_000_000)
                for key in ((0,AUX[1]),(8,AUX[1])):
                    for _ in range(w.comm_release.count):
                        w.comm_release.get(key)
                        w.comm_release[key] = busy
                done = w.engram_lookup(0,8,12,[ready],spool_offset=0)
                read, = (e for e in s.events if e['op_name']=='engram.table_rows.hbm')
                write, = (e for e in s.events if e['op_name']=='engram.prefetch_packed_commit.hbm')
                self.assertEqual((read['bytes'],write['bytes']),(3168,3168))
                self.assertGreaterEqual(read['start_tick'],ready.end)
                self.assertGreaterEqual(write['start_tick'],read['end_tick'])
                self.assertEqual(done.end,write['end_tick'])
                if dedicated:
                    self.assertLess(done.end,busy.end)
                    self.assertTrue(all(w.comm_release.next_release_tick(key)==busy.end
                                        for key in ((0,AUX[1]),(8,AUX[1]))))
                    layout = w.memory['engram_lookup_sram']
                    start = layout['base_by_core'][AUX[1]]
                    self.assertEqual(write['engram_request_slot_offset_bytes'],start)
                    self.assertEqual(write['engram_service_slot_offset_bytes'],start)
                    self.assertLessEqual(start+layout['bytes_per_core'],w.h['sram_bytes_per_core'])
                    self.assertEqual(w.engram_comm_release.summary()['max_message_bytes'],3168)
                else:
                    self.assertGreaterEqual(read['start_tick'],busy.end)
                self.assertEqual(w.comm_release.summary()['slots'],8)
                completed.append(done.end)
        self.assertLess(completed[1],completed[0])

    def test_engram_prefetch_uses_token_readiness_and_preserves_residual_dependency(self):
        w = make_workload(engram_prefetch=True)
        s = w.s
        tokens = s.event('fixture.valid_tokens','fixture/tokens',ticks=40)
        release = s.event('fixture.last_expert','fixture/expert',ticks=5_000_000)
        residual = s.event('fixture.residual','fixture/residual',ticks=30_000_000)
        w.wave_bank_release[0] = tokens
        w.expert_banks[0,1] = [release,None]
        w.prefetch_engram(0,tokens,32,1)
        projected = w.engram_pending[0,1]
        finish = w.engram(0,residual,32,1)
        self.assertFalse(w.engram_pending)

        def events(name):
            return [e for e in s.events if e['op_name']==name]

        writes = events('engram.prefetch_packed_commit.hbm')
        layout = w.memory['engram_prefetch']
        self.assertEqual(len(writes),64)
        self.assertLess(max(e['end_tick'] for e in writes),release.end)
        self.assertEqual(sum(e['bytes'] for e in writes),32*24*264)
        for rank,e in enumerate(writes):
            self.assertEqual(e['spool_offset_bytes'],rank*12*264)
            self.assertEqual(e['logical_row_first'],rank)
            self.assertEqual(e['logical_row_stride'],64)
            self.assertEqual(e['source_core'],(33,67,101,135)[rank%4])
        self.assertLessEqual(writes[-1]['spool_offset_bytes']+writes[-1]['bytes'],
                             layout['widened_offset'])
        packed, = events('engram.prefetch_packed_load.hbm')
        widened, = events('engram.prefetch_widened_commit.hbm')
        broadcasts = events('engram.prefetch_wkv_input.hbm')
        self.assertEqual(len(broadcasts),8)
        self.assertLess(packed['end_tick'],release.end)
        self.assertTrue(all(e['ready_tick']>=widened['end_tick'] for e in broadcasts))
        self.assertGreaterEqual(next(e for e in broadcasts if e['group_id']==1)['ready_tick'],release.end)
        self.assertLess(next(e for e in broadcasts if e['group_id']==0)['end_tick'],release.end)
        self.assertGreaterEqual(packed['ready_tick'],max(e['end_tick'] for e in writes))
        self.assertEqual(packed['bytes'],32*24*264)
        self.assertEqual(widened['bytes'],32*6144*2)
        self.assertEqual(sum(e['bytes'] for e in broadcasts),128*widened['bytes'])
        self.assertLessEqual(layout['widened_offset']+widened['bytes'],layout['bytes'])
        self.assertLessEqual(layout['sram_bytes'],layout['sram_limit'])
        gate, = events('engram.gate_input_ready')
        self.assertEqual(gate['dependency_ids'],[residual.id,projected.id])
        self.assertGreaterEqual(gate['end_tick'],residual.end)
        self.assertGreaterEqual(gate['end_tick'],projected.end)
        self.assertLessEqual(max(s.free.values()),finish.end)

    def test_early_engram_reserves_data_before_returns_without_acquiring_projection_banks(self):
        w = make_workload(engram_prefetch=True,engram_lookup_before_returns=True)
        s = w.s
        tokens = s.event('fixture.valid_tokens','fixture/tokens',ticks=40)
        bank = s.event('fixture.bank_busy','fixture/bank',ticks=5_000_000)
        w.engram_previous_inputs = [tokens]
        w.wave_bank_release[0] = bank
        w.before_moe_returns(0,32,False)
        packed,widened = w.engram_prefetched_data[0,1]
        self.assertLess(packed.end,bank.end)
        self.assertFalse(w.engram_pending)
        self.assertFalse(any(event['op_name']=='engram.prefetch_wkv_input.hbm' for event in s.events))
        assert 'engram_consumer_layer' not in s.context
        w.prefetch_engram(0,tokens,32,1)
        self.assertFalse(w.engram_prefetched_data)
        self.assertEqual(sum(event['op_name']=='engram.prefetch_packed_load.hbm' for event in s.events),1)
        projection_inputs = [e for e in s.events if e['op_name']=='engram.prefetch_wkv_input.hbm']
        self.assertEqual(len(projection_inputs),8)
        self.assertTrue(all(e['ready_tick']>=max(widened.end,bank.end) for e in projection_inputs))

    def test_engram_lookup_before_dispatch_preserves_projection_handoff(self):
        w = make_workload(engram_prefetch=True,engram_lookup_before_dispatch=True)
        s = w.s
        tokens = s.event('fixture.valid_tokens','fixture/tokens',ticks=40)
        bank = s.event('fixture.bank_busy','fixture/bank',ticks=5_000_000)
        w.engram_previous_inputs = [tokens]
        w.attention_waves = [[AttentionWave(tokens,tokens,tokens,tokens)]]
        w.wave_bank_release[0] = bank
        w.schedule_shared = lambda *_: tokens
        w.prepare_moe_inputs([tokens],32,False,0)
        packed,widened = w.engram_prefetched_data[0,1]
        self.assertLess(packed.end,bank.end)
        self.assertFalse(w.engram_pending)
        dispatch = s.event('fixture.dispatch','fixture/dispatch',[tokens],ticks=100)
        self.assertLess(widened.id,dispatch.id)
        w.before_moe_returns(0,32,False)
        self.assertEqual(w.engram_prefetched_data[0,1],(packed,widened))
        w.prefetch_engram(0,tokens,32,1)
        self.assertFalse(w.engram_prefetched_data)
        self.assertEqual(sum(e['op_name']=='engram.prefetch_packed_load.hbm' for e in s.events),1)
        inputs = [e for e in s.events if e['op_name']=='engram.prefetch_wkv_input.hbm']
        self.assertEqual(len(inputs),8)
        self.assertTrue(all(e['ready_tick']>=max(bank.end,widened.end) for e in inputs))

    def test_early_engram_projection_is_published_once_before_returns(self):
        w = make_workload(engram_prefetch=True,nohbm_engram_project_before_returns=True)
        s = w.s
        token = s.event('fixture.tokens','fixture/tokens',ticks=40)
        packed = s.event('fixture.packed','fixture/read',[token],ticks=60)
        w.engram_previous_inputs = [token]
        w.engram_prefetched_data = {(0,1):(packed,(packed,))}
        calls = []

        def project(card,dep,rows,layer):
            staged,_ = w.engram_prefetched_data.pop((card,layer))
            calls.append((card,dep,rows,layer,s.context['engram_consumer_layer']))
            w.engram_pending[card,layer] = (staged,)

        w.prefetch_engram = project
        w.before_moe_returns(0,32,False)
        self.assertEqual(w.engram_pending,{(0,1):(packed,)})
        self.assertFalse(w.engram_prefetched_data)
        w.prefetch_next_engram(1,32)
        self.assertEqual(calls,[(0,token,32,1,1)])
        self.assertNotIn('engram_consumer_layer',s.context)

    def test_engram_input_segments_fit_hbm_gaps_and_preserve_projection_work(self):
        results = []
        for segmented in (False, True):
            w = make_workload(batch=1024,engram_prefetch=True,engram_segment_wkv_input=segmented)
            s = w.s
            port = 'System/Cards/Card 0/HBM/Aggregate port'
            release = s.event('fixture.bank_release','fixture/expert',ticks=5_000_000)
            w.wave_bank_release[0] = release
            # Each 70,000-tick opening fits either segment but not the full read.
            for i in range(40):
                s.event('fixture.background_hbm',port,not_before=release.end+i*90_000,ticks=20_000)
            # Sixty-three rows exercise the short second segment.
            q = 63
            w.prefetch_engram(0,s.join('fixture.tokens',[]),q,1)
            reads = [e for e in s.events if e['op_name']=='engram.prefetch_wkv_input.hbm']
            projection = [e for e in s.events if e['op_name']=='engram.key_value.read']
            last_background = release.end+39*90_000+20_000
            if segmented:
                self.assertLess(max(e['end_tick'] for e in reads),last_background)
            else:
                self.assertGreaterEqual(min(e['start_tick'] for e in reads),last_background)
            for group in range(8):
                parts = [e for e in reads if e['group_id']==group]
                self.assertEqual([(e['row_first'],e['row_count']) for e in parts],
                                 [(0,32),(32,31)] if segmented else [(0,q)])
                for part in parts:
                    self.assertEqual(part['spool_offset_bytes'],
                                     w.memory['engram_prefetch']['widened_offset']+part['row_first']*6144*2)
                    self.assertEqual(part['bytes'],part['row_count']*6144*2*16)
                    self.assertGreaterEqual(part['start_tick'],release.end)
                self.assertGreaterEqual(min(e['ready_tick'] for e in projection if e['group_id']==group),
                                        max(e['end_tick'] for e in parts))
            results.append((w.engram_pending[0,1].end,sum(e['bytes'] for e in reads),
                            w.ledger['engram.key_value']['FLOPs'],w.backing.stats['read_bytes']))
        bulk, tiled = results
        self.assertEqual(bulk[1:],tiled[1:])
        self.assertLess(tiled[0],bulk[0])

    def test_separate_engram_projection_obeys_data_readiness_and_skips_old_bank_lease(self):
        w = make_workload(
            batch=512, engram_prefetch=True, engram_wave_handoff=True,
            nohbm_engram_projection_sram=True, decode_layer_wave_handoff=True,
            mhc_carried_mix=True, mhc_distributed_norm=True, moe_receiver_append=True,
            attention_moe_overlap=True, expert_decoded_panels=True, expert_balanced_columns=True,
            moe_return_source_sram=True, moe_return_sram_spill=True,
        )
        s = w.s
        tokens = s.event('fixture.tokens','fixture/tokens',ticks=1000)
        arrival = s.event('fixture.arrival','fixture/arrival',[tokens],ticks=1000)
        old = s.event('fixture.old_bank','fixture/bank',ticks=100_000_000)
        w.memory['engram_projection_sram'] = w.memory['engram_prefetch']['sram_bytes']
        w.engram_prefetched_data[0,1] = tokens,(arrival,)
        w.wave_bank_release[0] = old
        w.decode_owner_waves[0] = ((0,0),old,(old,))
        w.prefetch_engram(0,tokens,32,1)
        projected, = w.engram_pending[0,1]
        self.assertLess(projected.end,old.end)
        loads = [e for e in s.events if e['op_name']=='engram.prefetch_wkv_input.hbm']
        self.assertEqual(len(loads),len(w.weights['1.engram']['shards'])//16)
        self.assertTrue(all(e['ready_tick']==arrival.end and
                            e['engram_projection_region']=='engram_projection_sram' for e in loads))
        s.context['layer_id'] = 1
        self.assertGreater(w.engram(0,old,32,1).end,old.end)
        self.assertNotIn((0,1),w.engram_bank_holds)

    def test_engram_wave_releases_other_attention_bank_only_after_its_gate(self):
        w = make_workload(
            batch=1024, engram_prefetch=True, engram_wave_handoff=True,
            decode_layer_wave_handoff=True, decode_layer_wave_ready_bank=True,
            mhc_carried_mix=True, mhc_distributed_norm=True, moe_receiver_append=True,
            attention_moe_overlap=True,
            expert_decoded_panels=True, expert_balanced_columns=True,
            moe_return_source_sram=True, moe_return_sram_spill=True,
        )
        s = w.s
        tokens = s.event('fixture.tokens','fixture/tokens',ticks=1000)
        released = s.event('fixture.old_bank','fixture/bank',ticks=5000)
        late = s.event('fixture.rows_32_to_63','fixture/late',ticks=100_000_000)
        owner = s.join('fixture.owner',[tokens,late])
        w.wave_bank_release[0] = released
        w.decode_owner_waves[0] = ((0,0),owner,(tokens,late))
        w.mhc_wave_coefficients[0,'ffn',0] = ((0,0),tokens)
        w.mhc_wave_coefficients[0,'ffn',32] = ((0,0),late)
        w.prefetch_engram(0,tokens,64,1)
        projection = w.engram_pending[0,1]
        self.assertEqual(len(projection),2)
        self.assertLess(projection[0].end,projection[1].end)
        self.assertEqual(w.ledger['engram.key_value']['FLOPs'],2*64*6144*25600)
        s.context['layer_id'] = 1
        complete = w.engram(0,owner,64,1)
        gated = w.decode_input_waves(0,complete,1)
        self.assertLess(gated[0].end,late.end)
        self.assertEqual(gated[1].end,complete.end)
        w.attention(0,complete,1,64,False)
        early,later = w.decode_wave_profile
        self.assertEqual((early['bank'],early['first']),(1,0))
        self.assertEqual(early['acquire_tick'],gated[0].end)
        self.assertGreaterEqual(later['acquire_tick'],gated[1].end)
        self.assertNotIn((0,1),w.engram_bank_holds)

        layout = w.memory['engram_prefetch']
        self.assertLessEqual(layout['sram_bytes'],w.attention_layout['bank_stride_bytes'])
        for read in (e for e in s.events if e['op_name']=='engram.gate_norm_residual.read'):
            wave = read['engram_row_first']//32
            self.assertEqual(read['dependency_ids'],[(tokens,late)[wave].id,projection[wave].id])
            selected = layout['wave_layout']
            self.assertEqual(read['engram_projection_offset'],selected['projection_base']+wave*selected['projection_stride'])
        wkv_loads = [e for e in s.events if e['op_name']=='engram.prefetch_wkv_input.hbm']
        for group in range(8):
            first,second = [e for e in wkv_loads if e['group_id']==group]
            self.assertEqual(first['staging_offset_bytes'],second['staging_offset_bytes'])
            self.assertLess(second['start_tick'],projection[1].end)
            self.assertGreaterEqual(second['start_tick'],first['end_tick'])

    def test_engram_alias_releases_only_after_every_gate(self):
        w = make_workload(batch=1024,engram_prefetch=True,engram_wave_handoff=True,
                          nohbm_engram_projection_sram=True,decode_layer_wave_handoff=True,
                          mhc_carried_mix=True,mhc_distributed_norm=True,moe_receiver_append=True,
                          expert_balanced_columns=True,
                          attention_moe_overlap=True,expert_decoded_panels=True,
                          moe_return_source_sram=True,moe_return_sram_spill=True,
                          nohbm_kv_reuse_engram_sram=True)
        w.selected_kv_cache = SimpleNamespace(engram_release={})
        s = w.s
        s.context['layer_id'] = 1
        prompt = s.event('fixture.prompt','fixture/token',ticks=1000)
        late = s.event('fixture.late','fixture/token',[prompt],ticks=100_000)
        w.decode_owner_waves[0] = ((0,0),late,(prompt,late))
        w.engram_pending[0,1] = (prompt,prompt)
        gate = w.engram(0,late,64,1)
        self.assertIs(w.selected_kv_cache.engram_release[0],gate)
        self.assertGreater(gate.end,late.end)
        writes = [e for e in s.events if e['op_name']=='engram.gate_norm_residual.writeback']
        self.assertEqual({e['engram_row_first'] for e in writes},{0,32})
        self.assertEqual(gate.end,max(e['end_tick'] for e in writes))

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

    def test_entry_only_dispatch_keeps_later_buckets_and_routes_intact(self):
        baseline = make_workload(batch=4096,moe_receiver_append=True)
        trial = make_workload(batch=4096,moe_receiver_append=True,moe_split_dispatch=True,
                              moe_split_dispatch_entry_only=True)
        self.assertEqual(len(baseline.routing),len(trial.routing))
        for index,(before,after) in enumerate(zip(baseline.routing,trial.routing,strict=True)):
            if index%43!=3:
                self.assertEqual(before,after)
                continue
            windows = set()
            for owner,buckets in after.items():
                joined = {}
                for (card,slot,window),rows in buckets.items():
                    key = card,slot
                    joined[key] = joined.get(key,0)+rows
                    windows.add(window)
                self.assertEqual(before[owner],joined)
            self.assertEqual(windows,{0,1})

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

    def test_split_router_stages_both_halves_and_reduces_before_topk(self):
        w = make_workload(moe_router_split_k=True,moe_router_bank_tail=True,
                          attention_owner_projection=True,attention_wo_b_split_k=True)
        s = w.s
        for part,cores in enumerate(ROUTER_K_CORES):
            spec = w.weights[f'0.router_k{part}']
            self.assertEqual((spec['k'],spec['n'],spec['dtype']),(2560,384,'fp32'))
            self.assertEqual([x['core'] for x in spec['shards']],list(cores))
            for shard in spec['shards']:
                shard['resident'] = False
        w.attention(0,s.join('first_layer',[]),0,51,False)

        def events(name):
            return [e for e in s.events if e['op_name']==name]

        fills = events('moe.router_bank_tail_fill.hbm')
        self.assertEqual(len(fills),4)
        self.assertEqual(sum(e['bytes'] for e in fills),5120*384*4)
        self.assertEqual(sum(e['bytes'] for e in events('mHC.ffn_pre.mix.writeback')),51*5120*2)
        self.assertEqual(sum(e['bytes'] for e in events('moe.router.input_shard_read')),51*5120*2)
        self.assertEqual(sum(e['bytes'] for e in events('moe.router.topk_input_write')),51*384*4)
        self.assertEqual(sum(e['FLOPs'] for e in events('moe.router')),2*64*5120*384)
        self.assertEqual(sum(e['FLOPs'] for e in events('moe.router.partial_reduce')),51*384)
        self.assertTrue(all(e['end_tick'] <= w.wave_bank_release[0].end
                            for e in events('moe.router_topk')))
        for tile,rows in enumerate((32,19)):
            wave = [e for e in s.events if e.get('query_tile')==tile]
            con = [e for e in wave if e['op_name']=='moe.router']
            self.assertEqual({e['router_k_offset'] for e in con},{0,2560})
            self.assertEqual(len(con),12)
            writes = [e for e in wave if e['op_name']=='moe.router.topk_input_write']
            topk = [e for e in wave if e['op_name']=='moe.router_topk']
            self.assertGreaterEqual(min(e['start_tick'] for e in topk),
                                    max(e['end_tick'] for e in writes))
            self.assertEqual(sum(e['FLOPs'] for e in topk),rows*384*12)
        self.assertLessEqual(max(s.free.values()),w.wave_bank_release[0].end)

    def test_die_local_router_moves_only_the_partials_between_dies(self):
        w = make_workload(moe_router_split_k=True,moe_router_die_local=True,
                          attention_owner_projection=True,attention_wo_b_split_k=True)
        s = w.s
        s.context['attention_buffer_bank'] = 0
        output = w.router_logits(0,0,32,s.join('first_layer',[]))
        inputs = [e for e in s.events if e['op_name']=='moe.router.input_half_multicast']
        self.assertEqual({e['modeled_link'][0]//40 for e in inputs},set(range(4)))
        self.assertTrue(all(a//40==b//40 for a,b in (e['modeled_link'] for e in inputs)))
        transfers = [e for e in s.events if e['op_name']=='moe.router.partial_to_owner']
        self.assertTrue(any(a//40!=b//40 for a,b in (e['modeled_link'] for e in transfers)))
        partial_writes = [e for e in s.events if e['op_name']=='moe.router.partial_write']
        self.assertEqual(len(partial_writes),18)
        self.assertEqual(len({e['staging_offset_bytes'] for e in partial_writes}),3)
        self.assertEqual(sum(e['bytes'] for e in partial_writes),3*32*384*4)
        reduce = [e for e in s.events if e['op_name']=='moe.router.partial_reduce']
        self.assertEqual(sum(e['FLOPs'] for e in reduce),3*32*384)
        self.assertGreaterEqual(min(e['start_tick'] for e in reduce),
                                max(e['end_tick'] for e in partial_writes))
        self.assertLessEqual(max(s.free.values()),output.end)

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
