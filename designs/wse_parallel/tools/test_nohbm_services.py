"""Small deterministic contract checks for the no-HBM storage services."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from comparison.scheduler import Done, Scheduler
from comparison.topology import resources
from fixed_ep64.attention_dataflow import (attention_bank_layout, distributed_qa_workers, full_scan_index_layout,
                                          multicast_qa, row_partitions, swa_verification_layout)
from fixed_ep64.attention_moe_overlap import AttentionMoEOverlapWorkload
from fixed_ep64.attention_reductions import (die_output_reduce_layout, die_output_reduction,
                                             die_projection_groups, hierarchical_index_merge,
                                             output_partial_routes, sharded_output_projection, wo_b_spool_layout)
from fixed_ep64.mapping import columns, expert_columns
from fixed_ep64.panel_gemm import compact_panel_fields, early_panel_layout
from fixed_ep64.pipeline import bank_layout
from fixed_ep64.index_score import HEADS, MX_KEY_BYTES, distribute_mx_query
from fixed_ep64.comm_slots import CommSlots
from fixed_ep64.return_inbox import ReturnInbox
from fixed_ep64.selected_kv_cache import CachedSelection, PREFIX_BYTES, QUERY_BYTES, QUERY_STRIDE, SelectedKVCache
from fixed_ep64.nohbm import (AUX, BANKS, BF16_HIDDEN_ROW, CARD_SRAM_RATE, CORE_COUNT, GROUPS, H2D, MAIN,
                              MXFP8_HIDDEN_ROW, SHARED_INPUT_BANKS, NoHBMWorkload, SramBacking, ticks)
from fixed_ep64.nohbm import (ENGRAM_ROWS_PER_QUERY, PAGE, SSD_CAPACITY, engram_hot_rows,
                              engram_page_counts, plan_dense_staging)

MODEL = json.loads((ROOT/'configs/comparison/model.json').read_text())


class NoHBMServices(unittest.TestCase):
    def test_dense_staging_rechecks_the_shards_displaced_by_the_first_slot(self):
        # On core 0 a 3-page spill displaces the larger 4-page weight once its
        # input slot is reserved. Core 1 has room for all local weights.
        tensors = [(str(i),{'shards':[{'core':core,'bytes':size*PAGE}]})
                   for i,(core,size) in enumerate(((0,4),(0,3),(1,2),(1,1)))]
        per_core = [{'total':2*PAGE},{'total':3*PAGE}]
        self.assertEqual(plan_dense_staging(tensors,per_core,8*PAGE),{0:4*PAGE})
        self.assertEqual(plan_dense_staging(tensors,per_core,9*PAGE),{})

    def test_shared_combine_prefetch_waits_for_old_readers_and_copies_once(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 2
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s, w.h = s, dict(s.hw,nohbm_prefetch_shared_combine=True)
        shared_offset = 4096
        w.decode_wave_layout = {'shared_offset':shared_offset}
        ready = s.event('fixture.shared_output','fixture/expert',ticks=1000)
        old_reader = s.event('fixture.previous_combine','fixture/old_reader',ticks=3000)
        w.shared_combine_release = {0:old_reader}
        w.direct_hbm = SramBacking(s)
        with (patch.object(AttentionMoEOverlapWorkload,'prepare_moe_inputs',
                           return_value=(None,[ready],None)),
              patch.object(s,'direct_read',side_effect=w.direct_hbm.read,create=True)):
            _,shared,_ = w.prepare_moe_inputs([],64,False,2)
            self.assertIs(w.shared_return_groups(0,64,shared[0],32),shared[0])
        writes = [e for e in s.events if e['op_name']=='shared.combine_input_read.sram_write']
        reads = [e for e in s.events if e['op_name']=='shared.combine_input_read.sram_read']
        # Self-routes keep resident columns in place.
        self.assertEqual(len(writes),len(MAIN)-sum(BANKS[core%len(BANKS)]==core for core in MAIN))
        self.assertTrue(all(e['bytes']==64*BF16_HIDDEN_ROW//len(MAIN) for e in writes))
        self.assertEqual(sum(e['bytes'] for e in reads),64*BF16_HIDDEN_ROW)
        self.assertTrue(all(e['workspace_offset_bytes']==shared_offset for e in writes))
        self.assertTrue(all(e['start_tick']>=old_reader.end for e in reads))
        self.assertEqual(shared[0].end,max(e['end_tick'] for e in writes))

    def test_routed_activation_multicast_writes_owned_columns_without_aliasing_other_banks(self):
        for region in ('regular','attention_tail','index_second_bank'):
            with self.subTest(region=region):
                s = self.scheduler(True)
                s.context.update(layer_id=2)
                w = NoHBMWorkload.__new__(NoHBMWorkload)
                w.s, w.h = s,s.hw
                w.direct_hbm = SramBacking(s)
                w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
                w.balance_expert_columns = True
                w.pipeline_layout = bank_layout(8_000_000)
                fields,stride = compact_panel_fields(w.pipeline_layout)
                w.panel_cache_layout = {'bank_bytes':stride}
                w.draft_panel_layout = None
                bank = 1
                if region == 'attention_tail':
                    layout = early_panel_layout(attention_bank_layout(),MXFP8_HIDDEN_ROW,balanced=True)
                    w.early_panel_layout = layout
                    s.context.update(expert_early_tile=True,expert_buffer_relative_offset=layout['base'])
                    bank = layout['bank_id']
                    offsets = dict.fromkeys(GROUPS[5],layout['fields']['activation_bf16']['offset'])
                elif region == 'index_second_bank':
                    field_offset = fields['activation_bf16']['offset']
                    bases = {core:8_000_000+core*4096 for core in GROUPS[5]}
                    w.early_index_panel_layout = dict(base=0,fields=fields,region_by_core=bases)
                    s.context.update(expert_early_tile=True,expert_buffer_relative_offset=stride,
                                     expert_buffer_region='moe_early_index_expert_tile')
                    bank = 3
                    offsets = {core:base+stride+field_offset for core,base in bases.items()}
                else:
                    offsets = dict.fromkeys(GROUPS[5],stride+fields['activation_bf16']['offset'])
                incoming = [Done(-1,1000),Done(-1,2000)]
                done = w.multicast_expert_activation(0,5,bank,13,incoming)
                ready = [e for e in s.events if e['op_name']=='expert.swiglu.writeback']
                reads = [e for e in s.events if e['op_name']=='expert.local_intermediate_multicast.sram_read']
                writes = [e for e in s.events if e['op_name']=='expert.local_intermediate_multicast.sram_write']
                self.assertEqual(len(ready),len(reads))
                self.assertEqual(len(writes),16)
                for event in reads+writes:
                    self.assertEqual(event['source_offsets'],offsets)
                    self.assertEqual(event['destination_offsets'],offsets)
                expected = tuple(zip(GROUPS[5],expert_columns(2304,balanced=True),strict=True))
                self.assertEqual(writes[0]['output_columns_by_source'],expected)
                self.assertEqual(sum(e['bytes'] for e in reads),13*2304*2)
                self.assertEqual({e['bytes'] for e in writes},{13*2304*2})
                self.assertLessEqual(max(e['end_tick'] for e in ready),min(e['start_tick'] for e in reads))
                self.assertLessEqual(max(e['end_tick'] for e in reads),min(e['start_tick'] for e in writes))
                self.assertEqual(done.end,max(e['end_tick'] for e in writes))

    def test_fp8_swiglu_ownership_tail_and_dependencies(self):
        for layer in (2,40):
            s = self.scheduler(True,routed_expert_fp8=dict(quant_ops_per_element=6),
                               nohbm_expert_down_m16_tail=True)
            s.context.update(layer_id=layer)
            w = NoHBMWorkload.__new__(NoHBMWorkload)
            w.s, w.h = s,s.hw
            w.direct_hbm = SramBacking(s)
            w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
            w.balance_expert_columns = True
            w.pipeline_layout = bank_layout(8_000_000)
            fields,stride = compact_panel_fields(w.pipeline_layout)
            w.panel_cache_layout = w.draft_panel_layout = {'bank_bytes':stride}
            done = w.multicast_expert_activation(0,5,1,13,[Done(-1,1000)])
            def events(op):
                return [e for e in s.events if e['op_name']=='expert.'+op]
            boundary = events('swiglu_boundary.sram_write')
            self.assertEqual(sum(e['bytes'] for e in boundary),13*8*16*2 if layer<40 else 0)
            reads = events('swiglu_mxfp8_pack.read')
            if boundary:
                self.assertGreaterEqual(min(e['start_tick'] for e in reads),max(e['end_tick'] for e in boundary))
            self.assertEqual(sum(e['bytes'] for e in reads),13*2304*2)
            writes = events('local_intermediate_multicast.sram_write')
            self.assertEqual(len(writes),16)
            self.assertEqual({e['bytes'] for e in writes},{13*2304*33//32})
            cols = writes[0]['output_columns_by_source']
            self.assertEqual(sorted(col for _,parts in cols for start,n,_ in parts
                                    for col in range(start,start+n)),list(range(2304)))
            self.assertTrue(all(start%32==n%32==0 for _,parts in cols for start,n,_ in parts))
            pad = events('down.mxfp8_zero_pad')
            self.assertEqual(len(pad),16)
            self.assertEqual({e['bytes'] for e in pad},{3*2304*33//32})
            self.assertEqual(done.end,max(e['end_tick'] for e in pad))

    def test_fp8_target_keeps_packed_input_and_draft_quantizes_locally(self):
        for layer in (0,40):
            s = self.scheduler(True,routed_expert_fp8=dict(quant_ops_per_element=6),
                               expert_bf16_m16_tail=True)
            s.context.update(layer_id=layer)
            w = NoHBMWorkload.__new__(NoHBMWorkload)
            w.s,w.h = s,s.hw
            w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
            w.pipeline_layout = bank_layout(8_000_000)
            w.fp8_spools = {} if layer<40 else None
            storage = SramBacking(s)
            s.direct_read = storage.read
            storage.expert_inboxes[0] = (GROUPS[0][0],4096,64*BF16_HIDDEN_ROW)
            fields,stride = compact_panel_fields(w.pipeline_layout)
            base = stride+fields['input_bf16']['offset']
            scratch = stride+fields['down_accumulator_fp32']['offset']
            w.expert_input(0,0,9,[Done(-1,123)],False,expert_buffer_bank=1,
                           packed_input_offset=scratch if layer<40 else base,
                           bf16_input_offset=base if layer<40 else scratch)
            self.assertNotIn('expert.mxfp8_unpack',w.ledger)
            self.assertEqual('expert.draft_mxfp8_pack' in w.ledger,layer>=40)
            pads = [e for e in s.events if e['op_name']=='expert.mxfp8_zero_pad']
            self.assertEqual(len(pads),16)
            self.assertEqual({e['bytes'] for e in pads},{7*MXFP8_HIDDEN_ROW})
            self.assertEqual({e['staging_offset_bytes'] for e in pads},{base+9*MXFP8_HIDDEN_ROW})

    def test_l2_cold_restore_admits_between_engram_waves(self):
        s = self.scheduler(True)
        s.context.update(layer_id=0)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s, w.h = s, dict(nohbm_l2_restore_after_engram_waves=2)
        w.engram_hot_rows, w.engram_pages, w.engram_data = None, None, {}
        order = []

        def host_read(card,endpoints,pages,deps,name,**meta):
            order.append(meta['query_first']//32)
            return deps[0]

        w.direct_hbm = SimpleNamespace(host_read=host_read)
        with (patch.object(w,'issue_l2_prefix_restore',side_effect=lambda *args: order.append('restore')),
              patch.object(w,'stage',side_effect=lambda card,name,deps,*args,**meta: deps[0])):
            w.issue_engram(0,Done(-1,1000),256)
        self.assertEqual(order,[0,1,'restore',2,3,4,5,6,7])
        self.assertEqual(len(w.engram_data[0][1]),8)

    def test_contiguous_restore_amortizes_commands_without_changing_bytes(self):
        rows = []
        for pages_per_io in (1,4):
            s = self.scheduler(True)
            s.hw['ssd_model'] = dict(read_iops=4_000_000,queue_depth=256,read_latency_us=40,
                                     read_Bps=32_000_000_000,gather_Bps=64_000_000_000)
            storage = SramBacking(s)
            storage.host_read(0,[(AUX[0],64*PAGE)],64,[Done(-1,0)],
                              'kv.l2_prefix_restore',ssd_pages_per_io=pages_per_io)
            request, = storage.request_log
            rows.append(request)
        control,coalesced = rows
        for key in ('pages','physical_bytes','payload_bytes','issue_tick'):
            self.assertEqual(control[key],coalesced[key])
        self.assertEqual(coalesced['ssd_commands'],16)
        self.assertLess(coalesced['ssd_end_tick'],control['ssd_end_tick'])

    def test_l2_cold_prefix_restores_one_host_copy_and_gates_all_four_dies(self):
        s = self.scheduler(True)
        s.context.update(layer_id=0)
        s.hw['ssd_model'] = dict(read_iops=4_000_000,queue_depth=256,read_latency_us=40,
                                 read_Bps=32_000_000_000,gather_Bps=64_000_000_000)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.h = dict(nohbm_l2_cold_prefix_rows=4112)
        w.s = s
        w.direct_hbm = SramBacking(s)
        w.l2_prefix_restored = {}
        w.selected_kv_banks = GROUPS[1::2]
        bases = {core:4096 for group in GROUPS[::2] for core in group}
        w.memory = dict(l2_ssd_prefix_restore=dict(rows=4112,chunk_rows=4096,issue_layer=0),
                        l2_kv_history_replica=dict(bases=bases))
        restored = w.issue_l2_prefix_restore(0,Done(-1,1000))
        loads = w.direct_hbm.request_log
        self.assertEqual([(r['history_row_first'],r['history_row_count'],r['pages']) for r in loads],
                         [(0,4096,288),(4096,16,2)])
        self.assertEqual(sum(r['payload_bytes'] for r in loads),4112*288)
        self.assertEqual(w.direct_hbm.stats['l2_prefix_restore_read_bytes'],4112*288)
        self.assertEqual(w.direct_hbm.stats['l2_prefix_restore_destination_write_bytes'],3*4112*288)
        writes = [e for e in s.events if e['op_name']=='kv.l2_prefix_restore_replicas.sram_write']
        self.assertEqual(len(writes),2*3*16)
        self.assertEqual({next(iter(e['destination_offsets'].values())) for e in writes},
                         {4096,4096+256*288})
        self.assertEqual(restored.end,max(e['end_tick'] for e in writes))
        s.context.update(layer_id=2)
        inputs = w.gather_l2_replicas(0,{0:512*288},dict.fromkeys(MAIN,0),[Done(-1,2000)],
                                     dict(query_first=0),{},retain=False)
        reads = [e for e in s.events if e['op_name']=='attention.packed_kv_replica_gather.sram_read']
        self.assertEqual(len(reads),64)
        self.assertEqual({e['ready_tick'] for e in reads},{restored.end})
        self.assertTrue(all(done.end>restored.end for done in inputs))

    def test_cold_prefix_can_keep_early_host_reads_and_defer_replica_reservations(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 0
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s,w.h = s,dict(nohbm_l2_restore_defer_replicas=True,nohbm_l2_restore_pages_per_io=2)
        w.direct_hbm = SramBacking(s)
        w.l2_prefix_pending,w.l2_prefix_restored = {},{}
        source,*targets = GROUPS[::2]
        bases = {core:4096 for group in (source,*targets) for core in group}
        w.memory = dict(l2_ssd_prefix_restore=dict(rows=4096,chunk_rows=4096,issue_layer=0),
                        l2_kv_history_replica=dict(bases=bases))
        self.assertIsNone(w.issue_l2_prefix_restore(0,Done(-1,1000)))
        host, = w.direct_hbm.request_log
        self.assertEqual((host['issue_tick'],host['pages'],host['ssd_commands']),(1000,288,144))
        self.assertFalse(w.l2_prefix_restored)
        path = f'System/Cards/Card 0/Die 1/Core {targets[0][0]}/SRAM'
        earlier = s.event('other_layer_0_write',path,[Done(-1,host['sram_ready_tick'])],ticks=100)
        restored = w.finish_l2_prefix_restore(0)
        self.assertFalse(w.l2_prefix_pending)
        writes = [e for e in s.events if e['op_name']=='kv.l2_prefix_restore_replicas.sram_write']
        self.assertEqual(len(writes),48)
        self.assertEqual(sum(e['bytes'] for e in writes),3*4096*288)
        self.assertGreaterEqual(next(e['start_tick'] for e in writes if e['resource']==path),earlier.end)
        self.assertEqual(restored.end,max(e['end_tick'] for e in writes))

    def test_expanded_kv_slots_follow_selected_wave_ids_and_keep_the_original_version(self):
        h = dict(sram_bytes_per_core=22_000_000_000//136,hbm_Bps_per_card=1)
        w = SimpleNamespace(b=64,h=h,m=dict(index_source_layers=(2,),kv_source_layers=(2,)),
                            attention_layout=attention_bank_layout(),allocations=[],
                            memory=dict(per_core=[dict(total=4096) for _ in range(136)],
                                        per_card_sram_bytes=4096*136))
        cache = SelectedKVCache(w,groups=(0,),max_waves=2,wave_ids=(1,7))
        core = GROUPS[0][0]
        self.assertIsNone(cache.version(0,3,0))
        self.assertEqual(cache.version(0,3,224),(0,2,2))
        self.assertEqual(cache.version(0,4,32),(0,2,2))
        self.assertEqual(cache.offsets((core,),32,0),{core:4096+PREFIX_BYTES})
        self.assertEqual(cache.offsets((core,),224,1),{core:4096+3*QUERY_STRIDE+PREFIX_BYTES})
        self.assertEqual(w.memory['selected_kv_cache']['bytes_per_core'],4*QUERY_STRIDE)

    def test_distributed_qa_multicast_delivers_twenty_shards_into_current_bank(self):
        s = self.scheduler(True)
        s.context.update(layer_id=0,attention_buffer_bank=1)
        layout = attention_bank_layout()
        workers = distributed_qa_workers()
        self.assertEqual(Counter(c//34 for c in workers),dict.fromkeys(range(4),5))
        shards = [dict(core=core,columns=tiles) for core,tiles in
                  zip(workers,columns(1280,len(workers)),strict=True)]
        w = SimpleNamespace(s=s,attention_layout=layout,direct_hbm=SramBacking(s),
                            weights={'0.q_a':dict(shards=shards)})
        ready = s.event('fixture.projection','fixture/projection',ticks=1_000)
        complete = multicast_qa(w,0,0,32,ready)
        reads = [e for e in s.events if e['op_name']=='attention.q_a_multicast.sram_read']
        writes = [e for e in s.events if e['op_name']=='attention.q_a_multicast.sram_write']
        self.assertEqual([e['bytes'] for e in reads],[32*64*2]*20)
        self.assertEqual([e['bytes'] for e in writes],[32*1280*2]*len(MAIN))
        field = layout['fields']['projection_input_bf16']
        first = layout['bank_stride_bytes']+field['offset']
        self.assertEqual({e['staging_offset_bytes'] for e in writes},
                         {first+field['bytes']-32*1280*2})
        self.assertLessEqual(first+32*4096*2,min(e['staging_offset_bytes'] for e in writes))
        self.assertEqual(writes[0]['output_columns_by_source'],
                         tuple((row['core'],tuple(row['columns'])) for row in shards))
        self.assertLessEqual(ready.end,min(e['start_tick'] for e in reads))
        self.assertLessEqual(max(e['end_tick'] for e in reads),min(e['start_tick'] for e in writes))
        self.assertEqual(complete.end,max(e['end_tick'] for e in writes))

    def test_index_query_multicast_delivers_all_original_column_shards(self):
        s = self.scheduler(True,nohbm_index_query_multicast=True)
        s.context.update(layer_id=2,attention_buffer_bank=1)
        backing = SramBacking(s)
        layout = attention_bank_layout()
        index = full_scan_index_layout(layout,4_000_000,65536,63488,mx_prefix=True)
        shards = [dict(core=core,columns=tiles) for core,tiles in
                  zip(MAIN,columns(4096,len(MAIN)),strict=True)]

        def stage(card,name,deps,flops,size,**meta):
            self.assertEqual(name,'index.query_rope_fp4_to_mx')
            self.assertEqual(meta['outputs'],[32*(64+2)]*64)
            return s.event(name,'fixture/'+name,deps,ticks=1000)

        w = SimpleNamespace(h=s.hw,s=s,attention_layout=layout,direct_hbm=backing,
                            weights={'2.index_q':dict(shards=shards)},stage=stage)
        ready = s.event('fixture.projection','fixture/projection',ticks=1_000)
        complete = distribute_mx_query(w,0,2,32,ready,index)
        reads = [e for e in s.events if e['op_name']=='index.mx_query_multicast.sram_read']
        writes = [e for e in s.events if e['op_name']=='index.mx_query_multicast.sram_write']
        self.assertEqual(len(reads),64)
        self.assertEqual(len(writes),len(MAIN))
        total = 32*HEADS*MX_KEY_BYTES
        self.assertEqual(sum(e['bytes'] for e in reads),total)
        self.assertEqual({e['bytes'] for e in writes},{total})
        self.assertEqual({e['staging_offset_bytes'] for e in writes},
                         {layout['bank_stride_bytes']+index['bank_fields']['query_mx']['offset']})
        actual = writes[0]['output_columns_by_source']
        self.assertEqual([(core,tiles) for core,tiles in actual],
                         [(row['core'],row['columns']) for row in shards if row['columns']])
        self.assertLessEqual(ready.end+1_000,min(e['start_tick'] for e in reads))
        self.assertLessEqual(max(e['end_tick'] for e in reads),min(e['start_tick'] for e in writes))
        self.assertEqual(complete.end,max(e['end_tick'] for e in writes))

    def test_packed_return_releases_aux_receiver_before_unpack_into_rank_slots(self):
        s = self.scheduler(True,nohbm_return_unpack_on_bank=True,nohbm_return_inbox_early=True)
        s.context.update(layer_id=0)
        s.hw['ssm_vector'] = dict(pes=4,tile_elements=1024,fp4_cycles=100,fp8_cycles=100,cast_cycles=45)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.h, w.s = s.hw, s
        w.comm_release = CommSlots(1,1_000_000)
        w.direct_staging_stats = Counter()
        w.moe_peer_return_stats = Counter()
        w.ledger = defaultdict(lambda:{'FLOPs':0,'logical_bytes':0,'calls':0})
        w.direct_hbm = SramBacking(s)
        bank,receiver = AUX[:2]
        inbox = ReturnInbox(w.direct_hbm,{bank:4096},192,192)
        w.direct_hbm.return_inbox = inbox
        received = Done(-1,1000)
        w.comm_release.get((0,receiver))
        prior = s.event('fixture.old_consumer','fixture/prior',[received],ticks=100_000)
        inbox.release[0,0] = prior
        done = w.commit_received_return(0,receiver,3,received,dict(
            return_wire_dtype='mxfp8',return_row_ids=(0,1,5),return_map_first=0))
        ops = {e['op_name']:e for e in s.events}
        to_bank = ops['moe.return_packed_commit.sram_write']
        read = ops['moe.return_mxfp8_unpack.read']
        write = ops['moe.return_mxfp8_unpack.writeback']
        self.assertEqual(to_bank['bytes'],3*MXFP8_HIDDEN_ROW)
        self.assertEqual(read['bytes'],to_bank['bytes'])
        self.assertLess(w.comm_release.next_release_tick((0,receiver)),read['start_tick'])
        self.assertGreaterEqual(read['start_tick'],prior.end)
        self.assertEqual(write['staging_output_spans'],[(4096,2*BF16_HIDDEN_ROW),(4096+5*BF16_HIDDEN_ROW,BF16_HIDDEN_ROW)])
        self.assertEqual(write['bytes'],3*BF16_HIDDEN_ROW)
        self.assertEqual(w.comm_release.next_release_tick((0,bank)),done.end)
        self.assertEqual({inbox.row_ready[0,row] for row in (0,1,5)},{done})
        self.assertFalse(w.comm_release.pending)

    def test_index_exchange_delivers_disjoint_score_spans_before_merge(self):
        s = self.scheduler(True)
        s.context.update(layer_id=2,attention_buffer_bank=1)
        backing = SramBacking(s)
        layout = full_scan_index_layout(attention_bank_layout(),4_000_000,65536,63488,
                                        implicit_positions=True)

        def stage(card,name,deps,flops,size,**meta):
            return s.event(name,'fixture/'+name,deps,ticks=1000,nbytes=size)

        w = SimpleNamespace(s=s,h={'nohbm_direct_index':True},direct_hbm=backing,
                            full_scan_layouts={2:layout},stage=stage)
        prefix,tail = Done(-1,1000),Done(-1,20*66_000)
        size = 32*128*512*4
        decisive = hierarchical_index_merge(w,0,32,tail,size,MAIN[:32],implicit_positions=True,
                                            score_spans=((0,448,prefix),(448,64,tail)))
        exchanges = [e for e in s.events if e['op_name']=='index.die_candidate_exchange.sram_write']
        a = [e for e in exchanges if e['index_score_first']==0]
        b = [e for e in exchanges if e['index_score_first']==448]
        self.assertEqual((len(a),len(b)),(128,128))
        for e in a+b:
            first,count = e['index_score_first'],e['index_score_count']
            self.assertEqual(e['bytes'],32*count*4)
            self.assertEqual(e['workspace_destination_offset_bytes'],
                             layout['workspace_bank_offsets'][1]+32*5120*8+first*4)
            self.assertEqual(e['staging_source_offset_bytes'],
                             layout['bank_capacity']+layout['bank_fields']['scores']['offset']+first*4)
            self.assertEqual(e['score_shard_stride_bytes'],512*4)
        self.assertLess(max(e['end_tick'] for e in a),tail.end)
        self.assertGreaterEqual(min(e['start_tick'] for e in b),tail.end)
        merge, = [e for e in s.events if e['op_name']=='index.die_merge_topk']
        self.assertGreaterEqual(merge['ready_tick'],max(e['end_tick'] for e in a+b))
        self.assertEqual(backing.stats['index_reduction_read_bytes'],size)
        self.assertEqual(backing.stats['index_reduction_destination_write_bytes'],size)
        self.assertGreater(decisive.end,merge['end_tick'])

    def test_incremental_index_merge_keeps_prefix_state_until_tail_is_visible(self):
        s = self.scheduler(True)
        s.context.update(layer_id=2,attention_buffer_bank=1)
        backing = SramBacking(s)
        layout = full_scan_index_layout(attention_bank_layout(),4_000_000,65536,63488,
                                        implicit_positions=True)

        def stage(card,name,deps,flops,size,**meta):
            return s.event(name,'fixture/'+name,deps,ticks=1000,nbytes=size,flops=flops,**meta)

        flags = dict(nohbm_direct_index=True,nohbm_index_incremental_topk=True)
        w = SimpleNamespace(s=s,h=flags,direct_hbm=backing,full_scan_layouts={2:layout},stage=stage)
        prefix,tail = Done(-1,1000),Done(-1,20*66_000)
        payload = 32*128*512*4
        done = hierarchical_index_merge(w,0,32,tail,payload,MAIN[:32],implicit_positions=True,
                                       score_spans=((0,448,prefix),(448,64,tail)))
        events = {e['op_name']:e for e in s.events if e['resource'] and e['resource'].startswith('fixture/')}
        pre = events['index.die_merge_prefix_topk']
        update = events['index.die_merge_update_topk']
        final = events['index.final_merge_topk']
        row_bytes = 512*8
        self.assertLess(pre['end_tick'],tail.end)
        self.assertGreaterEqual(update['start_tick'],tail.end)
        self.assertEqual(pre['staging_output_offset_bytes'],update['retained_candidates_offset_bytes'])
        self.assertEqual(pre['staging_output_offset_bytes']+row_bytes,update['staging_output_offset_bytes'])
        self.assertEqual(update['staging_output_offset_bytes'],final['staging_input_offset_bytes'])
        self.assertGreaterEqual(final['start_tick'],update['end_tick'])
        self.assertEqual(pre['FLOPs'],128*32*448*13)
        self.assertEqual(update['FLOPs'],128*(32*64+512)*13)
        self.assertEqual(backing.stats['index_reduction_destination_write_bytes'],payload)
        self.assertEqual(done.end,final['end_tick'])

    def test_index_topk_starts_each_die_when_its_own_scores_are_visible(self):
        s = self.scheduler(True)
        s.context.update(layer_id=2,attention_buffer_bank=1)
        backing = SramBacking(s)
        layout = full_scan_index_layout(attention_bank_layout(),4_000_000,65536,63488,
                                        implicit_positions=True)
        copy = backing.copy

        def delayed_copy(card,moves,deps,name,region,**meta):
            if meta['die']==3 and meta['index_score_first']==448:
                deps = [*deps,Done(-1,2_000_000)]
            return copy(card,moves,deps,name,region,**meta)

        def stage(card,name,deps,flops,size,*,cores,**meta):
            die = cores[0]//34
            return s.event(name,f'fixture/Die {die}/'+name,deps,ticks=1000,nbytes=size,flops=flops)

        flags = dict(nohbm_direct_index=True,nohbm_index_topk_per_die=True)
        w = SimpleNamespace(s=s,h=flags,direct_hbm=backing,full_scan_layouts={2:layout},stage=stage)
        prefix,tail = Done(-1,1000),Done(-1,10*66_000)
        payload = 32*128*512*4
        with patch.object(backing,'copy',side_effect=delayed_copy):
            done = hierarchical_index_merge(w,0,32,tail,payload,MAIN[:32],implicit_positions=True,
                                            score_spans=((0,448,prefix),(448,64,tail)))
        merges = [e for e in s.events if e['op_name']=='index.die_merge_topk']
        self.assertEqual(len(merges),4)
        writes = [e for e in s.events if e['op_name']=='index.die_candidate_exchange.sram_write']
        for die,merge in enumerate(merges):
            self.assertEqual(merge['ready_tick'],max(e['end_tick'] for e in writes if e['die']==die))
        self.assertLess(max(e['end_tick'] for e in merges[:3]),merges[3]['ready_tick'])
        self.assertEqual(sum(e['FLOPs'] for e in merges),32*128*512*13)
        self.assertEqual(backing.stats['index_reduction_destination_write_bytes'],payload)
        final, = [e for e in s.events if e['op_name']=='index.final_merge_topk']
        self.assertGreaterEqual(final['start_tick'],merges[3]['end_tick'])
        self.assertEqual(done.end,final['end_tick'])

    def test_peer_rows_use_rank_slots_and_wait_for_previous_gather(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 0
        inbox = ReturnInbox(SramBacking(s),{AUX[0]:4096,AUX[2]:8192},192,192)
        a,b = AUX[0],AUX[2]
        ids_a, ids_b, local = (1,2,6,10),(0,3,7,8,11),(4,5,9)
        start = [Done(-1,1000)]
        first = inbox.receive(0,[(a,len(ids_a)*BF16_HIDDEN_ROW)],start,ids_a,8)
        second = inbox.receive(0,[(b,len(ids_b)*BF16_HIDDEN_ROW)],start,ids_b,0)
        inbox.record(0,None,local)
        with self.assertRaises(AssertionError):
            inbox.record(0,a,(3,))
        meta = dict(token_offset=0,token_rows=2,workspace_offset_bytes=65536)
        dst = [(c,12*BF16_HIDDEN_ROW//len(MAIN)) for c in MAIN]
        done = inbox.gather(0,dst,[first,second],meta)
        self.assertFalse(inbox.owners)
        self.assertEqual(inbox.stats,dict(received_rows=9,gathered_peer_rows=9,gathered_local_rows=3))
        events = lambda op: [e for e in s.events if e['op_name'] == op]
        writes = events('moe.return_inbox_write')
        self.assertEqual(sorted(e['inbox_offset'] for e in writes),
                         sorted([4096+i*BF16_HIDDEN_ROW for i in (1,6,10)]
                                + [8192+i*BF16_HIDDEN_ROW for i in (0,3,7,11)]))
        self.assertEqual(sum(e['bytes'] for e in events('moe.return_inbox_columns')),12*BF16_HIDDEN_ROW)
        self.assertEqual(sum(e['bytes'] for e in events('moe.return_inbox_read')),9*BF16_HIDDEN_ROW)
        self.assertLessEqual(inbox.release[0,0].end,done.end)
        s.context['layer_id'] = 1
        inbox.receive(0,[(a,BF16_HIDDEN_ROW)],start,(1,),8)
        maps = events('moe.return_map_write')
        self.assertEqual(maps[0]['map_offset'],4096+192*BF16_HIDDEN_ROW+16)
        self.assertGreaterEqual(maps[-1]['ready_tick'],events('moe.return_map_read')[0]['end_tick'])
        self.assertGreaterEqual(events('moe.return_inbox_write')[-1]['ready_tick'],inbox.release[0,0].end)

    def test_return_inbox_prefills_disjoint_columns_and_preserves_next_layer_fence(self):
        s = self.scheduler(True,nohbm_return_inbox_early=True)
        backing = SramBacking(s)
        inbox = ReturnInbox(backing,{AUX[0]:4096,AUX[2]:8192},192,192)
        dst = [(c,192*BF16_HIDDEN_ROW//len(MAIN)) for c in MAIN]
        meta = dict(token_offset=0,token_rows=32,workspace_offset_bytes=65536)
        for layer in (0,1):
            s.context['layer_id'] = layer
            fast = tuple(range(0,192,2))[:-1]
            slow = tuple(range(1,192,2))
            inbox.record(0,None,(190,))
            first = inbox.receive(0,[(AUX[0],len(fast)*BF16_HIDDEN_ROW)],
                                  [Done(-1,1000)],fast,0)
            last = inbox.receive(0,[(AUX[2],len(slow)*BF16_HIDDEN_ROW)],
                                 [Done(-1,900_000)],slow,96)
            done = inbox.gather(0,dst,[first,last],meta)
            events = [e for e in s.events if e['op_name']=='moe.return_inbox_columns' and
                      e['resource'].endswith('/Core 0/SRAM') and e['layer_id']==layer]
            spans = [span for e in events for span in e['column_row_spans']]
            self.assertEqual(sorted(row for first,n in spans for row in range(first,first+n)),
                             [row for row in range(192) if row!=190])
            self.assertEqual(sum(e['bytes'] for e in events),191*80)
            if layer == 0:
                self.assertLess(events[0]['end_tick'],last.end)
            else:
                self.assertGreaterEqual(events[0]['start_tick'],consumer.end)
            self.assertGreaterEqual(done.end,last.end)
            consumer = s.event('fixture.combine','fixture/consumer',[done],ticks=100_000)
            inbox.combine_release[0,0] = consumer
        self.assertFalse(inbox.owners)
        self.assertFalse(inbox.row_ready)
        self.assertGreater(inbox.stats['early_batches'],0)

    def scheduler(self, capture=False, **options):
        h = json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text())
        h.update(cards=1, no_hbm=True, sram_first_ticks=0,
                 sram_Bps_per_core=CARD_SRAM_RATE//CORE_COUNT,
                 ssd_model=json.loads((ROOT/'configs/fixed_ep64/nohbm-ssd.json').read_text()))
        h.update(options)
        s = Scheduler(h, capture=capture, scheduling_policy='gap_backfill')
        s.context['iteration_id'] = 1
        resources(s)
        return s

    def test_kv_history_stripes_keep_logical_bank_ids_for_writes_and_reads(self):
        s = self.scheduler(True, nohbm_stripe_kv_history=True)
        storage = SramBacking(s)
        self.assertEqual(Counter(c//34 for c in storage.kv_banks), dict.fromkeys(range(4), 4))
        requests = [(lane, 36*(lane+1)) for lane in range(16)]
        written = storage.write(0, requests, [], 'kv.packed_append')
        storage.read(0, requests, [written], 'index.private_or_candidate_read')
        for name in ('kv.packed_append.sram_write', 'index.private_or_candidate_read.sram_read'):
            events = [e for e in s.events if e['op_name'] == name]
            expected = {f'Core {storage.kv_banks[lane]}': size for lane, size in requests}
            self.assertEqual({e['resource'].split('/')[-2]: e['bytes'] for e in events}, expected)
            if name.startswith('index.'):
                self.assertTrue(all(e['start_tick'] >= written.end for e in events))

    def test_136_ports_and_same_port_write_conflict(self):
        for capture in (False, True):
            with self.subTest(capture=capture):
                s = self.scheduler(capture)
                ready = Done(-1, 1017)
                size = 1 << 20
                expected = ticks(size, s.hw['sram_Bps_per_core'])
                reads = [s.memory(0, size, [ready], 'read', hbm=False, core=c)
                         for c in range(CORE_COUNT)]
                self.assertEqual({r.end for r in reads}, {ready.end + expected})
                same_core = s.event('write', 'System/Cards/Card 0/Die 0/Core 0/MEM', [ready],
                                    ticks=expected, nbytes=size)
                self.assertEqual(same_core.end, ready.end + 2*expected)
                self.assertEqual(s.stats['System/Cards/Card 0/Die 0/Core 0/SRAM']['bytes'], 2*size)
                self.assertNotIn('System/Cards/Card 0/Die 0/Core 0/MEM', s.stats)
                with self.assertRaises(ValueError):
                    s.memory(0, size, [ready], 'prohibited_hbm')

    def test_ssd_physical_bytes_h2d_and_sram_publish(self):
        s = self.scheduler(True)
        storage = SramBacking(s)
        core = AUX[0]
        # Two concurrent batches to one endpoint, each with two 4 KiB pages
        # and two 264 B rows of useful data. They share the one SSD and H2D.
        a = storage.host_read(0, [(core, 528)], 2, [], 'engram.lookup')
        b = storage.host_read(0, [(core, 528)], 2, [], 'engram.lookup')
        self.assertGreater(b.end, a.end)
        self.assertEqual(storage.stats['engram.lookup_page_bytes'], 4*4096)
        self.assertEqual(storage.stats['engram.lookup_h2d_bytes'], 1056)
        h2d = [x for x in s.events if x['op_name'] == 'engram.lookup.h2d_payload']
        self.assertTrue(all(x['end_tick']-x['start_tick'] == ticks(528, H2D) for x in h2d))
        self.assertLess(h2d[-1]['end_tick'], b.end)
        self.assertEqual([e['bytes'] for e in s.events if e['op_name']=='engram.lookup.arrive_sram'], [528,528])

    def test_engram_row_trace_coalesces_pages_and_charges_straddles(self):
        offsets = [0,264,PAGE-128]+[0]*(32*ENGRAM_ROWS_PER_QUERY-3)
        offsets += [PAGE-128]*ENGRAM_ROWS_PER_QUERY
        trace = dict(schema_version=1,kind='synthetic',provenance='Two request batches',
                     row_offsets_by_card=[offsets])
        self.assertEqual(engram_page_counts(trace,1,33),((2,2),))
        with self.assertRaisesRegex(ValueError,'all 2 cards'):
            engram_page_counts(trace,2,33)
        with self.assertRaisesRegex(ValueError,'24 lookup addresses'):
            engram_page_counts(trace,1,32)
        offsets[-1] = SSD_CAPACITY-128
        with self.assertRaisesRegex(ValueError,'per-card SSD range'):
            engram_page_counts(trace,1,33)

    def test_engram_hot_rows_use_real_sram_and_only_cold_rows_use_host(self):
        s = self.scheduler(True)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s = s
        w.h = s.hw
        w.ledger = defaultdict(lambda: dict(FLOPs=0,logical_bytes=0,calls=0))
        w.direct_hbm = SramBacking(s)
        w.engram_hot_waves = []
        # All eight consumers request one hit, plus one cross-page cold row.
        # The two hot values share a page with the cold row but do not use H2D.
        manifest = dict(schema_version=1,kind='synthetic',provenance='Fixture',row_offsets=[264,0])
        w.engram_hot_rows = engram_hot_rows(manifest)
        cold = PAGE-128
        addresses = [hot for lane in range(len(AUX)) for hot in (264*(lane%2),cold)]
        counts = [2]*len(AUX)
        first = w.load_engram_hot_wave(0,0,Done(-1,1000),addresses,counts)
        fully_hot = w.load_engram_hot_wave(0,32,first,[0]*len(addresses),counts)
        request, = w.direct_hbm.request_log
        self.assertEqual((request['pages'],request['payload_bytes']),(2,len(AUX)*264))
        self.assertLessEqual(request['sram_ready_tick'],first.end)
        self.assertEqual([(r['hot_rows'],r['cold_rows'],r['cold_pages']) for r in w.engram_hot_waves],
                         [(8,8,2),(16,0,0)])
        self.assertGreater(fully_hot.end,first.end)
        stats = w.direct_hbm.stats
        self.assertEqual(stats['engram_hot_data_read_bytes'],24*264)
        self.assertEqual(stats['engram_hot_data_destination_write_bytes'],24*264)
        self.assertEqual(w.ledger['engram.hot_directory']['logical_bytes'],32*2*8)
        manifest['row_offsets'].append(0)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            engram_hot_rows(manifest)

    def test_engram_projection_multicasts_one_widened_wave(self):
        s = self.scheduler(True)
        storage = SramBacking(s)
        storage.allocations['engram_staging'] = dict.fromkeys(AUX, 32*6144*2//len(AUX))
        size = 32*6144*2
        storage.read(0, [(c, size) for c in range(16)], [], 'engram.prefetch_wkv_input')
        self.assertEqual(storage.stats['engram_staging_read_bytes'], size)
        self.assertEqual(storage.stats['engram_staging_destination_write_bytes'], size*16)

    def test_engram_source_multicast_keeps_routes_bytes_and_destination_dependencies(self):
        outputs = []
        size = 32*6144*2
        for separate in (False,True):
            s = self.scheduler(True,nohbm_engram_source_multicast=separate)
            storage = SramBacking(s)
            writes = [(c,size) for c in MAIN]
            done = storage.read(0,writes,[], 'engram.prefetch_wkv_input')
            prefix = 'engram.prefetch_wkv_input.'
            hops = [e for e in s.events if e['op_name']==prefix+'noc']
            ready = max(e['end_tick'] for e in hops)
            destinations = [e for e in s.events if e['op_name']==prefix+'sram_write']
            self.assertEqual(len(destinations),len(MAIN))
            self.assertTrue(all(e['start_tick']>=ready and e['end_tick']<=done.end for e in destinations))
            self.assertEqual(len({e['transfer_id'] for e in hops}),len(AUX) if separate else 1)
            self.assertEqual(storage.stats['engram_staging_read_bytes'],size)
            self.assertEqual(storage.stats['engram_staging_destination_write_bytes'],size*len(MAIN))
            outputs.append({resource:stat['bytes'] for resource,stat in s.stats.items() if '/Link ' in resource})
        self.assertEqual(outputs[0],outputs[1])

    def test_engram_segmented_multicast_retains_four_segments_and_waits_for_tail(self):
        s = self.scheduler(True,nohbm_engram_segmented_multicast=True)
        storage = SramBacking(s)
        size = 32*6144*2
        prefix = 'engram.prefetch_wkv_input.'
        storage.read(0,[(c,size) for c in MAIN],[], 'engram.prefetch_wkv_input')
        hops = [e for e in s.events if e['op_name']==prefix+'noc']
        payload_by_segment = defaultdict(dict)
        for hop in hops:
            key = hop['source_router'],hop['segment']
            payload_by_segment[key][hop['transfer_id']] = hop['payload_bytes']
        self.assertEqual(len(payload_by_segment), len(AUX)*4)
        self.assertTrue(all(list(v.values())==[size//len(AUX)//4] for v in payload_by_segment.values()))
        tail = max(e['tail_arrival_tick'] for e in hops)
        writes = [e for e in s.events if e['op_name']==prefix+'sram_write']
        self.assertEqual(len(writes),len(MAIN))
        self.assertTrue(all(e['ready_tick']>=tail and e['bytes']==size for e in writes))
        self.assertEqual(storage.stats['engram_staging_read_bytes'],size)

    def test_engram_coalesced_input_waits_for_every_projection_group(self):
        s = self.scheduler(True)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s = s
        w.h = dict(nohbm_engram_coalesced_input=True,nohbm_engram_projection_sram=True)
        w.direct_hbm = SramBacking(s)
        s.direct_read = w.direct_hbm.read
        key = '1.engram'
        w.weights = {key:dict(shards=[dict(core=c,columns=[(i,1,1)]) for i,c in enumerate(MAIN)])}

        def consume(card, name, weight, rows, deps):
            core = w.weights[weight]['shards'][0]['core']
            return s.memory(card,64*1024,deps,name+'.consume',hbm=False,core=core)

        w.gemm = consume
        layout = dict(wave_layout=dict(projection_base=4096,projection_stride=4096),widened_offset=0)
        releases = [(Done(-1,group*1000),group) for group in range(8)]
        stored = (Done(-1,0),Done(-1,0))
        waves = w.project_engram_waves(0,64,key,stored,releases,layout)
        reads = [e for e in s.events if e['op_name']=='engram.prefetch_wkv_input.sram_read']
        self.assertEqual(len(reads),2*len(AUX))
        self.assertEqual({e['ready_tick'] for e in reads if e['engram_row_first']==0},{7000})
        self.assertEqual({e['ready_tick'] for e in reads if e['engram_row_first']==32},{waves[0].end})
        stats = w.direct_hbm.stats
        self.assertEqual(stats['engram_staging_read_bytes'],64*6144*2)
        self.assertEqual(stats['engram_staging_destination_write_bytes'],64*6144*2*len(MAIN))

    def test_engram_two_inputs_overlap_copy_but_release_after_previous_use(self):
        s = self.scheduler(True)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s = s
        w.h = dict(nohbm_engram_coalesced_input=True,nohbm_engram_projection_sram=True,nohbm_engram_input_slots=2)
        w.memory = dict(engram_projection_sram=dict(input_offsets=[0,2*1024**2]))
        w.direct_hbm = SramBacking(s)
        s.direct_read = w.direct_hbm.read
        key = '1.engram'
        w.weights = {key:dict(shards=[dict(core=c,columns=[(i,1,1)]) for i,c in enumerate(MAIN)])}

        def consume(card, name, weight, rows, deps):
            core = w.weights[weight]['shards'][0]['core']
            return s.event(name+'.fixture',f'Core {core}/Projection',deps,ticks=5_000_000)

        w.gemm = consume
        layout = dict(wave_layout=dict(projection_base=4096,projection_stride=4096),widened_offset=0)
        releases = [(Done(-1,group*1000),group) for group in range(8)]
        stored = (Done(-1,0),)*3
        waves = w.project_engram_waves(0,96,key,stored,releases,layout)
        reads = [e for e in s.events if e['op_name']=='engram.prefetch_wkv_input.sram_read']
        self.assertEqual(len(reads),3*len(AUX))
        self.assertEqual([reads[i*len(AUX)]['staging_offset_bytes'] for i in range(3)], [0,2*1024**2,0])
        self.assertLess(reads[len(AUX)]['start_tick'],waves[0].end)
        self.assertEqual(reads[2*len(AUX)]['ready_tick'],waves[0].end)
        compute = [e for e in s.events if e['op_name']=='engram.key_value.fixture']
        for i in range(8,24):
            self.assertGreaterEqual(compute[i]['ready_tick'],compute[i-8]['end_tick'])
        self.assertEqual(w.direct_hbm.stats['engram_staging_read_bytes'],96*6144*2)

    def test_routed_mxfp8_inbox_commits_and_multicasts_on_expert_die(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 2
        storage = SramBacking(s)
        slot = 3
        group = GROUPS[slot]
        root, offset = group[0], 4096
        row = MXFP8_HIDDEN_ROW
        storage.expert_inboxes[slot] = (root, offset, 64*row)
        first = storage.write(0, [(root, 8*row)], [Done(-1, 500)], 'moe.dispatch_spool_write',
                              physical_slot=slot, append_claim_id=1)
        done = storage.read(0, [(core, 4*row) for core in group], [first], 'expert.mxfp8_input_gather',
                            physical_slot=slot, source_row_offset=4)
        self.assertEqual(storage.expert_inbox_written[1, 2, 0, slot], 8*row)
        self.assertEqual(storage.stats['expert_inbox_read_bytes'], 4*row)
        copies = [e for e in s.events if e['op_name'] == 'expert.mxfp8_input_gather.sram_write']
        self.assertEqual({e['resource'].split('/')[-2] for e in copies}, {f'Core {core}' for core in group})
        self.assertTrue(all(e['bytes'] == 4*row and first.end < e['start_tick'] < done.end
                            and e['inbox_offset_bytes'] == offset+4*row for e in copies))
        links = [e for e in s.events if e['op_name'] == 'expert.mxfp8_input_gather.noc']
        self.assertTrue(links and all('/Die 1/NoC/' in e['resource'] for e in links))
        with self.assertRaises(AssertionError):
            storage.read(0, [(core, 4*row) for core in group], [first], 'expert.mxfp8_input_gather',
                         physical_slot=slot, source_row_offset=62)

    def test_draft_bf16_expert_inbox_uses_the_same_row_addresses_for_write_and_read(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 40
        backing = SramBacking(s)
        slot = 0
        root = GROUPS[slot][0]
        base = 4096
        row_bytes = BF16_HIDDEN_ROW
        backing.expert_inboxes[slot] = (root, base, 8*row_bytes)
        visible = backing.write(0, [(root, 2*row_bytes)], [], 'moe.dispatch_spool_write',
                                physical_slot=slot, input_row_offset=6, input_rows=2)
        backing.read(0, [(core, 2*row_bytes) for core in GROUPS[slot]], [visible],
                     'expert.input', physical_slot=slot, input_row_offset=6)
        events = [e for e in s.events if 'inbox_offset_bytes' in e]
        self.assertTrue(events)
        self.assertEqual({e['inbox_offset_bytes'] for e in events}, {base+6*row_bytes})
        with self.assertRaises(AssertionError):
            backing.write(0, [(root, 2*row_bytes)], [], 'moe.dispatch_spool_write',
                          physical_slot=slot, input_row_offset=7, input_rows=2)

    def test_native_mxfp8_input_uses_disjoint_banks_and_pads_only_the_tail(self):
        s = self.scheduler(True)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s, w.h = s, s.hw
        w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
        w.h['expert_mx_ops'] = 'gate-up'
        w.pipeline_layout = bank_layout(8_000_000)
        w.fp8_spools = {}
        storage = SramBacking(s)
        s.direct_read = storage.read
        group = GROUPS[0]
        row = MXFP8_HIDDEN_ROW
        storage.expert_inboxes[0] = (group[0], 4096, 64*row)
        regions,stride = compact_panel_fields(w.pipeline_layout,packed_rhs=True)
        base = regions['down_accumulator_fp32']['offset']
        for bank in (0,1):
            w.expert_input(0,0,19,[Done(-1,1000)],False,retain_mxfp8=True,
                           expert_buffer_bank=bank,input_ranges=((0,7),(24,12)))
        copied = [e for e in s.events if e['op_name']=='expert.mxfp8_input_gather.sram_write']
        pad = [e for e in s.events if e['op_name']=='expert.mxfp8_zero_pad']
        self.assertEqual({e['destination_offset_bytes'] for e in copied},
                         {base+i*stride+j*row for i in (0,1) for j in (0,7)})
        self.assertEqual(sum(e['bytes'] for e in copied),2*len(group)*19*row)
        self.assertEqual(len(pad),2*len(group))
        self.assertTrue(all(e['bytes']==13*row for e in pad))
        self.assertEqual({e['staging_offset_bytes'] for e in pad},
                         {base+i*stride+19*row for i in (0,1)})
        self.assertNotIn('expert.mxfp8_unpack',w.ledger)

    def test_shared_collects_column_shards_once_and_multicasts_explicit_wave(self):
        s = self.scheduler(True)
        storage = SramBacking(s)
        wave = 32 * BF16_HIDDEN_ROW
        storage.shared_inputs = {core: (4096, wave*2//4) for core in SHARED_INPUT_BANKS}
        stored = storage.write(0, [(core, wave//len(MAIN)) for core in MAIN], [],
                               'shared.input_spool_write', tensor_offset_bytes=wave)
        storage.read(0, [(core, wave) for core in GROUPS[7]], [stored],
                     'shared.input', physical_slot=7, input_row_offset=32)
        writes = [e for e in s.events if e['op_name'] == 'shared.input_spool_write.sram_write']
        sources = [e for e in s.events if e['op_name'] == 'shared.input.sram_read']
        destinations = [e for e in s.events if e['op_name'] == 'shared.input.sram_write']
        self.assertEqual([e['bytes'] for e in writes], [wave//4]*4)
        self.assertEqual([e['bytes'] for e in sources], [wave//4]*4)
        self.assertEqual([e['bytes'] for e in destinations], [wave]*16)
        self.assertTrue(all(min(e['shared_bank_offsets'].values()) == 4096+wave//4
                            and e['start_tick'] >= stored.end for e in sources))
        self.assertFalse(any('/Interdie/' in e['resource'] for e in s.events
                             if e['op_name'] == 'shared.input.noc'))

    def test_equal_time_server_port_choices_spread_wire_bytes(self):
        finishes = []
        for balance in (False, True):
            s = self.scheduler(True)
            s.hw.update(moe_adaptive_dispatch_path=True, moe_independent_server_ports=True,
                        moe_balance_server_ports=balance)
            ends = []
            # Same rank pair, eight separated 1 MB payloads. All eight
            # ports can start immediately on every message.
            for i in range(8):
                ready = i * 10_000_000
                done = s.transfer(39, 8*160+39, 1_000_000, [Done(-1, ready)], 'moe.dispatch')
                ends.append(done.end - ready)
            used_tx = {key for key, row in s.stats.items()
                       if 'Shared Port' in key and key.endswith(' TX') and row['bytes']}
            self.assertEqual(len(used_tx), 8 if balance else 1)
            if balance:
                self.assertEqual(len({s.stats[key]['bytes'] for key in used_tx}), 1)
            finishes.append(ends)
        self.assertEqual(*finishes)

    def test_packed_kv_selection_is_filled_once_and_reused_within_each_die(self):
        for fanout in (False, True):
            with self.subTest(fanout=fanout):
                s = self.scheduler(True)
                workload = NoHBMWorkload.__new__(NoHBMWorkload)
                workload.m = MODEL
                workload.h = dict(nohbm_die_selected_kv=True, nohbm_kv_fill_fanout=fanout)
                workload.direct_hbm = SramBacking(s)
                workload.iteration = 0
                workload.kv_stats = Counter()
                workload.selected_kv_waves = {}
                workload.selected_kv_banks = tuple(GROUPS[2*die+1] for die in range(4))
                workload.selected_kv_offsets = {core: 4096 for group in workload.selected_kv_banks for core in group}
                per_query = 512*288
                workload.memory = {'die_selected_kv': {'waves': 8, 'bytes_per_wave_per_core': 2*per_query}}
                workload.packed_selection_slots = dict(enumerate(range(8)))
                parts = [{'lane': 0, 'rows': 2}, {'lane': 1, 'rows': 1}]
                waits = [Done(-1, 1000)]
                for layer in (2, 3, 4):
                    s.context['layer_id'] = layer
                    waits = workload.selected_delivery(0, parts, 32, layer, waits, staging_offset_bytes=8192)
                    self.assertEqual(len(waits), 8)
                self.assertEqual(workload.kv_stats['history_sram_selected_rows'], 3*512)
                self.assertEqual(workload.kv_stats['die_cached_selected_rows'], 6*512)
                stats = workload.direct_hbm.stats
                self.assertEqual(stats['kv_history_read_bytes'], 3*per_query)
                self.assertTrue(any('/Interdie/' in e['resource'] for e in s.events
                                    if e['op_name'] == 'attention.packed_kv_fill_die.noc'))
                self.assertFalse(any('/Interdie/' in e['resource'] for e in s.events
                                     if e['op_name'] == 'attention.packed_kv_read_die.noc'))
                self.assertEqual(stats['kv_history_destination_write_bytes'], (4 + 8*fanout)*3*per_query)
                self.assertEqual(stats['die_selected_kv_destination_write_bytes'], (3-fanout)*3*8*per_query)

    def test_balanced_kv_history_preserves_stripes_and_moves_private_keys(self):
        s = self.scheduler(True,nohbm_stripe_kv_history=True,nohbm_balance_kv_history_banks=True)
        storage = SramBacking(s)
        banks = {c for group in GROUPS[::2] for c in group[1::4]}
        self.assertEqual(set(storage.kv_banks),banks)
        self.assertEqual(len(storage.kv_banks),16)
        core = MAIN[0]
        home = storage.kv_banks[0]
        stored = storage.write(0,[(core,68)],[],'kv.packed_append')
        storage.read(0,[(core,68)],[stored],'index.private_or_candidate_read')
        writes = [e for e in s.events if e['op_name']=='kv.packed_append.sram_write']
        reads = [e for e in s.events if e['op_name']=='index.private_or_candidate_read.sram_read']
        self.assertEqual(len(writes),1)
        self.assertEqual(len(reads),1)
        self.assertNotEqual(home,core)
        self.assertTrue(writes[0]['resource'].endswith(f'/Core {home}/SRAM'))
        self.assertEqual(reads[0]['resource'],writes[0]['resource'])
        self.assertEqual(reads[0]['ready_tick'],stored.end)

    def test_l2_body_replicas_gather_all_shards_and_preserve_the_packed_selection(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 2
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.m = MODEL
        w.s = s
        w.h = dict(nohbm_die_selected_kv=True,nohbm_replicate_l2_kv=True)
        w.direct_hbm = SramBacking(s)
        w.iteration = 0
        w.kv_stats = Counter()
        w.l2_replica_visible = {}
        w.selected_kv_waves = {}
        w.selected_kv_banks = GROUPS[1::2]
        w.selected_kv_offsets = {c:8192 for g in w.selected_kv_banks for c in g}
        bases = {c:4096 for g in GROUPS[::2] for c in g}
        w.memory = dict(l2_kv_history_replica=dict(rows_per_die=194816,bases=bases),
                        die_selected_kv=dict(waves=8,bytes_per_wave_per_core=2*512*288))
        w.packed_selection_slots = dict(enumerate(range(8)))
        w.append_l2_replicas(0,16,[Done(-1,1000)],0)
        previous = w.l2_replica_visible[0]
        parts = [dict(lane=0,rows=2),dict(lane=1,rows=1)]
        l2 = w.selected_delivery(0,parts,0,2,[Done(-1,1000)],staging_offset_bytes=8192)
        self.assertEqual(len(l2),8)
        def operations(suffix):
            return [e for e in s.events if e['op_name']==suffix]
        append = operations('kv.append_l2_replica.sram_write')
        self.assertEqual(sum(e['bytes'] for e in append),4*16*288)
        self.assertEqual({offset for e in append for offsets in e['replica_row_addresses'].values()
                          for offset in offsets},
                         {4096+((63488+2048+r*2052+i)//16)*288 for r in range(8) for i in range(2)})
        reads = operations('attention.packed_kv_replica_gather.sram_read')
        self.assertEqual(len(reads),64)
        self.assertEqual({e['ready_tick'] for e in reads},{previous.end})
        self.assertEqual(sum(e['bytes'] for e in reads),4*3*512*288)
        self.assertEqual(sum(e['bytes'] for e in operations('attention.packed_kv_replica_fanout.sram_write')),
                         8*3*512*288)
        self.assertFalse(any('/Interdie/' in e['resource'] for e in
                            operations('attention.packed_kv_replica_gather.noc')))
        s.context['layer_id'] = 3
        l3 = w.selected_delivery(0,parts,0,3,l2,staging_offset_bytes=8192)
        self.assertEqual(len(l3),8)
        self.assertEqual(w.kv_stats['die_cached_selected_rows'],3*512)
        self.assertEqual(len(operations('attention.packed_kv_replica_gather.sram_read')),64)
        s.context['layer_id'] = 2
        w.packed_selection_slots = {wave:wave-2 for wave in range(2,8)}
        before = w.direct_hbm.stats['l2_replica_fanout_destination_write_bytes']
        compact = w.selected_delivery(0,parts,32,2,l3,staging_offset_bytes=16384)
        self.assertNotIn((0,0,32),w.selected_kv_waves)
        self.assertTrue(all(compact[g].end>compact[g+1].end for g in range(0,8,2)))
        self.assertEqual(w.direct_hbm.stats['l2_replica_fanout_destination_write_bytes']-before,4*3*512*288)
        live = [e for e in operations('attention.packed_kv_replica_gather.sram_write')
                if e['query_first']==32]
        self.assertEqual({off for e in live for off in e['selected_offsets'].values()},{16384})

    def test_l2_query_pipeline_publishes_each_half_at_its_own_address(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 2
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.m = MODEL
        w.h = dict(nohbm_l2_query_pipeline=True,nohbm_die_selected_kv=True,nohbm_replicate_l2_kv=True)
        w.s = s
        w.direct_hbm = SramBacking(s)
        w.iteration = 0
        w.kv_stats = Counter()
        w.l2_replica_visible = {0:Done(-1,2000)}
        w.selected_kv_waves = {}
        w.selected_kv_banks = GROUPS[1::2]
        w.selected_kv_offsets = {core:1_048_576 for group in w.selected_kv_banks for core in group}
        packed_rows = 512*288
        w.memory = dict(die_selected_kv=dict(waves=8,bytes_per_wave_per_core=2*packed_rows))
        w.packed_selection_slots = {0:0,3:1}
        parts = [dict(lane=0,rows=2),dict(lane=1,rows=1)]
        for first, retain, direct, in_place in (
                (0,True,False,False),(32,False,False,True),
                (64,False,True,False),(96,True,False,True)):
            w.h['nohbm_l2_direct_owner_gather'] = direct
            w.h['nohbm_l2_retained_in_place'] = in_place
            delivered = w.selected_delivery(0,parts,first,2,[Done(-1,1000)],staging_offset_bytes=8192)
            self.assertEqual(len(delivered),8)
            self.assertTrue(all(len(group)==2 and group[0].end<group[1].end for group in delivered))
            if not retain or in_place:
                owner = 0 if direct else 1
                self.assertTrue(all(delivered[g+owner][0].end<delivered[g+1-owner][0].end
                                    for g in range(0,8,2)))
            copy = [e for e in s.events if e['op_name']=='attention.packed_kv_replica_fanout.sram_write'
                    and e['query_first']==first]
            for query in (0,1):
                subset = [e for e in copy if e['attention_local_query']==query]
                self.assertEqual(sum(e['bytes'] for e in subset),(2-query)*packed_rows*(8 if retain and not in_place else 4))
                self.assertEqual({e['staging_offset_bytes'] for e in subset},{8192+query*packed_rows})
                source = 1_048_576+2*packed_rows*w.packed_selection_slots[first//32] if retain else 8192
                self.assertEqual({offset for e in subset for offset in e['source_offsets'].values()},
                                 {source+query*packed_rows})
            if direct:
                gather = [e for e in s.events if e['op_name']=='attention.packed_kv_replica_gather.sram_write'
                          and e['query_first']==first]
                self.assertEqual(sum(e['bytes'] for e in gather),4*3*packed_rows)
                self.assertTrue(all(int(e['resource'].split('/')[-2].split()[-1]) in GROUPS[::2][e['die']]
                                    for e in gather))
            if retain:
                sizes,ready = w.selected_kv_waves[0,0,first]
                self.assertEqual(sizes,{0:2*packed_rows,1:packed_rows})
                writes = [e for e in s.events if e['op_name']=='attention.packed_kv_replica_gather.sram_write'
                          and e['query_first']==first]
                self.assertEqual(ready.end,max(e['end_tick'] for e in writes))
                if in_place:
                    for die in range(4):
                        for query in (0,1):
                            gathered = [e for e in writes if e['die']==die and e['attention_local_query']==query]
                            self.assertEqual(delivered[die*2+1][query].end,
                                             max(e['end_tick'] for e in gathered))
                            self.assertEqual({offset for e in gathered for offset in e['selected_offsets'].values()},
                                             {source+query*packed_rows})
                next_layer = w.selected_delivery(0,parts,first,3,[Done(-1,1000)],staging_offset_bytes=8192)
                self.assertTrue(all(done.end>ready.end for done in next_layer))
            else:
                self.assertNotIn((0,0,first),w.selected_kv_waves)

    def test_l2_shared_expansion_respects_both_cache_slot_readers(self):
        for chunk_rows in (512,128,32):
            with self.subTest(chunk_rows=chunk_rows):
                self.check_l2_shared_expansion(chunk_rows)

    def test_l2_segmented_gather_allows_first_unpack_before_final_gather(self):
        self.check_l2_shared_expansion(32,gather_rows=128)

    def test_engram_alias_bounds_and_last_consumer_fence(self):
        w = SimpleNamespace(
            b=64,h={'nohbm_kv_reuse_engram_sram':True,'sram_bytes_per_core':20_000_000,
                    'hbm_Bps_per_card':1},m={'index_source_layers':[2],'kv_source_layers':[2]},
            attention_layout={'max_queries_per_lane':2},allocations=[],
            memory={'per_core':[{'total':4_000_000} for _ in range(136)],'per_card_sram_bytes':0,
                    'engram_projection_sram':{'offsets':dict.fromkeys(MAIN,4096),
                                               'bytes_per_core':2*QUERY_STRIDE}})
        cache = SelectedKVCache(w,groups=tuple(range(8)),max_waves=8,wave_ids=range(8))
        self.assertEqual(cache.offsets((0,),0,1)[0],4096+QUERY_STRIDE+PREFIX_BYTES)
        self.assertEqual(cache.offsets((0,),32,0)[0],cache.bases[0]+PREFIX_BYTES)
        self.assertEqual({a['valid_bytes'] for a in w.allocations},{7*2*QUERY_STRIDE})
        with self.assertRaises(KeyError):
            cache.wait_for_engram(0,2,0)
        fence = Done(-1,900_000)
        cache.engram_release[0] = fence
        self.assertEqual(cache.wait_for_engram(0,2,0),[fence])
        self.assertEqual(cache.wait_for_engram(0,2,32),[])
        self.check_l2_shared_expansion(32,engram=True)

    def check_l2_shared_expansion(self, chunk_rows, *, engram=False, gather_rows=512):
        s = self.scheduler(True)
        s.context['layer_id'] = 2
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s,w.h = s,s.hw
        w.h.update(nohbm_l2_share_expansion=True,nohbm_l2_share_expansion_rows=chunk_rows,
                   nohbm_l2_query_pipeline=True,nohbm_l2_gather_rows=gather_rows)
        w.direct_hbm = SramBacking(s)
        w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
        w.selected_kv_banks = GROUPS[1::2]
        packed = 8192
        query_bytes = 512*288
        parts = [dict(lane=0,rows=2),dict(lane=1,rows=1)]
        history = dict(kv_source_layer=2,index_source_layer=2,query_first=0)
        gather_ready = 1_000_000 if gather_rows!=512 else 1000
        delivery = w.gather_l2_replicas(0,{0:2*query_bytes,1:query_bytes},dict.fromkeys(MAIN,packed),
                                         [Done(-1,gather_ready)],history,dict(staging_offset_bytes=packed),retain=False)
        self.assertEqual([tuple(val is not None for val in pair) for pair in delivery],
                         [(True,False),(False,True)]*4)
        cache = SelectedKVCache.__new__(SelectedKVCache)
        cache.wave_slots = {0:None if engram else 0}
        cache.bytes_per_wave = 2*QUERY_STRIDE
        cache.bases = {core:2_000_000+core*4096 for core in MAIN}
        cache.engram_wave = 0 if engram else None
        cache.engram_bases = {core:12_000_000+core*4096 for core in MAIN}
        cache.engram_release = {0:Done(-1,900_000)}
        cache.entries = {}
        cache.stats = Counter()
        version = (0,2,2)
        prior = [Done(-1,300_000),Done(-1,600_000)]
        slots = {g:((0,0,g),CachedSelection((-1,2,2),(),prior[g]),False) for g in range(2)}
        visible = cache.expand_l2_die_pair(w,0,0,0,parts,version,slots,delivery,packed)
        converts = [e for e in s.events if e['op_name']=='attention.kv_unpack_scale.read']
        copies = [e for e in s.events if e['op_name']=='attention.l2_shared_expansion.sram_write']
        chunks = 512//chunk_rows
        self.assertEqual((len(converts),len(copies)),(3*chunks,3*chunks))
        if engram:
            self.assertTrue(all(e['ready_tick']>=cache.engram_release[0].end for e in converts+copies))
        for query in (0,1):
            conv = [e for e in converts if e['attention_local_query']==query]
            peer = [e for e in copies if e['attention_local_query']==query]
            self.assertEqual(sum(e['bytes'] for e in conv),(2-query)*query_bytes)
            self.assertEqual(sum(e['bytes'] for e in peer),(2-query)*QUERY_BYTES)
            self.assertTrue(all(e['ready_tick']>=prior[query].end for e in conv))
            self.assertTrue(all(e['ready_tick']>=prior[1-query].end for e in peer))
            self.assertEqual(visible[1-query].visible[query].end,max(e['end_tick'] for e in peer))
            if gather_rows!=512:
                arrivals = delivery[query][query]
                writes = [e for e in s.events if e['op_name']=='attention.packed_kv_replica_gather.sram_write'
                          and e['die']==0 and e['attention_local_query']==query]
                self.assertEqual(sum(e['bytes'] for e in writes),(2-query)*query_bytes)
                self.assertLess(min(e['ready_tick'] for e in conv),arrivals[-1].end)
                for segment,arrival in enumerate(arrivals):
                    start = packed+query*query_bytes+segment*gather_rows*288
                    segment_writes = [e for e in writes if e['selected_row_first']==segment*gather_rows]
                    self.assertEqual({a for e in segment_writes for a in e['selected_offsets'].values()},{start})
                    self.assertEqual(max(e['end_tick'] for e in segment_writes),arrival.end)
                    self.assertTrue(all(e['ready_tick']>=arrival.end for e in conv
                                        if start<=e['staging_selected_offset_bytes']<start+gather_rows*288))
            for index in range(chunks):
                packed_offset = packed+(query*512+index*chunk_rows)*288
                unpacked = [e for e in s.events if e['op_name']=='attention.kv_unpack_scale.writeback'
                            and e['staging_selected_offset_bytes']==packed_offset]
                shift = index*chunk_rows*1024
                targets = cache.offsets(GROUPS[1-query],0,query)
                copied = []
                for event in peer:
                    core = int(event['resource'].split('/Core ')[1].split('/')[0])
                    if event['destination_offsets'][core] == targets[core]+shift:
                        copied.append(event)
                self.assertEqual((len(unpacked),len(copied)),(2-query,2-query))
                self.assertLessEqual(max(e['end_tick'] for e in unpacked),
                                     min(e['start_tick'] for e in copied))
        self.assertEqual(cache.stats['fill_kv_rows'],6*512)
        self.assertEqual(cache.entries[0,0,0].version,version)

    def test_replica_only_append_stores_keys_in_striped_history_and_body_on_each_die(self):
        s = self.scheduler(True,nohbm_stripe_kv_history=True,nohbm_l2_body_replicas_only=True)
        s.context['layer_id'] = 2
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s = s
        w.h = dict(nohbm_l2_body_replicas_only=True,nohbm_replicate_l2_kv=True)
        w.direct_hbm = SramBacking(s)
        s.direct_write = w.direct_hbm.write
        w.l2_replica_visible = {}
        bases = {c:4096 for g in GROUPS[::2] for c in g}
        w.memory = dict(l2_kv_history_replica=dict(rows_per_die=194816,bases=bases))
        rows = 16
        ready = w.hbm_store(0,rows*356,[Done(-1,1000)],'kv.packed_append',
                            w.packed_kv_sources(rows),source_layer=2,query_tile=0,version=1)
        keys = [e for e in s.events if e['op_name']=='kv.packed_append.sram_write']
        bodies = [e for e in s.events if e['op_name']=='kv.append_l2_replica.sram_write']
        self.assertEqual(sum(e['bytes'] for e in keys),rows*68)
        self.assertEqual({int(e['resource'].split('/Core ')[1].split('/')[0]) for e in keys},
                         set(w.direct_hbm.kv_banks[:2]))
        self.assertEqual(ready.end,max(e['end_tick'] for e in keys))
        self.assertEqual(sum(e['bytes'] for e in bodies),4*rows*288)
        self.assertEqual(w.l2_replica_visible[0].end,max(e['end_tick'] for e in bodies))
        self.assertEqual(w.direct_hbm.stats['kv_history_destination_write_bytes'],rows*68)
        self.assertEqual(w.direct_hbm.stats['l2_master_index_append_bytes'],rows*68)

    def test_compact_selected_kv_uses_live_inputs_and_packs_the_remaining_waves(self):
        s = self.scheduler(True)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.m = MODEL
        w.h = dict(nohbm_die_selected_kv=True)
        w.direct_hbm = SramBacking(s)
        w.iteration = 0
        w.kv_stats = Counter()
        w.selected_kv_waves = {}
        w.selected_kv_banks = tuple(GROUPS[2*die+1] for die in range(4))
        w.selected_kv_offsets = {c: 4096 for group in w.selected_kv_banks for c in group}
        stride = 2*512*288
        w.packed_selection_slots = {3:0,6:1}
        w.memory = {'die_selected_kv': dict(waves=8,packed_wave_slots=w.packed_selection_slots,
                                            bytes_per_wave_per_core=stride)}
        parts = [dict(lane=0, rows=2)]
        dep = [Done(-1, 1000)]
        for wave in (7,3,6,0):
            w.selected_delivery(0, parts, wave*32, 2, dep, staging_offset_bytes=8192)
        self.assertEqual(set(w.selected_kv_waves), {(0, 0, 96), (0, 0, 192)})
        events = s.events
        direct = [e for e in events if e['op_name'] == 'attention.packed_kv_fill_expanded.sram_write']
        self.assertEqual(sum(e['bytes'] for e in direct), 2*8*stride)
        self.assertTrue(all(e['staging_offset_bytes'] == 8192 for e in direct))
        for wave,slot in w.packed_selection_slots.items():
            retained = [e for e in events if e['op_name'] == 'attention.packed_kv_fill_die.sram_write'
                        and e['query_first'] == wave*32]
            self.assertEqual(sum(e['bytes'] for e in retained), 4*stride)
            self.assertTrue(all(set(e['selected_offsets'].values()) == {4096+slot*stride}
                                for e in retained))

    def test_retained_selection_fanout_skips_the_core_which_already_owns_the_rows(self):
        s = self.scheduler(True)
        s.context['layer_id'] = 3
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.m = MODEL
        w.s = s
        w.h = dict(nohbm_die_selected_kv=True,nohbm_read_retained_kv_in_place=True)
        w.direct_hbm = SramBacking(s)
        w.iteration = 1
        w.kv_stats = Counter()
        w.selected_kv_banks = GROUPS[1::2]
        w.selected_kv_offsets = {c:4096 for group in w.selected_kv_banks for c in group}
        stride = 2*512*288
        w.memory = {'die_selected_kv': dict(waves=8,first_packed_wave=2,bytes_per_wave_per_core=stride)}
        w.packed_selection_slots = {wave:wave-2 for wave in range(2,8)}
        size = 2*512*288
        established = Done(-1,1000)
        acquire = Done(-1,2000)
        w.selected_kv_waves = {(1,0,96):({0:size},established)}
        gates = w.selected_delivery(0,[dict(lane=0,rows=2)],96,3,[acquire],staging_offset_bytes=8192)
        self.assertEqual(len(gates),8)
        self.assertEqual({gate.end for gate in gates[1::2]},{acquire.end})
        self.assertTrue(all(gate.end>acquire.end for gate in gates[::2]))
        self.assertEqual(set(w.packed_selection_offsets(96).values()),{4096+stride})
        reads = [e for e in s.events if e['op_name']=='attention.packed_kv_read_die.sram_read']
        writes = [e for e in s.events if e['op_name']=='attention.packed_kv_read_die.sram_write']
        for events,groups in ((reads,GROUPS[1::2]),(writes,GROUPS[::2])):
            self.assertEqual(len(events),4)
            self.assertEqual({int(e['resource'].split('/Core ')[1].split('/')[0]) for e in events},
                             {group[0] for group in groups})
            self.assertEqual(sum(e['bytes'] for e in events),4*size)
            self.assertGreaterEqual(min(e['ready_tick'] for e in events),acquire.end)
        self.assertTrue(all(e['staging_offset_bytes']==8192 for e in writes))

    def test_retained_queries_publish_independently_and_use_disjoint_ranges(self):
        for in_place in (False,True):
            with self.subTest(in_place=in_place):
                s = self.scheduler(True)
                s.context['layer_id'] = 3
                w = NoHBMWorkload.__new__(NoHBMWorkload)
                w.m = MODEL
                w.s = s
                w.h = dict(nohbm_die_selected_kv=True,nohbm_reused_kv_query_pipeline=True,
                           nohbm_read_retained_kv_in_place=in_place)
                w.direct_hbm = SramBacking(s)
                w.iteration = 1
                w.kv_stats = Counter()
                w.selected_kv_banks = GROUPS[1::2]
                w.selected_kv_offsets = {core:4096 for group in w.selected_kv_banks for core in group}
                query_bytes = 512*288
                w.memory = {'die_selected_kv':dict(waves=8,bytes_per_wave_per_core=2*query_bytes)}
                w.packed_selection_slots = {3:1}
                sizes = {0:2*query_bytes,1:query_bytes}
                w.selected_kv_waves = {(1,0,96):(sizes,Done(-1,3000))}
                ready = w.selected_delivery(0,[dict(lane=0,rows=2),dict(lane=1,rows=1)],
                                             96,3,[Done(-1,2000)],staging_offset_bytes=8192)
                self.assertEqual(len(ready),8)
                for g, (first,second) in enumerate(ready):
                    if g%2 and in_place:
                        self.assertEqual((first.end,second.end),(3000,3000))
                    else:
                        self.assertLess(first.end,second.end)
                for query in (0,1):
                    writes = [e for e in s.events if e['op_name']=='attention.packed_kv_read_die.sram_write'
                              and e['attention_local_query']==query]
                    self.assertEqual(len(writes),(2-query)*(4 if in_place else 8))
                    self.assertEqual({e['bytes'] for e in writes},{query_bytes})
                    self.assertEqual({e['staging_offset_bytes'] for e in writes},{8192+query*query_bytes})
                    expected = 4096+2*query_bytes+query*query_bytes
                    self.assertEqual({value for e in writes for value in e['selected_offsets'].values()},{expected})
                    self.assertTrue(all(e['ready_tick']>=3000 for e in writes))
                self.assertEqual(w.kv_stats['die_cached_selected_rows'],3*512)

    def test_projection_tiles_cover_every_residual_owner_without_padding(self):
        rows, owner_width = 32, 40
        for group in GROUPS:
            shards = tuple((core, tuple(spans)) for core, spans in zip(group, columns(5120), strict=True))
            sent, received = Counter(), Counter()
            for source, destination, size in output_partial_routes(shards, rows, owner_width):
                sent[source] += size
                received[destination] += size
            self.assertEqual(received, dict.fromkeys(MAIN, rows*owner_width*4))
            self.assertEqual(sent, {core: rows*sum(valid for _, valid, _ in spans)*4 for core, spans in shards})

    def test_l2_die_k_waits_for_two_local_inputs_and_reduces_four_partials(self):
        s = self.scheduler(True,nohbm_wo_b_l2_die_k=True,
                           attention_owner_projection=True,nohbm_coalesced_output=True)
        s.context.update(layer_id=2,attention_buffer_bank=1)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s,w.h = s,s.hw
        w.direct_hbm = SramBacking(s)
        w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
        w.attention_layout = attention_bank_layout()
        w.wo_b_layout = wo_b_spool_layout()
        w.weights = {f'2.wo_a.{g}':dict(shards=[dict(core=core,columns=spans)
                     for core,spans in zip(group,columns(1024),strict=True)]) for g,group in enumerate(GROUPS)}
        for die,cores in enumerate(die_projection_groups()):
            w.weights[f'2.wo_b.{die}'] = dict(shards=[dict(core=core,columns=spans)
                for core,spans in zip(cores,columns(5120,len(cores)),strict=True)])
        calls = []
        def gemm(card,name,key,rows,deps,*,result_bytes):
            calls.append((key,deps[0].end,result_bytes))
            return s.event(name,f'fixture/{key}',deps,ticks=100)
        w.gemm = gemm
        deps = [Done(-1,i*10_000_000) for i in range(8)]
        rows = 32
        done = sharded_output_projection(w,0,2,rows,deps)
        self.assertEqual([key for key,_,_ in calls],[f'2.wo_b.{die}' for die in range(4)])
        writes = [e for e in s.events if e['op_name']=='attention.wo_b_die_k_input.sram_write']
        reads = [e for e in s.events if e['op_name']=='attention.wo_b_die_k_input.sram_read']
        self.assertEqual(sum(e['bytes'] for e in reads),rows*8192*2)
        self.assertEqual(sum(e['bytes'] for e in writes),rows*8192*2*32)
        for die, (_,gate,dtype) in enumerate(calls):
            self.assertEqual(dtype,4)
            self.assertEqual(gate,max(e['end_tick'] for e in writes if e['die']==die))
            self.assertTrue(all(e['ready_tick']==deps[2*die+1].end for e in reads if e['die']==die))
        self.assertTrue(all('/Interdie/' not in e['resource'] for e in s.events
                            if e['op_name']=='attention.wo_b_die_k_input.noc'))
        exchange = [e for e in s.events if e['op_name']=='attention.wo_b_partial_exchange.sram_write']
        self.assertEqual(sum(e['bytes'] for e in exchange),rows*5120*4*4)
        self.assertEqual(w.ledger['attention.wo_b_partial_reduce']['FLOPs'],rows*5120*3)
        self.assertGreater(done.end,max(e['end_tick'] for e in exchange))

    def test_die_output_reduction_accounts_for_both_exchanges_and_bank_addresses(self):
        s = self.scheduler(True)
        s.context.update(layer_id=0,attention_buffer_bank=1)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s, w.h = s, s.hw
        w.direct_hbm = SramBacking(s)
        w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
        w.weights = {f'0.wo_b.{g}':dict(shards=[dict(core=c,columns=spans)
                    for c,spans in zip(group,columns(5120),strict=True)]) for g,group in enumerate(GROUPS)}
        layout = die_output_reduce_layout()
        bases = dict.fromkeys(MAIN,4096)
        w.memory = {'die_output_reduce':dict(layout,base_by_core=bases)}
        rows, width = 32, 40
        owners = [(c,width) for c in MAIN]
        payload = rows*5120*4*4
        deps = [Done(-1,1000*(g+1)) for g in range(8)]
        done = die_output_reduction(w,0,0,rows,deps,owners,dict(owner_column_count=width))
        stats = w.direct_hbm.stats
        self.assertEqual(stats['output_die_partner_read_bytes'],payload)
        self.assertEqual(stats['output_die_exchange_read_bytes'],payload)
        self.assertEqual(stats['output_die_exchange_destination_write_bytes'],payload)
        self.assertEqual(stats['output_die_exchange_cross_die_payload_bytes'],payload*3//4)
        partner = [e for e in s.events if e['op_name']=='attention.wo_b_die_partner.noc']
        self.assertTrue(partner)
        self.assertFalse(any('/Interdie/' in e['resource'] for e in partner))
        self.assertLessEqual(max(e['end_tick'] for e in s.events),done.end)
        self.assertEqual(w.ledger['attention.wo_b_die_sum']['FLOPs'],4*rows*5120)
        self.assertEqual(w.ledger['attention.wo_b_partial_reduce']['FLOPs'],3*rows*5120)
        writes = [e for e in s.events if e['op_name']=='attention.wo_b_die_sum.writeback']
        self.assertEqual(len(writes),64)
        self.assertTrue(all(e['staging_output_offset_bytes']==4096+2*layout['partner_bytes']
                            +layout['exchange_bytes']+layout['partner_bytes'] for e in writes))

    def test_die_swa_reads_the_shared_and_leading_rows_once(self):
        s = self.scheduler(True)
        workload = NoHBMWorkload.__new__(NoHBMWorkload)
        workload.s = s
        workload.b = 64
        workload.direct_hbm = SramBacking(s)
        workload.swa_banks = tuple(GROUPS[2*die+1][::2] for die in range(4))
        layout = {core: 4096 for banks in workload.swa_banks for core in banks}
        workload.memory = {'die_swa': {'offsets': layout, 'bytes_per_ring': 136*528}}
        first, layer = 64, 2
        lanes = {p['lane']: swa_verification_layout(p, first) for p in row_partitions(32)}
        ready = workload.die_swa_history(0, first, layer, lanes, Done(-1, 1400),
                                         staging_offset_bytes=4096)
        self.assertEqual(len(ready), 8)
        self.assertEqual(workload.direct_hbm.stats['die_swa_read_bytes'], 4*8*128*528)
        self.assertEqual(workload.direct_hbm.stats['die_swa_destination_write_bytes'], 8*8*(128+126)*528)
        self.assertTrue(all('/Interdie/' not in e['resource'] for e in s.events
                            if e['op_name'] in ('attention.swa_die_common.noc', 'attention.swa_die_leading.noc')))
        suffix = next(e for e in s.events if e['op_name'] == 'attention.swa_die_common.sram_write')
        prefix = next(e for e in s.events if e['op_name'] == 'attention.swa_die_leading.sram_write')
        self.assertEqual(suffix['history_write_offsets'][0], prefix['history_write_offsets'][0]+2*528)
        self.assertEqual(suffix['history_write_offsets'][1], 4096)
        ends = max(d.end for d in ready)
        workload.append_die_swa(0, first, layer, ready)
        writes = [e for e in s.events if e['op_name']=='attention.swa_die_append.sram_write']
        self.assertEqual([e['bytes'] for e in writes], [4*528]*32)
        self.assertTrue(all(e['start_tick'] >= ends for e in writes))

    def test_die_swa_owner_expansion_writes_full_and_trimmed_lanes(self):
        s = self.scheduler(True)
        w = NoHBMWorkload.__new__(NoHBMWorkload)
        w.s,w.h,w.b = s,s.hw,64
        w.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
        w.direct_hbm = SramBacking(s)
        w.swa_banks = tuple(group[::2] for group in GROUPS[1::2])
        bases = {core:4096 for group in w.swa_banks for core in group}
        ring_bytes = 136*528
        w.memory = {'die_swa':{'offsets':bases,'bytes_per_ring':ring_bytes}}
        first, layer, dest = 64,2,2_000_000
        lanes = {p['lane']:swa_verification_layout(p,first) for p in row_partitions(32)}
        readers,visible = w.expand_die_swa_history(0,first,layer,lanes,Done(-1,1234),dest)
        self.assertEqual((len(readers),len(visible)),(4,8))
        stats = w.direct_hbm.stats
        self.assertEqual(stats['swa_expanded_read_bytes'],32*128*1024)
        self.assertEqual(stats['swa_expanded_destination_write_bytes'],32*(128+2*126)*1024)
        unpack = [e for e in s.events if e['op_name']=='attention.kv_unpack_scale.read']
        self.assertEqual({e['staging_input_offset_bytes'] for e in unpack},{4096+18*ring_bytes})
        self.assertEqual(sum(e['bytes'] for e in unpack),32*128*528)
        for event in s.events:
            name = event['op_name']
            if name.endswith('.noc'):
                self.assertNotIn('/Interdie/',event['resource'])
            if name.startswith('attention.swa_die_expanded') and name.endswith('.sram_write'):
                core = int(event['resource'].rsplit('/',2)[1].split()[-1])
                die = core//34
                self.assertNotIn(core,w.swa_banks[die])
                self.assertLessEqual(readers[die].end,event['start_tick'])
                self.assertLessEqual(event['end_tick'],visible[2*die].end)
                shift = 2*1024 if name.endswith('common.sram_write') and core in GROUPS[2*die][::2] else 0
                self.assertEqual(event['destination_offsets'][core],dest+shift)
        w.append_die_swa(0,first,layer,readers)
        writes = [e for e in s.events if e['op_name']=='attention.swa_die_append.sram_write']
        self.assertEqual(sum(e['bytes'] for e in writes),32*4*528)
        self.assertTrue(all(max(d.end for d in readers)<=e['start_tick'] for e in writes))


if __name__ == '__main__':
    unittest.main()
