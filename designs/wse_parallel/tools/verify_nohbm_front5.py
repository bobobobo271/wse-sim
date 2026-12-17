"""Verify the EP64 no-HBM capacity, B64 workload and captured resource lanes."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fixed_ep64.nohbm import (BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW, CARD_SRAM, CARD_SRAM_RATE, CORE_COUNT, ENGRAM_ROW_BYTES, ENGRAM_ROWS_PER_QUERY,
                              AUX, BANKS, GROUPS, H2D, MAIN, PAGE, SSD_CAPACITY, TICKS_PER_SECOND, engram_hot_rows, engram_page_counts)
from fixed_ep64.attention_reductions import output_projection_column_workers
from fixed_ep64.attention_dataflow import distributed_qa_workers


def verify(run, baseline, *, layers=5):
    raw = (run / 'summary.json').read_bytes()
    summary = json.loads(raw)
    old = json.loads(baseline.read_text())
    hardware, memory = summary['hardware'], summary['memory']
    assert hardware['no_hbm'] and hardware['hbm_connection_model'] == 'absent'
    assert memory['per_card_hbm_bytes'] == hardware['hbm_bytes_per_card'] == hardware['hbm_Bps_per_card'] == 0
    assert hardware['sram_Bps_per_core'] * CORE_COUNT <= CARD_SRAM_RATE
    assert (summary['batch_total'], summary['b_per_rank'], hardware['seed']) == (4096, 64, 1017)
    assert (summary['batch_total'], summary['b_per_rank']) == (old['batch_total'], old['b_per_rank'])
    assert len(summary['layers']) == layers
    assert [r['routed_rows'] for r in summary['layers']] == [r['routed_rows'] for r in old['layers'][:layers]]
    assert summary['pipeline']['contribution_rows'] == layers*64*256*6
    window_rows = hardware.get('nohbm_direct_dispatch_window_rows',0)
    if 0 < window_rows < 256:
        cross_rows = sum(layer['routed_rows']['cross_server'] for layer in summary['layers'])
        relay_rows = summary['server_dispatch_relay']['cross_server_contributions']
        assert summary['pipeline']['direct_dispatch_window_rows'] == cross_rows-relay_rows
        assert 0 < summary['pipeline']['direct_dispatch_window_buckets'] <= cross_rows-relay_rows
    if hardware.get('moe_return_single_wave_packets'):
        assert summary['pipeline']['single_wave_split_buckets'] > 0
        peer = summary['moe_peer_return']
        assert peer['peer_rows'] + peer['local_rows'] == summary['pipeline']['contribution_rows']
        assert peer['peer_payload_bytes'] == peer['peer_rows']*BF16_HIDDEN_ROW
    assert summary['all_services_drained']
    if hardware.get('nohbm_return_mxfp8'):
        peer = summary['moe_peer_return']
        rows = sum(layer['routed_rows']['cross_server'] for layer in summary['layers'])
        assert peer['mxfp8_rows'] == rows
        assert peer['mxfp8_payload_bytes'] == rows*MXFP8_HIDDEN_ROW
        assert peer['peer_rows'] + peer['local_rows'] == summary['pipeline']['contribution_rows']
        assert peer['peer_payload_bytes'] == peer['peer_rows']*BF16_HIDDEN_ROW
        assert peer['gather_bytes'] == summary['pipeline']['contribution_rows']*BF16_HIDDEN_ROW
        ledger = summary['workload_ledger']
        assert ledger['moe.return_mxfp8_pack']['logical_bytes'] == rows*BF16_HIDDEN_ROW
        assert ledger['moe.return_mxfp8_unpack']['logical_bytes'] == rows*MXFP8_HIDDEN_ROW
        if hardware.get('nohbm_return_unpack_on_bank'):
            assert peer['mxfp8_bank_unpack_rows'] == rows
        if hardware.get('nohbm_return_mxfp8_shards'):
            assert 0 < peer['mxfp8_shard_rows'] <= rows
            per_shard = MXFP8_HIDDEN_ROW//16
            assert per_shard*16 == MXFP8_HIDDEN_ROW
            assert peer['mxfp8_shard_gather_bytes'] == peer['mxfp8_shard_rows']*per_shard*15

    allocations = json.loads((run/'sram_placement.json').read_text())
    by_core = defaultdict(list)
    accounted = Counter()
    for row in allocations:
        assert row['offset'] % 4096 == 0 and row['allocated_bytes'] >= row['valid_bytes'] >= 0
        if row['allocated_bytes']:
            by_core[row['core']].append(row)
            accounted[row['category']] += row['allocated_bytes']
    total = 0
    for core, slots in by_core.items():
        end = 0
        for row in sorted(slots, key=lambda a: a['offset']):
            assert row['offset'] >= end, (core, row, end)
            end = row['offset'] + row['allocated_bytes']
        assert end == memory['per_core'][core]['total'] <= hardware['sram_bytes_per_core']
        total += end
    assert len(by_core) == CORE_COUNT and total == memory['per_card_sram_bytes'] <= CARD_SRAM
    if 'nohbm_weight_staging_bytes' in hardware or hardware.get('nohbm_per_core_weight_staging'):
        capacity = hardware.get('nohbm_weight_staging_bytes',2_000_000)
        staging = {a['core']:a for a in allocations if a['tensor']=='relocated_weight_input'}
        if hardware.get('nohbm_per_core_weight_staging'):
            sizes = {str(core):a['valid_bytes'] for core,a in staging.items()}
            assert sizes == memory['relocated_weight_stage_bytes_by_core']
            assert all(0 < size <= capacity for size in sizes.values())
            dense = [a for a in allocations if a['category']=='resident_dense']
            if all('compute_core' in a for a in dense):
                relocated = [a for a in dense if a['compute_core']!=a['core']]
                assert all(a['valid_bytes']<=sizes[str(a['compute_core'])] for a in relocated)
                assert memory['relocated_shards']==len(relocated)
                assert memory['relocated_weight_bytes']==sum(a['valid_bytes'] for a in relocated)
                assert memory['max_relocated_weight_shard_bytes']==max(
                    (a['valid_bytes'] for a in relocated),default=0)
            else:
                # Early captures omit compute ownership in the placement rows.
                assert not any('compute_core' in a for a in dense)
                assert memory['max_relocated_weight_shard_bytes']<=max(sizes.values(),default=0)
        else:
            assert set(staging) == (set(MAIN) if capacity else set())
            assert all(a['valid_bytes']==capacity for a in staging.values())
        assert {str(core):a['offset'] for core,a in staging.items()} == memory['relocated_weight_stage_bases']
        assert 0<=memory['max_relocated_weight_shard_bytes']<=capacity
    if hardware.get('expert_up_panel_cache'):
        cached = {str(row['core']):dict(base=row['offset'],bytes=row['allocated_bytes'])
                  for row in allocations if row['tensor']=='expert_up_decoded_panel_cache'}
        assert cached and cached == memory['up_decoded_panel_cache']
        assert set(map(int,cached)) <= set(MAIN[:112])
        packed = hardware.get('expert_mx_profile',{}).get('operand_format')=='packed_e2m1_n8'
        for op in ('expert.up.panel_cache_write','expert.up.cached_panel_read'):
            used = summary['workload_ledger'].get(op,{}).get('logical_bytes',0)
            if packed:
                assert used == 0, op
            else:
                assert used > 0, op
    if hardware.get('expert_mx_profile',{}).get('gate_up_shared_a'):
        ledger = summary['workload_ledger']
        assert ledger['expert.gate_up.packed_a_fill']['logical_bytes'] > 0
        assert ledger['expert.gate.panel_packed_read']['logical_bytes'] > 0
        assert ledger['expert.up.panel_packed_read']['logical_bytes'] > 0
    if hardware.get('stream_expert_inputs'):
        rows = summary['pipeline']['contribution_rows']
        replicas = len(GROUPS[1])
        inbox = summary['no_hbm']['sram_backing']
        assert inbox['expert_inbox_read_bytes'] == rows*MXFP8_HIDDEN_ROW
        assert inbox['expert_inbox_destination_write_bytes'] == rows*MXFP8_HIDDEN_ROW*(1+replicas)
        if hardware.get('routed_expert_fp8'):
            assert 'expert.mxfp8_unpack' not in summary['workload_ledger']
        else:
            unpack = summary['workload_ledger']['expert.mxfp8_unpack']
            assert unpack['logical_bytes'] == rows*MXFP8_HIDDEN_ROW*replicas
            assert unpack['FLOPs'] == rows*5120*3*replicas
        panel = summary['layers'][-1]['panel']
        assert 0 <= panel['inputs_before_output'] <= panel['input_lookaheads']
    if hardware.get('nohbm_expert_activation_multicast'):
        elements = summary['pipeline']['contribution_rows']*2304
        assert summary['workload_ledger']['expert.swiglu']['FLOPs'] == elements*18
        assert summary['workload_ledger']['expert.swiglu']['logical_bytes'] == elements*8
        activation = summary['no_hbm']['sram_backing']
        size = elements*2
        if hardware.get('routed_expert_fp8'):
            size = elements*33//32
            assert summary['workload_ledger']['expert.swiglu_mxfp8_pack']['logical_bytes']==elements*2
            if hardware.get('expert_balanced_columns'):
                assert activation['expert_boundary_read_bytes']==rows*8*16*2
        assert activation['expert_activation_read_bytes'] == size
        assert activation['expert_activation_destination_write_bytes'] == size*16
    assert memory['ssd_engram_bytes'] + memory['kv_bytes'] + memory['swa_bytes'] < SSD_CAPACITY
    live_history = memory['kv_bytes']
    if hardware.get('nohbm_archive_inactive_kv'):
        live_history = 194816*356
        live_swa = 64*5*136*528
        assert memory['live_kv_bytes'] == live_history
        assert memory['live_swa_bytes'] == live_swa
        assert memory['index_prefix_sram'] == 63488*68
        expected_archive = memory['kv_bytes']-live_history + memory['swa_bytes']-live_swa
        assert memory['ssd_inactive_kv_bytes'] == expected_archive
        assert sum(a['valid_bytes'] for a in allocations if a['tensor']=='shared_index_prefix') == 63488*68
        swa_shards = {a['core']:a['allocated_bytes'] for a in allocations if a['tensor']=='swa'}
        assert set(swa_shards) == set(BANKS)
        bytes_per_bank, remainder = divmod(live_swa,len(BANKS))
        assert swa_shards == {core: (bytes_per_bank+(lane<remainder)+PAGE-1)//PAGE*PAGE
                              for lane,core in enumerate(BANKS)}
    history_banks = {a['core'] for a in allocations if a['tensor'] == 'kv_history'}
    omitted_body = (194816*288 if hardware.get('nohbm_l2_body_replicas_only') else 0)
    assert memory.get('l2_omitted_master_body_bytes',0) == omitted_body
    if hardware.get('nohbm_stripe_kv_history'):
        assert Counter(c//34 for c in history_banks) == dict.fromkeys(range(4), 4)
        unaligned = live_history - memory['index_prefix_sram'] - omitted_body
        assert sum(a['allocated_bytes'] for a in allocations if a['tensor'] == 'kv_history') == (
            (unaligned + 16*PAGE - 1) // (16*PAGE) * (16*PAGE))
    if hardware.get('nohbm_balance_kv_history_banks'):
        lanes = memory['kv_history_bank_by_lane']
        assert len(lanes) == len(set(lanes)) == 16
        assert set(lanes) == history_banks
    if hardware.get('nohbm_replicate_l2_kv'):
        layout = memory['l2_kv_history_replica']
        placements = [a for a in allocations if a['tensor']=='l2_kv_history_replica']
        assert layout['rows_per_die'] == 194816 and layout['row_bytes'] == 288
        assert len(placements) == 64
        assert Counter(a['core']//34 for a in placements) == dict.fromkeys(range(4),16)
        assert sum(a['valid_bytes'] for a in placements) == 4*194816*288
        assert {str(a['core']):a['offset'] for a in placements} == layout['bases']

    host_requests = summary['no_hbm']['host_requests']
    host = [row for row in host_requests if row['op']=='engram.lookup']
    restores = [row for row in host_requests if row['op']=='kv.l2_prefix_restore']
    assert len(host_requests)==len(host)+len(restores)
    cold_prefix = hardware.get('nohbm_l2_cold_prefix_rows',0)
    if cold_prefix:
        layout = memory['l2_ssd_prefix_restore']
        assert layout['rows']==cold_prefix and layout['prefix_bytes']==cold_prefix*288
        assert layout['issue_layer']==hardware['nohbm_l2_restore_layer']
        after = hardware.get('nohbm_l2_restore_after_engram_waves')
        if after is not None:
            request_orders = defaultdict(list)
            for row in host_requests:
                request_orders[row['card']].append(row)
            for order in request_orders.values():
                first = next(i for i,row in enumerate(order) if row['op']=='kv.l2_prefix_restore')
                last = max(i for i,row in enumerate(order) if row['op']=='kv.l2_prefix_restore')
                assert all(row['op']=='kv.l2_prefix_restore' for row in order[first:last+1])
                assert all(row['query_first']//32 < after for row in order[:first])
                assert all(row['query_first']//32 >= after for row in order[last+1:])
        by_card = defaultdict(list)
        for row in restores:
            by_card[row['card']].append(row)
        assert set(by_card)==set(range(64))
        for card, rows in by_card.items():
            position = 0
            for row in rows:
                assert row['history_row_first']==position and row['kv_source_layer']==2
                assert row['issue_layer']==layout['issue_layer']
                count = row['history_row_count']
                assert count == min(layout['chunk_rows'],cold_prefix-position)
                assert row['payload_bytes']==count*288
                start_byte, end_byte = position*288,(position+count)*288
                expected_pages = (end_byte+PAGE-1)//PAGE-start_byte//PAGE
                assert row['pages']==expected_pages and row['physical_bytes']==PAGE*expected_pages
                pages_per_io = hardware.get('nohbm_l2_restore_pages_per_io',1)
                assert row.get('ssd_pages_per_io',1)==pages_per_io
                assert row.get('ssd_commands',row['pages'])==(expected_pages+pages_per_io-1)//pages_per_io
                position += count
                assert 0 <= row['issue_tick'] < row['ssd_end_tick'] < row['h2d_end_tick'] < row['sram_ready_tick']
            assert position==cold_prefix
    else:
        assert not restores
    pages_by_batch = ((32*ENGRAM_ROWS_PER_QUERY,)*8,)*64
    cold_rows = dict.fromkeys(((card,first) for card in range(64) for first in range(0,256,32)),
                             32*ENGRAM_ROWS_PER_QUERY)
    if trace_meta := hardware.get('engram_row_trace'):
        raw_trace = (run/'engram_row_trace.json').read_bytes()
        assert hashlib.sha256(raw_trace).hexdigest() == trace_meta['sha256']
        trace = json.loads(raw_trace)
        assert all(trace[field]==trace_meta[field] for field in ('kind','provenance'))
        pages_by_batch = engram_page_counts(trace,64,256)
    hot_waves = {}
    if hot_meta := hardware.get('engram_hot_rows'):
        raw_hot = (run/'engram_hot_rows.json').read_bytes()
        assert hashlib.sha256(raw_hot).hexdigest() == hot_meta['sha256']
        manifest = json.loads(raw_hot)
        assert all(manifest[field]==hot_meta[field] for field in ('kind','provenance'))
        hot_rows = engram_hot_rows(manifest)
        assert len(hot_rows) == hot_meta['count'] == memory['engram_hot_sram']['rows']
        for name,width in (('data',ENGRAM_ROW_BYTES),('directory',8)):
            entries = [a for a in allocations if a['tensor']=='engram_hot_'+name]
            assert {str(a['core']):a['offset'] for a in entries} == memory['engram_hot_sram'][name]
            expected_cores = AUX[:len(hot_rows)] if name=='data' else AUX
            assert {a['core'] for a in entries} == set(expected_cores)
            copies = 1 if name=='data' else len(AUX)
            assert sum(a['valid_bytes'] for a in entries) == len(hot_rows)*width*copies
        addresses = [[a if a not in hot_rows else None for a in offsets]
                     for offsets in trace['row_offsets_by_card']]
        pages_by_batch = [[0]*8 for _ in range(64)]
        for card, first in cold_rows:
            lo, hi = first*ENGRAM_ROWS_PER_QUERY, (first+32)*ENGRAM_ROWS_PER_QUERY
            remaining = [a for a in addresses[card][lo:hi] if a is not None]
            cold_rows[card,first] = len(remaining)
            pages_by_batch[card][first//32] = len({p for a in remaining
                for p in range(a//PAGE,(a+ENGRAM_ROW_BYTES-1)//PAGE+1)})
        reported = summary['no_hbm']['engram_hot_waves']
        hot_waves = {(r['card'],r['query_first']):r for r in reported}
        assert len(reported) == len(hot_waves) == 64*8 and hot_waves.keys() == cold_rows.keys()
        for (card,first),row in hot_waves.items():
            assert row['cold_rows'] == cold_rows[card,first]
            assert row['hot_rows'] + row['cold_rows'] == 32*ENGRAM_ROWS_PER_QUERY
            assert row['cold_pages'] == pages_by_batch[card][first//32]
            assert 0 <= row['directory_tick'] < row['sram_ready_tick']
        hot_bytes = sum(r['hot_rows'] for r in reported)*ENGRAM_ROW_BYTES
        backing_stats = summary['no_hbm']['sram_backing']
        assert backing_stats.get('engram_hot_data_read_bytes',0) == hot_bytes
        assert backing_stats.get('engram_hot_data_destination_write_bytes',0) == hot_bytes
    requests = {(r['card'],r['query_first']):r for r in host}
    assert len(host) == len(requests)
    assert requests.keys() == {key for key,count in cold_rows.items() if count}
    for row in host:
        assert row['op'] == 'engram.lookup'
        assert row['pages'] == pages_by_batch[row['card']][row['query_first']//32]
        assert row['physical_bytes'] == PAGE*row['pages']
        key = row['card'],row['query_first']
        assert row['payload_bytes'] == cold_rows[key]*ENGRAM_ROW_BYTES
        assert 0 <= row['issue_tick'] < row['ssd_end_tick'] < row['h2d_end_tick'] < row['sram_ready_tick']
        if hot_waves:
            assert hot_waves[key]['directory_tick'] == row['issue_tick']
            assert row['sram_ready_tick'] <= hot_waves[key]['sram_ready_tick']
    if hardware.get('nohbm_engram_projection_sram'):
        projection = memory['engram_projection_sram']
        expected = {int(core): base for core, base in projection['offsets'].items()}
        rows = [a for a in allocations if a['tensor'] == 'engram_projection_sram']
        assert {a['core']: a['offset'] for a in rows} == expected
        assert set(expected) == set(MAIN)
        assert all(a['valid_bytes'] == projection['bytes_per_core'] for a in rows)
        base_size = memory['engram_prefetch']['sram_bytes']
        input_slots = hardware.get('nohbm_engram_input_slots',1)
        input_bytes = 32*6144*2
        assert projection['bytes_per_core'] == base_size+(input_slots-1)*input_bytes
        if input_slots > 1:
            assert projection['input_offsets'] == [0,*(base_size+i*input_bytes for i in range(input_slots-1))]
        ready = {key:row['sram_ready_tick'] for key,row in (hot_waves or requests).items()}
        profiles = summary['engram_prefetch_profile']
        assert len(profiles) == 64
        for row in profiles:
            assert row['acquire_tick'] == row['packed_tick']
            assert len(row['wave_projected_ticks']) == 8
            for first, tick in enumerate(row['wave_projected_ticks']):
                assert tick >= ready[row['card'], first*32]
    kv = summary['no_hbm']['kv']
    if layers >= 3:
        if hardware.get('nohbm_die_selected_kv'):
            assert kv['history_sram_selected_rows'] == 64*256*512
            waves = hardware.get('nohbm_expanded_kv_waves',0)
            expanded = (layers-3)*64*waves*32*512
            assert kv.get('expanded_selected_rows',0) == expanded
            assert kv.get('die_cached_selected_rows',0) == (layers-3)*64*256*512 - expanded
            if waves:
                cache = memory['selected_kv_cache']
                stats = summary['selected_kv_cache_stats']
                assert cache['waves'] == waves and set(map(int,cache['base_by_core'])) == set(MAIN)
                assert stats['fill_kv_rows'] == 64*waves*32*512*8
                assert stats['hit_kv_rows'] == expanded*8
                if hardware.get('nohbm_kv_reuse_engram_sram'):
                    alias = cache['engram_bytes_per_core']
                    assert cache['engram_wave']==0 and alias==2*(512+4)*1024
                    assert cache['bytes_per_core']==(waves-1)*alias
                    assert alias<=projection['bytes_per_core']
                    slots = {str(a['core']):a for a in allocations if a['tensor']=='selected_kv_bf16_cache'}
                    assert {c:a['offset'] for c,a in slots.items()}==cache['base_by_core']
                    assert all(a['valid_bytes']==cache['bytes_per_core'] for a in slots.values())
                if hardware.get('nohbm_compact_expanded_kv'):
                    packed = memory['die_selected_kv']
                    ids = hardware.get('nohbm_expanded_kv_wave_ids')
                    if ids:
                        assert cache['wave_ids'] == ids and len(ids) == waves
                        remaining = sorted(set(range(packed['waves'])) - set(ids))
                        assert packed['packed_wave_slots'] == {str(wave):slot for slot,wave in enumerate(remaining)}
                    else:
                        assert packed['first_packed_wave'] == waves
                    assert sum(a['valid_bytes'] for a in allocations if a['tensor'] == 'die_selected_kv') == (
                        (packed['waves']-waves)*32*512*288*4)
        else:
            assert kv['history_sram_selected_rows'] == (layers-2)*64*256*512
        assert kv.get('cross_layer_selected_rows', 0) == (layers-3)*64*256*512
    backing = summary['no_hbm']['sram_backing']
    assert sum(row['physical_bytes'] for row in host) == backing.get('engram.lookup_page_bytes',0)
    if cold_prefix:
        assert sum(row['physical_bytes'] for row in restores) == backing['kv.l2_prefix_restore_page_bytes']
        assert backing['kv.l2_prefix_restore_h2d_bytes'] == 64*cold_prefix*288
        assert backing['l2_prefix_restore_read_bytes'] == 64*cold_prefix*288
        assert backing['l2_prefix_restore_destination_write_bytes'] == 3*64*cold_prefix*288
    if layers >= 3 and hardware.get('nohbm_replicate_l2_kv'):
        body = 64*256*512*288
        expanded = hardware.get('nohbm_expanded_kv_waves',0)*64*32*512*288
        assert backing['l2_replica_append_read_bytes'] == 64*128*288
        assert backing['l2_replica_append_destination_write_bytes'] == 4*64*128*288
        assert backing['l2_replica_history_read_bytes'] == 4*body
        assert backing['l2_replica_history_destination_write_bytes'] == 4*body
        shared = expanded if hardware.get('nohbm_l2_share_expansion') else 0
        local = (body-expanded) if hardware.get('nohbm_l2_retained_in_place') else 0
        # With all eight waves expanded by one group per die, the packed
        # fanout stage never runs, so its counters may be absent.
        fanout = {'l2_replica_fanout_read_bytes': 4*(body-shared),
                  'l2_replica_fanout_destination_write_bytes': 8*body-4*(expanded+shared+local)}
        for counter, expected in fanout.items():
            assert backing.get(counter, 0) == expected, counter
        if shared:
            broadcast = shared//288*4*1024
            assert backing['l2_shared_expansion_read_bytes'] == broadcast
            assert backing['l2_shared_expansion_destination_write_bytes'] == broadcast
        if omitted_body:
            assert backing['l2_master_index_append_bytes'] == 64*128*68
    if hardware.get('nohbm_engram_coalesced_input'):
        moved = 64*256*6144*2
        assert backing['engram_staging_read_bytes'] == moved
        assert backing['engram_staging_destination_write_bytes'] == moved*len(MAIN)
    column_layers = set(hardware.get('nohbm_wo_b_column_shards',()))
    if column_layers:
        assert column_layers <= set(range(layers))
        workers = set(output_projection_column_workers())
        for layer in column_layers:
            shards = [row for row in allocations if row['tensor']==f'{layer}.wo_b']
            assert {row['core'] for row in shards} == workers and len(shards)==80
            assert all(row['valid_bytes']==8192*(64+2) for row in shards)
            assert not any(row['tensor'].startswith(f'{layer}.wo_b.') for row in allocations)
        rows = len(column_layers)*64*256
        assert backing['output_projection_input_read_bytes'] == rows*8192*2
        assert backing['output_projection_input_destination_write_bytes'] == rows*8192*2*80
        for op in ('read_bytes','destination_write_bytes'):
            assert backing['output_projection_output_'+op] == rows*5120*2
        assert summary['workload_ledger']['attention.wo_b']['FLOPs'] == layers*64*2*256*8192*5120
    die_k = hardware.get('nohbm_wo_b_l2_die_k',False)
    if die_k:
        from fixed_ep64.attention_reductions import die_projection_groups

        shards = [a for a in allocations if a['tensor'].startswith('2.wo_b.')]
        assert {a['tensor'] for a in shards} == {f'2.wo_b.{die}' for die in range(4)}
        for die,workers in enumerate(die_projection_groups()):
            local = [a for a in shards if a['tensor']==f'2.wo_b.{die}']
            assert len(local)==len(workers) and {a['core'] for a in local}==set(workers)
            assert sum(a['valid_bytes'] for a in local)==2048*(5120+5120//32)
        staged = 64*256*8192*2
        assert backing['output_die_k_input_read_bytes']==staged
        assert backing['output_die_k_input_destination_write_bytes']==staged*32
        assert summary['workload_ledger']['attention.wo_b']['FLOPs']==layers*64*2*256*8192*5120
    if hardware.get('nohbm_die_output_reduce'):
        layout = memory['die_output_reduce']
        projection = {str(a['core']):a for a in allocations if a['tensor'] == 'wo_b_die_output_reduce'}
        assert set(projection) == {str(c) for c in MAIN}
        for core, row in projection.items():
            assert row['offset'] == layout['base_by_core'][core]
            assert row['valid_bytes'] == 2*layout['stride_by_core'][core]
        payload = layers*64*256*5120*4*4
        for region in ('output_die_partner','output_die_exchange'):
            assert backing[region+'_read_bytes'] == backing[region+'_destination_write_bytes'] == payload
        assert backing['output_die_exchange_cross_die_payload_bytes'] == payload*3//4
        assert summary['workload_ledger']['attention.wo_b_die_sum']['FLOPs'] == payload//4
        assert summary['workload_ledger']['attention.wo_b_partial_reduce']['FLOPs'] == payload*3//16
    elif hardware.get('nohbm_direct_attention_reductions') or hardware.get('nohbm_coalesced_output'):
        count = layers-len(column_layers)
        for suffix in ('read_bytes','destination_write_bytes'):
            assert backing.get('output_reduction_'+suffix,0) == (8*count-4*die_k)*64*256*5120*4
    if layers >= 3 and hardware.get('nohbm_index_query_multicast'):
        payload = 64*256*32*132
        assert backing['index_query_read_bytes'] == payload
        assert backing['index_query_destination_write_bytes'] == payload*len(MAIN)
    if hardware.get('nohbm_qa_multicast'):
        payload = layers*64*256*1280*2
        assert backing['query_a_read_bytes'] == payload
        assert backing['query_a_destination_write_bytes'] == payload*len(MAIN)
        if hardware.get('nohbm_qa_distributed'):
            workers = set(distributed_qa_workers())
            for layer in range(layers):
                shards = [row for row in allocations if row['tensor']==f'{layer}.q_a']
                assert len(shards)==20 and {row['core'] for row in shards} == workers
                assert all(row['valid_bytes']==5120*(64+2) for row in shards)
    if layers >= 3 and (hardware.get('nohbm_direct_attention_reductions') or hardware.get('nohbm_direct_index')):
        assert backing['index_reduction_read_bytes'] == backing['index_reduction_destination_write_bytes'] == 64*256*128*512*4
    if layers >= 3 and hardware.get('nohbm_index_incremental_topk'):
        reducers = 64*256*4
        ledger = summary['workload_ledger']
        for suffix,candidates in (('prefix',32*448),('update',32*64+512)):
            assert ledger[f'index.die_merge_{suffix}_topk']['FLOPs'] == reducers*candidates*13
        assert ledger['index.final_merge_topk']['FLOPs'] == 64*256*4*512*12
        assert 'index.die_merge_topk' not in ledger
    if layers >= 3 and hardware.get('nohbm_index_mx_tail'):
        ledger = summary['workload_ledger']
        fields = summary['index_full_scan_layouts']['2']['bank_fields']
        assert 'query' not in fields
        assert fields['query_mx']['valid_bytes'] == 32*32*132
        assert fields['private_keys']['valid_bytes'] == 32*16*132
        assert 'index.query_mx_to_bf16' not in ledger
        assert ledger['index.prefix_tail_fp4_widen']['logical_bytes'] == 64*128*48*68
        assert ledger['index.private_fp4_widen']['logical_bytes'] == 64*64*2048*68
        assert ledger['index.score']['FLOPs'] == 2*64*256*32*128*65536
    if layers >= 3 and (hardware.get('nohbm_index_return_disjoint') or hardware.get('nohbm_index_mx_tail')):
        tail = memory['moe_return_source_sram']
        index = summary['index_full_scan_layouts']['2']
        assert index['bank_capacity'] + index['bank_need'] <= tail['base']
        assert tail['rows'] >= 32 and tail['end'] <= hardware['core_staging_bytes']
        assert index['workspace_used'] <= memory['decode_layer_wave_handoff']['combine_offset']
        waves = [row for row in summary['decode_wave_profile'] if row['layer'] == 2]
        assert len(waves) == 64*8
        assert {(row['card'], row['first']) for row in waves} == {(c, q) for c in range(64) for q in range(0, 256, 32)}
        assert all(row['rows'] == 32 and row['residual_tick'] <= row['acquire_tick'] for row in waves)
    if hardware.get('nohbm_die_swa'):
        # Four replicas. Per request, the first lane consumes all 128 old
        # rows and the second consumes 126. Each die has two head groups.
        appended = 64*layers*256*4*528
        requests = 64*layers*64
        if hardware.get('nohbm_die_expand_swa'):
            assert backing['die_swa_read_bytes'] == appended
            assert backing['die_swa_destination_write_bytes'] == appended
            assert backing['swa_expanded_read_bytes'] == requests*4*128*1024
            assert backing['swa_expanded_destination_write_bytes'] == requests*4*(128+2*126)*1024
        else:
            assert backing['die_swa_read_bytes'] == requests*4*128*528 + appended
            assert backing['die_swa_destination_write_bytes'] == requests*8*(128+126)*528 + appended

    capture = run/'front5_resource_capture'
    manifest = json.loads((capture/'manifest.json').read_text())
    digest = hashlib.sha256(raw).hexdigest()
    assert manifest['reference_sha256'] == digest
    assert len(manifest['layer_events']) == layers
    paths, ops = manifest['paths'], manifest['ops']
    assert not any('/HBM/' in path or path.endswith('/MEM') for path in paths)
    busy = defaultdict(list)
    bytes_by_host = Counter()
    replica_write_bytes = Counter()
    last_replica_write = 0
    first_replica_read = None
    last_residual_event = -1
    first_restore_copy = None
    return_bytes = defaultdict(Counter)
    compressed_bytes = Counter()
    selected_fill_reads = Counter()
    selected_fill_writes = 0
    selected_reuse_bytes = Counter()
    index_exchange_sizes = Counter()
    master_append_bytes = Counter()
    expanded_fill_reads = Counter()
    expanded_fill_writes = 0
    l2_query_gathers = Counter()
    l2_fanout_writes = Counter()
    l2_shared_bytes = Counter()
    projection_bytes = Counter()
    alias_filled = 0
    last_engram_read = 0
    alias_release = None
    if hardware.get('nohbm_kv_reuse_engram_sram'):
        release = summary['engram_kv_release_ticks']
        assert set(release)=={str(card) for card in range(64)}
        alias_release = release['0']
        assert all(0 < tick <= summary['layers'][1]['end_tick'] for tick in release.values())
    host_tracks = {'SSD', 'Gather', 'H2D'}
    for layer, count in enumerate(manifest['layer_events']):
        seen = 0
        with gzip.open(capture/f'layer_{layer}.jsonl.gz', 'rt') as stream:
            for line in stream:
                track, start, end, ready, op, event, nbytes, _, dependencies = json.loads(line)
                seen += 1
                assert 0 <= ready <= start < end <= summary['model_ticks'], (layer, track, event)
                assert all(dep < event for dep in dependencies) if event >= 0 else True
                suffix = paths[track].rsplit('/', 1)[-1]
                name = ops[op].removesuffix('.engram_alias')
                if cold_prefix:
                    if name=='kv.l2_prefix_restore_replicas.sram_write':
                        assert suffix=='SRAM'
                        die = int(paths[track].split('/Die ')[1].split('/')[0])
                        assert die in (1,2,3)
                        replica_write_bytes[die] += nbytes
                        last_replica_write = max(last_replica_write,end)
                    if name=='attention.packed_kv_replica_gather.sram_read':
                        first_replica_read = ready if first_replica_read is None else min(ready,first_replica_read)
                    if hardware.get('nohbm_l2_restore_defer_replicas') and layer==0:
                        if name=='mHC.ffn_post.writeback':
                            last_residual_event = max(last_residual_event,event)
                        if name=='kv.l2_prefix_restore_replicas.sram_read' and first_restore_copy is None:
                            first_restore_copy = event
                if alias_release is not None and name=='engram.gate_norm_residual.read':
                    assert layer==1
                    last_engram_read = max(last_engram_read,end)
                if name!=ops[op]:
                    assert alias_release is not None and layer==2 and ready>=alias_release
                    if name in ('attention.kv_unpack_scale.writeback','attention.l2_shared_expansion.sram_write'):
                        alias_filled += nbytes
                if ops[op].startswith('moe.return_mxfp8_') and suffix == 'SRAM':
                    compressed_bytes[ops[op]] += nbytes
                if ops[op] == 'moe.return_mxfp8_shard_gather':
                    assert '/NoC/' in paths[track]
                if hardware.get('nohbm_return_inbox'):
                    op_name = ops[op]
                    assert not op_name.startswith(('moe.peer_return_commit.', 'moe.peer_return_gather.'))
                    if suffix == 'SRAM' and op_name.startswith(('moe.return_inbox_', 'moe.return_map_',
                            'moe.return_local_spool', 'moe.return_packed_commit.', 'moe.return_mxfp8_unpack.')):
                        return_bytes[layer][op_name] += nbytes
                if name in ('index.die_candidate_exchange.noc', 'attention.swa_die_common.noc',
                               'attention.swa_die_expanded_common.noc','attention.swa_die_expanded_leading.noc',
                               'attention.swa_die_leading.noc','attention.wo_b_die_partner.noc',
                               'attention.packed_kv_replica_gather.noc','attention.packed_kv_replica_fanout.noc',
                               'attention.wo_b_output_to_owner.noc','expert.local_intermediate_multicast.noc',
                               'attention.l2_shared_expansion.noc','attention.wo_b_die_k_input.noc'):
                    assert '/Interdie/' not in paths[track]
                if hardware.get('nohbm_l2_query_pipeline') and ops[op] in (
                        'attention.packed_kv_replica_gather.sram_read',
                        'attention.packed_kv_replica_gather.sram_write'):
                    assert layer==2 and suffix=='SRAM' and nbytes==hardware.get('nohbm_l2_gather_rows',512)*288
                    l2_query_gathers[ops[op]] += nbytes
                if (hardware.get('nohbm_l2_retained_in_place')
                        and ops[op]=='attention.packed_kv_replica_fanout.sram_write'):
                    assert layer==2 and suffix=='SRAM' and nbytes==512*288
                    core = int(paths[track].rsplit('/', 2)[1].split()[-1])
                    l2_fanout_writes[core] += nbytes
                if hardware.get('nohbm_l2_share_expansion') and name in (
                        'attention.l2_shared_expansion.sram_read','attention.l2_shared_expansion.sram_write'):
                    assert layer==2 and suffix=='SRAM'
                    assert nbytes==hardware.get('nohbm_l2_share_expansion_rows',512)*1024
                    l2_shared_bytes[name] += nbytes
                if omitted_body and ops[op] in ('kv.packed_append.sram_read','kv.packed_append.sram_write'):
                    assert layer == 2 and suffix == 'SRAM'
                    master_append_bytes[ops[op]] += nbytes
                if hardware.get('nohbm_index_early_exchange') and ops[op] in (
                        'index.die_candidate_exchange.sram_read','index.die_candidate_exchange.sram_write'):
                    assert layer == 2 and suffix == 'SRAM'
                    index_exchange_sizes[ops[op],nbytes] += 1
                if ops[op] == 'attention.packed_kv_fill_die.sram_read':
                    core = int(paths[track].rsplit('/', 2)[1].split()[-1])
                    selected_fill_reads[core] += nbytes
                if ops[op] == 'attention.packed_kv_fill_die.sram_write':
                    selected_fill_writes += nbytes
                if ops[op] in ('attention.packed_kv_read_die.sram_read','attention.packed_kv_read_die.sram_write'):
                    selected_reuse_bytes[layer,ops[op]] += nbytes
                    if hardware.get('nohbm_reused_kv_query_pipeline'):
                        assert layer in (3,4) and suffix=='SRAM' and nbytes==512*288
                if ops[op] == 'attention.packed_kv_fill_expanded.sram_read':
                    assert layer == 2
                    core = int(paths[track].rsplit('/', 2)[1].split()[-1])
                    expanded_fill_reads[core] += nbytes
                if ops[op] == 'attention.packed_kv_fill_expanded.sram_write':
                    assert layer == 2
                    expanded_fill_writes += nbytes
                if ops[op] in ('attention.wo_b_partial_exchange.sram_read',
                               'attention.wo_b_partial_exchange.sram_write',
                               'attention.wo_b_die_partner.sram_read','attention.wo_b_die_partner.sram_write',
                               'attention.wo_b_die_exchange.sram_read','attention.wo_b_die_exchange.sram_write',
                               'attention.wo_b_die_k_input.sram_read','attention.wo_b_die_k_input.sram_write',
                               'attention.wo_b_input_multicast.sram_read','attention.wo_b_input_multicast.sram_write',
                               'attention.wo_b_output_to_owner.sram_read','attention.wo_b_output_to_owner.sram_write'):
                    projection_bytes[layer,ops[op]] += nbytes
                if hardware.get('nohbm_kv_fill_fanout') and layer == 2:
                    assert not ops[op].startswith('attention.packed_kv_read_die.')
                if suffix in host_tracks:
                    bytes_by_host[suffix] += nbytes
                if suffix in host_tracks or suffix == 'SRAM':
                    busy[track].append((start, end))
                if suffix in ('SRAM', 'H2D'):
                    rate = hardware['sram_Bps_per_core'] if suffix == 'SRAM' else H2D
                    assert nbytes*TICKS_PER_SECOND <= (end-start)*rate, (paths[track], ops[op])
        assert seen == count
    for track, spans in busy.items():
        previous = 0
        for start, end in sorted(spans):
            assert start >= previous, (paths[track], start, previous)
            previous = end
    disk_restore = sum(r['physical_bytes'] for r in restores if r['card']==0)
    h2d_restore = sum(r['payload_bytes'] for r in restores if r['card']==0)
    assert bytes_by_host['SSD'] == sum(pages_by_batch[0])*PAGE+disk_restore
    assert bytes_by_host['H2D'] == sum(cold_rows[0,first] for first in range(0,256,32))*ENGRAM_ROW_BYTES+h2d_restore
    if cold_prefix:
        assert replica_write_bytes == {die:h2d_restore for die in (1,2,3)}
        assert 0 < last_replica_write <= first_replica_read
        if hardware.get('nohbm_l2_restore_defer_replicas'):
            assert 0 <= last_residual_event < first_restore_copy
    if omitted_body and layers >= 3:
        # An index-key shard already on its destination bank uses only a
        # local store. The network path reads only the remote source shards.
        banks = memory.get('kv_history_bank_by_lane',BANKS)
        remote_bytes = sum(128*34 for core in GROUPS[0][8:10]
                           if banks[core%len(banks)]!=core)
        assert master_append_bytes['kv.packed_append.sram_read'] == remote_bytes
        assert master_append_bytes['kv.packed_append.sram_write'] == 128*68
    if layers >= 3 and hardware.get('nohbm_index_early_exchange'):
        assert index_exchange_sizes == {(op,32*width*4):8*128
            for op in ('index.die_candidate_exchange.sram_read','index.die_candidate_exchange.sram_write')
            for width in (448,64)}
    if hardware.get('nohbm_return_inbox'):
        row_bytes = 5120*2
        layout = memory['return_inbox']
        assert len(layout['bases']) == 4 and layout['rows'] == 256*6
        assert layout['bytes_per_core'] == layout['rows']*(row_bytes+2)
        assert sum(a['valid_bytes'] for a in allocations if a['tensor'] == 'peer_return_inbox') == 4*layout['bytes_per_core']
        totals = summary['no_hbm']['return_inbox']
        peer = summary['moe_peer_return']
        assert totals['gathered_peer_rows'] == totals['received_rows'] == peer['peer_rows']
        assert totals['gathered_local_rows'] == peer['local_rows']
        on_bank = hardware.get('nohbm_return_unpack_on_bank')
        if on_bank:
            assert totals['packed_received_rows'] == peer['mxfp8_rows']
        if hardware.get('nohbm_return_inbox_early'):
            assert totals['early_batches'] > 0
        for layer in range(layers):
            b = return_bytes[layer]
            unpacked = 0
            if on_bank:
                packed = b['moe.return_packed_commit.sram_write']
                assert packed > 0 and packed%MXFP8_HIDDEN_ROW == 0
                assert packed == b['moe.return_packed_commit.source_sram_read'] == b['moe.return_mxfp8_unpack.read']
                unpacked = b['moe.return_mxfp8_unpack.writeback']
                assert unpacked == packed//MXFP8_HIDDEN_ROW*row_bytes
            remote = b['moe.return_inbox_write'] + unpacked
            assert b['moe.return_inbox_write'] == b['moe.return_inbox_source']
            assert remote > 0 and remote == b['moe.return_inbox_read']
            assert b['moe.return_map_write'] == b['moe.return_map_read'] == remote//row_bytes*2
            if hardware.get('nohbm_return_inbox_early'):
                assert remote == b['moe.return_inbox_columns']
                assert b['moe.return_local_spool.sram_read'] == b['moe.return_local_spool.sram_write']
                assert remote + b['moe.return_local_spool.sram_write'] == 256*6*row_bytes
            else:
                assert remote + b['moe.return_local_spool_read'] == b['moe.return_inbox_columns'] == 256*6*row_bytes
    if hardware.get('nohbm_return_mxfp8'):
        for stage, before, after in (
                ('pack', BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW),
                ('unpack', MXFP8_HIDDEN_ROW, BF16_HIDDEN_ROW)):
            reads = compressed_bytes[f'moe.return_mxfp8_{stage}.read']
            assert reads > 0 and reads % before == 0
            assert compressed_bytes[f'moe.return_mxfp8_{stage}.writeback'] == reads//before*after
        if hardware.get('nohbm_return_mxfp8_shards'):
            assert compressed_bytes['moe.return_mxfp8_shard_read'] == (
                compressed_bytes['moe.return_mxfp8_shard_gather.writeback']) > 0
    if hardware.get('nohbm_die_output_reduce'):
        assert len(projection_bytes) == 4*layers
        assert set(projection_bytes.values()) == {256*5120*4*4}
    elif hardware.get('nohbm_coalesced_output'):
        for layer in range(layers):
            seen = {op:nb for (index,op),nb in projection_bytes.items() if index==layer}
            if layer in column_layers:
                assert seen == {
                    'attention.wo_b_input_multicast.sram_read':256*8192*2,
                    'attention.wo_b_input_multicast.sram_write':256*8192*2*80,
                    'attention.wo_b_output_to_owner.sram_read':256*5120*2,
                    'attention.wo_b_output_to_owner.sram_write':256*5120*2,
                }
            else:
                groups = 4 if die_k and layer==2 else 8
                expected = {f'attention.wo_b_partial_exchange.sram_{suffix}':256*5120*groups*4
                            for suffix in ('read','write')}
                if groups == 4:
                    expected.update({
                        'attention.wo_b_die_k_input.sram_read':256*8192*2,
                        'attention.wo_b_die_k_input.sram_write':256*8192*2*32,
                    })
                assert seen == expected
    if layers >= 3 and hardware.get('nohbm_replicate_l2_kv'):
        assert not selected_fill_reads and selected_fill_writes == 0
        assert not expanded_fill_reads and expanded_fill_writes == 0
    elif layers >= 3 and hardware.get('nohbm_die_selected_kv'):
        layout = memory['die_selected_kv']
        packed_waves = len(layout['packed_wave_slots']) if 'packed_wave_slots' in layout else (
            layout['waves']-layout.get('first_packed_wave',0))
        direct_bytes = (layout['waves']-packed_waves)*32*512*288
        packed_bytes = 256*512*288 - direct_bytes
        assert set(selected_fill_reads) == (history_banks if packed_bytes else set())
        assert set(expanded_fill_reads) == (history_banks if direct_bytes else set())
        assert sum(selected_fill_reads.values()) == packed_bytes
        assert sum(expanded_fill_reads.values()) == direct_bytes
        assert expanded_fill_writes == 8*direct_bytes
        copies = 12 if hardware.get('nohbm_kv_fill_fanout') else 4
        assert selected_fill_writes == copies*packed_bytes
    if hardware.get('nohbm_early_selected_kv'):
        packed = memory['die_selected_kv']
        packed_waves = len(packed['packed_wave_slots']) if 'packed_wave_slots' in packed else (
            packed['waves']-packed.get('first_packed_wave',0))
        packed_bytes = packed_waves*32*512*288
        copies = 4 if hardware.get('nohbm_read_retained_kv_in_place') else 8
        for layer in range(3,layers):
            assert selected_reuse_bytes[layer,'attention.packed_kv_read_die.sram_read'] == 4*packed_bytes
            assert selected_reuse_bytes[layer,'attention.packed_kv_read_die.sram_write'] == copies*packed_bytes
    if hardware.get('nohbm_l2_query_pipeline'):
        assert l2_query_gathers == {
            'attention.packed_kv_replica_gather.sram_read':4*256*512*288,
            'attention.packed_kv_replica_gather.sram_write':4*256*512*288,
        }
    if hardware.get('nohbm_l2_share_expansion'):
        copied = hardware['nohbm_expanded_kv_waves']*32*512*1024*4
        assert l2_shared_bytes == {'attention.l2_shared_expansion.sram_read':copied,
                                   'attention.l2_shared_expansion.sram_write':copied}
    if alias_release is not None:
        assert 0 < last_engram_read <= alias_release
        assert alias_filled == 32*8*512*1024
    if hardware.get('nohbm_l2_retained_in_place'):
        assert sum(l2_fanout_writes.values()) == backing.get('l2_replica_fanout_destination_write_bytes',0)//64
        odd = set(core for group in GROUPS[1::2] for core in group)
        odd_writes = sum(size for core,size in l2_fanout_writes.items() if core in odd)
        assert odd_writes == (4*expanded//64 if hardware.get('nohbm_l2_direct_owner_gather') else 0)
    result = dict(passed=True, summary_sha256=digest, sram_bytes=total,
                max_core_bytes=max(r['total'] for r in memory['per_core']),
                allocations=dict(accounted), checked_resource_tracks=len(busy),
                captured_events=sum(manifest['layer_events']), hbm_events=0,
                card0_host_bytes=dict(bytes_by_host), uniform_aggregate_sram_Bps=hardware['sram_Bps_per_core']*CORE_COUNT)
    if cold_prefix:
        result['card0_cold_prefix'] = dict(
            replica_write_bytes=dict(replica_write_bytes),last_replica_write_tick=last_replica_write,
            first_gather_ready_tick=first_replica_read)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--layers', type=int, choices=(3, 5), default=5)
    args = parser.parse_args()
    result = verify(args.run, args.baseline, layers=args.layers)
    (args.run/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
