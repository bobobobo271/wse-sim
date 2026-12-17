"""Compare tiled kernels on the fixed cold B64 prefix or full decode step."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fixed_ep64.hbm_workload import DirectHBMWorkload
from fixed_ep64.mapping import AUX
from fixed_ep64.network import CARDS_PER_SERVER
from fixed_ep64.panel_gemm import panel_sizes
from fixed_ep64.peer_return import PeerReturnWorkload
from fixed_ep64.attention_moe_overlap import AttentionMoEOverlapWorkload


def resource_utilization(scheduler, model_ticks):
    """Report directional wire-rate use and reserved link time separately."""
    links = {}
    from fixed_ep64.pe4 import SHARED, PRIVATE
    pe = scheduler.hw.get('pe_model')
    unit_busy = dict.fromkeys(SHARED+PRIVATE if pe else ('Cube','Vec'),0)
    peak_unit = dict.fromkeys(unit_busy, (0, ''))
    for key, stat in scheduler.stats.items():
        unit = key.rsplit('/',1)[-1]
        if unit in unit_busy:
            unit_busy[unit] += stat['busy_ticks']
            peak_unit[unit] = max(peak_unit[unit], (stat['busy_ticks'], key))
        resource = scheduler.resources[key]
        if resource['kind'] != 'link' or not stat['bytes']:
            continue
        if 'Shared Port' in key:
            family = 'server_shared_port'
        elif '/Interdie/' in key:
            family = 'die_io' if ' IO R' in key else 'interdie'
        elif '/NoC/' in key:
            family = 'noc'
        elif '/Mesh/' in key:
            family = 'server_mesh'
        elif 'NIC Port' in key:
            family = 'card_nic'
        else:
            family = 'die_external'
        raw_rate = resource['raw_Bps']
        row = dict(path=key, wire_bytes=stat['bytes'], raw_Bps=raw_rate,
                   wire_utilization=stat['bytes']*66_000_000_000/(raw_rate*model_ticks),
                   reservation_fraction=stat['busy_ticks']/model_ticks)
        links.setdefault(family,[]).append(row)
    cards = scheduler.hw['cards']
    units = {'Cube':cards*128,'Vec':cards*136}
    if pe:
        units={k:cards*136*(4 if k in PRIVATE else 1) for k in unit_busy}
    shared_ports = links.get('server_shared_port', [])
    direction_bytes = Counter()
    for row in shared_ports:
        identity = row['path'].split('/')[2]
        direction_bytes[identity + ' ' + row['path'].rsplit(' ', 1)[1]] += row['wire_bytes']
    server_rate = scheduler.hw.get('server_uplink_wire_Bps')
    return dict(model_ticks=model_ticks,
                whole_system_unit_busy={k:dict(unit_count=units[k],busy_ticks=v,
                                             fraction=v/(units[k]*model_ticks),
                                             peak_unit_path=peak_unit[k][1],
                                             peak_unit_busy_ticks=peak_unit[k][0])
                                        for k,v in unit_busy.items()},
                server_wire_floor=dict(direction_bytes=dict(sorted(direction_bytes.items())),
                                       busiest_port_seconds=max((r['wire_bytes']/r['raw_Bps']
                                                                for r in shared_ports), default=0),
                                       busiest_server_direction_seconds=max(direction_bytes.values(), default=0)
                                       / server_rate if server_rate else None),
                link_families={k:dict(active_links=len(rows),
                                      busiest_by_wire_rate=sorted(rows,key=lambda r:(-r['wire_utilization'],r['path']))[:4])
                               for k,rows in links.items()})


def route_locality(w, cursor):
    """Count dispatched rows once before the matching layer consumes this route."""
    rows = dict(local_card=0, same_server=0, cross_server=0)
    for owner,buckets in w.routing[cursor].items():
        for bucket,count in buckets.items():
            card = bucket[0]
            if card == owner:
                rows['local_card'] += count
            elif card//CARDS_PER_SERVER == owner//CARDS_PER_SERVER:
                rows['same_server'] += count
            else:
                rows['cross_server'] += count
    assert sum(rows.values()) == int(w.route_totals[cursor].sum())
    return rows


def run(reference, case, output, capture_card0=False, ssm_vector=None, combine_tile_rows=0, num_layers=5,
        return_ready_order=False, index_prefix_merge=False, direct_combine_receive=False,
        dispatch_source_ready=False, mhc_split_k=False, expert_decoded_panels=False,
        fp8_dispatch=False, unicast_flight_overlap=False, index_full_scan_two_banks=False,
        moe_stripe_endpoints=False, moe_peer_return=False,
        index_hierarchical_topk=False, attention_wo_b_split_k=False, attention_moe_overlap=False,
        attention_owner_projection=False, moe_router_bank_tail=False, moe_arrival_tiles=False,
        moe_receiver_append=False, moe_shared_wave_overlap=False, moe_split_dispatch=False,
        index_implicit_positions=False, expert_up_panel_cache=False, moe_return_burst_payload_bytes=0,
        ssm_native_e8m0=None, moe_return_egress_sender=False, moe_return_source_sram=False,
        moe_return_sram_spill=False, index_score_keys=None, swa_verify_reuse=False,
        expert_mx_profile=None, expert_mx_ops='gate-up', moe_expert_wave_interleave=False,
        full_step=False, moe_adaptive_return_path=False, index_reuse_private_history=False,
        kv_split_compression_gate=False, index_query_overlap_compression=False, moe_early_expert_tile=False,
        engram_prefetch=False, moe_stream_return_tiles=False, moe_early_expert_index=False,
        moe_server_relay_dispatch=False, moe_coalesce_ready_returns=False, attention_row_multicast=False,
        moe_router_split_k=False, moe_router_die_local=False, index_prefetch_immutable=False,
        swa_prefetch_history=False, kv_compression_split_k=False, moe_shared_ready_combine=False,
        moe_return_prefetch_before_rx=False, moe_return_stripe_senders=False,
        moe_return_pair_ports=False, expert_prefetch_panel_weights=False, expert_balanced_columns=False,
        mhc_distributed_norm=False, attention_stream_kv_queries=False, tree_plan_cache_entries=0,
        mhc_carried_mix=False, engram_segment_wkv_input=False, moe_return_pair_hbm=False,
        moe_dispatch_pair_hbm=False, moe_dispatch_pair_store_hbm=False,index_early_prefix_score=False,
        moe_adaptive_dispatch_path=False, moe_separate_expert_staging=False,
        moe_replica_owner_server=False, hbm_pipeline_first_access=False, decode_layer_wave_handoff=False,
        attention_shifted_row_multicast=False, moe_return_two_sram_senders=False,
        decode_layer_wave_ready_bank=False, index_keep_prefix_tile=False,
        moe_return_source_retirement=False, moe_dispatch_four_way_hbm=False,
        moe_relay_duplicate_rows=False, moe_return_early_wave_priority=False,
        attention_selected_kv_cache=False, moe_return_ready_wave_priority=False,
        moe_return_dual_aux=False, engram_lookup_before_returns=False,
        moe_independent_server_ports=False, index_keep_query_pairs=False,
        moe_return_stream_sram_shards=False, moe_buffered_return_switch=False,
        moe_return_fill_link_gaps=False, attention_share_selected_kv_on_die=False,
        moe_split_dispatch_entry_only=False, hbm_concurrent_shares=False,
        engram_wave_handoff=False, index_mx_prefix=False, moe_elastic_return_switch=False,
        index_mx_query_window=None, moe_server_fabric_multicast=False, moe_return_head_gate=False,
        moe_dispatch_source_retirement=False, engram_lookup_before_dispatch=False,
        engram_lookup_sram_slots=False, moe_interleave_dispatch_return=False,
        moe_interleave_reserve_dispatch_slots=False, expert_pair_wait_us=0,
        moe_interleave_ready_experts=False, moe_return_focus_wave=False,
        index_prefix_before_returns=False, index_private_keys_from_append=False,
        expert_bf16_m16_tail=False, no_hbm=None, nohbm_expert_inbox=False, nohbm_shared_input=False,
        moe_balance_server_ports=False, nohbm_die_selected_kv=False,
        nohbm_direct_attention_reductions=False, nohbm_rightsize_workspace=False, nohbm_die_swa=False,
        nohbm_direct_index=False, nohbm_index_return_disjoint=False, nohbm_stripe_kv_history=False,
        nohbm_kv_fill_fanout=False, nohbm_engram_projection_sram=False, nohbm_coalesced_output=False,
        nohbm_expanded_kv_waves=0, nohbm_compact_expanded_kv=False, nohbm_return_inbox=False,
        nohbm_die_output_reduce=False, nohbm_engram_coalesced_input=False,
        nohbm_balance_kv_history_banks=False, nohbm_replicate_l2_kv=False,
        nohbm_early_selected_kv=False, nohbm_engram_row_trace=None, moe_return_single_wave_packets=False,
        nohbm_engram_hot_rows=None, nohbm_engram_input_slots=1, nohbm_engram_source_multicast=False,
        nohbm_engram_segmented_multicast=False, nohbm_return_mxfp8=False, nohbm_return_mxfp8_shards=False,
        nohbm_return_inbox_early=False, nohbm_index_mx_tail=False, nohbm_index_early_exchange=False,
        nohbm_read_retained_kv_in_place=False, nohbm_l2_body_replicas_only=False,
        nohbm_return_unpack_on_bank=False, nohbm_archive_inactive_kv=False,
        nohbm_direct_dispatch_window_rows=0, nohbm_index_query_multicast=False,
        nohbm_wo_b_column_shards=(), nohbm_qa_multicast=False, nohbm_qa_distributed=False,
        nohbm_index_incremental_topk=False, nohbm_expanded_kv_wave_ids=(),
        nohbm_l2_cold_prefix_rows=0, nohbm_l2_restore_layer=0,
        nohbm_expert_activation_multicast=False, nohbm_l2_query_pipeline=False,
        nohbm_l2_direct_owner_gather=False, nohbm_l2_share_expansion=False, nohbm_weight_staging_bytes=None,
        nohbm_reused_kv_query_pipeline=False, nohbm_engram_project_before_returns=False,
        nohbm_wo_b_l2_die_k=False, nohbm_l2_retained_in_place=False, nohbm_l2_share_expansion_rows=512,
        nohbm_expert_a_prefetch=False, nohbm_expert_down_m16_tail=False,
        nohbm_prefetch_shared_combine=False, nohbm_per_core_weight_staging=False,
        nohbm_kv_reuse_engram_sram=False, nohbm_l2_split_qk=False, nohbm_l2_early_current_kv=False,
        nohbm_l2_gather_rows=512, nohbm_die_expand_swa=False, nohbm_index_topk_per_die=False,
        nohbm_l2_restore_chunk_rows=4096, nohbm_l2_restore_after_engram_waves=None,
        nohbm_l2_restore_pages_per_io=1, tail_capture_cards=(), nohbm_l2_restore_defer_replicas=False,
        probe_attention=False, layer_weight_reuse=False, early_qb=False, full_placement=False,
        reuse_index_groups=False, ring_multicast=False, short_index_merge=False,
        draft_panels=False, draft_ring=False, probe_draft=False,
        candidate_banks=False, later_kv_fanout=False, early_up_reuse=False,
        candidate_replicas=False,candidate_prefetch=False,overlap_queries=False,probe_candidates=False,pin_kv_layout=False,
        prefetch_weights=False,probe_window=None,weight_chunk_bytes=0,kv_handoff=None,
        stream_expert_inputs=False,expert_unpack_rows=0,
        prefetch_late_weights=False,independent_weight_packets=False,die_projection_layers=(),
        draft_weight_prefetch=False,target_expert_a_prefetch=False,
        refresh_kv_pipeline=False,request_rings=False,reuse_ring_late=False,draft_ring_late=False,die_io_full_mesh=False,deepinfer_expert_fp8=None,port_gbps=None,pe_model=None):
    if die_io_full_mesh and no_hbm is None:
        raise ValueError('die I/O full mesh requires no HBM')
    if draft_weight_prefetch and not (full_step and draft_panels and layer_weight_reuse
                                      and weight_chunk_bytes and (probe_draft or not (probe_attention or probe_window or probe_candidates))):
        raise ValueError('draft prefetch requires the full draft path and packetized layer staging')
    if die_projection_layers and not (no_hbm and attention_wo_b_split_k and attention_owner_projection
            and nohbm_coalesced_output and not nohbm_die_output_reduce and (full_step or full_placement)
            and set(die_projection_layers)<=set(range(5,43))-set(nohbm_wo_b_column_shards)):
        raise ValueError('die projection requires distinct layers 5-42 and coalesced owner reduction')
    if independent_weight_packets and not prefetch_late_weights:
        raise ValueError('independent packets require --prefetch-late-weights')
    if prefetch_late_weights and not prefetch_weights:
        raise ValueError('late or per-core prefetch requires --prefetch-weights')
    if expert_unpack_rows and (not stream_expert_inputs or expert_unpack_rows not in (4,8,16)):
        raise ValueError('expert row chunks require streamed inputs and a 4, 8 or 16 row conversion')
    if stream_expert_inputs and not (no_hbm and fp8_dispatch and moe_receiver_append
            and nohbm_expert_inbox and expert_decoded_panels and not moe_separate_expert_staging
            and not expert_mx_profile and not moe_expert_wave_interleave and case=='matmul'):
        raise ValueError('expert input streaming needs the no-HBM analytical panel path and FP8 inboxes')
    if kv_handoff and not (no_hbm and reuse_index_groups and ring_multicast and not nohbm_die_expand_swa):
        raise ValueError('early KV bank release requires packed sliding windows and versioned KV')
    if weight_chunk_bytes and not (layer_weight_reuse and weight_chunk_bytes>0):
        raise ValueError('packetized weight movement requires per-layer weight staging')
    if probe_window and (not full_step or not reuse_index_groups or not layer_weight_reuse
                         or probe_draft or probe_candidates or probe_attention):
        raise ValueError('target window needs a full-layout versioned no-HBM workload')
    if probe_window:
        from tools.probe_attention import validate_window
        validate_window(*probe_window)
    if prefetch_weights and not (layer_weight_reuse and moe_router_split_k and full_step and not probe_attention
                                 and not probe_draft and weight_chunk_bytes):
        raise ValueError('weight prefetch requires packet transfers, split router and continuous target layers')
    if pin_kv_layout and not nohbm_kv_reuse_engram_sram:
        raise ValueError('fixed placement needs shared projection SRAM')
    if probe_candidates and (not full_step or not candidate_banks or probe_attention or probe_draft):
        raise ValueError('candidate replay requires a full layout with candidate banks and no other probe')
    if overlap_queries and (early_qb or not candidate_banks):
        raise ValueError('selective query overlap requires candidate banks and disables blanket early Q_b')
    if (candidate_replicas or candidate_prefetch) and not (candidate_banks and index_full_scan_two_banks
            and nohbm_rightsize_workspace and not nohbm_archive_inactive_kv and (full_step or full_placement)):
        raise ValueError('candidate gather requires full B64 layout and direct two-bank scans')
    if early_up_reuse and not (no_hbm and expert_up_panel_cache and moe_early_expert_tile
                               and expert_mx_profile is None and expert_decoded_panels):
        raise ValueError('early up reuse needs a dedicated up cache and early expert tiles')
    if refresh_kv_pipeline and not (later_kv_fanout and candidate_banks and attention_stream_kv_queries
                                    and index_full_scan_two_banks and nohbm_die_selected_kv and ring_multicast):
        raise ValueError('KV refresh requires two-query scans, candidate banks, die storage, fanout and rings')
    if request_rings and not (reuse_index_groups and ring_multicast):
        raise ValueError('per-request multicast requires retained selections and rings')
    if reuse_ring_late and not (reuse_index_groups and ring_multicast and not nohbm_die_expand_swa):
        raise ValueError('front scheduling requires a packed history ring')
    if draft_ring_late and not draft_ring:
        raise ValueError('late draft scheduling requires a draft ring')
    if later_kv_fanout and not reuse_index_groups:
        raise ValueError('later fanout requires index group reuse')
    if candidate_banks and not (short_index_merge and decode_layer_wave_handoff and moe_return_source_sram
                                and moe_early_expert_index and swa_prefetch_history):
        raise ValueError('candidate banks require short merge and disjoint wave, return and early expert staging')
    if draft_panels and not (no_hbm and case=='matmul' and expert_decoded_panels
            and expert_mx_profile is None and nohbm_expert_inbox):
        raise ValueError('draft panels need no-HBM analytical panel matmul, decoded panels and expert inboxes')
    if draft_ring and not (no_hbm and ring_multicast and not nohbm_archive_inactive_kv):
        raise ValueError('draft multicast needs all 43 resident rings and ring multicast')
    if probe_draft and (not full_step or no_hbm is None or probe_attention):
        raise ValueError('draft probe needs the full no-HBM layout and all draft routes')
    if short_index_merge and not (no_hbm and nohbm_direct_index and index_hierarchical_topk and index_prefix_merge):
        raise ValueError('short index requires hierarchical direct reduction and private keys')
    if reuse_index_groups and not (no_hbm and nohbm_early_selected_kv and nohbm_compact_expanded_kv
            and not nohbm_kv_fill_fanout and not nohbm_read_retained_kv_in_place):
        raise ValueError('index group reuse needs separate compact and die-local buffers')
    if ring_multicast and not (no_hbm and nohbm_die_swa and swa_prefetch_history):
        raise ValueError('ring multicast needs the full SWA snapshot')
    if probe_attention and (not full_step or no_hbm is None):
        raise ValueError('attention probe needs the full no-HBM layout')
    if full_placement and (no_hbm is None or nohbm_archive_inactive_kv):
        raise ValueError('full placement requires full history')
    if layer_weight_reuse and not (no_hbm and nohbm_per_core_weight_staging):
        raise ValueError('layer weight reuse needs no HBM and per-core staging')
    if early_qb and no_hbm is None:
        raise ValueError('early Q projection requires no HBM')
    if tail_capture_cards and (not capture_card0 or full_step or len(tail_capture_cards) != num_layers
                               or any(not 0 <= card < 64 for card in tail_capture_cards)):
        raise ValueError('tail capture needs one card per layer in addition to the normal capture')
    raw = reference.read_bytes()
    frozen = json.loads(raw)
    h = frozen['hardware']
    assert (frozen['batch_total'],frozen['pipeline_policy'],frozen['scheduling_policy'],
            h['comm_slots'],h['warmup_iterations']) == (4096,'expert_streaming','gap_backfill',8,0)
    h = dict(h,expert_matmul={'baseline':'legacy','acc':'acc','matmul':'panel'}[case])
    if tree_plan_cache_entries:
        if tree_plan_cache_entries<0:
            raise ValueError('tree plan cache size must be nonnegative')
        h['tree_plan_cache_entries']=tree_plan_cache_entries
    if combine_tile_rows:
        h['combine_tile_rows']=combine_tile_rows
    if attention_row_multicast:
        h['attention_row_multicast'] = True
    if attention_shifted_row_multicast:
        if not attention_row_multicast:
            raise ValueError('shifted broadcasts require Attention row multicast')
        h['attention_shifted_row_multicast'] = True
    if moe_router_split_k:
        if not attention_moe_overlap or not attention_owner_projection:
            raise ValueError('split router requires attention-to-MoE overlap and owner projection')
        h['moe_router_split_k'] = True
    if moe_router_die_local:
        if not moe_router_split_k:
            raise ValueError('Die-local router placement requires split K')
        h['moe_router_die_local'] = True
    if return_ready_order:
        h['return_ready_order']=True
    if index_prefix_merge:
        h['index_prefix_merge']=True
    if direct_combine_receive:
        h['direct_combine_receive']=True
    if dispatch_source_ready:
        h['dispatch_source_ready']=True
    if mhc_split_k:
        h['mhc_split_k']=True
    if mhc_distributed_norm:
        if not (mhc_split_k and attention_moe_overlap):
            raise ValueError('distributed mHC normalization needs split-K and the attention bank layout')
        h['mhc_distributed_norm']=True
    if mhc_carried_mix:
        if not mhc_distributed_norm:
            raise ValueError('carried mHC requires distributed mHC coefficients')
        h['mhc_carried_mix']=True
    if expert_decoded_panels:
        h['expert_decoded_panels']=True
    if nohbm_expert_activation_multicast and (no_hbm is None or case!='matmul'
            or not expert_decoded_panels):
        raise ValueError('expert activation multicast requires no HBM and decoded-panel staging')
    if (nohbm_expert_a_prefetch or target_expert_a_prefetch) and (
            no_hbm is None or case!='matmul' or expert_mx_profile is not None):
        raise ValueError('expert activation panel prefetch requires the no-HBM analytical panel path')
    if expert_up_panel_cache:
        h['expert_up_panel_cache']=True
    if expert_prefetch_panel_weights:
        if case != 'matmul':
            raise ValueError('expert weight prefetch requires panel matmul')
        h['expert_prefetch_panel_weights']=True
    if expert_pair_wait_us:
        if case!='matmul' or not 0 < expert_pair_wait_us <= 32:
            raise ValueError('expert pair wait must be in (0,32] µs with panel matmul')
        h['expert_pair_wait_ticks'] = expert_pair_wait_us*66_000
    if expert_bf16_m16_tail:
        if case!='matmul' or expert_mx_profile is not None:
            raise ValueError('M16 tail experiment requires the analytical panel path')
        h['expert_bf16_m16_tail'] = True
    if nohbm_expert_down_m16_tail:
        if no_hbm is None or case!='matmul' or expert_mx_profile is not None:
            raise ValueError('M16 down tail requires the no-HBM analytical panel path')
        h['nohbm_expert_down_m16_tail'] = True
    if expert_balanced_columns:
        if case != 'matmul':
            raise ValueError('balanced routed expert columns require panel matmul')
        h['expert_balanced_columns']=True
    if fp8_dispatch:
        h['fp8_dispatch']=True
    if unicast_flight_overlap:
        h['unicast_flight_overlap']=True
    if index_full_scan_two_banks:
        h['index_full_scan_two_banks']=True
    if index_reuse_private_history:
        h['index_reuse_private_history']=True
    if kv_split_compression_gate:
        h['kv_split_compression_gate']=True
    if kv_compression_split_k:
        h['kv_compression_split_k']=True
    if moe_shared_ready_combine:
        if not attention_moe_overlap or not moe_shared_wave_overlap:
            raise ValueError('ready shared combine requires attention overlap and shared expert waves')
        h['moe_shared_ready_combine']=True
    if moe_return_prefetch_before_rx:
        if not moe_peer_return:
            raise ValueError('return prefetch requires peer return')
        h['moe_return_prefetch_before_rx']=True
    if moe_return_stripe_senders:
        if not moe_peer_return:
            raise ValueError('striped senders require peer return')
        h['moe_return_stripe_senders']=True
    if moe_return_pair_ports:
        if not moe_adaptive_return_path:
            raise ValueError('independent port selection requires adaptive return paths')
        h['moe_return_pair_ports']=True
    if index_query_overlap_compression:
        if not index_full_scan_two_banks:
            raise ValueError('index query overlap requires the banked full-scan index path')
        h['index_query_overlap_compression']=True
    if engram_prefetch:
        if not attention_moe_overlap or num_layers < 2 and not full_step:
            raise ValueError('Engram prefetch requires attention-to-MoE overlap and the Engram consumer layer')
        h['engram_prefetch'] = True
    if engram_segment_wkv_input:
        if not engram_prefetch:
            raise ValueError('segmented Engram input requires --engram-prefetch')
        h['engram_segment_wkv_input'] = True
    if engram_lookup_before_returns:
        if not engram_prefetch:
            raise ValueError('early Engram lookup requires Engram prefetch')
        h['engram_lookup_before_returns'] = True
    if engram_lookup_before_dispatch:
        if not engram_prefetch or engram_lookup_before_returns:
            raise ValueError('dispatch-priority Engram lookup requires one prefetch submission stage')
        h['engram_lookup_before_dispatch'] = True
    if engram_lookup_sram_slots:
        if not engram_prefetch:
            raise ValueError('Engram lookup SRAM slots require Engram prefetch')
        h['engram_lookup_sram_slots'] = True
    if moe_early_expert_index:
        if not moe_early_expert_tile:
            raise ValueError('index-layer early experts require the early expert tile path')
        h['moe_early_expert_index'] = True
    if moe_separate_expert_staging:
        if not (attention_moe_overlap and moe_receiver_append and expert_decoded_panels and moe_return_sram_spill):
            raise ValueError('separate expert staging requires streamed panel experts with SRAM return spill')
        h['moe_separate_expert_staging'] = True
    if moe_early_expert_tile:
        if not attention_moe_overlap:
            raise ValueError('early expert tile requires attention-to-MoE overlap')
        h['moe_early_expert_tile'] = True
    if moe_stripe_endpoints:
        h['moe_stripe_endpoints']=True
    if moe_peer_return:
        h['moe_peer_return'] = True
        h.setdefault('combine_tile_rows', 32)
    if moe_adaptive_return_path:
        if not moe_peer_return or h['network_topology']!='server8_mesh_router':
            raise ValueError('adaptive return paths require peer returns on the eight-port server topology')
        h['moe_adaptive_return_path'] = True
    if moe_adaptive_dispatch_path:
        if h['network_topology']!='server8_mesh_router':
            raise ValueError('adaptive dispatch requires the eight-port server topology')
        h['moe_adaptive_dispatch_path'] = True
    if moe_independent_server_ports:
        if not (moe_adaptive_dispatch_path or moe_adaptive_return_path) or moe_return_pair_ports:
            raise ValueError('independent server ports require adaptive routing and supersede local pair selection')
        h['moe_independent_server_ports'] = True
    if moe_balance_server_ports:
        if not moe_independent_server_ports:
            raise ValueError('server port load balancing requires independent TX/RX port selection')
        h['moe_balance_server_ports'] = True
    if moe_replica_owner_server:
        h['moe_replica_owner_server'] = True
    if hbm_pipeline_first_access:
        if h.get('hbm_connection_model')!='direct_per_core_sram':
            raise ValueError('HBM first-access pipeline requires direct SRAM endpoints')
        h['hbm_pipeline_first_access'] = True
    if hbm_concurrent_shares:
        if not hbm_pipeline_first_access:
            raise ValueError('concurrent HBM shares require the first-access pipeline')
        h['hbm_concurrent_shares'] = True
    if decode_layer_wave_handoff:
        if not attention_moe_overlap:
            raise ValueError('decode wave handoff requires Attention/MoE overlap')
        h['decode_layer_wave_handoff'] = True
    if engram_wave_handoff:
        if not (engram_prefetch and decode_layer_wave_handoff):
            raise ValueError('Engram wave handoff requires prefetched Engram and decode-layer handoff')
        h['engram_wave_handoff'] = True
    if decode_layer_wave_ready_bank:
        if not decode_layer_wave_handoff:
            raise ValueError('ready-bank selection requires decode wave handoff')
        h['decode_layer_wave_ready_bank'] = True
    if moe_stream_return_tiles:
        if not moe_peer_return or not return_ready_order:
            raise ValueError('streamed return tiles require ready-order peer returns')
        h['moe_stream_return_tiles'] = True
    if moe_coalesce_ready_returns:
        if not moe_peer_return or not return_ready_order:
            raise ValueError('return coalescing requires ready-order peer returns')
        h['moe_coalesce_ready_returns'] = True
    if moe_return_pair_hbm:
        if not (moe_peer_return and return_ready_order and moe_stripe_endpoints) or moe_coalesce_ready_returns:
            raise ValueError('paired HBM commits require ready-order striped peer returns without packet coalescing')
        h['moe_return_pair_hbm'] = True
    if moe_return_two_sram_senders:
        if not (moe_peer_return and return_ready_order and moe_return_source_sram):
            raise ValueError('two SRAM senders require ready-order peer returns and retained outputs')
        h['moe_return_two_sram_senders'] = True
    if moe_dispatch_pair_hbm:
        if not (attention_moe_overlap and moe_stripe_endpoints) or (
                moe_server_relay_dispatch and not moe_relay_duplicate_rows):
            raise ValueError('paired dispatch reads require attention overlap and striped non-relayed dispatch')
        h['moe_dispatch_pair_hbm'] = True
    if moe_dispatch_four_way_hbm:
        if not moe_dispatch_pair_hbm or moe_dispatch_pair_store_hbm:
            raise ValueError('four-way dispatch reads require paired reads without joint stores')
        h['moe_dispatch_four_way_hbm'] = True
    if moe_dispatch_pair_store_hbm:
        if not moe_dispatch_pair_hbm:
            raise ValueError('paired dispatch stores require --moe-dispatch-pair-hbm')
        h['moe_dispatch_pair_store_hbm'] = True
    if moe_server_relay_dispatch:
        if not attention_moe_overlap or not moe_receiver_append:
            raise ValueError('server relay requires attention-to-MoE overlap and receiver append')
        h['moe_server_relay_dispatch'] = True
    if moe_relay_duplicate_rows:
        if not moe_server_relay_dispatch:
            raise ValueError('duplicate-only relay requires --moe-server-relay-dispatch')
        h['moe_relay_duplicate_rows'] = True
    if moe_server_fabric_multicast:
        if not (moe_relay_duplicate_rows and unicast_flight_overlap
                and h['network_topology']=='server8_mesh_router'):
            raise ValueError('fabric multicast requires duplicate-only selection and the server mesh')
        h['moe_server_fabric_multicast'] = True
    if moe_return_burst_payload_bytes:
        if not moe_peer_return:
            raise ValueError('return bursts require --moe-peer-return')
        h['moe_return_burst_payload_bytes'] = moe_return_burst_payload_bytes
    if moe_buffered_return_switch:
        burst_flits = (moe_return_burst_payload_bytes+h['payload_flit_bytes']-1)//h['payload_flit_bytes']
        if not (moe_peer_return and moe_adaptive_return_path and h['network_topology']=='server8_mesh_router'
                and 0<burst_flits<=h['router_credit_flits']):
            raise ValueError('buffered returns require adaptive server routing and bursts within one ingress credit pool')
        h['moe_buffered_return_switch'] = True
    if moe_elastic_return_switch:
        if not (moe_peer_return and moe_adaptive_return_path and unicast_flight_overlap
                and moe_return_burst_payload_bytes and h['network_topology']=='server8_mesh_router'):
            raise ValueError('elastic returns require adaptive cross-server routing and finite cut-through bursts')
        if moe_buffered_return_switch or moe_return_fill_link_gaps:
            raise ValueError('elastic returns require the original circuit as their fallback')
        h['moe_elastic_return_switch'] = True
    if moe_return_head_gate:
        if not moe_elastic_return_switch or any((moe_return_pair_hbm,moe_return_dual_aux,
                moe_return_two_sram_senders,moe_coalesce_ready_returns)):
            raise ValueError('receiver head gating requires single-receiver adaptive elastic returns')
        h['moe_return_head_gate'] = True
    if moe_return_fill_link_gaps:
        if not (moe_adaptive_return_path and unicast_flight_overlap) or moe_buffered_return_switch:
            raise ValueError('gap splitting requires adaptive cut-through peer returns')
        h['moe_return_fill_link_gaps'] = True
    if attention_share_selected_kv_on_die:
        if not attention_selected_kv_cache:
            raise ValueError('Die-local selected KV sharing requires the widened selected KV cache')
        h['attention_share_selected_kv_on_die'] = True
    if moe_return_egress_sender:
        if not moe_peer_return:
            raise ValueError('egress sender selection requires --moe-peer-return')
        h['moe_return_egress_sender'] = True
    if moe_return_source_sram:
        if not attention_moe_overlap or not expert_decoded_panels:
            raise ValueError('SRAM output return requires --attention-moe-overlap and --expert-decoded-panels')
        h['moe_return_source_sram'] = True
    if moe_return_stream_sram_shards:
        if not moe_return_source_sram:
            raise ValueError('streaming SRAM shards requires retained expert outputs')
        h['moe_return_stream_sram_shards'] = True
    if moe_return_sram_spill:
        if not moe_return_source_sram:
            raise ValueError('partial SRAM retention requires --moe-return-source-sram')
        h['moe_return_sram_spill'] = True
    if moe_expert_wave_interleave:
        if case!='matmul':
            raise ValueError('expert wave interleave requires panel matmul')
        h['moe_expert_wave_interleave'] = True
    if moe_interleave_dispatch_return or moe_interleave_ready_experts:
        if not (attention_moe_overlap and moe_receiver_append and moe_peer_return and return_ready_order):
            raise ValueError('interleaved dispatch and return needs streamed attention, append, and ordered peer returns')
        if moe_interleave_dispatch_return and moe_interleave_ready_experts:
            raise ValueError('select one strategy for interleaving dispatch and return')
        h['moe_interleave_dispatch_return' if moe_interleave_dispatch_return else 'moe_interleave_ready_experts'] = True
    if moe_interleave_reserve_dispatch_slots:
        if not (moe_interleave_dispatch_return or moe_interleave_ready_experts) or h['comm_slots']<2:
            raise ValueError('reserve dispatch slots only when interleaving with multiple communication slots')
        h['moe_interleave_reserve_dispatch_slots'] = True
    if index_hierarchical_topk:
        h['index_hierarchical_topk'] = True
    if index_implicit_positions:
        h['index_implicit_positions'] = True
    if index_score_keys:
        if not index_full_scan_two_banks or not index_hierarchical_topk:
            raise ValueError('tiled index score requires the banked hierarchical index path')
        h['index_score_keys'] = index_score_keys
    if swa_verify_reuse:
        h['swa_verify_reuse'] = True
    if swa_prefetch_history:
        h['swa_prefetch_history'] = True
    if attention_stream_kv_queries:
        h['attention_stream_kv_queries'] = True
    if attention_selected_kv_cache:
        if not (attention_moe_overlap and attention_stream_kv_queries):
            raise ValueError('selected KV cache requires the banked attention path and per-query KV streaming')
        h['attention_selected_kv_cache'] = True
    if index_prefetch_immutable:
        h['index_prefetch_immutable'] = True
    if index_early_prefix_score:
        if not (index_prefetch_immutable and index_query_overlap_compression):
            raise ValueError('early prefix score requires immutable prefix prefetch and query overlap')
        h['index_early_prefix_score'] = True
    if index_keep_prefix_tile:
        if not index_early_prefix_score:
            raise ValueError('prefix tile retention requires the early prefix score path')
        h['index_keep_prefix_tile'] = True
    if index_keep_query_pairs:
        if not index_keep_prefix_tile:
            raise ValueError('paired query residency requires resident immutable prefix keys')
        h['index_keep_query_pairs'] = True
    if index_mx_prefix:
        h['index_mx_prefix'] = True
        h['index_mx_query_window'] = index_mx_query_window or 4
    elif index_mx_query_window is not None:
        raise ValueError('MX query window requires MX prefix scoring')
    if moe_return_source_retirement:
        if not moe_peer_return:
            raise ValueError('source slot retirement requires peer return')
        h['moe_return_source_retirement'] = True
    if moe_dispatch_source_retirement:
        if not (attention_moe_overlap and unicast_flight_overlap):
            raise ValueError('dispatch source retirement requires streamed unicast dispatch')
        h['moe_dispatch_source_retirement'] = True
    if moe_return_early_wave_priority:
        if (not (moe_peer_return and return_ready_order and decode_layer_wave_handoff)
                or moe_coalesce_ready_returns or moe_return_pair_hbm):
            raise ValueError('early-wave priority requires ready-order peer returns and the wave handoff')
        h['moe_return_early_wave_priority'] = True
    if moe_return_ready_wave_priority:
        if not moe_return_early_wave_priority:
            raise ValueError('ready-wave selection requires early-wave return priority')
        h['moe_return_ready_wave_priority'] = True
    if moe_return_focus_wave:
        if not moe_return_ready_wave_priority:
            raise ValueError('first-wave focus requires ready-wave return priority')
        h['moe_return_focus_wave'] = True
    if moe_return_single_wave_packets:
        if not (moe_stream_return_tiles and moe_return_ready_wave_priority):
            raise ValueError('single-wave packets require streamed returns and ready-wave priority')
        h['moe_return_single_wave_packets'] = True
    if index_prefix_before_returns:
        if not (attention_moe_overlap and decode_layer_wave_handoff and index_prefetch_immutable
                and moe_shared_wave_overlap):
            raise ValueError('previous-layer prefix prefetch requires disjoint combine and shared expert storage')
        h['index_prefix_before_returns'] = True
    if index_private_keys_from_append:
        if not (index_prefetch_immutable and index_query_overlap_compression and index_reuse_private_history):
            raise ValueError('independent private index keys require prefix prefetch and per-request history')
        h['index_private_keys_from_append'] = True
    if moe_return_dual_aux:
        if not moe_peer_return:
            raise ValueError('dual AUX receive requires peer return')
        h['moe_return_dual_aux'] = True
    if attention_wo_b_split_k:
        h['attention_wo_b_split_k'] = True
    if attention_owner_projection:
        h['attention_owner_projection'] = True
    if moe_receiver_append:
        if not attention_moe_overlap or moe_arrival_tiles:
            raise ValueError('receiver append requires --attention-moe-overlap and its own inbox layout')
        h['moe_receiver_append'] = True
    if moe_shared_wave_overlap:
        if not attention_moe_overlap:
            raise ValueError('shared expert wave overlap requires --attention-moe-overlap')
        h['moe_shared_wave_overlap'] = True
    if moe_split_dispatch:
        if not moe_receiver_append:
            raise ValueError('split dispatch requires --moe-receiver-append')
        h['moe_split_dispatch'] = True
    if moe_split_dispatch_entry_only:
        if not moe_split_dispatch:
            raise ValueError('entry-only selection requires split dispatch')
        h['moe_split_dispatch_entry_only'] = True
    if moe_arrival_tiles:
        if not attention_moe_overlap:
            raise ValueError('arrival-ordered expert tiles require --attention-moe-overlap')
        h['moe_arrival_tiles'] = True
    if moe_router_bank_tail:
        if not attention_moe_overlap:
            raise ValueError('router bank tails require --attention-moe-overlap')
        h['moe_router_bank_tail'] = True
    if attention_moe_overlap:
        if not moe_peer_return:
            raise ValueError('attention-to-MoE overlap requires --moe-peer-return')
        h['attention_moe_overlap'] = True
    if ssm_vector is not None:
        probe_bytes = ssm_vector.read_bytes()
        probe = json.loads(probe_bytes)
        cases = probe['cases']
        assert case=='matmul' and probe['fp32_scales_preexpanded']
        assert all(cases[fmt+'_1pe']['functional_single_pe_exact'] for fmt in ('fp4','fp8'))
        h['ssm_vector'] = dict(pes=4,tile_elements=probe['elements_per_tile'],
                               fp4_cycles=max(max(x) for x in cases['fp4_4pe']['chain_cycles_by_pe']),
                               fp8_cycles=max(max(x) for x in cases['fp8_4pe']['chain_cycles_by_pe']),
                               cast_cycles=max(row[2] for fmt in ('fp4','fp8') for row in cases[fmt+'_4pe']['stage_cycles']),
                               probe_sha256=hashlib.sha256(probe_bytes).hexdigest(),
                               ssm_revision=probe['ssm_revision'],gfsim_sha256=probe['gfsim_sha256'])
    if ssm_native_e8m0 is not None:
        native_bytes = ssm_native_e8m0.read_bytes()
        native = json.loads(native_bytes)
        if (ssm_vector is None or not native['weights_and_scales_prepacked']
                or native['scale_block_elements'] != 32 or native['tile_shape'] != [32,32]):
            raise ValueError('native E8M0 requires the same local Tile vector calibration')
        cfg = h['ssm_vector']
        for field in ('tile_elements','ssm_revision','gfsim_sha256'):
            if native[field] != cfg[field]:
                raise ValueError('native E8M0 probe mismatch for '+field)
        for fmt in ('fp4','fp8'):
            single,group = (native['cases'][f'{fmt}_{p}pe'] for p in (1,4))
            if not single['functional_single_pe_exact'] or group.get('timing_outputs_exact') != cfg['pes']:
                raise ValueError('native E8M0 probe must match the output on every configured PE')
            assert group['retired_vector_blocks'] == 4*len(group['chain_samples'])
            cfg[f'native_{fmt}_e8m0_cycles'] = max(x['cycles'] for x in group['chain_samples'])
        cfg['native_e8m0_probe_sha256'] = hashlib.sha256(native_bytes).hexdigest()
    if deepinfer_expert_fp8 is not None:
        if not (case=='matmul' and no_hbm and fp8_dispatch and nohbm_expert_inbox
                and expert_decoded_panels and stream_expert_inputs and nohbm_expert_activation_multicast
                and expert_mx_profile is None and ssm_vector and (not full_step or draft_panels)):
            raise ValueError('FP8 routed experts require streamed no-HBM panels and activation multicast')
        fp8_probe_bytes = deepinfer_expert_fp8.read_bytes()
        conversion = json.loads(fp8_probe_bytes)
        if (conversion['clock_hz']!=h['core_hz'] or conversion['convert_elements']!=1024
                or conversion['convert_fp4_fp8_cycles']<=0):
            raise ValueError('incompatible FP4 to FP8 vector calibration')
        # Leave the generic (non-routed) FP4 operator settings unchanged.
        h['routed_expert_fp8'] = dict(projections=['gate','up','down'], storage='mxfp4',
            lhs='mxfp8', rhs='mxfp8', accumulator='fp32', output='bf16', scale_block=32,
            convert_elements=conversion['convert_elements'], convert_cycles=conversion['convert_fp4_fp8_cycles'],
            probe_sha256=hashlib.sha256(fp8_probe_bytes).hexdigest(), quant_ops_per_element=6,
            cube_model='configured FP8 peak and efficiency with existing K128 launch and M16 tail')
    if expert_mx_profile is not None:
        mx_bytes = expert_mx_profile.read_bytes()
        mx = json.loads(mx_bytes)
        if (case!='matmul' or not fp8_dispatch or ssm_vector is None or mx['clock_hz']!=h['core_hz']
                or mx['accumulator'] not in ('explicit_vec_fp32','cube_cell_fp32') or not mx['full_k_validated']
                or mx['validated_k']!=5120):
            raise ValueError('expert MX requires the validated 5120-wide native chain and matching clock')
        if mx['schema_version']==2 and mx.get('operand_format')=='packed_e2m1_n8':
            if expert_mx_ops!='gate-up':
                raise ValueError('packed expert MX requires both gate and up to consume MXFP8 activation')
            if mx['accumulator']=='cube_cell_fp32' and (
                    type(mx.get('cellreg_bytes_per_pe')) is not int or mx['cellreg_bytes_per_pe']<=0):
                raise ValueError('packed Cube accumulation requires a calibrated CellReg budget')
            if mx.get('gate_up_shared_a') and mx['accumulator']!='cube_cell_fp32':
                raise ValueError('shared-A gate/up requires Cube CellReg accumulation')
            accumulate = 'cube_accumulate_cycles' if mx['accumulator']=='cube_cell_fp32' else 'vec_add_cycles'
            for width in (16,32,64):
                timing = mx.get('widths',{}).get(str(width),{})
                if (timing.get('shape')!=[32,width,512] or any(
                        type(timing.get(key)) is not int or timing[key]<=0
                        for key in ('cube_cycles',accumulate,'a_fill_cycles','b_fill_cycles'))):
                    raise ValueError(f'packed expert MX requires valid timings for width {width}')
        elif (mx['schema_version']!=1 or mx['accumulator']!='explicit_vec_fp32'
              or mx['tile_shape']!=[32,32,512] or mx['valid_rows']>=32):
            raise ValueError('unsupported expert MX profile')
        h['expert_mx_ops'] = expert_mx_ops
        h['expert_mx_profile'] = dict(mx,sha256=hashlib.sha256(mx_bytes).hexdigest())
        if no_hbm is not None and (mx.get('operand_format')!='packed_e2m1_n8'
                or mx['accumulator']!='cube_cell_fp32' or not nohbm_expert_inbox):
            raise ValueError('no-HBM native expert MX requires packed FP4, Cube accumulation and local inboxes')
    model = json.loads((ROOT/'configs/comparison/model.json').read_text())
    if nohbm_expert_inbox and (no_hbm is None or not moe_receiver_append or moe_dispatch_pair_store_hbm):
        raise ValueError('local expert inbox requires no HBM and individual receiver append commits')
    if nohbm_shared_input and (no_hbm is None or not moe_shared_wave_overlap):
        raise ValueError('local shared input buffer requires no HBM and independent shared waves')
    if nohbm_die_selected_kv and no_hbm is None:
        raise ValueError('die-local selected KV staging requires no HBM')
    if nohbm_stripe_kv_history and no_hbm is None:
        raise ValueError('striped KV history requires no HBM')
    if nohbm_balance_kv_history_banks and not nohbm_stripe_kv_history:
        raise ValueError('balanced KV bank order requires the four-die striped history')
    if nohbm_kv_fill_fanout and (no_hbm is None or not nohbm_die_selected_kv):
        raise ValueError('first-fill fanout requires no HBM and die-local selected KV')
    if nohbm_replicate_l2_kv and (no_hbm is None or not nohbm_die_selected_kv or nohbm_kv_fill_fanout
                                 or nohbm_expanded_kv_waves and not nohbm_compact_expanded_kv):
        raise ValueError('L2 replicas require die-local gathers and compact placement of any expanded KV waves')
    if nohbm_engram_projection_sram and (no_hbm is None or not engram_wave_handoff):
        raise ValueError('dedicated Engram projection SRAM requires no HBM and Engram waves')
    if nohbm_engram_coalesced_input and not nohbm_engram_projection_sram:
        raise ValueError('coalesced Engram input requires dedicated projection SRAM')
    if nohbm_engram_source_multicast and not nohbm_engram_coalesced_input:
        raise ValueError('per-source Engram multicast requires coalesced input')
    if nohbm_engram_segmented_multicast and (not nohbm_engram_coalesced_input or nohbm_engram_source_multicast):
        raise ValueError('segmented Engram multicast requires coalesced input without per-source whole trees')
    if nohbm_engram_input_slots != 1 and (not nohbm_engram_coalesced_input
                                         or not 2 <= nohbm_engram_input_slots <= 8):
        raise ValueError('multiple Engram input slots require coalesced input and at most eight slots')
    if nohbm_expanded_kv_waves and (no_hbm is None or not nohbm_die_selected_kv or
                                  not attention_stream_kv_queries or not 1 <= nohbm_expanded_kv_waves <= 8):
        raise ValueError('expanded KV needs no HBM, die-local packed KV, and one to eight resident waves')
    if nohbm_compact_expanded_kv and not nohbm_expanded_kv_waves:
        raise ValueError('compact placement requires resident expanded KV waves')
    if nohbm_kv_reuse_engram_sram:
        if not (no_hbm and num_layers==5 and nohbm_compact_expanded_kv
                and nohbm_l2_query_pipeline and nohbm_engram_projection_sram
                and (not nohbm_expanded_kv_wave_ids or 0 in nohbm_expanded_kv_wave_ids)):
            raise ValueError('Engram space sharing requires projection SRAM and expanded wave zero')
        if full_step or full_placement:
            if not (reuse_index_groups and engram_prefetch and nohbm_engram_coalesced_input):
                raise ValueError('full Engram reuse requires versioned selections and coalesced input')
        elif nohbm_expanded_kv_waves!=8:
            raise ValueError('standalone Engram reuse requires eight expanded waves')
    if nohbm_expanded_kv_wave_ids and (not nohbm_compact_expanded_kv
            or len(set(nohbm_expanded_kv_wave_ids)) != nohbm_expanded_kv_waves
            or len(nohbm_expanded_kv_wave_ids) != nohbm_expanded_kv_waves
            or not set(nohbm_expanded_kv_wave_ids) <= set(range(8))):
        raise ValueError('expanded KV requires a distinct valid query wave ID for each compact slot')
    if nohbm_early_selected_kv and (no_hbm is None or not (nohbm_die_swa and nohbm_die_selected_kv)
                                    or nohbm_expanded_kv_waves and not nohbm_compact_expanded_kv):
        raise ValueError('early selected-KV unpack needs the packed die-local cache and SWA banks')
    if nohbm_read_retained_kv_in_place and not nohbm_early_selected_kv:
        raise ValueError('in-place retained KV reads require early selected-KV unpack')
    if nohbm_reused_kv_query_pipeline and (not nohbm_early_selected_kv or num_layers not in (4,5)):
        raise ValueError('query-wise KV reuse requires the no-HBM early selected KV path and layers 3–4')
    if nohbm_engram_project_before_returns and (no_hbm is None or num_layers<2
            or not (engram_prefetch and engram_wave_handoff and nohbm_engram_projection_sram)
            or engram_lookup_before_returns or engram_lookup_before_dispatch):
        raise ValueError('early Engram projection requires dedicated SRAM and the target-wave handoff')
    if nohbm_l2_body_replicas_only and (not nohbm_replicate_l2_kv or full_step or num_layers>5):
        raise ValueError('replica-only L2 body storage requires four die replicas and a front-five run')
    if nohbm_l2_query_pipeline and (no_hbm is None or not 3<=num_layers<=5
            or not (nohbm_replicate_l2_kv and nohbm_die_selected_kv and nohbm_die_swa
                    and attention_stream_kv_queries and index_full_scan_two_banks)):
        raise ValueError('L2 query pipeline requires the no-HBM replicated KV and banked per-query attention path')
    if nohbm_l2_direct_owner_gather and not (nohbm_l2_query_pipeline and nohbm_compact_expanded_kv):
        raise ValueError('L2 direct owner gather requires the per-query pipeline and compact expanded KV')
    if nohbm_l2_retained_in_place and not (nohbm_l2_query_pipeline and nohbm_compact_expanded_kv):
        raise ValueError('in-place L2 retained KV reads require compact per-query KV')
    if nohbm_l2_split_qk and not (nohbm_l2_query_pipeline and nohbm_expanded_kv_waves):
        raise ValueError('split L2 QK requires the per-query pipeline and expanded KV')
    if nohbm_l2_early_current_kv and not (nohbm_kv_reuse_engram_sram and nohbm_expanded_kv_waves==8 and nohbm_l2_share_expansion):
        raise ValueError('early L2 current KV requires all eight expanded KV waves and shared expansion')
    if nohbm_l2_share_expansion and (not (nohbm_l2_query_pipeline and nohbm_compact_expanded_kv
            and nohbm_expanded_kv_waves) or nohbm_l2_direct_owner_gather):
        raise ValueError('L2 shared expansion requires compact per-query KV and chooses its own packed owner')
    if nohbm_l2_share_expansion_rows not in (16,32,64,128,256,512) or (
            nohbm_l2_share_expansion_rows!=512 and not nohbm_l2_share_expansion):
        raise ValueError('L2 shared expansion chunks require a supported row count with shared expansion')
    if nohbm_l2_gather_rows not in (32,64,128,256,512) or (nohbm_l2_gather_rows!=512 and not (
            nohbm_kv_reuse_engram_sram and nohbm_expanded_kv_waves==8 and nohbm_l2_share_expansion
            and nohbm_l2_gather_rows%nohbm_l2_share_expansion_rows==0)):
        raise ValueError('L2 segmented gathers require eight expanded waves and aligned expansion chunks')
    if nohbm_weight_staging_bytes is not None and (no_hbm is None or not 0<=nohbm_weight_staging_bytes<=2_000_000):
        raise ValueError('relocated weight staging requires no HBM and a budget between 0 and 2000000 bytes')
    if nohbm_per_core_weight_staging and no_hbm is None:
        raise ValueError('per-core dense weight staging is a no-HBM placement policy')
    if nohbm_l2_cold_prefix_rows and (not nohbm_l2_body_replicas_only or num_layers<3
            or not 0 < nohbm_l2_cold_prefix_rows <= 63_488 or nohbm_l2_cold_prefix_rows%16
            or nohbm_l2_restore_layer not in (0,1,2)):
        raise ValueError('L2 cold prefix restore needs replica-only history and aligned immutable rows within L0–L2')
    if nohbm_l2_restore_chunk_rows not in (512,1024,2048,4096,8192) or (
            nohbm_l2_restore_chunk_rows!=4096 and not nohbm_l2_cold_prefix_rows):
        raise ValueError('L2 restore chunks require a cold prefix and whole SSD pages per full chunk')
    if nohbm_l2_restore_after_engram_waves is not None and not (
            nohbm_l2_cold_prefix_rows and nohbm_l2_restore_layer==0
            and 0<=nohbm_l2_restore_after_engram_waves<8):
        raise ValueError('Engram/restore admission ordering requires L0 cold-prefix restore')
    if nohbm_l2_restore_pages_per_io not in (1,2,4,8,16,32) or (
            nohbm_l2_restore_pages_per_io!=1 and not nohbm_l2_cold_prefix_rows):
        raise ValueError('coalesced SSD commands require a contiguous L2 cold prefix')
    if nohbm_l2_restore_defer_replicas and not (nohbm_l2_cold_prefix_rows and nohbm_l2_restore_layer==0):
        raise ValueError('deferred replica reservation requires L0 cold-prefix restore')
    if nohbm_archive_inactive_kv and (no_hbm is None or full_step or num_layers!=5):
        raise ValueError('inactive KV archive placement requires the no-HBM five-layer window')
    if nohbm_direct_dispatch_window_rows and (no_hbm is None or not (
            moe_server_relay_dispatch and moe_relay_duplicate_rows and moe_receiver_append)):
        raise ValueError('direct dispatch windows require no HBM, duplicate-only relay and receiver append')
    if nohbm_return_inbox and (no_hbm is None or not (moe_stream_return_tiles and moe_stripe_endpoints
            and moe_peer_return and decode_layer_wave_handoff) or any((moe_coalesce_ready_returns,
            moe_return_dual_aux,moe_return_two_sram_senders,moe_return_pair_hbm))):
        raise ValueError('peer return inbox requires streamed unmerged returns on the four primary receivers')
    if nohbm_return_mxfp8 and (no_hbm is None or not moe_peer_return or any((
            moe_coalesce_ready_returns, moe_return_pair_hbm, moe_return_two_sram_senders, moe_return_head_gate))):
        raise ValueError('MXFP8 return requires the no-HBM single-sender return path')
    if nohbm_return_mxfp8_shards and not (nohbm_return_mxfp8 and moe_return_source_sram):
        raise ValueError('MXFP8 shard packing requires retained SRAM expert output and MXFP8 return')
    if nohbm_return_unpack_on_bank and not (nohbm_return_mxfp8 and nohbm_return_inbox):
        raise ValueError('bank-side return unpack requires MXFP8 and the on-card return inbox')
    if nohbm_return_inbox_early and not nohbm_return_inbox:
        raise ValueError('early return gather requires the no-HBM return inbox')
    if nohbm_index_mx_tail and (no_hbm is None or not (index_mx_prefix and index_early_prefix_score)):
        raise ValueError('MX index tail requires the no-HBM mixed prefix/private index pipeline')
    if nohbm_index_query_multicast and (no_hbm is None or not (
            index_mx_prefix and index_early_prefix_score)):
        raise ValueError('index query multicast requires the no-HBM MX prefix score pipeline')
    if nohbm_index_early_exchange and (no_hbm is None or not (
            index_early_prefix_score and index_implicit_positions and index_hierarchical_topk
            and (nohbm_direct_index or nohbm_direct_attention_reductions))):
        raise ValueError('early score exchange requires no HBM, split scoring and direct implicit index reads')
    if nohbm_index_incremental_topk and not nohbm_index_early_exchange:
        raise ValueError('incremental index Top-K requires early score exchange')
    if nohbm_index_topk_per_die and (no_hbm is None or not nohbm_index_early_exchange
            or not (nohbm_direct_index or nohbm_direct_attention_reductions) or nohbm_index_incremental_topk):
        raise ValueError('per-die Top-K requires direct early score exchange and one pass per die')
    if nohbm_direct_attention_reductions and (no_hbm is None or
            not attention_owner_projection or not index_hierarchical_topk):
        raise ValueError('direct attention reductions require no HBM, owner projection and hierarchical top-K')
    if nohbm_coalesced_output and (no_hbm is None or not attention_owner_projection):
        raise ValueError('coalesced output exchange requires no HBM and owner projection')
    if nohbm_die_output_reduce and not nohbm_coalesced_output:
        raise ValueError('die output reduction requires the coalesced owner output exchange')
    if nohbm_wo_b_l2_die_k and (no_hbm is None or num_layers<3 or not (
            attention_wo_b_split_k and attention_owner_projection and nohbm_coalesced_output)
            or nohbm_die_output_reduce or 2 in nohbm_wo_b_column_shards):
        raise ValueError('L2 die-local K requires the coalesced owner exchange and exclusive L2 projection placement')
    if nohbm_wo_b_column_shards and (no_hbm is None or not (
            attention_wo_b_split_k and attention_owner_projection and nohbm_coalesced_output)
            or nohbm_die_output_reduce or any(layer not in range(num_layers)
                                      for layer in nohbm_wo_b_column_shards)):
        raise ValueError('column-sharded projection requires no HBM, coalesced residual-owner output '
                         'and layers within the active window')
    if ((nohbm_qa_multicast and no_hbm is None)
            or (nohbm_qa_distributed and not nohbm_qa_multicast)):
        raise ValueError('direct Q_a delivery requires no HBM; distributed producers require multicast')
    if nohbm_direct_index and (no_hbm is None or not index_hierarchical_topk):
        raise ValueError('direct index exchange requires no HBM and hierarchical top-K')
    if nohbm_index_return_disjoint and (no_hbm is None or not index_full_scan_two_banks
                                        or not moe_return_source_sram or not decode_layer_wave_handoff):
        raise ValueError('disjoint index return requires no HBM, two index banks, retained output and wave handoff')
    if nohbm_rightsize_workspace and no_hbm is None:
        raise ValueError('batch-sized workspace is a no-HBM placement policy')
    if nohbm_prefetch_shared_combine and (no_hbm is None or not (
            decode_layer_wave_handoff and h.get('combine_tile_rows')) or moe_shared_ready_combine):
        raise ValueError('shared combine prefetch requires the no-HBM layer handoff and one shared copy')
    if nohbm_die_swa and (no_hbm is None or not swa_verify_reuse):
        raise ValueError('die-local SWA requires no HBM and four-position verification reuse')
    if nohbm_die_expand_swa and not nohbm_die_swa:
        raise ValueError('owner-side SWA expansion requires die-local SWA rings')
    if nohbm_engram_row_trace is not None and no_hbm is None:
        raise ValueError('Engram row addresses describe the no-HBM SSD path')
    if nohbm_engram_hot_rows is not None and nohbm_engram_row_trace is None:
        raise ValueError('Engram hot rows require a no-HBM row trace')
    if no_hbm is not None:
        from fixed_ep64.nohbm import (CARD_SRAM, CARD_SRAM_RATE, CORE_COUNT, H2D, MXFP8_HIDDEN_ROW,
                                     NoHBMWorkload, engram_hot_rows, engram_page_counts)
        if (not attention_moe_overlap or
                not (engram_wave_handoff and swa_prefetch_history and index_prefetch_immutable)):
            raise ValueError('no-HBM mode requires the fixed target wave pipeline')
        ssd_model = json.loads(no_hbm.read_text())
        required = ('read_iops', 'queue_depth', 'read_latency_us', 'read_Bps', 'gather_Bps')
        if any(type(ssd_model.get(key)) is not int or ssd_model[key] <= 0 for key in required):
            raise ValueError('SSD profile requires positive integer IOPS, queue depth, latency and rates')
        h.update(no_hbm=True, hbm_bytes_per_card=0, sram_bytes_per_core=CARD_SRAM // CORE_COUNT,
                 sram_Bps_per_core=CARD_SRAM_RATE // CORE_COUNT, sram_Bps_per_card=CARD_SRAM_RATE,
                 h2d_Bps_per_card=H2D, ssd_model=ssd_model, hbm_pipeline_first_access=False,
                 attention_selected_kv_cache=False, moe_router_bank_tail=False)
        if port_gbps is not None:
            from fixed_ep64.network import set_ep64_fabric
            set_ep64_fabric(h,port_gbps)
        if die_io_full_mesh:
            from fixed_ep64.network import enable_die_io
            enable_die_io(h)
        if nohbm_expert_inbox:
            h['nohbm_expert_inbox'] = True
        if nohbm_shared_input:
            h['nohbm_shared_input'] = True
        if nohbm_prefetch_shared_combine:
            h['nohbm_prefetch_shared_combine'] = True
        if nohbm_die_selected_kv:
            h['nohbm_die_selected_kv'] = True
        if nohbm_stripe_kv_history:
            h['nohbm_stripe_kv_history'] = True
        if nohbm_balance_kv_history_banks:
            h['nohbm_balance_kv_history_banks'] = True
        if nohbm_kv_fill_fanout:
            h['nohbm_kv_fill_fanout'] = True
        if nohbm_replicate_l2_kv:
            h['nohbm_replicate_l2_kv'] = True
        if nohbm_l2_query_pipeline:
            h['nohbm_l2_query_pipeline'] = True
        if nohbm_l2_split_qk:
            h['nohbm_l2_split_qk'] = True
        if nohbm_l2_early_current_kv:
            h['nohbm_l2_early_current_kv'] = True
        if nohbm_l2_direct_owner_gather:
            h['nohbm_l2_direct_owner_gather'] = True
        if nohbm_l2_retained_in_place:
            h['nohbm_l2_retained_in_place'] = True
        if nohbm_l2_share_expansion:
            h['nohbm_l2_share_expansion'] = True
            h['nohbm_l2_share_expansion_rows'] = nohbm_l2_share_expansion_rows
        if nohbm_l2_gather_rows!=512:
            h['nohbm_l2_gather_rows'] = nohbm_l2_gather_rows
        if nohbm_l2_restore_chunk_rows!=4096:
            h['nohbm_l2_restore_chunk_rows'] = nohbm_l2_restore_chunk_rows
        if nohbm_l2_restore_after_engram_waves is not None:
            h['nohbm_l2_restore_after_engram_waves'] = nohbm_l2_restore_after_engram_waves
        if nohbm_l2_restore_pages_per_io!=1:
            h['nohbm_l2_restore_pages_per_io'] = nohbm_l2_restore_pages_per_io
        if nohbm_l2_restore_defer_replicas:
            h['nohbm_l2_restore_defer_replicas'] = True
        if nohbm_die_expand_swa:
            h['nohbm_die_expand_swa'] = True
        if nohbm_weight_staging_bytes is not None:
            h['nohbm_weight_staging_bytes'] = nohbm_weight_staging_bytes
        if nohbm_per_core_weight_staging:
            h['nohbm_per_core_weight_staging'] = True
        if nohbm_l2_body_replicas_only:
            h['nohbm_l2_body_replicas_only'] = True
        if nohbm_l2_cold_prefix_rows:
            h['nohbm_l2_cold_prefix_rows'] = nohbm_l2_cold_prefix_rows
            h['nohbm_l2_restore_layer'] = nohbm_l2_restore_layer
        if nohbm_expert_activation_multicast:
            h['nohbm_expert_activation_multicast'] = True
        if target_expert_a_prefetch:
            h['target_expert_a_prefetch'] = True
        if nohbm_expert_a_prefetch:
            h['nohbm_expert_a_prefetch'] = True
        if nohbm_archive_inactive_kv:
            h['nohbm_archive_inactive_kv'] = True
        if nohbm_engram_projection_sram:
            h['nohbm_engram_projection_sram'] = True
        if nohbm_engram_project_before_returns:
            h['nohbm_engram_project_before_returns'] = True
        if nohbm_engram_coalesced_input:
            h['nohbm_engram_coalesced_input'] = True
        if nohbm_engram_input_slots > 1:
            h['nohbm_engram_input_slots'] = nohbm_engram_input_slots
        if nohbm_engram_source_multicast:
            h['nohbm_engram_source_multicast'] = True
        if nohbm_engram_segmented_multicast:
            h['nohbm_engram_segmented_multicast'] = True
        if nohbm_expanded_kv_waves:
            h['nohbm_expanded_kv_waves'] = nohbm_expanded_kv_waves
        if nohbm_expanded_kv_wave_ids:
            h['nohbm_expanded_kv_wave_ids'] = sorted(nohbm_expanded_kv_wave_ids)
        if nohbm_compact_expanded_kv:
            h['nohbm_compact_expanded_kv'] = True
        if pin_kv_layout:
            h['pin_kv_layout'] = True
        if nohbm_kv_reuse_engram_sram:
            h['nohbm_kv_reuse_engram_sram'] = True
        if nohbm_early_selected_kv:
            h['nohbm_early_selected_kv'] = True
        if nohbm_reused_kv_query_pipeline:
            h['nohbm_reused_kv_query_pipeline'] = True
        if nohbm_read_retained_kv_in_place:
            h['nohbm_read_retained_kv_in_place'] = True
        if nohbm_return_inbox:
            h['nohbm_return_inbox'] = True
        if nohbm_return_inbox_early:
            h['nohbm_return_inbox_early'] = True
        if nohbm_return_mxfp8:
            h['nohbm_return_mxfp8'] = True
        if nohbm_return_mxfp8_shards:
            h['nohbm_return_mxfp8_shards'] = True
        if nohbm_return_unpack_on_bank:
            h['nohbm_return_unpack_on_bank'] = True
        if nohbm_direct_dispatch_window_rows:
            h['nohbm_direct_dispatch_window_rows'] = nohbm_direct_dispatch_window_rows
        if nohbm_direct_attention_reductions:
            h['nohbm_direct_attention_reductions'] = True
        if nohbm_coalesced_output:
            h['nohbm_coalesced_output'] = True
        if draft_weight_prefetch:
            h['draft_weight_prefetch'] = True
        if die_projection_layers:
            h['die_projection_layers'] = sorted(set(die_projection_layers))
        if nohbm_wo_b_l2_die_k:
            h['nohbm_wo_b_l2_die_k'] = True
        if nohbm_die_output_reduce:
            h['nohbm_die_output_reduce'] = True
        if nohbm_wo_b_column_shards:
            h['nohbm_wo_b_column_shards'] = sorted(set(nohbm_wo_b_column_shards))
        if nohbm_qa_multicast:
            h['nohbm_qa_multicast'] = True
        if nohbm_qa_distributed:
            h['nohbm_qa_distributed'] = True
        if nohbm_direct_index:
            h['nohbm_direct_index'] = True
        if nohbm_index_mx_tail:
            h['nohbm_index_mx_tail'] = True
        if nohbm_index_early_exchange:
            h['nohbm_index_early_exchange'] = True
        if nohbm_index_incremental_topk:
            h['nohbm_index_incremental_topk'] = True
        if nohbm_index_topk_per_die:
            h['nohbm_index_topk_per_die'] = True
        if nohbm_index_query_multicast:
            h['nohbm_index_query_multicast'] = True
        if nohbm_index_return_disjoint:
            h['nohbm_index_return_disjoint'] = True
        if nohbm_rightsize_workspace:
            h['nohbm_rightsize_workspace'] = True
        if nohbm_die_swa:
            h['nohbm_die_swa'] = True
        if nohbm_engram_row_trace is not None:
            trace_bytes = nohbm_engram_row_trace.read_bytes()
            trace = json.loads(trace_bytes)
            engram_pages = engram_page_counts(trace,h['cards'],256)
            h['engram_row_trace'] = dict(kind=trace['kind'],provenance=trace['provenance'],
                                         sha256=hashlib.sha256(trace_bytes).hexdigest())
        if nohbm_engram_hot_rows is not None:
            hot_bytes = nohbm_engram_hot_rows.read_bytes()
            hot_manifest = json.loads(hot_bytes)
            hot_rows = engram_hot_rows(hot_manifest)
            h['engram_hot_rows'] = dict(kind=hot_manifest['kind'],provenance=hot_manifest['provenance'],
                                        sha256=hashlib.sha256(hot_bytes).hexdigest(),count=len(hot_rows))
    output.mkdir(parents=True,exist_ok=False)
    if nohbm_engram_row_trace is not None:
        (output/'engram_row_trace.json').write_bytes(trace_bytes)
    if nohbm_engram_hot_rows is not None:
        (output/'engram_hot_rows.json').write_bytes(hot_bytes)
    if ssm_vector is not None:
        (output/'vector_probe.json').write_bytes(probe_bytes)
    if ssm_native_e8m0 is not None:
        (output/'native_e8m0_probe.json').write_bytes(native_bytes)
    if deepinfer_expert_fp8 is not None:
        (output/'fp4_fp8_probe.json').write_bytes(fp8_probe_bytes)
    if expert_mx_profile is not None:
        (output/'expert_mx_profile.json').write_bytes(mx_bytes)
    source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [*sorted((ROOT/'fixed_ep64').glob('*.py')),
                             *sorted((ROOT/'comparison').glob('*.py')),Path(__file__)]}
    started = time.perf_counter()
    workload = PeerReturnWorkload if moe_peer_return else DirectHBMWorkload
    if attention_moe_overlap:
        workload = AttentionMoEOverlapWorkload
    if no_hbm is not None:
        workload = NoHBMWorkload
        if full_step or full_placement:
            h['nohbm_full_step'] = True
        if stream_expert_inputs:
            h['stream_expert_inputs'] = True
            if expert_unpack_rows:
                h['expert_unpack_rows'] = expert_unpack_rows
        if kv_handoff:
            h['kv_handoff'] = kv_handoff
        if weight_chunk_bytes:
            h['weight_chunk_bytes'] = weight_chunk_bytes
        if prefetch_weights:
            h['prefetch_weights'] = True
            if prefetch_late_weights:
                h['prefetch_late_weights'] = True
            if independent_weight_packets:
                h['independent_weight_packets'] = True
        if layer_weight_reuse:
            h['layer_weight_reuse'] = True
        if reuse_index_groups:
            h['reuse_index_groups'] = True
        if short_index_merge:
            h['short_index_merge'] = True
        if early_up_reuse:
            h['early_up_reuse'] = True
        if overlap_queries:
            h['overlap_queries'] = overlap_queries
        if candidate_banks:
            h['candidate_banks'] = True
            if candidate_replicas:
                h['candidate_replicas'] = True
            if candidate_prefetch:
                h['candidate_prefetch'] = True
        if refresh_kv_pipeline:
            h['refresh_kv_pipeline'] = True
        if request_rings:
            h['request_rings'] = True
        if reuse_ring_late:
            h['reuse_ring_late'] = True
        if draft_ring_late:
            h['draft_ring_late'] = True
        if later_kv_fanout:
            h['later_kv_fanout'] = True
        if draft_panels:
            h['draft_panels'] = True
        if draft_ring:
            h['draft_ring'] = True
        if ring_multicast:
            h['ring_multicast'] = True
        if early_qb:
            h['early_qb'] = True
    if pe_model:
        from fixed_ep64.pe4 import configure
        configure(h,pe_model)
    if no_hbm is not None:
        h['_driver_route_range'] = (range(probe_window[0]+3,probe_window[1]+4) if probe_window else range(0) if probe_attention else range(3) if probe_draft else
                                    range(23,28) if probe_candidates else range(43) if full_step else range(3,3+num_layers))
    try:
        w = workload(h,model,4096,capture_card0,'gap_backfill','expert_streaming')
    finally:
        h.pop('_driver_route_range',None)
    if no_hbm is not None:
        h.update(hbm_Bps_per_card=0, hbm_first_ticks=0, hbm_connection_model='absent')
        if nohbm_engram_row_trace is not None:
            w.engram_pages = engram_pages
        if nohbm_engram_hot_rows is not None:
            w.engram_trace = trace['row_offsets_by_card']
            w.engram_hot_rows = hot_rows
    if index_prefix_before_returns:
        w.index_prefix_prefetch_last_layer = 39 if full_step else num_layers-1
    s = w.s
    if s.native is not None:
        source_sha256['comparison/_native.pyx'] = hashlib.sha256((ROOT/'comparison/_native.pyx').read_bytes()).hexdigest()
    if probe_attention:
        from tools.probe_attention import profile
        source_sha256['tools/probe_attention.py'] = hashlib.sha256((ROOT/'tools/probe_attention.py').read_bytes()).hexdigest()
        return profile(w, output, source_sha256)
    # All timing decisions read live reservation lanes. Load-balanced ports
    # also read byte counters mid-run and therefore need eager publication.
    if s.native is not None and not h.get('moe_balance_server_ports'):
        s.native.defer_counters = True
    if probe_window:
        from tools.probe_attention import profile_window
        source_sha256['tools/probe_attention.py'] = hashlib.sha256((ROOT/'tools/probe_attention.py').read_bytes()).hexdigest()
        return profile_window(w, output, source_sha256, started, *probe_window)
    if probe_candidates:
        from tools.probe_attention import profile_candidates
        source_sha256['tools/probe_attention.py'] = hashlib.sha256((ROOT/'tools/probe_attention.py').read_bytes()).hexdigest()
        return profile_candidates(w, output, source_sha256, started)
    if probe_draft:
        from tools.probe_attention import profile_draft
        source_sha256['tools/probe_attention.py'] = hashlib.sha256((ROOT/'tools/probe_attention.py').read_bytes()).hexdigest()
        return profile_draft(w, output, source_sha256, started)
    if full_step:
        return run_full_step(w, h, raw, output, capture_card0, source_sha256, started)
    w.route_cursor = 3
    deps = [s.join('initial',[]) for _ in range(64)]
    s.context = {'iteration_id':1,'run_id':case}
    layers = []
    tail_capture = None
    if capture_card0:
        capture = Card0Capture(output/'front5_resource_capture')
        s.sink = capture.record
        s.capture_filter = capture.accepts
        if s.native is not None and not tail_capture_cards:
            s.compact_sink = capture.write_row
        if tail_capture_cards:
            tail_capture = Card0Capture(output/'front5_tail_capture',tail_capture_cards)

            def accepts(path, context, meta):
                return capture.accepts(path,context,meta) or tail_capture.accepts(path,context,meta)

            def record(event, scheduler):
                capture.record(event,scheduler)
                tail_capture.record(event,scheduler)

            s.capture_filter = accepts
            s.sink = record
    for layer in range(num_layers):
        if capture_card0:
            capture.start_layer(layer)
            s.capture_cards = (0,tail_capture_cards[layer]) if tail_capture is not None else (0,)
        if tail_capture is not None:
            tail_capture.start_layer(layer)
        s.advance_frontier(w.decode_layer_frontier(deps,layer))
        s.context['layer_id'] = layer
        if layer == 0 and no_hbm is not None:
            for c,d in enumerate(deps):
                w.issue_engram(c,d,256)
        if (nohbm_l2_cold_prefix_rows and layer==nohbm_l2_restore_layer
                and nohbm_l2_restore_after_engram_waves is None):
            for c,d in enumerate(deps):
                w.issue_l2_prefix_restore(c,d)
        if layer == 0:
            deps = [w.stage(c,'target.embedding',[d],256*5120*2,256*5120*2,cores=AUX)
                    for c,d in enumerate(deps)]
        if layer == 1:
            deps = [w.engram(c,d,256,layer) for c,d in enumerate(deps)]
        attn = [w.attention(c,d,layer,256,False) for c,d in enumerate(deps)]
        locality = route_locality(w,w.route_cursor)
        deps = w.moe(attn,256,False)
        if layer==0 and nohbm_l2_restore_defer_replicas:
            for card in range(64):
                w.finish_l2_prefix_restore(card)
        assert w.pipeline_stats['contribution_rows']==(layer+1)*64*256*6
        layers.append(dict(layer=layer,end_tick=max(d.end for d in deps),events=s.count,routed_rows=locality,
                           panel=dict(w.panel_stats)))
        print(json.dumps({'case':case,**layers[-1],'end_ms':layers[-1]['end_tick']/66e6}),flush=True)
    if s.native is not None:
        s.native.publish()
    assert max(s.free.values())<=layers[-1]['end_tick']
    if capture_card0:
        capture.close()
    if tail_capture is not None:
        tail_capture.close()
    result = dict(case=case,hardware=h,reference_sha256=hashlib.sha256(raw).hexdigest(),
                  scope=f'64 cards, B64 per owner, target layers 0–{num_layers-1} from cold state, no draft or warmup',
                  layers=layers,model_ticks=layers[-1]['end_tick'],host_seconds=time.perf_counter()-started,
                  events=s.count,memory=w.memory,workload_ledger=dict(w.ledger),
                  phase_events=w.phase_events,all_services_drained=True,pipeline=w.pipeline_stats,
                  b_per_rank=w.b,batch_total=w.batch,warmup_iterations=h['warmup_iterations'],
                  hbm=dict(w.direct_hbm.stats),communication=dict(w.direct_staging_stats),
                  comm_slots=w.comm_release.summary(),panel_layout_bytes=panel_sizes(packed_rhs=w.packed_expert_rhs),
                  expert_decoded_panel_layout=w.panel_cache_layout,
                  index_full_scan_layouts=w.full_scan_layouts,source_sha256=source_sha256)
    if moe_peer_return:
        result['moe_peer_return'] = dict(w.moe_peer_return_stats)
    if moe_adaptive_return_path:
        result['adaptive_return_paths'] = dict(s.adaptive_return_paths)
    if moe_adaptive_dispatch_path:
        result['adaptive_dispatch_paths'] = dict(s.adaptive_dispatch_paths)
    if w.wo_b_layout:
        result['attention_wo_b_layout'] = w.wo_b_layout
    if w.index_score_bytes:
        result['index_score_bytes'] = dict(w.index_score_bytes)
    if w.swa_reuse_stats:
        result['swa_reuse'] = dict(w.swa_reuse_stats)
    if w.selected_kv_cache:
        result['selected_kv_cache_stats'] = dict(w.selected_kv_cache.stats)
        if nohbm_kv_reuse_engram_sram:
            result['engram_kv_release_ticks'] = {
                card:done.end for card,done in w.selected_kv_cache.engram_release.items()}
    if expert_mx_profile is not None:
        result['matrix_resource_busy_ticks'] = {
            unit:sum(st['busy_ticks'] for key,st in s.stats.items() if key.endswith('/'+unit))
            for unit in ('Cube','Vec','SRAM','MEM')}
    if attention_moe_overlap:
        result['wave_dispatch_profile'] = w.wave_dispatch_profile
        result['pinned_router_weight_bytes'] = w.pinned_router_weight_bytes
    if h.get('engram_prefetch'):
        result['engram_prefetch_profile'] = w.engram_prefetch_profile
    if engram_lookup_sram_slots:
        result['engram_lookup_comm_slots'] = w.engram_comm_release.summary()
    if decode_layer_wave_handoff:
        result['decode_wave_profile'] = w.decode_wave_profile
    if moe_server_relay_dispatch:
        result['server_dispatch_relay'] = dict(w.relay_dispatch_stats)
    if h.get('engram_prefetch') or moe_server_relay_dispatch:
        result['resource_utilization'] = resource_utilization(s, result['model_ticks'])
    if s.tree_plan_cache is not None:
        result['host_tree_plan_cache'] = s.tree_plan_cache.cache_info()._asdict()
    if no_hbm is not None:
        assert not any('/HBM/' in resource for resource in s.stats)
        assert not any('/MEM' in resource for resource in s.stats)
        if nohbm_expert_inbox:
            inbox = w.direct_hbm.expert_inbox_written
            for layer in range(num_layers):
                totals = w.route_totals[layer+3]
                assert all(inbox[1, layer, card, slot] == int(totals[card, slot])*MXFP8_HIDDEN_ROW
                           for card in range(64) for slot in range(7))
        result.pop('hbm')
        result['scope'] = '64 cards, B64 per owner, target L0–L4, resident history, cold Engram'
        result['no_hbm'] = dict(sram_backing=dict(w.direct_hbm.stats),
                                kv=dict(w.kv_stats), host_requests=w.direct_hbm.request_log)
        if nohbm_engram_hot_rows is not None:
            result['scope'] = '64 cards, B64 per owner, target L0–L4, resident history and manifest-pinned Engram rows'
            result['no_hbm']['engram_hot_waves'] = w.engram_hot_waves
        if nohbm_return_inbox:
            inbox = w.direct_hbm.return_inbox
            assert not inbox.row_ready
            assert not inbox.owners
            assert inbox.stats['gathered_peer_rows'] == inbox.stats['received_rows'] == w.moe_peer_return_stats['peer_rows']
            assert inbox.stats['gathered_local_rows'] == w.moe_peer_return_stats['local_rows']
            result['no_hbm']['return_inbox'] = dict(inbox.stats)
        (output/'sram_placement.json').write_text(json.dumps(w.allocations, separators=(',', ':'))+'\n')
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    if capture_card0:
        capture.finish(hashlib.sha256(summary.encode()).hexdigest())
    if tail_capture is not None:
        tail_capture.finish(hashlib.sha256(summary.encode()).hexdigest(),
                            scope='target layers and associated links of the selected card per layer')


def run_full_step(w, hardware, reference, output, capture_card0, source_sha256, started):
    scheduler = w.s
    capture = Card0Capture(output/'front5_resource_capture') if capture_card0 else None
    if capture is not None:
        scheduler.capture_filter = capture.accepts
        scheduler.capture_cards = (0,)
        if scheduler.native is not None:
            scheduler.compact_sink = capture.write_row
    bounds = []

    def before(layer, earliest):
        if capture is not None:
            capture.close()
            scheduler.capture = 0 <= layer < 5
            scheduler.sink = capture.record if scheduler.capture else None
            if scheduler.capture:
                capture.start_layer(layer)
        bounds.append(dict(layer=layer, ready_tick=earliest))

    def after(layer, end):
        record = bounds[-1]
        assert record['layer'] == layer
        record.update(end_tick=end, events=scheduler.count)
        print(json.dumps({**record, 'end_ms':end/66e6}), flush=True)

    result = w.run(before_layer=before, after_layer=after)
    if hardware.get('prefetch_weights') or hardware.get('draft_weight_prefetch'):
        if any(block['pending'] for block in w.layer_weights.blocks.values()):
            raise RuntimeError('full step ended with unconsumed weights')
    if scheduler.native is not None:
        scheduler.native.publish()
    expected = [40,41,42,*range(40),43]
    if [entry['layer'] for entry in bounds] != expected or not result['all_services_drained']:
        raise RuntimeError('full decode step did not complete and drain all stages')
    expected_rows = w.batch * (3*3*3 + 40*4*6)
    if result['pipeline_stats']['contribution_rows'] != expected_rows:
        raise RuntimeError('full decode expert contribution mismatch')
    step_ticks = result['model_ticks']
    tps = result['tau'] * 66e9 / step_ticks
    result.update(
        full_step=True, hardware=hardware,
        scope='64 cards, B64 per owner, 3 draft and 40 target layers, sampling and state update, no warmup',
        source_sha256=source_sha256, reference_sha256=hashlib.sha256(reference).hexdigest(),
        host_seconds=time.perf_counter()-started, phase_events=w.phase_events, stage_boundaries=bounds,
        layers=[row for row in bounds if 0<=row['layer']<40],
        front5_origin_tick=bounds[3]['ready_tick'],
        front5_end_tick=bounds[7]['end_tick'],
        T_step_seconds=step_ticks/66e9, X_tokens_s_user=tps, Y_tokens_s_card=w.b*tps,
    )
    if hardware.get('engram_prefetch'):
        result['engram_prefetch_profile'] = w.engram_prefetch_profile
    if hardware.get('engram_lookup_sram_slots'):
        result['engram_lookup_comm_slots'] = w.engram_comm_release.summary()
    if hardware.get('decode_layer_wave_handoff'):
        result['decode_wave_profile'] = w.decode_wave_profile
    if hardware.get('engram_prefetch') or hardware.get('moe_server_relay_dispatch'):
        result['resource_utilization'] = resource_utilization(scheduler, step_ticks)
    if hardware.get('moe_adaptive_return_path'):
        result['adaptive_return_paths'] = dict(scheduler.adaptive_return_paths)
    if hardware.get('moe_adaptive_dispatch_path'):
        result['adaptive_dispatch_paths'] = dict(scheduler.adaptive_dispatch_paths)
    if hardware.get('no_hbm'):
        if any('/HBM/' in path or path.endswith('/MEM') for path in scheduler.stats):
            raise RuntimeError('complete no-HBM step included legacy memory traffic')
        result['no_hbm'] = dict(sram_backing=dict(w.direct_hbm.stats),kv=dict(w.kv_stats),
                                host_requests=w.direct_hbm.request_log,engram_hot_waves=w.engram_hot_waves)
        (output/'sram_placement.json').write_text(json.dumps(w.allocations,separators=(',',':'))+'\n')
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    if capture is not None:
        capture.finish(hashlib.sha256(summary.encode()).hexdigest(),
                       scope='full decode step, target layers 0–4, Card 0 and associated external links')
    return result


class Card0Capture:
    def __init__(self,output,cards=()):
        self.output = output
        self.cards = cards
        self.output.mkdir()
        self.paths,self.ops = {},{}
        import os
        if os.environ.get('WSE_NATIVE_SCHEDULER')=='1':
            from comparison._native import encode_trace
            self.encode_row = encode_trace
        else:
            encode = json.JSONEncoder(separators=(',',':')).encode
            self.encode_row = lambda row: (encode(row)+'\n').encode('ascii')
        self.pending = bytearray()
        self.counts,self.minima,self.maxima = [],[],[]
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.write(self.pending)
            self.pending.clear()
            self.stream.close()
            self.stream = None

    def start_layer(self,layer):
        self.close()
        assert layer==len(self.counts)
        self.card = self.cards[layer] if self.cards else 0
        self.card_path = f'System/Cards/Card {self.card}/'
        self.stream = gzip.open(self.output/f'layer_{layer}.jsonl.gz','wb',compresslevel=1)
        self.counts.append(0)
        self.minima.append(None)
        self.maxima.append(0)

    def accepts(self,path,context,meta):
        if not path:
            return False
        card = self.card
        return path.startswith(self.card_path) or (path.startswith('System/Interconnect/') and (
            meta.get('source_router',context.get('source_router',-160))//160==card
            or meta.get('target_router',context.get('target_router',-160))//160==card
            or any(r//160==card for r in meta.get('target_routers',()))))

    def record(self,e,_):
        path = e['resource']
        if not self.accepts(path,{},e):
            return
        self.write_row(path,e['op_name'],e['start_tick'],e['end_tick'],e['ready_tick'],
                       e['event_id'],e['bytes'],e['FLOPs'],e['dependency_ids'],
                       e.get('vec_worker_ticks',()),e.get('selected_kv_engram_alias'))

    def write_row(self,path,name,start,end,ready,event_id,nbytes,flops,ids,workers,alias):
        # Single-card native capture has already selected this resource.
        # Do not materialize the full event dictionary just to drop metadata.
        assert 0<=ready<=start<end
        if alias:
            name += '.engram_alias'
        op = self.ops.setdefault(name,len(self.ops))
        track = self.paths.setdefault(path,len(self.paths))
        self.pending.extend(self.encode_row((track,start,end,ready,op,event_id,nbytes,flops,ids)))
        self.counts[-1] += 1
        if workers:
            assert max(workers)==end-start and path.endswith('/Vec')
            core = path.removesuffix('/Vec')
            for pe,duration in enumerate(workers):
                if duration:
                    worker = f'{core}/PE {pe}/Vec'
                    index = self.paths.setdefault(worker,len(self.paths))
                    self.pending.extend(self.encode_row(
                        (index,start,start+duration,ready,op,-1-event_id*4-pe,0,0,ids)))
                    self.counts[-1] += 1
        if len(self.pending)>=65536:
            self.stream.write(self.pending)
            self.pending.clear()
        self.minima[-1] = start if self.minima[-1] is None else min(start,self.minima[-1])
        self.maxima[-1] = max(end,self.maxima[-1])

    def finish(self,summary,scope='cold target layers 0–4, Card 0 and associated external links'):
        meta = dict(paths=list(self.paths),ops=list(self.ops),layer_events=self.counts,
                    min_tick=self.minima,max_tick=self.maxima,reference_sha256=summary,
                    scope=scope)
        if self.cards:
            meta['cards'] = self.cards
        (self.output/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--case',choices=('baseline','acc','matmul'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--probe-attention',action='store_true',
                        help='Card 0 attention and shared expert diagnostic with drained layer boundaries')
    parser.add_argument('--layer-weight-reuse',action='store_true')
    parser.add_argument('--reuse-index-groups',action='store_true')
    parser.add_argument('--short-index-merge',action='store_true')
    parser.add_argument('--early-up-reuse',action='store_true')
    parser.add_argument('--overlap-queries',action='store_true')
    parser.add_argument('--candidate-banks',action='store_true')
    parser.add_argument('--candidate-replicas',action='store_true')
    parser.add_argument('--candidate-prefetch',action='store_true')
    parser.add_argument('--pe-model',choices=('split','ssm'))
    parser.add_argument('--port-gbps', type=int, choices=(56,112), help='No-HBM mesh, NIC and shared port rate in GB/s/direction')
    parser.add_argument('--die-io-full-mesh',action='store_true',
                        help='Connect every core directly to a die I/O unit and all four units pairwise')
    parser.add_argument('--refresh-kv-pipeline',action='store_true')
    parser.add_argument('--request-rings',action='store_true')
    parser.add_argument('--reuse-ring-late',action='store_true')
    parser.add_argument('--draft-ring-late',action='store_true')
    parser.add_argument('--later-kv-fanout',action='store_true')
    parser.add_argument('--draft-panels',action='store_true')
    parser.add_argument('--draft-ring',action='store_true')
    parser.add_argument('--probe-window',type=int,nargs=2,metavar=('START','LAST'),
                        help='Run a continuous inclusive 64-card window starting at 2, 8 or 20')
    parser.add_argument('--weight-chunk-bytes',type=int,choices=(32768,65536,131072,262144,524288,2097152))
    parser.add_argument('--expert-unpack-rows',type=int,choices=(4,8,16),
                        help='Split conversion of the next expert input into independent rows after one multicast')
    parser.add_argument('--stream-expert-inputs',action='store_true',
                        help='Stage the next routed input after SwiGLU, overlapping the current down projection')
    parser.add_argument('--kv-handoff',choices=('packed','history','both'),
                        help='Release packed selections, sliding history or both after the last attention reader')
    parser.add_argument('--draft-weight-prefetch',action='store_true',
                        help='prefetch the next draft layer after scheduling draft MoE')
    parser.add_argument('--die-projection-layers',type=int,nargs='+',default=(),
                        help='use four balanced K2048 output projections in these layers')
    parser.add_argument('--prefetch-weights',action='store_true')
    parser.add_argument('--prefetch-late-weights',action='store_true',
                        help='stage next-layer weights for target layers 20-39')
    parser.add_argument('--independent-weight-packets',action='store_true',
                        help='in layers 20-39, wait only for the packet destination core to drain')
    parser.add_argument('--pin-kv-layout',action='store_true')
    parser.add_argument('--probe-candidates',action='store_true')
    parser.add_argument('--probe-draft',action='store_true')
    parser.add_argument('--ring-multicast',action='store_true')
    parser.add_argument('--early-qb',action='store_true')
    parser.add_argument('--full-placement',action='store_true',
                        help='Include the draft inbox capacity when testing just the target prefix')
    parser.add_argument('--capture-card0',action='store_true')
    parser.add_argument('--tail-capture-cards',type=int,nargs='+',default=(),
                        help='Also capture one selected card per layer for tail analysis')
    parser.add_argument('--combine-tile-rows',type=int,default=0,choices=(0,4,8,16,32))
    parser.add_argument('--return-ready-order',action='store_true')
    parser.add_argument('--index-prefix-merge',action='store_true')
    parser.add_argument('--direct-combine-receive',action='store_true')
    parser.add_argument('--dispatch-source-ready',action='store_true')
    parser.add_argument('--mhc-split-k',action='store_true')
    parser.add_argument('--expert-decoded-panels',action='store_true')
    parser.add_argument('--deepinfer-expert-fp8',type=Path,
                        help='FP4 to FP8 Vec probe for FP8 routed gate/up/down with FP32 sums')
    parser.add_argument('--expert-up-panel-cache',action='store_true')
    parser.add_argument('--expert-prefetch-panel-weights',action='store_true',
                        help='Prepare resident B panels while loading each expert activation wave')
    parser.add_argument('--expert-balanced-columns',action='store_true',
                        help='Give each expert gate/up core two N64 tiles and an N16 tail')
    parser.add_argument('--mhc-distributed-norm',action='store_true',
                        help='Reduce mHC square sums on the local residual shards')
    parser.add_argument('--mhc-carried-mix',action='store_true',
                        help='Consume the preceding sublayer pre-mix while computing current coefficients')
    parser.add_argument('--attention-stream-kv-queries',action='store_true',
                        help='Start each full-scan query after widening its own selected KV')
    parser.add_argument('--tree-plan-cache-entries',type=int,default=0,
                        help='Bound the host cache of immutable tree routes and bytes')
    parser.add_argument('--fp8-dispatch',action='store_true')
    parser.add_argument('--unicast-flight-overlap',action='store_true')
    parser.add_argument('--index-full-scan-two-banks',action='store_true')
    parser.add_argument('--index-reuse-private-history',action='store_true')
    parser.add_argument('--kv-split-compression-gate',action='store_true')
    parser.add_argument('--kv-compression-split-k',action='store_true',
                        help='Project ratio-two compression and gate on Die-local input shards')
    parser.add_argument('--moe-shared-ready-combine',action='store_true',
                        help='Release each combine group from its own shared expert output')
    parser.add_argument('--moe-return-prefetch-before-rx',action='store_true',
                        help='Prepare the expert result in its source slot before receiver credit')
    parser.add_argument('--moe-return-stripe-senders',action='store_true',
                        help='Stripe an expert\'s return buckets across two existing source cores')
    parser.add_argument('--moe-return-pair-ports',action='store_true',
                        help='Allow different TX/RX ports on the same existing server fabric router')
    parser.add_argument('--index-query-overlap-compression',action='store_true')
    parser.add_argument('--moe-early-expert-tile',action='store_true')
    parser.add_argument('--moe-separate-expert-staging',action='store_true',
                        help='Keep routed expert banks and SRAM returns disjoint from Attention')
    parser.add_argument('--engram-prefetch',action='store_true')
    parser.add_argument('--engram-segment-wkv-input',action='store_true',
                        help='Load Engram projection input in independent M32 HBM bursts')
    parser.add_argument('--moe-stream-return-tiles',action='store_true')
    parser.add_argument('--moe-early-expert-index',action='store_true')
    parser.add_argument('--moe-stripe-endpoints',action='store_true')
    parser.add_argument('--moe-peer-return',action='store_true',help='Commit peer expert rows directly to the owner HBM before token-group combine')
    parser.add_argument('--index-hierarchical-topk',action='store_true')
    parser.add_argument('--index-implicit-positions',action='store_true')
    parser.add_argument('--index-score-keys',choices=('reload','resident'))
    parser.add_argument('--swa-verify-reuse',action='store_true')
    parser.add_argument('--swa-prefetch-history',action='store_true',
                        help='Read and widen old sliding-window rows early on compressed-KV layers')
    parser.add_argument('--index-prefetch-immutable',action='store_true',
                        help='Read and widen the immutable index prefix at layer entry')
    parser.add_argument('--index-early-prefix-score',action='store_true',
                        help='Score complete immutable-prefix tiles before private index keys arrive')
    parser.add_argument('--index-keep-prefix-tile',action='store_true',
                        help='Reuse one BF16 key tile for eight queries in full immutable-prefix tiles')
    parser.add_argument('--index-keep-query-pairs',action='store_true',
                        help='Reuse each resident BF16 query tile across two immutable prefix key tiles')
    parser.add_argument('--index-mx-prefix',action='store_true',
                        help='Use native-calibrated MX operands for full ratio-2 immutable prefix tiles')
    parser.add_argument('--index-mx-query-window',type=int,choices=(4,8),
                        help='Queries per PE window. Four passed the SMT4 oracle, eight is a sensitivity only.')
    parser.add_argument('--moe-elastic-return-switch',action='store_true',
                        help='Use finite cut-through at the fabric router when an earlier ingress gap fits')
    parser.add_argument('--moe-return-head-gate',action='store_true',
                        help='Schedule a cross-server return to reach the receiver no earlier than its slot release')
    parser.add_argument('--moe-return-source-retirement',action='store_true',
                        help='Release each source slot after every return burst finishes its first link')
    parser.add_argument('--moe-dispatch-source-retirement',action='store_true',
                        help='Release the dispatch sender SRAM slot as soon as its first link drains')
    parser.add_argument('--moe-independent-server-ports',action='store_true',
                        help='Select independent TX/RX indices on the same physical fabric router')
    parser.add_argument('--moe-return-early-wave-priority',action='store_true',
                        help='Prioritize return packets for the first two token waves within 4 us')
    parser.add_argument('--moe-return-single-wave-packets',action='store_true',
                        help='Keep each expert return packet within one requester token wave')
    parser.add_argument('--attention-selected-kv-cache',action='store_true',
                        help='Keep selected compressed KV widened in the SRAM of its query lanes')
    parser.add_argument('--expert-mx-profile',type=Path)
    parser.add_argument('--expert-mx-ops',choices=('up','gate-up'),default='gate-up')
    parser.add_argument('--moe-expert-wave-interleave',action='store_true')
    parser.add_argument('--attention-wo-b-split-k',action='store_true')
    parser.add_argument('--attention-row-multicast',action='store_true',
                        help='Send disjoint attention rows directly from their owning cores to Wo_a consumers')
    parser.add_argument('--moe-router-split-k',action='store_true',
                        help='Split target MoE router K across twelve cores on the same Die')
    parser.add_argument('--moe-router-die-local',action='store_true',
                        help='Place each router split on six cores in the input shard\'s Die')
    parser.add_argument('--attention-moe-overlap',action='store_true')
    parser.add_argument('--attention-owner-projection',action='store_true')
    parser.add_argument('--moe-router-bank-tail',action='store_true')
    parser.add_argument('--moe-arrival-tiles',action='store_true')
    parser.add_argument('--moe-receiver-append',action='store_true')
    parser.add_argument('--moe-shared-wave-overlap',action='store_true')
    parser.add_argument('--moe-split-dispatch',action='store_true',help='Send expert inputs in 128-row owner windows')
    parser.add_argument('--moe-split-dispatch-entry-only',action='store_true',
                        help='Limit 128-row dispatch windows to target layer 0')
    parser.add_argument('--moe-server-relay-dispatch',action='store_true',
                        help='Send each activation once per destination server and fan out to its physical experts')
    parser.add_argument('--moe-relay-duplicate-rows',action='store_true',
                        help='Relay only rows shared by multiple experts on the destination server')
    parser.add_argument('--moe-interleave-dispatch-return',action='store_true',
                        help='Issue returns for the first expert groups before sending the remaining dispatch buckets')
    parser.add_argument('--moe-interleave-ready-experts',action='store_true',
                        help='Start return as one eighth of the expert inboxes become complete in normal dispatch order')
    parser.add_argument('--moe-interleave-reserve-dispatch-slots',action='store_true',
                        help='Keep half the existing auxiliary-core slots available for late dispatch')
    parser.add_argument('--expert-pair-wait-us',type=int,default=0,
                        help='Bounded wait for pairs of full later M32 tiles to share a weight stream')
    parser.add_argument('--expert-bf16-m16-tail',action='store_true',
                        help='Use a short gate/up tail with explicit FP32 partial sums')
    parser.add_argument('--nohbm-expert-down-m16-tail',action='store_true',
                        help='Use a short routed down projection with explicit FP32 partial sums')
    parser.add_argument('--moe-server-fabric-multicast',action='store_true',
                        help='Sensitivity: replicate duplicate dispatch rows at the destination switch port')
    parser.add_argument('--moe-coalesce-ready-returns',action='store_true',
                        help='Pack already-ready expert return fragments for one peer into a bounded slot')
    parser.add_argument('--moe-return-pair-hbm',action='store_true',
                        help='Pair received fragments on distinct SRAM ports in a shared HBM write')
    parser.add_argument('--moe-dispatch-pair-hbm',action='store_true',
                        help='Read two dispatch buckets into distinct SRAM endpoints with one HBM lease')
    parser.add_argument('--moe-dispatch-four-way-hbm',action='store_true',
                        help='Extend dispatch HBM read coalescing to all four distinct sender endpoints')
    parser.add_argument('--moe-dispatch-pair-store-hbm',action='store_true',
                        help='Prefer dispatch pairs sharing a destination and combine their ready HBM writes')
    parser.add_argument('--moe-return-burst-payload-bytes',type=int,default=0)
    parser.add_argument('--moe-return-egress-sender',action='store_true')
    parser.add_argument('--moe-return-source-sram',action='store_true')
    parser.add_argument('--moe-return-stream-sram-shards',action='store_true',
                        help='Send and pack the SRAM column shards independently into the existing send slot')
    parser.add_argument('--moe-buffered-return-switch',action='store_true',
                        help='Buffer return bursts within existing cross-server ingress credits before forwarding')
    parser.add_argument('--moe-return-fill-link-gaps',action='store_true',
                        help='Split a peer-return burst only if a flit-aligned prefix fits before its path lease')
    parser.add_argument('--attention-share-selected-kv-on-die',action='store_true',
                        help='Split widened selected KV fills between paired head groups on each Die')
    parser.add_argument('--moe-return-sram-spill',action='store_true')
    parser.add_argument('--moe-adaptive-return-path',action='store_true',
                        help='Choose the earliest available existing server-port path for cross-server expert returns')
    parser.add_argument('--moe-adaptive-dispatch-path',action='store_true',
                        help='Choose the earliest available existing server-port path for cross-server dispatch')
    parser.add_argument('--moe-replica-owner-server',action='store_true',
                        help='Prefer an already-resident expert replica on the request owner server')
    parser.add_argument('--hbm-pipeline-first-access',action='store_true',
                        help='Sensitivity: overlap first-access waits with one descriptor per direct SRAM endpoint')
    parser.add_argument('--hbm-concurrent-shares',action='store_true',
                        help='Allow SRAM-limited HBM accesses to share the existing per-card bandwidth')
    parser.add_argument('--decode-layer-wave-handoff',action='store_true',
                        help='Release next-layer attention by completed 32-row residual chunks')
    parser.add_argument('--engram-wave-handoff',action='store_true',
                        help='Apply prefetched Engram to ready residual waves and release attention independently')
    parser.add_argument('--attention-shifted-row-multicast',action='store_true',
                        help='Reserve each Attention row source on its own shifted collective tree')
    parser.add_argument('--moe-return-two-sram-senders',action='store_true',
                        help='Return cached expert columns on two SRAM paths and commit jointly at the owner')
    parser.add_argument('--decode-layer-wave-ready-bank',action='store_true',
                        help='Assign each ready residual chunk to the first available attention bank')
    parser.add_argument('--moe-return-ready-wave-priority',action='store_true',
                        help='Choose two return waves per owner by estimated last packet eligibility')
    parser.add_argument('--moe-return-focus-wave',action='store_true',
                        help='Within each eligibility window, favor completion of the first residual block')
    parser.add_argument('--index-prefix-before-returns',action='store_true',
                        help='Prefetch the next immutable ratio-two index prefix after prior attention releases its workspace')
    parser.add_argument('--index-private-keys-from-append',action='store_true',
                        help='Load private index keys after their append, independently of query projection')
    parser.add_argument('--moe-return-dual-aux',action='store_true',
                        help='Use the other existing receiving AUX core when its slot is earlier')
    parser.add_argument('--engram-lookup-before-returns',action='store_true',
                        help='Reserve independent Engram lookup before peer returns, then project after bank release')
    parser.add_argument('--engram-lookup-before-dispatch',action='store_true',
                        help='Reserve token-only Engram lookup before MoE dispatch and auxiliary relay slots')
    parser.add_argument('--engram-lookup-sram-slots',action='store_true',
                        help='Allocate separate finite SRAM slots for prefetched Engram lookup on auxiliary cores')
    parser.add_argument('--layers',type=int,choices=(1,2,3,5),default=5)
    parser.add_argument('--full-step',action='store_true',
                        help='Run three draft layers, 40 target layers, and final sampling')
    parser.add_argument('--no-hbm',type=Path,help='Use the no-HBM front-five pipeline and this SSD JSON profile')
    parser.add_argument('--nohbm-engram-row-trace',type=Path,
                        help='Read per-card physical Engram row offsets for distinct-page accounting')
    parser.add_argument('--nohbm-engram-hot-rows',type=Path,
                        help='Pin the same external manifest of packed Engram rows in each card’s SRAM')
    parser.add_argument('--nohbm-expert-activation-multicast', action='store_true',
                        help='Multicast each routed expert SwiGLU column shard to the down projection cores')
    parser.add_argument('--nohbm-expert-inbox', action='store_true',
                        help='Retain routed MXFP8 rows on the receiving expert die and multicast each tile')
    parser.add_argument('--nohbm-shared-input', action='store_true',
                        help='Gather each BF16 wave into the shared expert die and multicast its four column shards')
    parser.add_argument('--nohbm-prefetch-shared-combine',action='store_true',
                        help='Reserve the shared expert result transfer before routed dispatch')
    parser.add_argument('--nohbm-per-core-weight-staging',action='store_true',
                        help='Size each relocated-weight input slot from that core’s dense placement')
    parser.add_argument('--nohbm-kv-reuse-engram-sram',action='store_true',
                        help='Reuse released L1 Engram projection SRAM for the first expanded KV wave')
    parser.add_argument('--moe-balance-server-ports', action='store_true',
                        help='Among equally early cross-server circuits use the least loaded shared ports')
    parser.add_argument('--nohbm-die-selected-kv', action='store_true',
                        help='Retain one packed copy of every selected L2 KV tile on each die for L3 and L4')
    parser.add_argument('--nohbm-stripe-kv-history', action='store_true',
                        help='Place four authoritative KV history stripes on every die')
    parser.add_argument('--nohbm-balance-kv-history-banks', action='store_true',
                        help='Permute the logical stripes over the existing sixteen banks to balance first-fill links')
    parser.add_argument('--nohbm-kv-fill-fanout', action='store_true',
                        help='Multicast selected KV to attention inputs and retained copies in the same operation')
    parser.add_argument('--nohbm-replicate-l2-kv', action='store_true',
                        help='Replicate the L2 compressed history body in each die and explicitly gather selected rows locally')
    parser.add_argument('--nohbm-engram-projection-sram', action='store_true',
                        help='Use a separate SRAM region for Engram projection waves')
    parser.add_argument('--nohbm-engram-coalesced-input', action='store_true',
                        help='Multicast each widened Engram wave to all projection cores in one exchange')
    parser.add_argument('--nohbm-engram-input-slots', type=int, default=1,
                        help='Use multiple widened activation slots to overlap Engram input and projection')
    parser.add_argument('--nohbm-engram-project-before-returns',action='store_true',
                        help='Reserve L1 Engram projection on its dedicated SRAM before scheduling L0 returns')
    parser.add_argument('--nohbm-engram-source-multicast',action='store_true',
                        help='Reserve each Engram source shard multicast independently')
    parser.add_argument('--nohbm-engram-segmented-multicast',action='store_true',
                        help='Send four segments per Engram source shard using shifted link reservations')
    parser.add_argument('--nohbm-expanded-kv-waves', type=int, default=0,
                        help='Retain BF16 selected KV through L3–L4 for this many L2 waves')
    parser.add_argument('--nohbm-expanded-kv-wave-ids', type=int, nargs='+', default=(),
                        help='Retain these zero-based query wave IDs in expanded KV SRAM')
    parser.add_argument('--nohbm-compact-expanded-kv', action='store_true',
                        help='Send expanded-cache fills directly to the head groups and retain only the other waves in packed SRAM')
    parser.add_argument('--nohbm-early-selected-kv', action='store_true',
                        help='Read and unpack retained L2 selections once the L3/L4 attention bank is free')
    parser.add_argument('--nohbm-reused-kv-query-pipeline',action='store_true',
                        help='Fetch, unpack and consume each retained KV query separately in L3/L4')
    parser.add_argument('--nohbm-l2-query-pipeline',action='store_true',
                        help='Gather each L2 selected-KV query separately within the wave')
    parser.add_argument('--nohbm-l2-direct-owner-gather',action='store_true',
                        help='Gather non-retained packed KV into the head group holding the L2 history')
    parser.add_argument('--nohbm-l2-retained-in-place',action='store_true',
                        help='Read the local L2 packed KV selection in place while copying to its sibling group')
    parser.add_argument('--nohbm-l2-share-expansion',action='store_true',
                        help='Decode the L2 selected KV once per die for each expanded-cache query')
    parser.add_argument('--nohbm-l2-share-expansion-rows',type=int,default=512,choices=(16,32,64,128,256,512),
                        help='Decoded rows per transfer from one L2 head group to its sibling')
    parser.add_argument('--nohbm-l2-gather-rows',type=int,default=512,choices=(32,64,128,256,512),
                        help='Selected packed rows made visible to L2 expansion at a time')
    parser.add_argument('--nohbm-die-expand-swa',action='store_true',
                        help='Decode each sliding-window history once per die before distribution')
    parser.add_argument('--nohbm-l2-split-qk',action='store_true',
                        help='Score sliding-window and resident selected KV separately in L2')
    parser.add_argument('--nohbm-l2-early-current-kv',action='store_true',
                        help='Stage and expand L2 current sliding-window KV before the index branch')
    prefetch_scope = parser.add_mutually_exclusive_group()
    prefetch_scope.add_argument('--target-expert-a-prefetch',action='store_true',
                        help='Read ahead single-tile activations only in the 40 target layers')
    prefetch_scope.add_argument('--nohbm-expert-a-prefetch',action='store_true',
                        help='Double-buffer activation panels for single-tile routed expert GEMMs')
    parser.add_argument('--nohbm-weight-staging-bytes',type=int,
                        help='Per-core reserved bytes for any relocated dense weight shard')
    parser.add_argument('--nohbm-return-inbox', action='store_true',
                        help='Keep returned BF16 rows on the receiving AUX until their token group is ready')
    parser.add_argument('--nohbm-return-inbox-early', action='store_true',
                        help='Gather ready return rows in bounded batches before the token group is complete')
    parser.add_argument('--nohbm-return-mxfp8', action='store_true',
                        help='Sensitivity: encode cross-server return rows as MXFP8 and restore BF16 before combine')
    parser.add_argument('--nohbm-return-mxfp8-shards', action='store_true',
                        help='Pack retained expert column shards on their producing cores before gathering')
    parser.add_argument('--nohbm-return-unpack-on-bank', action='store_true',
                        help='Forward compressed RX data to the final return bank and unpack there')
    parser.add_argument('--nohbm-direct-dispatch-window-rows', type=int, default=0,
                        help='Split direct cross-server dispatch at this multiple of 32 producer rows')
    parser.add_argument('--nohbm-direct-attention-reductions', action='store_true',
                        help='Send index candidates and FP32 projection partials directly to their reducers')
    parser.add_argument('--nohbm-coalesced-output', action='store_true',
                        help='Route all eight output projection partials together to the residual owners')
    parser.add_argument('--nohbm-die-output-reduce', action='store_true',
                        help='Add the two FP32 partials within each die before the coalesced output exchange')
    parser.add_argument('--nohbm-wo-b-column-shards', type=int, nargs='+', default=(),
                        help='Use full-K output columns and die-local residual delivery in the given layers')
    parser.add_argument('--nohbm-wo-b-l2-die-k',action='store_true',
                        help='Use four L2 output-projection K slices with two input groups per die')
    parser.add_argument('--nohbm-qa-multicast', action='store_true',
                        help='Send the first query projection shards directly to their consumer cores')
    parser.add_argument('--nohbm-qa-distributed', action='store_true',
                        help='Spread the twenty first-query projection shards across the four dies')
    parser.add_argument('--nohbm-direct-index', action='store_true',
                        help='Send index candidates directly to the reducers on each scanning die')
    parser.add_argument('--nohbm-index-mx-tail', action='store_true',
                        help='Widen the mixed index tail keys to MXFP8 and reuse the resident MX query')
    parser.add_argument('--nohbm-index-early-exchange', action='store_true',
                        help='Send immutable index scores to the die reducer before the private tile is ready')
    parser.add_argument('--nohbm-index-topk-per-die',action='store_true',
                        help='Start each die Top-K after its own score exchange')
    parser.add_argument('--nohbm-index-incremental-topk', action='store_true',
                        help='Select a die-local prefix Top-K before merging in the remaining scores')
    parser.add_argument('--nohbm-index-query-multicast', action='store_true',
                        help='Deliver compact index query shards directly from their producers to all scanners')
    parser.add_argument('--nohbm-read-retained-kv-in-place', action='store_true',
                        help='Unpack the L2 selection at its original address on the retaining L3/L4 cores')
    parser.add_argument('--nohbm-l2-restore-chunk-rows',type=int,default=4096,choices=(512,1024,2048,4096,8192),
                        help='Rows per cold-prefix SSD read and SRAM replication batch')
    parser.add_argument('--nohbm-l2-restore-after-engram-waves',type=int,choices=range(8),
                        help='Admit the cold-prefix reads after this many initial Engram waves')
    parser.add_argument('--nohbm-l2-restore-pages-per-io',type=int,default=1,choices=(1,2,4,8,16,32),
                        help='Model contiguous L2 prefix pages coalesced into each SSD command')
    parser.add_argument('--nohbm-l2-restore-defer-replicas',action='store_true',
                        help='Reserve replica copies after scheduling L0 while keeping early host reads')
    parser.add_argument('--nohbm-l2-body-replicas-only', action='store_true',
                        help='Store L2 keys in striped history and L2 body rows only in the four die replicas')
    parser.add_argument('--nohbm-l2-cold-prefix-rows', type=int, default=0,
                        help='Restore this many L2 immutable prefix body rows from SSD to the four SRAM replicas')
    parser.add_argument('--nohbm-l2-restore-layer', type=int, choices=(0,1,2), default=0,
                        help='Issue the cold prefix restore at the entry of this layer')
    parser.add_argument('--nohbm-archive-inactive-kv', action='store_true',
                        help='Place history unused by L0–L4 on SSD and reserve SRAM only for active KV sources')
    parser.add_argument('--nohbm-index-return-disjoint', action='store_true',
                        help='Start the expert return tail after the actual 2:1 index staging footprint')
    parser.add_argument('--nohbm-rightsize-workspace', action='store_true',
                        help='Size the index and expert spool for the actual per-card batch')
    parser.add_argument('--nohbm-die-swa', action='store_true',
                        help='Prefill a SWA ring on each die for target layers 0–4')
    parser.add_argument('--ssm-vector',type=Path,help='SSM Vector scale probe summary (Matmul case)')
    parser.add_argument('--ssm-native-e8m0',type=Path,help='SSM packed E8M0 conversion and broadcast-multiply probe')
    args=parser.parse_args()
    if args.no_hbm:
        import gc
        import os
        if os.getenv('WSE_NATIVE_SCHEDULER') == '1':
            # Bound automatic rescans of long-lived route plans to the CLI run.
            gc.set_threshold(50000,50,100)
    run(args.reference,args.case,args.output,args.capture_card0,args.ssm_vector,
        args.combine_tile_rows,args.layers,args.return_ready_order,args.index_prefix_merge,
        args.direct_combine_receive,args.dispatch_source_ready,args.mhc_split_k,args.expert_decoded_panels,
        args.fp8_dispatch,args.unicast_flight_overlap,args.index_full_scan_two_banks,
        args.moe_stripe_endpoints,args.moe_peer_return,
        args.index_hierarchical_topk,args.attention_wo_b_split_k,args.attention_moe_overlap,
        args.attention_owner_projection,args.moe_router_bank_tail,args.moe_arrival_tiles,
        args.moe_receiver_append,args.moe_shared_wave_overlap,args.moe_split_dispatch,
        args.index_implicit_positions,args.expert_up_panel_cache,args.moe_return_burst_payload_bytes,
        args.ssm_native_e8m0,args.moe_return_egress_sender,args.moe_return_source_sram,
        args.moe_return_sram_spill,args.index_score_keys,args.swa_verify_reuse,
        args.expert_mx_profile,args.expert_mx_ops,args.moe_expert_wave_interleave,args.full_step,
        args.moe_adaptive_return_path,args.index_reuse_private_history,args.kv_split_compression_gate,
        args.index_query_overlap_compression,args.moe_early_expert_tile,args.engram_prefetch,
        args.moe_stream_return_tiles,args.moe_early_expert_index,args.moe_server_relay_dispatch,
        args.moe_coalesce_ready_returns,args.attention_row_multicast,args.moe_router_split_k,
        args.moe_router_die_local,args.index_prefetch_immutable,args.swa_prefetch_history,
        args.kv_compression_split_k,args.moe_shared_ready_combine,args.moe_return_prefetch_before_rx,
        args.moe_return_stripe_senders,args.moe_return_pair_ports,args.expert_prefetch_panel_weights,
        args.expert_balanced_columns,args.mhc_distributed_norm,args.attention_stream_kv_queries,
        args.tree_plan_cache_entries,args.mhc_carried_mix,args.engram_segment_wkv_input,args.moe_return_pair_hbm,
        args.moe_dispatch_pair_hbm,args.moe_dispatch_pair_store_hbm,args.index_early_prefix_score,
        args.moe_adaptive_dispatch_path,args.moe_separate_expert_staging,args.moe_replica_owner_server,
        args.hbm_pipeline_first_access,args.decode_layer_wave_handoff,args.attention_shifted_row_multicast,
        args.moe_return_two_sram_senders,args.decode_layer_wave_ready_bank,args.index_keep_prefix_tile,
        args.moe_return_source_retirement,args.moe_dispatch_four_way_hbm,args.moe_relay_duplicate_rows,
        args.moe_return_early_wave_priority,args.attention_selected_kv_cache,
        args.moe_return_ready_wave_priority,args.moe_return_dual_aux,
        args.engram_lookup_before_returns,args.moe_independent_server_ports,args.index_keep_query_pairs,
        args.moe_return_stream_sram_shards,args.moe_buffered_return_switch,
        args.moe_return_fill_link_gaps,args.attention_share_selected_kv_on_die,
        args.moe_split_dispatch_entry_only,args.hbm_concurrent_shares,args.engram_wave_handoff,
        args.index_mx_prefix,args.moe_elastic_return_switch,args.index_mx_query_window,
        args.moe_server_fabric_multicast,args.moe_return_head_gate,args.moe_dispatch_source_retirement,
        args.engram_lookup_before_dispatch,args.engram_lookup_sram_slots,args.moe_interleave_dispatch_return,
        args.moe_interleave_reserve_dispatch_slots,args.expert_pair_wait_us,args.moe_interleave_ready_experts,
        args.moe_return_focus_wave,args.index_prefix_before_returns,args.index_private_keys_from_append,
        args.expert_bf16_m16_tail,args.no_hbm,args.nohbm_expert_inbox,args.nohbm_shared_input,
        args.moe_balance_server_ports,args.nohbm_die_selected_kv,
        args.nohbm_direct_attention_reductions,args.nohbm_rightsize_workspace,args.nohbm_die_swa,
        args.nohbm_direct_index,args.nohbm_index_return_disjoint,args.nohbm_stripe_kv_history,
        args.nohbm_kv_fill_fanout,args.nohbm_engram_projection_sram,args.nohbm_coalesced_output,
        args.nohbm_expanded_kv_waves,args.nohbm_compact_expanded_kv,args.nohbm_return_inbox,
        args.nohbm_die_output_reduce,args.nohbm_engram_coalesced_input,args.nohbm_balance_kv_history_banks,
        args.nohbm_replicate_l2_kv,args.nohbm_early_selected_kv,args.nohbm_engram_row_trace,
        args.moe_return_single_wave_packets,args.nohbm_engram_hot_rows,args.nohbm_engram_input_slots,
        args.nohbm_engram_source_multicast,args.nohbm_engram_segmented_multicast,args.nohbm_return_mxfp8,
        args.nohbm_return_mxfp8_shards,args.nohbm_return_inbox_early,args.nohbm_index_mx_tail,
        args.nohbm_index_early_exchange,args.nohbm_read_retained_kv_in_place,args.nohbm_l2_body_replicas_only,
        args.nohbm_return_unpack_on_bank,args.nohbm_archive_inactive_kv,
        args.nohbm_direct_dispatch_window_rows,args.nohbm_index_query_multicast,args.nohbm_wo_b_column_shards,
        args.nohbm_qa_multicast,args.nohbm_qa_distributed,args.nohbm_index_incremental_topk,
        args.nohbm_expanded_kv_wave_ids,args.nohbm_l2_cold_prefix_rows,args.nohbm_l2_restore_layer,
        args.nohbm_expert_activation_multicast,args.nohbm_l2_query_pipeline,args.nohbm_l2_direct_owner_gather,
        args.nohbm_l2_share_expansion,args.nohbm_weight_staging_bytes,args.nohbm_reused_kv_query_pipeline,
        args.nohbm_engram_project_before_returns,args.nohbm_wo_b_l2_die_k,args.nohbm_l2_retained_in_place,
        args.nohbm_l2_share_expansion_rows,args.nohbm_expert_a_prefetch,args.nohbm_expert_down_m16_tail,
        args.nohbm_prefetch_shared_combine,args.nohbm_per_core_weight_staging,args.nohbm_kv_reuse_engram_sram,
        args.nohbm_l2_split_qk,args.nohbm_l2_early_current_kv,args.nohbm_l2_gather_rows,args.nohbm_die_expand_swa,
        args.nohbm_index_topk_per_die,args.nohbm_l2_restore_chunk_rows,args.nohbm_l2_restore_after_engram_waves,
        args.nohbm_l2_restore_pages_per_io,args.tail_capture_cards,args.nohbm_l2_restore_defer_replicas,
        args.probe_attention,args.layer_weight_reuse,args.early_qb,args.full_placement,args.reuse_index_groups,args.ring_multicast,args.short_index_merge,
        args.draft_panels,args.draft_ring,args.probe_draft,args.candidate_banks,args.later_kv_fanout,args.early_up_reuse,
        args.candidate_replicas,args.candidate_prefetch,args.overlap_queries,args.probe_candidates,args.pin_kv_layout,args.prefetch_weights,args.probe_window,args.weight_chunk_bytes,args.kv_handoff,args.stream_expert_inputs,args.expert_unpack_rows,
        args.prefetch_late_weights,args.independent_weight_packets,args.die_projection_layers,args.draft_weight_prefetch,args.target_expert_a_prefetch,
        args.refresh_kv_pipeline,args.request_rings,args.reuse_ring_late,args.draft_ring_late,args.die_io_full_mesh,args.deepinfer_expert_fp8,args.port_gbps,args.pe_model)
