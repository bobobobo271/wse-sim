"""Compare tiled kernels on the fixed cold B64 prefix or full decode step."""
import argparse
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
    unit_busy = dict.fromkeys(('Cube','Vec'),0)
    for key, stat in scheduler.stats.items():
        unit = key.rsplit('/',1)[-1]
        if unit in unit_busy:
            unit_busy[unit] += stat['busy_ticks']
        resource = scheduler.resources[key]
        if resource['kind'] != 'link' or not stat['bytes']:
            continue
        if 'Shared Port' in key:
            family = 'server_shared_port'
        elif '/Interdie/' in key:
            family = 'interdie'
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
    return dict(model_ticks=model_ticks,
                whole_system_unit_busy={k:dict(unit_count=units[k],busy_ticks=v,
                                             fraction=v/(units[k]*model_ticks))
                                        for k,v in unit_busy.items()},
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
        expert_bf16_m16_tail=False):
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
            raise ValueError('M16 tail experiment requires the BF16 panel path')
        h['expert_bf16_m16_tail'] = True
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
    model = json.loads((ROOT/'configs/comparison/model.json').read_text())
    output.mkdir(parents=True,exist_ok=False)
    if ssm_vector is not None:
        (output/'vector_probe.json').write_bytes(probe_bytes)
    if ssm_native_e8m0 is not None:
        (output/'native_e8m0_probe.json').write_bytes(native_bytes)
    if expert_mx_profile is not None:
        (output/'expert_mx_profile.json').write_bytes(mx_bytes)
    source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [*sorted((ROOT/'fixed_ep64').glob('*.py')),
                             *sorted((ROOT/'comparison').glob('*.py')),Path(__file__)]}
    started = time.perf_counter()
    workload = PeerReturnWorkload if moe_peer_return else DirectHBMWorkload
    if attention_moe_overlap:
        workload = AttentionMoEOverlapWorkload
    w = workload(h,model,4096,capture_card0,'gap_backfill','expert_streaming')
    if index_prefix_before_returns:
        w.index_prefix_prefetch_last_layer = 39 if full_step else num_layers-1
    s = w.s
    if full_step:
        return run_full_step(w, h, raw, output, capture_card0, source_sha256, started)
    w.route_cursor = 3
    deps = [s.join('initial',[]) for _ in range(64)]
    s.context = {'iteration_id':1,'run_id':case}
    layers = []
    if capture_card0:
        capture = Card0Capture(output/'front5_resource_capture')
        s.sink = capture.record
        s.capture_filter = capture.accepts
    for layer in range(num_layers):
        if capture_card0:
            capture.start_layer(layer)
        s.advance_frontier(w.decode_layer_frontier(deps,layer))
        s.context['layer_id'] = layer
        if layer == 0:
            deps = [w.stage(c,'target.embedding',[d],256*5120*2,256*5120*2,cores=AUX)
                    for c,d in enumerate(deps)]
        if layer == 1:
            deps = [w.engram(c,d,256,layer) for c,d in enumerate(deps)]
        attn = [w.attention(c,d,layer,256,False) for c,d in enumerate(deps)]
        locality = route_locality(w,w.route_cursor)
        deps = w.moe(attn,256,False)
        assert w.pipeline_stats['contribution_rows']==(layer+1)*64*256*6
        layers.append(dict(layer=layer,end_tick=max(d.end for d in deps),events=s.count,routed_rows=locality,
                           panel=dict(w.panel_stats)))
        print(json.dumps({'case':case,**layers[-1],'end_ms':layers[-1]['end_tick']/66e6}),flush=True)
    assert max(s.free.values())<=layers[-1]['end_tick']
    if capture_card0:
        capture.close()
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
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    if capture_card0:
        capture.finish(hashlib.sha256(summary.encode()).hexdigest())


def run_full_step(w, hardware, reference, output, capture_card0, source_sha256, started):
    scheduler = w.s
    capture = Card0Capture(output/'front5_resource_capture') if capture_card0 else None
    if capture is not None:
        scheduler.capture_filter = capture.accepts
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
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    if capture is not None:
        capture.finish(hashlib.sha256(summary.encode()).hexdigest(),
                       scope='full decode step, target layers 0–4, Card 0 and associated external links')
    return result


class Card0Capture:
    def __init__(self,output):
        self.output = output
        self.output.mkdir()
        self.paths,self.ops = {},{}
        self.counts,self.minima,self.maxima = [],[],[]
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def start_layer(self,layer):
        self.close()
        assert layer==len(self.counts)
        self.stream = gzip.open(self.output/f'layer_{layer}.jsonl.gz','wt',compresslevel=1)
        self.counts.append(0)
        self.minima.append(None)
        self.maxima.append(0)

    @staticmethod
    def accepts(path,context,meta):
        if not path:
            return False
        return path.startswith('System/Cards/Card 0/') or (path.startswith('System/Interconnect/') and (
            meta.get('source_router',context.get('source_router',-160))//160==0
            or meta.get('target_router',context.get('target_router',-160))//160==0
            or any(r//160==0 for r in meta.get('target_routers',()))))

    def record(self,e,_):
        path = e['resource']
        if not self.accepts(path,{},e):
            return
        start,end,ready = e['start_tick'],e['end_tick'],e['ready_tick']
        assert 0<=ready<=start<end
        op = self.ops.setdefault(e['op_name'],len(self.ops))
        def write(resource,stop,event_id,nbytes,flops):
            track = self.paths.setdefault(resource,len(self.paths))
            row = (track,start,stop,ready,op,event_id,nbytes,flops,e['dependency_ids'])
            self.stream.write(json.dumps(row,separators=(',',':'))+'\n')
            self.counts[-1] += 1
        write(path,end,e['event_id'],e['bytes'],e['FLOPs'])
        workers = e.get('vec_worker_ticks',())
        if workers:
            assert max(workers)==end-start and path.endswith('/Vec')
            core = path.removesuffix('/Vec')
            for pe,duration in enumerate(workers):
                if duration:
                    # Model sub-intervals share the parent's input dependencies.
                    # Their IDs occupy a separate range from scheduler events.
                    write(f'{core}/PE {pe}/Vec', start+duration,
                          -1-e['event_id']*4-pe,0,0)
        self.minima[-1] = start if self.minima[-1] is None else min(start,self.minima[-1])
        self.maxima[-1] = max(end,self.maxima[-1])

    def finish(self,summary,scope='cold target layers 0–4, Card 0 and associated external links'):
        meta = dict(paths=list(self.paths),ops=list(self.ops),layer_events=self.counts,
                    min_tick=self.minima,max_tick=self.maxima,reference_sha256=summary,
                    scope=scope)
        (self.output/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--case',choices=('baseline','acc','matmul'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--capture-card0',action='store_true')
    parser.add_argument('--combine-tile-rows',type=int,default=0,choices=(0,4,8,16,32))
    parser.add_argument('--return-ready-order',action='store_true')
    parser.add_argument('--index-prefix-merge',action='store_true')
    parser.add_argument('--direct-combine-receive',action='store_true')
    parser.add_argument('--dispatch-source-ready',action='store_true')
    parser.add_argument('--mhc-split-k',action='store_true')
    parser.add_argument('--expert-decoded-panels',action='store_true')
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
                        help='Use a short BF16 gate/up tail with explicit FP32 partial sums')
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
    parser.add_argument('--ssm-vector',type=Path,help='SSM Vector scale probe summary (Matmul case)')
    parser.add_argument('--ssm-native-e8m0',type=Path,help='SSM packed E8M0 conversion and broadcast-multiply probe')
    args=parser.parse_args()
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
        args.expert_bf16_m16_tail)
