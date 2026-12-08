#!/usr/bin/env python3
"""Compare completed B64 cases with explicit, tightly scoped HBM wiring changes.

Uses summaries, tensor placement and phase envelopes; never reconstructs a
critical path by summing resource waits. No full simulation is launched.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TICKS_PER_SECOND = 66_000_000_000


def read_case(path):
    path = Path(path)
    if path.is_file():
        summary = path
    elif (path / 'b64/summary.json').exists():
        summary = path / 'b64/summary.json'
    else:
        summary = path / 'summary.json'
    return summary, json.loads(summary.read_text())


def resource_kind(name):
    if '/NoC/' in name: return 'die_noc'
    if '/Interdie/' in name: return 'interdie'
    if '/External port/' in name: return 'die_external_port'
    if ' Shared Port ' in name: return 'server_shared_port'
    if ' NIC Port ' in name: return 'card_nic'
    if '/Mesh/Card ' in name: return 'server_mesh'
    if '/HBM/' in name: return 'hbm'
    return name.rsplit('/', 1)[-1].lower()


def audit_resources(result):
    h = result['hardware']
    window = result['iteration_end_ticks'][-1]
    groups = defaultdict(list)
    errors = []
    bounds = {}
    for name, row in result['resource_stats_two_iterations'].items():
        kind = resource_kind(name)
        groups[kind].append((name, row))
        rate = {'die_noc': h['noc_wire_Bps'], 'interdie': h['interdie_wire_Bps'],
            'die_external_port': h['noc_wire_Bps'], 'server_shared_port': h['server_uplink_wire_Bps'] / 8,
            'card_nic': h['server_nic_wire_Bps_per_card'] / 8, 'server_mesh': h['su_wire_Bps_per_card'] / 7,
            'hbm': h['hbm_Bps_per_card'], 'sram': h['sram_Bps_per_core'],
            'mem': h['sram_Bps_per_core']}.get(kind)
        if min(row['bytes'], row['flops'], row['busy_ticks'], row['queue_ticks'], row['events']) < 0:
            errors.append({'resource': name, 'error': 'negative counter'})
        if rate and row['bytes'] * TICKS_PER_SECOND > rate * row['busy_ticks'] * (1 + 1e-12):
            errors.append({'resource': name, 'error': 'byte service rate exceeds hardware'})
        if kind == 'cube':
            ceiling = max(h['cube_flops_per_s_per_core'].values()) * h['cube_efficiency']
            if row['flops'] * TICKS_PER_SECOND > ceiling * row['busy_ticks'] * (1 + 1e-12):
                errors.append({'resource': name, 'error': 'Cube work exceeds maximum configured dtype rate'})
        if kind == 'vec':
            ceiling = h['vec_bytes_per_cycle'] * h['core_hz'] * h['vec_efficiency']
            if 4 * row['flops'] * TICKS_PER_SECOND > ceiling * row['busy_ticks'] * (1 + 1e-12):
                errors.append({'resource': name, 'error': 'Vec work exceeds configured operation rate'})
        if rate:
            lower = row['bytes'] / rate * 1000 / 2
            if kind not in bounds or lower > bounds[kind]['average_iteration_byte_bound_ms']:
                bounds[kind] = {'resource': name, 'bytes_two_iterations': row['bytes'],
                                'average_iteration_byte_bound_ms': lower}
    occupancy = {kind: {'resources': len(rows),
        'average_occupancy_percent': sum(r['busy_ticks'] for _, r in rows) / len(rows) / window * 100,
        'max_occupancy_percent': max(r['busy_ticks'] for _, r in rows) / window * 100,
        'bytes_two_iterations': sum(r['bytes'] for _, r in rows),
        'max_average_iteration_service_ms': max(r['busy_ticks'] for _, r in rows) / TICKS_PER_SECOND * 1000 / 2}
        for kind, rows in groups.items()}
    return {'violations': errors, 'occupancy': occupancy, 'byte_bounds': bounds,
        'window_ticks': window, 'window': 'warm plus measured iteration',
        'bounds_note': 'total work divided by two: average per iteration, not measured-only critical path'}


def audit_phases(result):
    phases = result.get('phase_events', [])
    errors = []
    indexed = {}
    counts = Counter()
    ends = result['iteration_end_ticks']
    wave_handoff = result.get('hardware',{}).get('decode_layer_wave_handoff',False)
    handoffs = defaultdict(list)
    checked_waves = 0
    for wave in result.get('decode_wave_profile',[]):
        key = (wave['iteration'],wave['card'],wave['layer'])
        it,card,layer = key
        if not wave_handoff or not (0<=it<len(ends) and 0<=card<64 and 1<=layer<40):
            errors.append(f'invalid decode handoff identity {key}')
            continue
        handoffs[key].append(wave)
    names = ['Attention ready-to-complete', 'MoE ready-to-complete',
             'dspark.lm_head ready-to-complete', 'target.lm_head ready-to-complete']
    for e in phases:
        key = (e['iteration'], e['card'], e['layer'], e['name'])
        if key in indexed: errors.append(f'duplicate phase {key}')
        indexed[key] = e
        counts[e['iteration'], e['name']] += 1
        it = e['iteration']
        if not 0 <= it < len(ends) or not 0 <= e['card'] < 64:
            errors.append(f'invalid phase identity {key}')
            continue
        start = 0 if it == 0 else ends[it-1]
        if not start <= e['ready_tick'] <= e['complete_tick'] <= ends[it]:
            errors.append(f'phase outside causal iteration bounds {key}')
    layers = [40, 41, 42, *range(40)]
    for it in range(len(ends)):
        for name, expected in zip(names, (43*64, 43*64, 64, 64)):
            if counts[it, name] != expected:
                errors.append(f'{it}/{name}: {counts[it,name]} != {expected}')
        for card in range(64):
            previous = 0 if it == 0 else ends[it-1]
            previous_ready = previous
            for layer in layers:
                a = indexed.get((it, card, layer, names[0]))
                m = indexed.get((it, card, layer, names[1]))
                if a is None or m is None:
                    errors.append(f'missing layer phase {it}/{card}/{layer}')
                    continue
                waves = handoffs.get((it,card,layer))
                predecessor_visible = previous<=a['ready_tick']
                if waves:
                    # A layer can start as soon as its first residual tile is
                    # committed. Every other tile still has its own producer.
                    expected_rows = result['b_per_rank']*4
                    wave_rows = sorted((w['first'],w['rows']) for w in waves)
                    owner_end = waves[0]['owner_complete_tick']
                    # Engram adds a gate after the preceding MoE before the
                    # residual is consumed by Attention in layers 1 and 14.
                    engram = layer in (1,14) and result['hardware'].get('engram_wave_handoff')
                    predecessor_visible = (
                        wave_rows==[(i,min(32,expected_rows-i)) for i in range(0,expected_rows,32)]
                        and (previous<=owner_end if engram else previous==owner_end)
                        and a['ready_tick']==min(w['residual_tick'] for w in waves)
                        and owner_end==max(w['residual_tick'] for w in waves)
                        and len({w['residual_event_id'] for w in waves})==len(waves)
                        and all(w['owner_complete_tick']==owner_end and w['bank'] in (0,1)
                                and 0<=w['residual_event_id']<=w['acquire_event_id']
                                and previous_ready<=w['residual_tick']<=w['acquire_tick']<=a['complete_tick']
                                for w in waves))
                    checked_waves += len(waves)
                if not (predecessor_visible and a['ready_tick'] <= a['complete_tick']
                        == m['ready_tick'] <= m['complete_tick']):
                    errors.append(f'invalid layer dependency {it}/{card}/{layer}')
                previous_ready = m['ready_tick']
                previous = m['complete_tick']
            for layer, name in ((42, names[2]), (43, names[3])):
                head = indexed.get((it, card, layer, name))
                predecessor = indexed.get((it, card, 42 if layer == 42 else 39, names[1]))
                if head and predecessor and head['ready_tick'] < predecessor['complete_tick']:
                    errors.append(f'head precedes MoE {it}/{card}/{layer}')
    if wave_handoff and checked_waves!=result.get('pipeline_stats',{}).get('decode_attention_waves'):
        errors.append('incomplete decode handoff records')
    return {'events': len(phases), 'violations': errors, 'decode_waves_checked': checked_waves,
        'counts': {f'{it}/{name}': count for (it, name), count in sorted(counts.items())},
        'semantics': 'ready-to-complete dependency envelopes include queueing, not resource busy slices'}



def hardware_changes(before, after, prefix=''):
    """Retain exact changed paths; never silently ignore capacity/rate changes."""
    changes = {}
    for key in sorted(set(before) | set(after)):
        path = prefix + key
        a, b = before.get(key), after.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            changes.update(hardware_changes(a, b, path+'.'))
        elif a != b:
            changes[path] = {'baseline': a, 'optimized': b}
    return changes


def audit_hardware(before, after):
    changes = hardware_changes(before, after)
    direct = after.get('hbm_connection_model') == 'direct_per_core_sram'
    allowed = {'hbm_connection_model', 'hbm_ports_per_card',
               'status.hbm_ports', 'status.hbm_arbitration'} if direct else set()
    errors = [key for key in changes if key not in allowed]
    if direct:
        if after.get('hbm_ports_per_card') != after['dies_per_card'] * after['cores_per_die']:
            errors.append('direct HBM endpoint count differs from logical core count')
        if before.get('hbm_connection_model') not in (None, 'direct_per_core_sram'):
            errors.append('unrecognized baseline HBM connection model')
        if before.get('hbm_connection_model') is None and before.get('hbm_ports_per_card') != 4:
            errors.append('unrecognized baseline HBM port count')
    return {'identical': not changes, 'direct_per_core_sram': direct,
            'allowed_changed_paths': sorted(allowed), 'changes': changes,
            'violations': errors,
            'scope': 'HBM connection changes only; capacities, rates, clocks, network, credits and other parameters must match exactly'}


def audit_direct_bytes(result):
    stats = result.get('direct_hbm_stats', {})
    resources = result['resource_stats_two_iterations']
    hbm = [v for k, v in resources.items() if '/HBM/' in k]
    sram = [v for k, v in resources.items() if k.endswith('/SRAM')]
    hbm_bytes = sum(v['bytes'] for v in hbm)
    sram_bytes = sum(v['bytes'] for v in sram)
    direct_bytes = stats.get('read_bytes', 0) + stats.get('write_bytes', 0)
    requests = stats.get('read_requests', 0) + stats.get('write_requests', 0)
    errors = []
    if not stats or min(stats.get('read_bytes', 0), stats.get('write_bytes', 0)) <= 0:
        errors.append('missing nonzero direct read/write evidence')
    if direct_bytes != hbm_bytes:
        errors.append('HBM resource bytes differ from direct read/write bytes')
    if sram_bytes < direct_bytes:
        errors.append('SRAM service bytes do not cover direct HBM endpoints')
    if requests != sum(v['events'] for v in hbm):
        errors.append('HBM event count differs from direct request count')
    if stats.get('endpoint_services', 0) < requests:
        errors.append('one or more direct requests have no serviced SRAM endpoint')
    if any(not isinstance(v, int) or v < 0 for v in stats.values()):
        errors.append('invalid direct service counter')
    return {'stats': stats, 'hbm_bytes': hbm_bytes, 'sram_bytes': sram_bytes,
            'direct_bytes': direct_bytes, 'violations': errors,
            'window': 'warm plus measured iteration',
            'note': 'HBM and SRAM bytes are two separate physical services; do not sum them as network payload. SRAM total also includes kernel operand traffic.'}

def verify(baseline, optimized, output=None, source_root=None):
    baseline_path, old = read_case(baseline)
    optimized_path, new = read_case(optimized)
    out = Path(output) if output else optimized_path.parent.parent
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    h = new['hardware']
    hardware = audit_hardware(old['hardware'], h)
    checks['only_authorized_hbm_connection_changes'] = not hardware['violations']
    checks['config_hashes_match_actual_configurations'] = all(r['config_sha256'] == hashlib.sha256(json.dumps(r['hardware'], sort_keys=True).encode()).hexdigest() for r in (old, new))
    direct_audit = audit_direct_bytes(new) if hardware['direct_per_core_sram'] else None
    if direct_audit is not None:
        checks['direct_hbm_byte_and_request_conservation'] = not direct_audit['violations']
    checks['source_model_and_tau_identical'] = new['source_metadata'] == old['source_metadata'] and new['tau'] == old['tau'] == 3.25
    fixed = {'batch_total': 4096, 'b_per_rank': 64, 'ep': 64, 'instances': 1,
             'attention_dp_per_instance': 64, 'cp': 1, 'cross_card_tp': 1, 'pp': 1, 'enp': 64}
    checks['same_fixed_b64_deployment'] = all(new[k] == old[k] == val for k, val in fixed.items())
    checks['same_outer_scheduler_pipeline'] = new['pipeline_policy'] == old['pipeline_policy'] == 'expert_streaming' and new['scheduling_policy'] == old['scheduling_policy'] == 'gap_backfill'
    checks['optimized_policy_selected'] = new.get('dataflow_policy') == 'local_pipeline'
    checks['both_complete_and_drained'] = all(r['all_services_drained'] and r['model_ticks'] > 0 for r in (old, new))
    checks['two_iterations_and_measurement_window'] = all(len(r['iteration_end_ticks']) == 2 and 0 < r['iteration_end_ticks'][0] < r['iteration_end_ticks'][1]
        and r['model_ticks'] == r['iteration_end_ticks'][1] - r['iteration_end_ticks'][0] for r in (old, new))
    checks['throughput_accounting'] = all(math.isclose(r['T_step_seconds'], r['model_ticks']/TICKS_PER_SECOND)
        and math.isclose(r['X_tokens_s_user'], r['tau']/r['T_step_seconds'])
        and math.isclose(r['Y_tokens_s_card'], 64*r['X_tokens_s_user']) for r in (old, new))
    checks['unchanged_port_budgets'] = h['su_wire_Bps_per_card'] == 7*56e9 and h['server_nic_wire_Bps_per_card'] == h['server_uplink_wire_Bps'] == 8*56e9

    old_place = json.loads((baseline_path.parent/'placement.json').read_text())
    new_place = json.loads((optimized_path.parent/'placement.json').read_text())
    prefix = old_place['per_card_allocations']
    allocations = new_place['per_card_allocations']
    extras = allocations[len(prefix):]
    checks['permanent_placement_preserved'] = allocations[:len(prefix)] == prefix and all(new_place[k] == old_place[k] for k in ('weights','target_slots','draft_slots'))
    prior_total = {r['core']: r['total'] for r in old['memory']['per_core']}
    checks['only_finite_cache_added'] = len(extras) == 136 and all(x['category'] == 'cache' and x['offset'] >= prior_total[x['core']]
        and x['offset']%4096 == 0 and x['allocated_bytes']%(256*1024) == 0 and x['offset']+x['allocated_bytes'] <= h['sram_bytes_per_core'] for x in extras)
    memory = new['memory']
    checks['all_capacity_bounds'] = memory['within_capacity'] and memory['per_card_hbm_bytes'] <= h['hbm_bytes_per_card'] and all(x['total'] <= h['sram_bytes_per_core'] for x in memory['per_core'])
    checks['memory_sum_and_cache_accounting'] = memory['per_card_sram_bytes'] == sum(x['total'] for x in memory['per_core']) and memory['temporary_weight_cache_bytes'] == sum(x['allocated_bytes'] for x in extras)
    checks['hbm_capacity_unchanged'] = memory['per_card_hbm_bytes'] == old['memory']['per_card_hbm_bytes']
    checks['finite_pipeline_banks'] = new['pipeline_layout']['bank_required_bytes'] == 3698688 and new['attention_layout']['bank_required_bytes'] == 3121152 and all(x['bank_required_bytes'] <= x['bank_stride_bytes'] for x in (new['pipeline_layout'],new['attention_layout'])) and 2*new['pipeline_layout']['bank_stride_bytes'] <= h['core_staging_bytes']
    cache = new.get('weight_cache_stats', {})
    checks['cache_reuse_observed'] = cache.get('hits', 0) > 0 and cache.get('avoided_hbm_bytes', 0) > 0 and cache.get('refill_bytes', 0) > 0

    before, after = old['measured_workload_ledger'], new['measured_workload_ledger']
    extra_decode = 64*8*512*4*(40*256*4+3*192*3)
    changes = {op: after.get(op,{}).get('FLOPs',0)-before.get(op,{}).get('FLOPs',0) for op in set(before)|set(after)}
    changes = {op: delta for op, delta in sorted(changes.items()) if delta}
    checks['same_operator_set'] = set(before) == set(after)
    checks['exact_math_except_declared_current_kv_decode'] = changes == {'attention.kv_unpack_scale': extra_decode}
    checks['attention_all_40_plus_3_layers'] = after['attention.q_a']['calls'] == 64*(40*8+3*6)
    checks['both_heads_present'] = after['target.lm_head']['calls'] == after['dspark.lm_head']['calls'] == 64

    source = Path(source_root) if source_root else ROOT
    mismatch = [name for name, digest in new['code_sha256'].items() if not (source/name).is_file() or hashlib.sha256((source/name).read_bytes()).hexdigest() != digest]
    checks['optimized_source_hashes_match'] = not mismatch
    old_resources, new_resources = audit_resources(old), audit_resources(new)
    phases = audit_phases(new)
    checks['resource_service_limits'] = not new_resources['violations']
    checks['phase_counts_and_dependencies'] = not phases['violations']
    metrics = ['T_step_seconds','X_tokens_s_user','Y_tokens_s_card','host_simulation_seconds','events']
    comparison = {'baseline': str(baseline_path.resolve()), 'optimized': str(optimized_path.resolve()),
        'metrics': {key: {'baseline': old[key], 'optimized': new[key], 'change_percent': 100*(new[key]/old[key]-1)} for key in metrics},
        'model_speedup': old['model_ticks']/new['model_ticks'], 'hardware_identical': hardware['identical'], 'hardware_audit': hardware, 'direct_hbm_audit': direct_audit,
        'operator_FLOPs_changes': changes, 'expected_current_kv_decode_extra_FLOPs': extra_decode,
        'baseline_resources': old_resources, 'optimized_resources': new_resources,
        'capacity': {'baseline': old['memory'], 'optimized': memory}, 'cache': cache,
        'capacity_evidence_scope': 'static placement plus explicitly sized expert/attention/communication buffers; oversized LM-head fallback runtime live set is not fully verified',
        'host_timing_note': 'single runs; inspect run manifests for concurrent host work, not a controlled host speed benchmark',
        'evidence_scope': 'complete event-model B64 comparison; no new checkpoint or SSM numerical calibration'}
    verification = {'passed': all(checks.values()), 'checks': checks, 'source_root': str(source.resolve()),
        'source_hash_mismatches': mismatch, 'hardware_audit': hardware, 'direct_hbm_audit': direct_audit, 'phase_audit': phases, 'resource_violations': new_resources['violations'],
        'expected_current_kv_decode_extra_FLOPs': extra_decode,
        'capacity_evidence_scope': 'all_capacity_bounds checks static allocation totals, not every runtime temporary live set; see validation/hbm_scope_audit.json',
        'all_runtime_capacity_verified': False,
        'traffic_note': 'KV distribution/cache/pipeline intentionally change bytes and event counts; only math change is declared current-KV decode'}
    (out/'verification.json').write_text(json.dumps(verification, indent=2))
    (out/'comparison.json').write_text(json.dumps(comparison, indent=2))
    print(json.dumps({'passed': verification['passed'], 'checks': checks, 'metrics': comparison['metrics'],
        'phase_violations': phases['violations'], 'resource_violations': new_resources['violations']}, indent=2))
    return verification, comparison


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--optimized', required=True)
    parser.add_argument('--output')
    parser.add_argument('--source-root', help='optional frozen source_snapshot containing fixed_ep64/ and comparison/')
    args = parser.parse_args()
    result, _ = verify(args.baseline,args.optimized,args.output,args.source_root)
    raise SystemExit(0 if result['passed'] else 1)
