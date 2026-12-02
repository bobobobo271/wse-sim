#!/usr/bin/env python3
"""Audit one completed fixed EP64 case without requiring all six batch points."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(run, baseline=None):
    run = Path(run)
    result = json.loads((run / 'b64/summary.json').read_text())
    h = result['hardware']
    checks = {}
    checks['complete_and_drained'] = result['all_services_drained'] and result['model_ticks'] > 0
    checks['two_iterations'] = len(result['iteration_end_ticks']) == 2
    checks['measured_interval'] = result['model_ticks'] == result['iteration_end_ticks'][1] - result['iteration_end_ticks'][0]
    checks['fixed_deployment'] = all(result[k] == v for k, v in {
        'batch_total': 4096, 'b_per_rank': 64, 'ep': 64, 'instances': 1,
        'attention_dp_per_instance': 64, 'cp': 1, 'cross_card_tp': 1, 'pp': 1, 'enp': 64}.items())
    checks['port_contract'] = (h['su_ports_per_card'] == 15
        and h['su_wire_Bps_per_card'] == 7 * 56e9
        and h['server_nic_wire_Bps_per_card'] == 8 * 56e9
        and h['server_uplink_wire_Bps'] == 8 * 56e9)
    checks['config_hash'] = hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest() == result['config_sha256']
    checks['source_hashes'] = all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == digest
                                   for p, digest in result['code_sha256'].items())
    memory = result['memory']
    checks['capacity'] = (memory['within_capacity']
        and memory['per_card_hbm_bytes'] <= h['hbm_bytes_per_card']
        and all(r['total'] <= h['sram_bytes_per_core'] for r in memory['per_core']))
    stats = result['resource_stats_two_iterations']
    violations = []
    counts = {}
    for resource, row in stats.items():
        limit = None
        category = None
        if '/NIC Port ' in resource or ' NIC Port ' in resource or ' Shared Port ' in resource or '/Mesh/Card ' in resource:
            limit, category = 56e9, 'external_or_mesh_ports'
        elif resource.endswith('/HBM/Aggregate port'):
            limit, category = h['hbm_Bps_per_card'], 'hbm'
        elif resource.endswith('/SRAM'):
            limit, category = h['sram_Bps_per_core'], 'sram'
        if limit is not None:
            counts[category] = counts.get(category, 0) + 1
            if row['bytes'] * 66e9 > limit * row['busy_ticks'] + 1:
                violations.append(resource)
    checks['service_bandwidth_limits'] = not violations
    checks['all_cards_hbm_observed'] = counts.get('hbm') == 64
    # This is a work-count audit. Numeric inference is not executed here.
    ledger = result['measured_workload_ledger']
    # Q projection is invoked once per M32 chunk: 8 target / 6 draft chunks.
    checks['target_40_and_draft_3_attention'] = ledger['attention.q_a']['calls'] == 64 * (40 * 8 + 3 * 6)
    checks['target_and_draft_heads'] = ledger['target.lm_head']['calls'] == ledger['dspark.lm_head']['calls'] == 64
    comparison = None
    if baseline:
        old = json.loads(Path(baseline).read_text())
        checks['same_operator_work_as_baseline'] = ledger == old['measured_workload_ledger']
        comparison = {
            'baseline': str(Path(baseline).resolve()),
            'baseline_step_seconds': old['T_step_seconds'],
            'step_change_percent': 100 * (result['T_step_seconds'] / old['T_step_seconds'] - 1),
            'host_change_percent': 100 * (result['host_simulation_seconds'] / old['host_simulation_seconds'] - 1),
            'scope': 'combined mesh, distributed HBM endpoints and port-bandwidth changes; not a single-variable experiment',
            'host_conditions': 'single run each; current run overlapped a short layer capture/render; descriptive, not isolated host benchmark'}
    report = {'passed': all(checks.values()), 'checks': checks, 'bandwidth_resource_counts': counts,
        'bandwidth_violations': violations, 'comparison': comparison,
        'scope': 'event-model completion, work counts, capacity, hashes and aggregate service-rate audit; no SSM/numeric calibration',
        'stats_window': 'warm plus measured iteration; queue sums are not critical-path latency'}
    (run / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--baseline')
    args = parser.parse_args()
    verify(args.run, args.baseline)
