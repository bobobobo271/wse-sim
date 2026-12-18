"""Compare two verified B64 steps using non-overlapping completion increments."""
import argparse
import hashlib
import json
from pathlib import Path

TICKS_PER_MS = 66_000_000
STAGES = [40,41,42,*range(40),43]


def records(root):
    raw = (root/'summary.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    result = json.loads(raw)
    def read(name):
        return json.loads((root/name).read_bytes())
    verified = read('verification.json')
    audit = read('lane_audit.json')
    metrics = read('comparison.json')
    if not (verified['passed'] and verified['checks'] and all(verified['checks'].values())
            and not verified['phase_audit']['violations']
            and verified['summary_sha256']==metrics['summary_sha256']==audit['sha256']==digest
            and [r['layer'] for r in audit['layers']]==list(range(5))
            and all(r['exclusive'] and r['events']>0 for r in audit['layers'])
            and result['all_services_drained'] and result['full_step']
            and [r['layer'] for r in result['stage_boundaries']]==STAGES
            and result['stage_boundaries'][-1]['end_tick']==result['model_ticks']):
        raise ValueError(f'Incomplete or mismatched run: {root}')
    return result, metrics, len(verified['checks'])


def increments(rows):
    prev = 0
    steps = []
    for r in rows:
        if not (0 <= r['ready_tick'] <= r['end_tick'] and prev<=r['end_tick']):
            raise ValueError('Invalid stage boundary')
        steps.append(r['end_tick']-prev)
        prev = r['end_tick']
    return steps


def compare(old_dir,new_dir):
    old, a, _ = records(old_dir)
    new, b, checks = records(new_dir)
    for field in ('tau','ep','b_per_rank','batch_total','warmup_iterations','cp','enp',
                  'attention_dp_per_instance','cross_card_tp','pp'):
        if old[field]!=new[field]:
            raise ValueError(f'Unequal deployments: {field}')
    if a['deepinfer_950dt']!=b['deepinfer_950dt']:
        raise ValueError('Different reference points')
    refs = [r['reference_sha256'] for r in (old,new)]
    if refs[0]!=refs[1] and refs!=[
        '2cfbc8dcf4fe1c497d7d65f21f86fbfcfee609e2ea47d1a4ac82e204933cd341',
        '2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809',
    ]:
        raise ValueError('Different model inputs outside the published d7f4699 migration')
    for key in ('no_hbm','cards','cores_per_die','dies_per_card','pes_per_core','core_hz',
                'pe_cube_flops_per_cycle','pe_vec_fp32_lanes','cellreg_bytes_per_pe',
                'hbm_Bps_per_card','hbm_bytes_per_card','sram_bytes_per_core','sram_Bps_per_card',
                'h2d_Bps_per_card','ssd_model','interdie_wire_Bps','noc_wire_Bps',
                'server_nic_wire_Bps_per_card','server_uplink_wire_Bps','seed'):
        if old['hardware'][key]!=new['hardware'][key]:
            raise ValueError(f'Changed hardware or workload: {key}')
    if (old_dir/'sram_placement.json').read_bytes()!=(new_dir/'sram_placement.json').read_bytes():
        raise ValueError('SRAM placement changed')
    if (old['no_hbm']['kv']!=new['no_hbm']['kv']
            or old['pipeline_stats']['contribution_rows']!=new['pipeline_stats']['contribution_rows']):
        raise ValueError('KV or expert contribution mismatch')
    for op in ('expert.gate','expert.up','expert.down'):
        for key,metric in [('.panel_accumulate','FLOPs'),('.output_write','logical_bytes')]:
            if old['workload_ledger'][op+key][metric]!=new['workload_ledger'][op+key][metric]:
                raise ValueError(f'Changed workload: {op+key}')
    left,right = (increments(r['stage_boundaries']) for r in (old,new))
    def delta(name,i,j):
        u,v = sum(left[i:j]),sum(right[i:j])
        return dict(stage=name,old_ms=u/TICKS_PER_MS,new_ms=v/TICKS_PER_MS,
                    change_us=(v-u)/66000,change_pct=100*(v/u-1))
    groups = [delta('draft',0,3)]
    groups.extend(delta(f'{i}-{i+4}',i+3,i+8) for i in range(0,40,5))
    groups.append(delta('output',43,44))
    metrics = {}
    for key in ('Cube','Vec.INT','Vec.FMA','Vec.LNEXP'):
        metrics[key] = [100*r['resource_utilization']['whole_system_unit_busy'][key]['fraction']
                        for r in (old,new)]
    stages=[]
    for i,layer in enumerate(STAGES):
        x,y = (r['stage_boundaries'][i] for r in (old,new))
        stages.append(dict(**delta(layer,i,i+1),
                           end_change_us=(y['end_tick']-x['end_tick'])/66000,
                           span_change_us=((y['end_tick']-y['ready_tick'])-
                                           (x['end_tick']-x['ready_tick']))/66000))
    return dict(old_sha256=a['summary_sha256'],new_sha256=b['summary_sha256'],checks=checks,
                scope='Consecutive end-tick differences. Groups add to the step. The separate front5 envelope includes draft overlap.',
                groups=groups,stages=stages,
                step=delta('full',0,44),busy_pct=metrics,
                front5_envelope_ms=[(r['front5_end_tick']-r['front5_origin_tick'])/TICKS_PER_MS
                                    for r in (old,new)],
                placement_match=True,expert_matmul_and_output_match=True,kv_row_counts_match=True,
                model_input_sha256=refs,
                deepinfer=b['deepinfer_950dt'],wse=b['wse_lite'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(args.old,args.new),indent=2))
