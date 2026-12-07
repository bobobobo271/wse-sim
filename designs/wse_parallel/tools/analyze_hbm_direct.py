"""Read completed event summaries; never estimate missing durations."""
from collections import defaultdict
import hashlib, json, sys
from pathlib import Path
T=66e9

def kind(key):
    if '/NoC/' in key:return 'die_noc'
    if '/Interdie/' in key:return 'interdie'
    if '/External port/' in key:return 'die_external_port'
    if ' Shared Port ' in key:return 'server_shared_port'
    if ' NIC Port ' in key:return 'card_nic'
    if '/Mesh/Card ' in key:return 'server_mesh'
    if '/HBM/' in key:return 'hbm'
    return key.rsplit('/',1)[-1].lower()

def resources(result):
    h=result['hardware'];window=result['iteration_end_ticks'][-1]
    count={'cube':64*128,'vec':64*136,'sram':64*136,'mem':64*136,
           'die_noc':64*4*134,'interdie':64*6,'hbm':64,'die_external_port':64*4*2,
           'server_mesh':8*8*7,'server_shared_port':8*8*2,'card_nic':64*8*2}
    rates={'die_noc':h['noc_wire_Bps'],'interdie':h['interdie_wire_Bps'],
        'die_external_port':h['noc_wire_Bps'],'server_shared_port':h['server_uplink_wire_Bps']/8,
        'card_nic':h['server_nic_wire_Bps_per_card']/8,'server_mesh':h['su_wire_Bps_per_card']/7,
        'hbm':h['hbm_Bps_per_card'],'sram':h['sram_Bps_per_core'],'mem':h['sram_Bps_per_core']}
    grouped=defaultdict(list)
    for key,row in result['resource_stats_two_iterations'].items():
        grouped[kind(key)].append((key,row))
    report={}
    for group,entries in grouped.items():
        ranked=sorted(entries,key=lambda x:x[1]['busy_ticks'],reverse=True)
        def item(key,row):
            rate=rates.get(group)
            return {'resource':key,'service_ms':row['busy_ticks']/T*1e3,
                'service_occupancy_pct':100*row['busy_ticks']/window,
                'bytes_two_iterations':row['bytes'],'FLOPs_two_iterations':row['flops'],
                'payload_or_wire_rate_GB_s':row['bytes']/(window/T)/1e9,
                'byte_rate_fraction_of_raw_budget_pct':100*row['bytes']*T/window/rate if rate else None,
                'queue_resource_ms':row['queue_ticks']/T*1e3,'events':row['events']}
        total_busy=sum(r['busy_ticks'] for _,r in entries);den=count.get(group,len(entries))
        report[group]={'observed_resource_count':len(entries),'physical_denominator':den,
            'physical_denominator_note':'Cube denominator is 128 main compute cores/card; auxiliary cores excluded' if group=='cube' else 'configured physical resources including unobserved idle units',
            'service_occupancy_all_resources_pct':100*total_busy/(den*window),
            'service_occupancy_observed_resources_pct':100*total_busy/(len(entries)*window),
            'bytes_two_iterations':sum(r['bytes'] for _,r in entries),
            'FLOPs_two_iterations':sum(r['flops'] for _,r in entries),
            'top_service_resources':[item(k,r) for k,r in ranked[:8]],
            'max_average_iteration_service_ms':ranked[0][1]['busy_ticks']/T*1e3/2,
            'total_resource_service_ms':total_busy/T*1e3}
    return {'window':'warm plus measured iteration','window_ms':window/T*1e3,'groups':report,
            'caveats':['service occupancy includes nonpreemptive reservation guards and can exceed byte-rate utilization',
                'resource service and queue times overlap across resources and are not additive critical-path components',
                'NoC bytes are per-hop wire bytes; do not treat their sum as end-to-end payload']}

def quantile(values,p):
    a=sorted(values);i=(len(a)-1)*p;lo=int(i);hi=min(lo+1,len(a)-1)
    return a[lo]+(a[hi]-a[lo])*(i-lo)

def phases(r):
    events=[e for e in r['phase_events'] if e['iteration']==1]
    layers=defaultdict(dict);percard=defaultdict(lambda:defaultdict(float))
    for e in events:
        phase=e['name'];d=(e['complete_tick']-e['ready_tick'])/T*1e3
        layers[e['layer']].setdefault(phase,[]).append(e)
        percard[e['card']][phase]+=d
    out=[]
    for layer,groups in layers.items():
        row={'layer':layer,'stage':'draft' if layer>=40 and layer<43 else 'target','phases':{}}
        all_events=[e for es in groups.values() for e in es]
        row['envelope_first_ready_to_last_complete_ms']=(max(e['complete_tick'] for e in all_events)-min(e['ready_tick'] for e in all_events))/T*1e3
        for phase,es in groups.items():
            durations=[(e['complete_tick']-e['ready_tick'])/T*1e3 for e in es]
            row['phases'][phase]={'cards':len(es),'min_ms':min(durations),'median_ms':quantile(durations,.5),
              'p95_ms':quantile(durations,.95),'max_ms':max(durations),'mean_ms':sum(durations)/len(durations),
              'first_ready_ms_from_measured_start':(min(e['ready_tick'] for e in es)-r['iteration_end_ticks'][0])/T*1e3,
              'last_complete_ms_from_measured_start':(max(e['complete_tick'] for e in es)-r['iteration_end_ticks'][0])/T*1e3}
        out.append(row)
    return {'window':'measured iteration only','event_count':len(events),
        'layers':sorted(out,key=lambda x:x['envelope_first_ready_to_last_complete_ms'],reverse=True),
        'per_card_phase_envelope_totals_ms':dict(percard),
        'caveat':'Each ready-to-complete phase includes dependency/queue wait. Layer envelopes across cards can overlap. These are not additive critical-path service costs.'}

if __name__=='__main__':
    import argparse
    from verify_dataflow_comparison import read_case
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',required=True);parser.add_argument('--run',required=True)
    args=parser.parse_args();OLD,_=read_case(args.baseline);NEW,_=read_case(args.run)
    if not NEW.exists():raise SystemExit('Completed summary not available; no analysis produced.')
    old,new=(json.loads(p.read_text()) for p in (OLD,NEW))
    assert new['all_services_drained'] and new['model_ticks']>0
    a,b=resources(old),resources(new)
    output={'baseline':str(OLD),'updated':str(NEW),'inputs_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (OLD,NEW)},
      'condition':{'cards':64,'batch_per_rank':64,'batch_total':4096,'context':131072,'shared_prefix':126976,'nextn':3,'tau':3.25,'warm_iterations':1,'measured_iterations':1},
      'comparison_scope':'Combined HBM wiring correction, explicit SRAM staging and local-pipeline optimizations; not an isolated HBM-only ablation',
      'metrics':{k:{'baseline':old[k],'updated':new[k],'change_percent':100*(new[k]/old[k]-1)} for k in ('T_step_seconds','X_tokens_s_user','Y_tokens_s_card','host_simulation_seconds','events')},
      'baseline_resources':a,'updated_resources':b,'measured_phases':phases(new),
      'resource_changes':{k:{'baseline_service_occupancy_pct':a['groups'][k]['service_occupancy_all_resources_pct'],
        'updated_service_occupancy_pct':b['groups'][k]['service_occupancy_all_resources_pct'],
        'byte_change_percent':100*(b['groups'][k]['bytes_two_iterations']/a['groups'][k]['bytes_two_iterations']-1) if a['groups'][k]['bytes_two_iterations'] else None,
        'max_resource_average_iteration_service_ms_before':a['groups'][k]['max_average_iteration_service_ms'],
        'max_resource_average_iteration_service_ms_after':b['groups'][k]['max_average_iteration_service_ms']} for k in sorted(set(a['groups'])&set(b['groups']))},
      'direct_hbm_stats':new['direct_hbm_stats'],'direct_staging_stats':new['direct_staging_stats'],
      'capacity':{'max_static_sram_per_core_bytes':max(x['total'] for x in new['memory']['per_core']),
        'static_sram_per_card_bytes':new['memory']['per_card_sram_bytes'],'hbm_per_card_bytes':new['memory']['per_card_hbm_bytes'],
        'scope':'static placement plus explicit new buffer allocations only; oversized LM-head fallback live set not fully verified'},
      'evidence_limits':['The baseline has no full-run phase envelopes, so before/after per-layer phase costs cannot be derived from its summary.',
        'No new SSM or checkpoint numerical calibration is performed.',
        'Host times are single run observations; source changes and concurrent host work differ.']}
    counts=[]
    for result in (old,new):
        grouped=defaultdict(int)
        for key,row in result['resource_stats_two_iterations'].items():grouped[kind(key)]+=row['events']
        grouped['logical_joins_and_other']=result['events']-sum(grouped.values());counts.append(grouped)
    deltas={key:{'before':counts[0].get(key,0),'after':counts[1].get(key,0),'delta':counts[1].get(key,0)-counts[0].get(key,0)} for key in set(counts[0])|set(counts[1])}
    output['event_count_attribution']=dict(sorted(deltas.items(),key=lambda x:x[1]['delta'],reverse=True))
    totals=defaultdict(list)
    for row in output['measured_phases']['per_card_phase_envelope_totals_ms'].values():
        for name,duration in row.items():totals[name].append(duration)
    output['owner_phase_totals']={name:{'mean_ms':sum(vals)/len(vals),'mean_fraction_step_pct':sum(vals)/len(vals)/(new['T_step_seconds']*1000)*100,'min_ms':min(vals),'max_ms':max(vals)} for name,vals in totals.items()}
    output['interpretation']={
      'scope':'Phase totals include waits and locate expensive phases; per-resource work amounts are non-additive lower bounds, not a reconstructed critical path.',
      'hbm_rate':'Inspect HBM byte-rate fraction separately from joint-lease occupancy: the lease holds HBM until its endpoint SRAM completes.',
      'host_cost':'Compare event_count_attribution with wall time. Explicit per-core SRAM staging and finer Cube/Vec/MEM scheduling increase host work; these are single-run observations.',
      'network_cost':'Inspect wire-byte changes separately from event count; splitting into smaller transfers can reduce bytes while increasing scheduling overhead.'}
    dest=NEW.parent.parent/'bottleneck_analysis.json';dest.write_text(json.dumps(output,indent=2))
    print(json.dumps({'output':str(dest),'metrics':output['metrics'],'resource_changes':output['resource_changes'],'top_layers':output['measured_phases']['layers'][:5]},indent=2))
