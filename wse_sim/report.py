"""Validate the full B64 measurement and compare it with the official 950DT point."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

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






ROOT = Path(__file__).resolve().parent
TICKS_PER_MS = 66_000_000


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')


def report(run):
    summary_bytes = (run/'summary.json').read_bytes()
    result = json.loads(summary_bytes)
    hardware = result['hardware']
    reference_path = ROOT/'data/950dt_digitized.json'
    reference_bytes = reference_path.read_bytes()
    reference = json.loads(reference_bytes)
    source = reference['source']
    point = next(p for p in reference['points'] if p['b_per_dp']==64)
    steps = result['stage_boundaries']
    by_layer = {stage['layer']:stage for stage in steps}
    ledger = result['measured_workload_ledger']
    capture = json.loads((run/'front5_resource_capture/manifest.json').read_text())
    phase_audit = audit_phases(result)
    step_ms = result['model_ticks']/TICKS_PER_MS
    user_tps = result['tau']*1000/step_ms
    card_tps = result['b_per_rank']*user_tps
    summary_sha256 = hashlib.sha256(summary_bytes).hexdigest()
    checks = {
        'single_cold_step_drained': result['full_step'] and result['warmup_iterations']==0
            and result['iteration_end_ticks']==[result['model_ticks']],
        'step_drained': result['all_services_drained'] and result['model_ticks']==steps[-1]['end_tick'],
        'all_stages': [stage['layer'] for stage in steps]==[40,41,42,*range(40),43],
        'fixed_deployment': (result['b_per_rank'],result['batch_total'],result['ep'],
                             result['attention_dp_per_instance'],result['cp'],
                             result['cross_card_tp'],result['pp'],result['enp'])==(64,4096,64,64,1,1,1,64),
        'phase_dependencies': not phase_audit['violations'],
        'expert_contributions': result['pipeline_stats']['contribution_rows']==4096*(3*3*3+40*4*6),
        'engram_and_sampling': ledger['engram.hash']['calls']==128
            and all(ledger[op]['calls']==64 for op in ('target.output_norm','target.lm_head',
                    'target.verify_sample','dspark.lm_head','dspark.markov','dspark.confidence_sample',
                    'dspark.features','dspark.main_kv')),
        'capacity': result['memory']['per_card_hbm_bytes']<=hardware['hbm_bytes_per_card']
            and all(row['total']<=hardware['sram_bytes_per_core'] for row in result['memory']['per_core']),
        'throughput': result['tau']==source['tau'] and math.isclose(result['X_tokens_s_user'],user_tps)
            and math.isclose(result['Y_tokens_s_card'],card_tps),
        'capture_from_this_run': capture['reference_sha256']==summary_sha256
            and len(capture['layer_events'])==5 and all(capture['layer_events'])
            and all(by_layer[layer]['ready_tick']<=capture['min_tick'][layer]
                    <=capture['max_tick'][layer]<=result['model_ticks'] for layer in range(5)),
    }
    if hardware.get('no_hbm'):
        from wse_sim.engine.scheduler import split
        from wse_sim.model.mapping import align
        from wse_sim.model.storage import BANKS, CARD_SRAM, CARD_SRAM_RATE, CORE_COUNT, PAGE, SSD_CAPACITY
        memory = result['memory']
        allocations = json.loads((run/'sram_placement.json').read_text())
        by_core = defaultdict(list)
        regions = defaultdict(dict)
        for row in allocations:
            if row['allocated_bytes']:
                by_core[row['core']].append(row)
            if row['tensor'] in ('kv_history','swa','candidate_ids','candidate_replica'):
                regions[row['tensor']][row['core']] = row['valid_bytes']
        core_ends = {}
        placement_valid = True
        for core, ranges in by_core.items():
            end = 0
            for row in sorted(ranges, key=lambda r: r['offset']):
                placement_valid &= (row['offset']>=end and row['offset']%PAGE==0
                                    and 0<=row['valid_bytes']<=row['allocated_bytes'])
                end = row['offset']+row['allocated_bytes']
            core_ends[core] = end
        rounds = Counter((row['card'],row.get('engram_layer',1))
                         for row in result['no_hbm']['host_requests'] if row['op']=='engram.lookup')
        kv_banks = memory['kv_history_bank_by_lane']
        kv_history = memory['kv_bytes']-memory['index_prefix_sram']
        if hardware.get('reuse_index_groups'):
            kv = result['no_hbm']['kv']
            cache = result['selected_kv_cache_stats']
            rows = 64*256*512
            expanded = 64*hardware['nohbm_expanded_kv_waves']*32*512
            checks.update(
                index_fills=kv.get('history_sram_selected_rows',0)==8*rows,
                reused_selections=kv.get('cross_layer_selected_rows',0)==30*rows,
                packed_hits=kv.get('die_cached_selected_rows',0)==30*(rows-expanded),
                expanded_hits=kv.get('expanded_selected_rows',0)==30*expanded,
                eight_group_reuse=cache['hit_kv_rows']==8*30*expanded
                    and cache['fill_kv_rows']==8*8*expanded,
            )
            if hardware.get('nohbm_kv_reuse_engram_sram'):
                checks.update(engram_alias_readers=cache.get('engram_alias_readers')==64*8,
                              engram_alias_gate_releases=cache.get('engram_alias_gate_releases')==64*2)
        if hardware.get('draft_panels'):
            checks['draft_expert_rows'] = result['expert_panel_stats']['draft_rows']==4096*3*3*3
        if hardware.get('draft_ring'):
            ring = result['no_hbm']['kv']
            checks.update(draft_history=ring['draft_history_rows']==4096*3*128,
                          draft_destinations=ring['draft_delivered_rows']==64*3*141312,
                          draft_append=ring['draft_append_rows']==4096*3*3)
        if hardware.get('early_up_reuse'):
            checks['early_up_cache'] = result['expert_panel_stats']['early_up_tiles']>0
        if hardware.get('candidate_banks'):
            scores = result['index_score_bytes']
            layout = memory['candidate_layout']
            checks.update(candidate_keys=scores['candidate_rows']==64*4*256*16384,
                          candidate_ids_written=scores['candidate_ids_written']==64*256*2048*4,
                          candidate_ids_read=scores['candidate_ids_read']==64*4*256*2048*4,
                          candidate_id_layout=regions['candidate_ids']==dict.fromkeys(BANKS,131072),
                          candidate_workspace=2*layout['workspace_stride']<=3854336
                            and layout['bank_end']+3997696<=7716864)
        if hardware.get('candidate_replicas'):
            traffic = result['no_hbm']['sram_backing']
            replicas = memory['candidate_replicas']
            reserved = align((126976+64*4104)*17)+2*65536
            checks['replica_layout'] = (regions['candidate_replica']==dict.fromkeys(BANKS,reserved)
                                        and replicas['bank_bytes']==reserved
                                        and replicas['request_bytes']==65536)
            for region,size,copies in (('candidate_append',64*256*68,4),
                                       ('candidate_requests',64*4*256*2048*4,4),
                                       ('candidate_key_shards',64*4*256*16384*68,1)):
                checks[region] = (traffic[region+'_read_bytes']==size
                                  and traffic[region+'_destination_write_bytes']==size*copies)
        if hardware.get('layer_weight_reuse'):
            storage = result['no_hbm']['sram_backing']
            checks['layer_weight_traffic'] = (storage['dense_weights_read_bytes'] ==
                storage['dense_weights_destination_write_bytes'] and storage['dense_weights_reused_bytes']>0)

            if hardware.get('prefetch_weights') or hardware.get('draft_weight_prefetch'):
                selected = set(range(5,10)) if hardware.get('prefetch_weights') else set()
                if hardware.get('prefetch_late_weights'):
                    selected.update(range(20,40))
                if hardware.get('draft_weight_prefetch'):
                    selected.update((41,42))
                if hardware.get('nohbm_per_core_weight_staging'):
                    prefixes = set(map(str,selected))
                    expected = sum(row['valid_bytes'] for row in allocations
                        if row['category']=='resident_dense' and row['core']!=row['compute_core']
                        and row['tensor'].split('.')[0] in prefixes)
                    checks['prefetch_volume'] = storage['dense_weights_prefetch_bytes']==64*expected
                checks['prefetch_consumed'] = (0 < storage['dense_weights_prefetch_bytes'] ==
                    storage['dense_weights_prefetch_used_bytes'] <= storage['dense_weights_read_bytes'])

        if hardware.get('die_projection_layers'):
            layers = set(hardware['die_projection_layers'])
            if hardware.get('nohbm_wo_b_l2_die_k'):
                layers.add(2)
            rows = sum(256 if layer<40 else 192 for layer in layers)
            payload = 64*rows*4*(2112 if hardware.get('deepinfer_precision') else 4096)
            storage = result['no_hbm']['sram_backing']
            checks['die_projection_input'] = (storage['output_die_k_input_read_bytes']==payload
                and storage['output_die_k_input_destination_write_bytes']==32*payload)
        checks.update(
            no_hbm=not hardware['hbm_bytes_per_card'] and not memory['per_card_hbm_bytes']
            and not any('/HBM/' in lane or lane.endswith('/MEM') for lane in capture['paths']),
            sram_placement=placement_valid and len(core_ends)==CORE_COUNT
            and all(core_ends.get(row['core'])==row['total'] for row in memory['per_core'])
            and sum(core_ends.values())==memory['per_card_sram_bytes']<=CARD_SRAM
            and hardware['sram_Bps_per_core']==CARD_SRAM_RATE//CORE_COUNT,
            full_history_sram=regions['kv_history']=={core:align(split(kv_history,len(kv_banks),lane))
                                                     for lane,core in enumerate(kv_banks)}
            and regions['swa']=={core:align(split(memory['swa_bytes'],len(BANKS),lane))
                                for lane,core in enumerate(BANKS)}
            and not memory.get('ssd_inactive_kv_bytes'),
            ssd_engram=memory['ssd_engram_bytes']<=SSD_CAPACITY
            and rounds=={(card,layer):8 for card in range(64) for layer in (1,14)},
        )
    fp8 = hardware.get('routed_expert_fp8')
    if fp8:
        rows = result['pipeline_stats']['contribution_rows']
        draft = result['expert_panel_stats']['draft_rows']
        traffic = result['no_hbm']['sram_backing']
        activation = rows*2304*33//32
        boundary = (rows-draft)*8*16*2 if hardware.get('expert_balanced_columns') else 0
        quant = ledger['expert.swiglu_mxfp8_pack']
        aligned = hardware.get('deepinfer_precision', False)
        draft_wire = 5280 if aligned else 10240
        checks.update(
            expert_fp8_profile=hashlib.sha256((run/'fp4_fp8_probe.json').read_bytes()).hexdigest()==fp8['probe_sha256'],
            expert_fp8_input='expert.mxfp8_unpack' not in ledger
                and traffic['expert_inbox_read_bytes']==(rows-draft)*5280+draft*draft_wire,
            expert_fp8_draft=('expert.draft_mxfp8_pack' not in ledger if aligned else
                              ledger['expert.draft_mxfp8_pack']['logical_bytes']==draft*16*5120*2),
            expert_fp8_swiglu=quant['FLOPs']==rows*2304*fp8['quant_ops_per_element']
                and quant['logical_bytes']==rows*2304*2,
            expert_fp8_multicast=traffic['expert_activation_read_bytes']==activation
                and traffic['expert_activation_destination_write_bytes']==activation*16,
            expert_fp8_scale_boundary=traffic.get('expert_boundary_read_bytes',0)==boundary
                and traffic.get('expert_boundary_destination_write_bytes',0)==boundary)
        if aligned:
            from .model.workload import TEXT_PARAMETERS
            peer = result['moe_peer_return']
            total_rows = 64*(40*256+3*192)
            checks.update(
                text_weights=memory['non_matrix_parameters']==TEXT_PARAMETERS and
                    memory['dense_backing']==memory['dense_listed_aligned_bytes']+sum(TEXT_PARAMETERS.values()),
                wo_a_packed=ledger['attention.context.mxfp8_pack']['logical_bytes']==total_rows*8*4096*2
                    and ledger['attention.wo_a.k_reduce_mxfp8_pack']['calls']==ledger['attention.wo_a']['calls'],
                expert_return_precision=(0<peer.get('mxfp8_rows',0)<=peer['peer_rows']
                    if hardware.get('nohbm_return_mxfp8') else
                    not peer.get('mxfp8_rows',0) and peer['peer_payload_bytes']==peer['peer_rows']*10240),
                gate_up_bf16=ledger['expert.swiglu']['logical_bytes']==rows*2304*4
                    and ledger['shared.swiglu']['logical_bytes']==total_rows*2304*4)
        for op,width in (('gate',2304),('up',2304),('down',5120)):
            prefix = 'expert.'+op+'.'
            converted = ledger[prefix+'fp4_to_fp8']
            packed = ledger[prefix+'panel_packed_read']
            hits = ledger.get(prefix+'cached_panel_read',{}).get('logical_bytes',0)
            checks['expert_fp8_'+op] = (
                prefix+'fp4_unpack_scale' not in ledger
                and prefix+'fp4_to_fp8' in capture['ops'] and prefix+'panel_accumulate' in capture['ops']
                and converted['calls']==packed['calls']>0
                and converted['FLOPs']*17==packed['logical_bytes']*32
                and ledger[prefix+'panel_b_ready']['logical_bytes']==converted['FLOPs']*33//32+hits
                and ledger[prefix+'output_write']['logical_bytes']==rows*width*2)
    direct = hardware.get('interdie_topology')=='direct_full_mesh'
    if direct:
        links = result['resource_utilization']['link_families']
        interdie = [key for key in capture['paths'] if '/Interdie/' in key]
        pairs = {f'System/Cards/Card 0/Interdie/Die {a} to Die {b}'
                 for a in range(4) for b in range(4) if a!=b}
        checks.update(
            full_mesh_links=links['interdie']['active_links']==64*12
                and pairs=={key for key in interdie if ' IO R' not in key},
            direct_core_links=0<links['die_io']['active_links']<=64*136*2
                and any(key.endswith(' TX') for key in interdie)
                and any(key.endswith(' RX') for key in interdie),
            die_link_rates=all(row['raw_Bps']==hardware[rate] and row['wire_utilization']<=1
                               for family,rate in [('die_io','die_io_wire_Bps_per_core'),
                                                   ('interdie','interdie_wire_Bps')]
                               for row in links[family]['busiest_by_wire_rate']))
    if hardware.get('pe_model'):
        from wse_sim.model.core import SHARED, PRIVATE, PE_PEAK
        stats=result['resource_utilization']['whole_system_unit_busy']
        paths=capture['paths']
        checks.update(
            pe4_fabric=hardware['external_port_wire_Bps']==112e9 and
                hardware['server_nic_wire_Bps_per_card']==hardware['server_uplink_wire_Bps']==896e9,
            pe4_clocks=hardware['core_hz']==1650000000 and hardware['cellreg_bytes_per_pe']==262144,
            pe4_peak=hardware['pe_model']=='split' or hardware['pe_cube_flops_per_cycle']==PE_PEAK,
            pe4_services=all(0<=stats[k]['peak_unit_busy_ticks']<=result['model_ticks']
                              and stats[k]['unit_count']==64*136*(4 if k in PRIVATE else 1)
                              for k in SHARED+PRIVATE),
            pe4_traces=all(any(p.endswith(f'/PE {pe}/Cube') for p in paths) for pe in range(4))
                and all(any(p.endswith('/'+k) for p in paths) for k in SHARED+('CellReg',))
                and not any(p.endswith(('/Vec','/Cube')) and '/PE ' not in p for p in paths))
    write_json(run/'verification.json',dict(passed=all(checks.values()),checks=checks,
                                            phase_audit=phase_audit,summary_sha256=summary_sha256))
    if not all(checks.values()):
        raise ValueError(f"Failed full-step checks: {[name for name, ok in checks.items() if not ok]}")

    ref_user = point['tokens_per_s_per_user']
    ref_card = point['tokens_per_s_per_card']
    ref_step_ms = source['tau']*1000/ref_user
    draft_barrier = by_layer[42]['end_tick']/TICKS_PER_MS
    target_barrier = by_layer[39]['end_tick']/TICKS_PER_MS
    earliest_target = result['front5_origin_tick']/TICKS_PER_MS
    front5_ms = result['front5_end_tick']/TICKS_PER_MS - earliest_target
    metrics = {
        'wse_lite': dict(step_ms=step_ms,tokens_s_user=user_tps,tokens_s_card=card_tps,
                         host_seconds=result['host_seconds'],mode='cold discrete-event simulation'),
        'deepinfer_950dt': dict(step_ms_inferred=ref_step_ms,tokens_s_user=ref_user,
                               tokens_s_card=ref_card,mode='official figure digitized'),
        'step_ms_gap': step_ms-ref_step_ms,
        'step_latency_ratio': step_ms/ref_step_ms,
        'user_tps_behind_percent': (1-user_tps/ref_user)*100,
        'card_tps_behind_percent': (1-card_tps/ref_card)*100,
        '950dt_over_wse_card_tps': ref_card/card_tps,
        'draft_all_cards_done_ms': draft_barrier,
        'target_first_card_ready_ms': earliest_target,
        'target_layer39_all_cards_done_ms': target_barrier,
        'final_drain_after_layer39_last_card_ms': step_ms-target_barrier,
        'front5_envelope_ms': front5_ms,
        'reference_b64': point,
        'reference_source': source,
        'official_plot_sha256': source['files_sha256']['doc/images/decode_pareto_ascend.png'],
        'digitized_reference_sha256': hashlib.sha256(reference_bytes).hexdigest(),
        'summary_sha256': summary_sha256,
    }
    if direct:
        metrics['interdie'] = {k:hardware[k] for k in ('interdie_topology','interdie_wire_Bps',
                                'die_io_wire_Bps_per_core','link_die_ticks','die_io_link_ticks')}
    if fp8:
        metrics['routed_expert_fp8'] = dict(fp8)
        if hardware.get('pe_model')=='ssm':
            metrics['routed_expert_fp8']['cube_model']=hardware['pe_cost_model']
    write_json(run/'comparison.json',metrics)
    official = ('https://github.com/deepseek-ai/DeepInfer/blob/'
                +source['deepinfer_commit']+'/doc/images/decode_pareto_ascend.png')
    storage = ''
    if hardware.get('no_hbm'):
        memory = result['memory']
        used = memory['per_card_sram_bytes']/1e9
        peak = max(row['total'] for row in memory['per_core'])/1e6
        hot = result['no_hbm']['engram_hot_waves']
        hot_rows = sum(row['hot_rows'] for row in hot)
        total_rows = hot_rows + sum(row['cold_rows'] for row in hot)
        hit_rate = f'{hot_rows/total_rows:.1%}' if total_rows else '0%'
        expanded_waves = hardware.get('nohbm_expanded_kv_waves',0)
        wave_ids = hardware.get('nohbm_expanded_kv_wave_ids',range(expanded_waves))
        expanded = '、'.join(map(str,wave_ids)) or '无'
        policy = ('第 2、8、14、20、24、28、32、36 层分别更新所选 KV。覆盖原有缓存前，先等旧版本的最后一次读取完成。'
                  if hardware.get('reuse_index_groups') else '自第 8 层起，每层从片上历史重新收集本层选中的行。')
        storage = f"""
每卡片上 SRAM 容量为 22 GB，合计带宽为 220 TB/s。本次放置占用每卡 {used:.3f} GB，单核最高占用 {peak:.3f} MB。专家和共享稠密权重、压缩后的键值缓存（KV cache）和滑窗留在 SRAM。编号为 {expanded} 的查询批次保留展开后的 KV，其余批次保留紧凑表示。{policy}

每卡主机侧固态硬盘（SSD）容量为 1 TB，主机到设备带宽为 384 GB/s。Engram 查表使用合成地址轨迹和预置热行，两个查表层复用同一轨迹，热行命中率为 {hit_rate}。第 1 层的查表在主干嵌入前发起，第 14 层在第 13 层提供前序输入后发起。SSD 服务时间采用配置中的假设。
"""
    if direct:
        storage += f'''
每卡 4 个芯粒两两直连。每个芯粒有一个进出口，34 个核各有独立收发通道。每对芯粒每方向共享 {hardware['interdie_wire_Bps']/1e12:g} TB/s，单跳传播 {hardware['link_die_ticks']/66:g} ns。仿真假设每核接入线速为 {hardware['die_io_wire_Bps_per_core']/1e12:.3f} TB/s，每端传播 {hardware['die_io_link_ticks']/66:g} ns。进出口可同时服务三个方向，片内网格为每方向 {hardware['noc_wire_Bps']/1e9:g} GB/s。同机每对卡单向 {hardware['external_port_wire_Bps']/1e9:g} GB/s，跨机网卡和整机共享出口分别为 {hardware['server_nic_wire_Bps_per_card']/1e9:g} 和 {hardware['server_uplink_wire_Bps']/1e9:g} GB/s。
'''
    if hardware.get('pe_model'):
        storage += f'''
每核四个处理单元（PE）独立排队。每个 PE 含矩阵单元、向量单元和 256 KiB 寄存器。每个 PE 的 FP8 峰值为每周期 {hardware['pe_cube_flops_per_cycle']['fp8']:g} 次浮点运算。共享发射、加载、存储各占一个周期，寄存器读写各占一个周期。实际数据搬运按片上带宽另计。复合向量操作按主要执行单元归类，未单独校准的算子沿用整核效率假设。
'''
    if fp8:
        cost = ('专家矩阵乘按每个 PE 的 M16、K128 分块周期串行累加，未再乘矩阵效率系数。'
                if hardware.get('pe_model')=='ssm' else
                f"专家矩阵乘采用配置的 FP8 峰值和 {hardware['cube_efficiency']:.0%} 的矩阵计算效率。")
        storage += f"""
主干和草稿的路由专家使用分组缩放格式，每 32 个值共享一个缩放因子。向量单元将 4 位权重展开为 8 位，矩阵单元用两个 8 位输入做乘法，按 32 位浮点数累加并转回 BF16。Gate、Up、Down 三个投影都走这条路径。{'主干和草稿均在源端量化后分发 FP8。' if aligned else '主干分发 FP8，草稿在接收端量化。'}SwiGLU 门控激活后再量化一次，主干每两个相邻分片交换 16 列 BF16 值，以凑齐缩放分组。

{cost}仿真沿用原有双缓冲和尾块累加方法。每个向量处理单元转换 {fp8['convert_elements']} 个权重计 {fp8['convert_cycles']} 个周期，每个激活值量化计 {fp8['quant_ops_per_element']} 次等效操作。这里对齐了运算精度和数据量，未验证模型的数值输出。
"""
    explanation = f"""# WSE-lite 与 DeepInfer 950DT 的 B64 Decode 对比

两边均为 64 卡、每卡 64 请求，共 4,096 个并发请求。每请求上下文为 131,072 个位置，包含 126,976 个共享前缀位置和 4,096 个私有位置。每步最多预测 3 个草稿 token。两边均按 75% 的名义接受率折算，即每请求每步计 3.25 个输出 token。

| 指标 | WSE-lite | DeepInfer 950DT |
|---|---:|---:|
| 每步延迟 | {step_ms:.3f} ms | 约 {ref_step_ms:.3f} ms |
| 每用户吞吐 | {user_tps:.2f} token/s | 约 {ref_user:.2f} token/s |
| 每卡吞吐 | {card_tps:,.1f} token/s | 约 {ref_card:,.1f} token/s |

每步时延比（WSE-lite ÷ 950DT）为 {step_ms/ref_step_ms:.2f}，每卡吞吐比为 {card_tps/ref_card:.2f}。950DT 每卡吞吐的读图误差约为 ±{point['y_error_bound']:.0f} token/s，每步延迟由 3.25 除以图上的每用户吞吐反推。[DeepInfer 官方曲线]({official})

WSE-lite 执行一次离散事件仿真，无预热。950DT 曲线来自预热后的稳态测量。WSE-lite 这一步经过 3 层草稿、40 层主干、词表输出投影、采样及状态写回。事件模型使用确定性合成路由，部分向量服务时间参考 SuperScalarModel 校准。仿真运行 {result['host_seconds']:.1f} 秒。
{storage}

以整步开始为零点，主干第 0 层最早在 {earliest_target:.3f} ms 可开始，草稿端最晚完成于 {draft_barrier:.3f} ms，主干第 39 层最晚完成于 {target_barrier:.3f} ms，最终于 {step_ms:.3f} ms 排空。各卡可以错峰，这些时刻用于定位工作区间。

本轮前五层从首卡可进入到末卡完成为 {front5_ms:.3f} ms。[64 卡阶段泳道](front5_timeline.html) · [Card 0 可展开硬件泳道](resource_timeline.html)
"""
    (run/'comparison.zh.md').write_text(explanation)
    print(json.dumps({key:metrics[key] for key in ('wse_lite','deepinfer_950dt','step_latency_ratio',
          '950dt_over_wse_card_tps','front5_envelope_ms')},indent=2))
