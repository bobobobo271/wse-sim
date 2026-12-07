"""Validate the full B64 measurement and compare it with the official 950DT point."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from verify_dataflow_comparison import audit_phases


ROOT = Path(__file__).resolve().parents[1]
TICKS_PER_MS = 66_000_000


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')


def report(run):
    summary_bytes = (run/'summary.json').read_bytes()
    result = json.loads(summary_bytes)
    hardware = result['hardware']
    reference_path = ROOT/'configs/comparison/950dt_digitized.json'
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
    write_json(run/'comparison.json',metrics)
    official = ('https://github.com/deepseek-ai/DeepInfer/blob/'
                +source['deepinfer_commit']+'/doc/images/decode_pareto_ascend.png')
    explanation = f"""# WSE-lite 与 DeepInfer 950DT 的 B64 Decode 对比

两边均为 64 卡、每卡 64 请求，共 4,096 个并发请求。每请求上下文为 131,072 个位置，包含 126,976 个共享前缀位置和 4,096 个私有位置。每步最多预测 3 个草稿 token。两边均按 75% 的名义接受率折算，即每请求每步计 3.25 个输出 token。

| 指标 | WSE-lite | DeepInfer 950DT |
|---|---:|---:|
| 每步延迟 | {step_ms:.3f} ms | 约 {ref_step_ms:.3f} ms |
| 每用户吞吐 | {user_tps:.2f} token/s | 约 {ref_user:.2f} token/s |
| 每卡吞吐 | {card_tps:,.1f} token/s | 约 {ref_card:,.1f} token/s |

WSE-lite 每步多花 {step_ms-ref_step_ms:.3f} ms，时延是 950DT 的 {step_ms/ref_step_ms:.2f} 倍。每卡吞吐低 {(1-card_tps/ref_card)*100:.1f}%。950DT 吞吐来自官方曲线读图，每步延迟由 3.25 除以图上的每用户吞吐反推。[DeepInfer 官方曲线]({official})

WSE-lite 只运行一次，无预热。950DT 曲线来自预热后的稳态测量。WSE-lite 这一步经过 3 层草稿、40 层主干、词表输出投影、采样及状态写回。事件模型使用确定性合成路由，部分向量服务时间参考 SuperScalarModel 校准。宿主运行 {result['host_seconds']:.1f} 秒。

以整步开始为零点，主干第 0 层最早在 {earliest_target:.3f} ms 可开始，草稿端最晚完成于 {draft_barrier:.3f} ms，主干第 39 层最晚完成于 {target_barrier:.3f} ms，最终于 {step_ms:.3f} ms 排空。各卡可以错峰，这些时刻用于定位工作区间。

本轮前五层从首卡可进入到末卡完成为 {front5_ms:.3f} ms。[64 卡阶段泳道](front5_timeline.html) · [Card 0 可展开硬件泳道](resource_timeline.html)
"""
    (run/'comparison.zh.md').write_text(explanation)
    print(json.dumps({key:metrics[key] for key in ('wse_lite','deepinfer_950dt','step_latency_ratio',
          '950dt_over_wse_card_tps','front5_envelope_ms')},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    report(parser.parse_args().run)
