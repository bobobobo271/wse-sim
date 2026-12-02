#!/usr/bin/env python3
"""Compare the same EP64 point, changing only reservation scheduling policy."""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path


def compare(before,after,out):
    before,after,out=Path(before),Path(after),Path(out);out.mkdir(parents=True,exist_ok=True)
    a=json.loads((before/'summary.json').read_text());b=json.loads((after/'summary.json').read_text())
    fields=['config_sha256','batch_total','b_per_rank','ep','cp','cross_card_tp','pp','enp','tau','events','memory','workload_ledger','measured_workload_ledger']
    checks={k:a[k]==b[k] for k in fields}
    checks['placement_bytes_identical']=(before/'placement.json').read_bytes()==(after/'placement.json').read_bytes()
    sa,sb=a['resource_stats_two_iterations'],b['resource_stats_two_iterations']
    checks['resource_set_identical']=sa.keys()==sb.keys()
    for f in ['bytes','flops','events']:
        checks['per_resource_'+f+'_identical']=all(v[f]==sb.get(k,{}).get(f) for k,v in sa.items())
    checks['all_services_drained']=b['all_services_drained']
    checks['backfill_used']=b['reservation_stats']['backfilled_reservations']>0
    def kind(k):
        if '/HBM/' in k:return 'HBM'
        if '/Interdie/' in k:return 'interdie'
        if '/NoC/' in k:return 'NoC'
        if '/Interconnect/' in k:return 'intercard'
        return k.rsplit('/',1)[-1]
    aggregates=[]
    for r in [a,b]:
        d=defaultdict(lambda:dict(bytes=0,flops=0,events=0,busy_resource_seconds=0,queued_resource_seconds=0))
        for k,v in r['resource_stats_two_iterations'].items():
            row=d[kind(k)]
            for f in ['bytes','flops','events']:row[f]+=v[f]
            row['busy_resource_seconds']+=v['busy_ticks']/66e9
            row['queued_resource_seconds']+=v['queue_ticks']/66e9
        aggregates.append(dict(d))
    metrics={k:{'before':a[k],'after':b[k],'change_percent':100*(b[k]/a[k]-1)} for k in ['T_step_seconds','X_tokens_s_user','Y_tokens_s_card','host_simulation_seconds']}
    result={'passed':all(checks.values()),'checks':checks,'baseline':str(before.resolve()),'candidate':str(after.resolve()),'policies':[a.get('scheduling_policy','append'),b['scheduling_policy']],
            'metrics':metrics,'resource_aggregates_two_iterations':aggregates,'reservation_stats':b['reservation_stats'],
            'host_time_comparison':'Historical baseline overlapped a trace job. Both disable trace, but host elapsed times are observations, not an isolated speedup benchmark.',
            'scope':'64 cards, b64/global4096, context131072/shared126976, nextn3/tau3.25, seed1017; 1 warm + 1 measured complete iteration.',
            'model_limitations':'Same analytical service models and batch barriers; no new SSM or numerical decode calibration.',
            'input_sha256':{str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [before/'summary.json',after/'summary.json']}}
    (out/'comparison.json').write_text(json.dumps(result,indent=2))
    if not result['passed']:raise AssertionError(checks)
    old,new=aggregates
    rows='\n'.join(f'| {k} | {old[k]["queued_resource_seconds"]:.3f} | {new[k]["queued_resource_seconds"]:.3f} |' for k in sorted(old))
    text=f'''# EP64 单点：资源预约空闲区间回填

修正前每步 {a['T_step_seconds']*1000:.3f} ms，修正后 {b['T_step_seconds']*1000:.3f} ms，变化 {metrics['T_step_seconds']['change_percent']:.2f}%。每用户吞吐从 {a['X_tokens_s_user']:.4f} 变为 {b['X_tokens_s_user']:.4f} tokens/s，每卡从 {a['Y_tokens_s_card']:.3f} 至 {b['Y_tokens_s_card']:.3f} tokens/s。

## 测试条件

64卡单实例，EP64、Attention请求owner DP64、ENP64，跨卡CP/TP/PP均为1。每卡batch64、全局4096；上下文131072、共享前缀126976、nextn3、tau3.25、seed1017。完整3层draft、40层主干及输出采样，先预热1轮，再测量1轮。此次只运行一个点，关闭完整trace。跨Die10 TB/s、服务器间端口、组映射、工作量及原有批次屏障全部保持不变。

唯一实验变量是预约策略：旧版资源只保存最后一个预约终点；新版保存空闲区间，可在不移动现有预约的前提下回填。多跳路径同时寻找可用窗口，Calendar随候选起点重算。按层依赖下界回收历史，避免长期保留全部事件。两种策略的资源字节数、FLOPs、事件数、布局及容量逐项核对通过。

## 结果

| 指标 | 修正前 | 修正后 |
|---|---:|---:|
| 每步模型时延 / ms | {a['T_step_seconds']*1000:.3f} | {b['T_step_seconds']*1000:.3f} |
| tokens/s/user | {a['X_tokens_s_user']:.4f} | {b['X_tokens_s_user']:.4f} |
| tokens/s/card | {a['Y_tokens_s_card']:.3f} | {b['Y_tokens_s_card']:.3f} |
| 宿主运行时间 / s | {a['host_simulation_seconds']:.3f} | {b['host_simulation_seconds']:.3f} |
| 两轮事件数 | {a['events']:,} | {b['events']:,} |

宿主时间与模型时间分别报告。旧版582.93秒来自此前无trace运行，当时与trace任务重叠；本轮未同时运行完整trace解析。因此此表可比较本次观测值，但不作为严格隔离环境的宿主加速比。

成功回填 {b['reservation_stats']['backfilled_reservations']:,} 次资源预约。所有服务在最终step结束前排空。以下是预热加测量两轮、跨全部同类资源累加的等待量，单位为资源·秒；这些并行等待不能相加解释单步时延。

| 资源 | 修正前累计等待 | 修正后累计等待 |
|---|---:|---:|
{rows}

## 结论范围与剩余问题

此结果测量了空闲区间回填的影响。已有未来预约仍保留，无法装入间隙的长任务继续等待；专家批次收齐、整批结果返回和整路径保守预约也保留。模型仍采用固定效率系数和确定性近似路由，本轮验证的是事件调度的合法性与工作量守恒，数值decode和真实芯片误差没有新增验证。

测试日志见validation/tests.log；逐项对照见comparison.json；新结果见b64/summary.json，布局见b64/placement.json。旧结果原样保留在fixed_ep64_mesh/control_no_capture/b64。
'''
    (out/'report_zh.md').write_text(text)
    print(json.dumps({'passed':result['passed'],'metrics':metrics,'backfilled_reservations':b['reservation_stats']['backfilled_reservations']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--before',required=True);p.add_argument('--after',required=True);p.add_argument('--output',required=True);a=p.parse_args();compare(a.before,a.after,a.output)
