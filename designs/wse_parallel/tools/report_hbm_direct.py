#!/usr/bin/env python3
"""Write an evidence-linked Chinese report from completed direct-HBM results."""
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();out=Path(a.run)
    n=json.loads((out/'b64/summary.json').read_text());c=json.loads((out/'comparison.json').read_text());v=json.loads((out/'verification.json').read_text())
    if not v['passed'] or not n['all_services_drained']:raise ValueError('A completed, verified run is required')
    before={k:r['baseline'] for k,r in c['metrics'].items()};mem=n['memory'];direct=n['direct_hbm_stats'];iso=json.loads((out/'validation/isolated_attention_comparison.json').read_text())
    table='| 指标 | 原r37拓扑及原数据流 | HBM直连及局部流水 | 变化 |\n|---|---:|---:|---:|\n'
    for title,k,scale in [('Step / ms','T_step_seconds',1000),('tokens/s/user','X_tokens_s_user',1),('tokens/s/card','Y_tokens_s_card',1),('宿主仿真 / s','host_simulation_seconds',1),('事件计数','events',1)]:
        x=c['metrics'][k];table+=f"| {title} | {x['baseline']*scale:,.3f} | {x['optimized']*scale:,.3f} | {x['change_percent']:+.2f}% |\n"
    probes='| 独立Attention层 | r37路径/ms | 直连/ms | HBM字节（两者相同） |\n|---|---:|---:|---:|\n'
    for layer,r in iso['cases'].items():probes+=f"| {layer} | {r['before']['latency_ms']:.6f} | {r['after']['latency_ms']:.6f} | {r['after']['hbm_bytes']:,} |\n"
    res='| 资源类别 | 原路径平均/最忙占用率 | 新路径平均/最忙占用率 | 新路径最忙资源每轮平均服务/ms |\n|---|---:|---:|---:|\n'
    for kind,label in [('hbm','HBM'),('die_noc','Die内NoC'),('interdie','跨Die'),('server_shared_port','服务器共享出口'),('cube','Cube'),('vec','Vec'),('sram','SRAM')]:
        x=c['baseline_resources']['occupancy'].get(kind,{});y=c['optimized_resources']['occupancy'].get(kind,{})
        if not y:continue
        res+=f"| {label} | {x.get('average_occupancy_percent',0):.2f}% / {x.get('max_occupancy_percent',0):.2f}% | {y['average_occupancy_percent']:.2f}% / {y['max_occupancy_percent']:.2f}% | {y['max_average_iteration_service_ms']:.3f} |\n"
    bound=json.loads((out/'validation/bound_check.json').read_text())
    detail=json.loads((out/'layer0_trace/manifest.json').read_text())
    event_audit=json.loads((out/'validation/layer0_event_audit.json').read_text())
    traces=json.loads((out/'validation/trace_validation.json').read_text())
    analysis=json.loads((out/'bottleneck_analysis.json').read_text())
    phases=analysis['measured_phases']['per_card_phase_envelope_totals_ms']
    moe_ms=sum(x['MoE ready-to-complete'] for x in phases.values())/len(phases)
    attn_ms=sum(x['Attention ready-to-complete'] for x in phases.values())/len(phases)
    occup=c['optimized_resources']['occupancy'];prior=c['baseline_resources']['occupancy']
    window_s=n['iteration_end_ticks'][-1]/66e9
    stats=n['resource_stats_two_iterations']
    hbm_rate=max(x['bytes'] for k,x in stats.items() if '/HBM/' in k)/window_s/1e9
    server_rate=max(x['bytes'] for k,x in stats.items() if ' Shared Port ' in k)/window_s/1e9
    from verify_dataflow_comparison import resource_kind
    old_stats=json.loads(Path(c['baseline']).read_text())['resource_stats_two_iterations']
    def extra_events(kind):
        return sum(x['events'] for k,x in stats.items() if resource_kind(k)==kind)-sum(x['events'] for k,x in old_stats.items() if resource_kind(k)==kind)
    text=f'''# EP64 B64：HBM直连每核SRAM复测

完整运行和结果验证已通过。每卡136个核的SRAM都可直接访问本卡HBM，HBM返回不再注入r37或普通NoC。SRAM之间的通信仍经过既有mesh、跨Die与跨卡网络。

## 完整代表点结果

{table}
完整case的模型速度比为{c['model_speedup']:.3f}倍。这是HBM连接修正、query行分片、有限权重缓存与FP4分块流水共同作用的结果；同时补齐了MoE和Engram端点的SRAM读写与分发。没有把全部收益归到单一修改。宿主时间分别来自一次实际运行，作为运行记录，不当作多次重复测量的稳定加速比。

固定条件：64张卡构成一个模型实例，EP64、请求owner DP64、Engram ENP64，跨卡CP/TP/PP均为1。每卡64请求、全局4096请求；初始上下文131072，其中公共前缀126976、私有后缀4096；nextn=3、tau=3.25。主干每rank验证256个query，draft处理192个query。每轮执行3层draft、40层主干及两种LM head，先预热一轮，再测量一轮。测量窗口为全局tick {n['iteration_end_ticks'][0]} 至 {n['iteration_end_ticks'][1]}，每tick为1/66 ns。

每请求吞吐 = 3.25 / Step秒数；每卡吞吐 = 64 × 每请求吞吐。tau是输入的平均每步有效输出token数，并非本轮功能执行测得的接受率。路由使用seed1017的确定性均衡近似。

## HBM路径如何修改

HBM容量仍为128,000,000,000 B/card，读写共同分享10,000,000,000,000 B/s。每核SRAM为100,000,000 B，沿用1,000,000,000,000 B/s服务预算。直连模块同时预约HBM和实际来源/目的SRAM，时间取总字节/HBM带宽与最慢端点字节/SRAM带宽中的较大值，再加原有200 ns HBM与10 ns SRAM访问延迟。消费者在完成事件后才继续。

权重refill按非驻留的实际列分片进入对应核；cache miss只写一次SRAM。KV/SWA、index候选与专家输出按生产核分片直接写回。专家每个输出列分片核都要完整输入，16份独立HBM读取均计费；输出每个元素只写一次。MoE和Engram消息先到实际核SRAM，再进行直接HBM访问，通信缓冲为既有1 MB/core，超出时按整行分块。

直连的HBM流量不使用52/64 NoC flit封装。原NoC继续按52 B payload对应64 B wire计费。其余数值硬件参数经逐字段比较保持一致：8卡server内两两单向56 GB/s；每卡7个内部端口、8个外部端口；整个server另共享8×56=448 GB/s/方向出口；跨Die链路10 TB/s/方向；Die内8×5 mesh、每方向链路128 GB/s。

本次两轮共有HBM读{direct['read_bytes']:,} B、写{direct['write_bytes']:,} B；它们与HBM资源统计及直连SRAM端点字节核对一致。直连采用保守的无中间缓存共同预约，持有HBM和所有参与SRAM直到最慢端点完成。它保留竞争与背压，但没有模拟多个部分带宽请求的流体仲裁。

## 控制变量与验证

第0层与第20层的隔离对照使用相同软件流水、计算维度、带宽、放置及query数：batch512容量布局、Card0、q32、release=777 ticks，全系统资源存在但只执行这一张卡的Attention。两种路径的算子FLOPs与HBM字节逐项相同；只改变HBM端点和服务路径。各次宿主测量只有一个样本。

{probes}
67项测试通过：61项基础回归和直连服务测试，加6项工作负载集成测试（包含两类数据流的子场景）。覆盖136端点、HBM共享带宽、同核SRAM争用、跨卡并行、完成后可见性、cache miss/hit、KV source/index、33行expert尾块、Engram跨卡请求、六个专家贡献与超1 MB桶的分块。集成测试把所有旧HBM服务与r37端点入口设为异常，确保新路径没有遗漏。另将重构后的旧路径与git HEAD逐项对照，13,031条事件、统计和完成时间完全相等。

新增测试的具体控制条件如下；除所列对照变量外，使用同一硬件JSON：

| 检查 | 条件与对照变量 |
|---|---|
| 136个直连端点 | Card0每核128 B，统一release=777 ticks；核对137个HBM/SRAM服务、零NoC流量 |
| HBM共享与跨卡并行 | 同卡两组各16核、每核1,000,000 B，release=0；另在Card1重复一组 |
| SRAM争用与延迟 | 同核已有20 MB访问，再提交1 MB直连；另仅增加HBM首包延迟6600 ticks，检查完成时间同量增加 |
| 完成可见性 | 两核分别写257/513 B，第三核读770 B，再启动消费者，逐条检查依赖 |
| 采集与快速路径 | 固定非对齐字节及release=777 ticks，分别用append/gap_backfill，对比事件数、统计与结束时间 |
| 工作负载集成 | batch512容量布局；layer2/q2及layer24/q1 Attention、33行expert、q1 Engram、六贡献跨卡0/1/8；原始/优化两类数据流均测 |
| 有限缓冲 | 超过1 MB的桶分为两块，检查dispatch→expert→return及缓冲复用 |

这些检查验证事件和存储服务契约，不执行完整checkpoint数值推理。

完整运行验证了43层及两个LM head覆盖、两轮边界、全部服务排空、端口服务速率上界、源码/配置哈希、逐核静态容量和{len(n['phase_events']):,}条阶段区间的依赖。证据见[verification.json](verification.json)、[测试记录](validation/regression.log)与[集成日志](validation/hbm_workload_tests.log)。

## 容量与资源

HBM分配{mem['per_card_hbm_bytes']:,} B/card（{mem['per_card_hbm_bytes']/1e9:.3f} GB，{mem['per_card_hbm_bytes']/2**30:.3f} GiB）；SRAM分配{mem['per_card_sram_bytes']:,} B/card（{mem['per_card_sram_bytes']/1e9:.3f} GB）；静态最大单核{max(r['total'] for r in mem['per_core']):,} B。新增权重缓存仅使用原未分配空间，专家与Attention槽复用既有staging，这些已明确分配的区域容量检查通过。详见[b64/memory.json](b64/memory.json)和[b64/placement.json](b64/placement.json)。

{res}
以上资源统计覆盖预热和测量两轮。占用率分母是两轮完整物理时间，表中平均值按产生过事件的资源计；最忙资源的“每轮平均服务”是累计busy除以二。它们用于定位压力，不等于测量轮的关键路径；重叠服务与各资源等待不能直接相加成Step时间。

## 剩余耗时与宿主开销

各owner卡在测量轮累计的MoE阶段包络均值为{moe_ms:.3f} ms，占step的{moe_ms/(n["T_step_seconds"]*1000)*100:.2f}%；Attention为{attn_ms:.3f} ms，占{attn_ms/(n["T_step_seconds"]*1000)*100:.2f}%。MoE包含通信、FP4转换、专家计算与等待。Vec最忙核平均每轮服务{occup["vec"]["max_average_iteration_service_ms"]:.3f} ms，服务器共享端口为{occup["server_shared_port"]["max_average_iteration_service_ms"]:.3f} ms，Cube为{occup["cube"]["max_average_iteration_service_ms"]:.3f} ms；这些资源工作量互相重叠，不能相加成关键路径。

原NoC热点的压力明显下降：最忙有向链路平均每轮服务由{prior["die_noc"]["max_average_iteration_service_ms"]:.3f} ms降到{occup["die_noc"]["max_average_iteration_service_ms"]:.3f} ms。跨server传输字节保持不变。按两轮完整窗口计算，最忙HBM的有效带宽约{hbm_rate:.3f} GB/s，最忙服务器出口约{server_rate:.3f} GB/s；这是整窗平均，局部突发仍可能排队。

宿主运行更慢与事件粒度有关：SRAM端点服务新增{extra_events("sram"):,}个事件，NoC边预约新增{extra_events("die_noc"):,}个事件。小粒度端点暂存和scatter增加了调度工作，虽然传输总字节下降，事件数仍从{before["events"]/1e8:.2f}亿增至{n["events"]/1e8:.2f}亿。精确计数与分析条件见[瓶颈说明](bottleneck_note.md)和[分析JSON](bottleneck_analysis.json)。

详细单层的专家窗口进一步显示局部Vec受限：Card0/G0/Core0前三个M32块，共{bound['window_us']:.3f} us，Vec忙时{bound['unit_busy_percent']['Vec']:.2f}%，其中FP4解包/scale转换占窗口{bound['fp4_conversion_window_percent']:.2f}%；Cube忙时{bound['unit_busy_percent']['Cube']:.2f}%。这说明当前模型的FP4→Vec转换→BF16 Cube路径中，转换是该专家窗口的主要限制。该局部结论与整步平均利用率分别统计，不能直接外推加速整步的倍数。[可复核数据](validation/bound_check.json)。

## 查看图与复现

- [HBM直连拓扑图](hbm_direct_topology.png)、[可缩放SVG](hbm_direct_topology.svg)。
- [离线HTML流水视图](views/index.html)、[全64卡阶段Perfetto](views/decode_phases.pftrace)、[Chrome格式](views/decode_phases.chrome.json)。
- [详细单层离线视图](layer0_views/index.html)、[独立第0层物理资源Perfetto](layer0_trace/layer0_card0.pftrace)、[原始物理事件](layer0_trace/events.jsonl.gz)。
- [原始summary](b64/summary.json)、[比较数据](comparison.json)、[运行命令与冻结哈希](run_manifest.json)、[源代码快照](source_snapshot)。

阶段图来自这次完整运行的实际调度区间，包含全部64卡、40层主干、3层draft和LM head的两轮活动。Attention/MoE区间是从依赖就绪到完成的包络，包含排队，不能当作Cube持续忙的区间；没有采集的物理单元不显示为空闲。完整运行的详细全资源事件本次关闭，以控制产物体积和宿主开销。另用相同配置实际模拟独立第0层的64卡活动，完成时间{detail["layer_ms"]:.6f} ms、宿主{detail["host_seconds"]:.3f} s，采集Card0及关联外部链路{detail["events_captured"]:,}条事件、{event_audit["resources"]:,}个资源；这份详细窗口从0开始，没有前层排队。{event_audit["direct_hbm_transactions"]:,}个直连事务的HBM/SRAM字节和共同服务区间一致，资源互斥及线速检查通过。Perfetto解析详细窗口{traces["layer0"]["slices"]:,}个slice、{traces["layer0"]["flows"]:,}个flow，负时长和解析错误为0；完整阶段trace为{traces["phase"]["slices"]:,}个slice、{traces["phase"]["flows"]:,}个flow，同样无错误。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \\
  --batch-per-rank 64 --scheduler gap_backfill --pipeline expert_streaming \\
  --dataflow local_pipeline --no-trace --output outputs/fixed_ep64_hbm_direct_reproduce
```

静态容量表未覆盖所有聚合kernel的瞬时驻留。LM head未常驻权重最大为10,485,760 B/core，而其超缓存fallback仍整shard预取；临时地址与tile生命周期尚待补齐。另外，现有核模型的SRAM操作数端口与MEM写回端口分离，各按1 TB/s计，不能把它表述成所有本地读写合计1 TB/s的单端口模型。具体证据见[范围审计](validation/hbm_scope_audit.json)。

本次属于事件级成本模型验证。核计算沿用现有代价公式和效率系数，FP4解包、BF16 Cube及Vec归约分别计费；没有新增SSM指令级校准或官方checkpoint数值验证，因此本轮结果不构成全模型时延误差小于10%的证据。网络整路径预约和HBM共同预约均是保守模型假设。当前b64的Engram输入为1,622,016 B/core，落在4 MB workspace内；未来b256的整批输入会超过该空间，需要先加入Engram分块流水。

工作分支：`wse-sim_vs_950DT`。本轮结果与代码保留在本地，未提交或推送远端。
'''
    (out/'report_zh.md').write_text(text)
    print(out/'report_zh.md')
if __name__=='__main__':main()
