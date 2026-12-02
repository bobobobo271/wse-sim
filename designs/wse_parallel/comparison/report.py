"""Build the evidence report from run outputs, never from hand-filled timings."""
from pathlib import Path
import csv,gzip,hashlib,json,platform,shutil,subprocess,tarfile
ROOT=Path(__file__).resolve().parents[1]

def write(out):
    out=Path(out);rows=json.loads((out/'candidates.json').read_text());front=json.loads((out/'pareto_frontier.json').read_text())
    trace=json.loads((out/'trace/summary.json').read_text());m=trace['memory'];manifest=json.loads((out/'trace/trace_manifest.json').read_text())
    common=json.loads((out/'common_speed_comparison.json').read_text())['points']
    sensitivity=json.loads((out/'sensitivity.json').read_text()) if (out/'sensitivity.json').exists() else []
    audit=json.loads((out/'trace/raw_event_verification.json').read_text()) if (out/'trace/raw_event_verification.json').exists() else {}
    verified=json.loads((out/'verification.json').read_text()) if (out/'verification.json').exists() else {'passed':False}
    base=next(r for r in rows if r['batch_total']==2048 and r['ep']==64 and not r['optimized'])
    best=max([r for r in rows if r['batch_total']==2048],key=lambda r:r['Y_tokens_s_card'])
    lines=['# 64 卡 WSE-lite 与 950DT：本轮结果','',
           '![Decode Pareto 对比](decode_pareto_950dt_vs_wse_lite.png)','',
           '![64 卡执行概览](perfetto_overview.png)','',
           '**本轮交付的是分析级性能预测及真实资源预约事件，不是芯片实测。** 950DT 曲线来自 DeepInfer 官方离线 benchmark 图，采用六个数字化点；WSE 曲线来自本分支的离散事件运行。','',
           f'共运行 {len(rows)} 个主扫描配置：B_total=512/1024/2048/4096/8192/16384，固定 EP64 基线和 EP64/32/16/8 缓存方案。每个点计算三层 draft、四十层 target、LM head 和采样，nextn=3，S=131072，输出折算 τ=3.25。','',
           '## 同一并发下的变化','',
           f'B_total=2048 的固定 EP64 基线为 {base["T_step_seconds"]*1000:.3f} ms/投机迭代，{base["X_tokens_s_user"]:.3f} token/s/user、{base["Y_tokens_s_card"]:.3f} token/s/card。该并发最佳候选为 {best["instances"]}×EP{best["ep"]}，{best["T_step_seconds"]*1000:.3f} ms、{best["Y_tokens_s_card"]:.3f} token/s/card，相对上述基线吞吐为 {best["Y_tokens_s_card"]/base["Y_tokens_s_card"]:.3f} 倍。这里比较的是同一总并发，并不是相同每用户速度下的跨平台提升。','',
           '## 与 950DT 的共同速度范围','']
    if common:
        ratios=[x['ratio'] for x in common]
        lines.append(f'共同速度区间为 {common[0]["X_tokens_s_user"]:.3f}–{common[-1]["X_tokens_s_user"]:.3f} token/s/user。在该区间作分段线性读图，WSE 每卡吞吐约为 950DT 的 {min(ratios):.3f}–{max(ratios):.3f} 倍。' + ('本轮没有达到高于 950DT 的目标。' if max(ratios)<1 else '各点的比例见 common_speed_comparison.json。'))
    else:lines.append('两条有效前沿没有共同速度区间，本轮不外推吞吐提升。')
    lines+=['','950DT 横轴/纵轴各有 ±2 像素的数字化读图误差；本轮也没有标定 WSE 成本模型相对实际芯片的误差，因此不把曲线差距解释成已证实的硬件性能差距。','',
            '## 预测前沿','',
            '| 总请求数 | 模型实例 × EP | 每用户 token/s | 每卡 token/s | 迭代 ms | HBM GB/card | SRAM GB/card |',
            '|---:|---|---:|---:|---:|---:|---:|']
    for r in front:lines.append(f'| {r["batch_total"]} | {r["instances"]}×EP{r["ep"]} | {r["X_tokens_s_user"]:.3f} | {r["Y_tokens_s_card"]:.3f} | {r["T_step_seconds"]*1000:.3f} | {r["memory"]["per_card_hbm_bytes"]/1e9:.3f} | {r["memory"]["per_card_sram_bytes"]/1e9:.3f} |')
    lines+=['','## 资源与参数对照','',
            '请求归属稳定在 64 个 attention owner 上；EP 缩小时复制模型实例，专家按 ID 对组内卡数取模。每卡仍只有 136 个核，attention、expert、index 等阶段复用这些核。共享前缀按官方 fork 方式每 owner 保存一份。','',
            f'捕获配置为 {trace["instances"]}×EP{trace["ep"]}、B_total={trace["batch_total"]}。每卡 HBM 分配 {m["per_card_hbm_bytes"]/1e9:.3f} GB（{m["per_card_hbm_bytes"]/2**30:.3f} GiB），SRAM {m["per_card_sram_bytes"]/1e9:.3f} GB；单核峰值预算 {max(x["total"] for x in m["per_core"])/1e6:.3f} MB。实际路由峰值为 {m["max_expert_tokens"]} 个 expert token，双缓冲 staging 预算为 {m["double_buffer_staging_bytes_per_core"]/1e6:.3f} MB/core。','',
            'SRAM 优化固定缓存部分专家权重和共享 index 前缀；大 batch 若双缓冲需要更多空间，会缩减权重驻留并增加 refill。Calendar 75% 窗口与完整开放窗口用同一个工作点比较。卡间为线形相邻连接，HBM 返回每 die 从一个 router 注入，这些端口和拓扑假设会显著影响结果。','',
            '| B=2048、EP8 对照 | 迭代 ms | 相对捕获配置时延变化 |','|---|---:|---:|']
    for r in sensitivity:lines.append(f'| {r["case"]} | {r["T_step_seconds"]*1000:.3f} | {(r["T_step_seconds"]/trace["T_step_seconds"]-1)*100:+.2f}% |')
    if (out/'trace/resource_statistics.json').exists():
        stats=json.loads((out/'trace/resource_statistics.json').read_text());window=trace['T_step_seconds']
        hbm=sum(x['bytes'] for x in stats if x['kind']=='hbm')
        cube=sum(x['busy_ticks'] for x in stats if x['kind']=='cube')/(8704*trace['model_ticks'])
        vec=sum(x['busy_ticks'] for x in stats if x['kind']=='vec')/(8704*trace['model_ticks'])
        links=sorted([x for x in stats if x['kind']=='link'],key=lambda x:x['reservation_fraction'],reverse=True)
        lines+=['',f'捕获窗口内 HBM 合计 {hbm/1e12:.3f} TB，平均每卡有效带宽 {hbm/64/window/1e9:.3f} GB/s；Cube 和 Vec 预约占 8704 核×窗口时间的 {cube*100:.2f}% 和 {vec*100:.2f}%。它们是本模型的服务占比。树形网络会保留分支空隙，链路预约比例不能直接当成净发送利用率。','', '瓶颈首先落在 HBM 返回的片内注入路径。当前每 die 仅一个注入位置，四个 die 的 128 GB/s 方向链路与 52/64 payload 比例，对集中方向形成约 416 GB/s/card 的入口上界；它远低于配置的 10 TB/s HBM 总带宽。这个上界用于解释事件结果，没有用来生成迭代时间。后续需要优先核对真实 HBM 端口和 NoC 拓扑，并验证更细的分支释放和预取重叠。', '', '最忙链路（按预约占比）：','']
        for x in links[:5]:lines.append(f'- `{x["resource"]}`：{x["reservation_fraction"]*100:.2f}%，wire {x["bytes"]/1e9:.3f} GB。')
    lines+=['','## Trace 与验证','',
            f'主 trace 包含 {manifest["events"]:,} 个原始调度事件、64 卡、256 die、{manifest["active_cores"]} 个参与核，覆盖三个 draft 层、四十个 target 层及输出阶段。捕获跨度 {trace["T_step_seconds"]*1000:.6f} ms；两轮不流水，因此跨度就是用于 Pareto 的稳态完成间隔。','',
            f'官方 Trace Processor 验证状态：**{'通过' if verified.get("passed",False) else '未通过'}**；原始事件全量审计状态：**{'通过' if audit.get("passed",False) else '未通过'}**。详见 verification.json、perfetto_validation_main.json、perfetto_validation_focus.json 和 trace/raw_event_verification.json。','',
            '本轮小测试固定硬件配置，检查商余分片、树形广播/分发字节守恒、统计/采集路径一致、共享 HBM 竞争、首包延迟单变量响应及全部候选容量。原始事件审计检查每条依赖的完成时间、同资源无重叠和单事件带宽上界；采集与扫描再次比较模型 tick、事件数、工作量及资源统计。','',
            '![核级细节](perfetto_core_detail.png)','', '![数据链路细节](perfetto_dataflow_detail.png)','',
            '上述三张预览来自同一调度事件数据，由 matplotlib 绘制，并非 Perfetto UI 截图。原生文件使用真实 parent_uuid 层级；本轮以官方 Trace Processor 导入验证。浏览器自动化打开 Perfetto UI 超时，因此没有交付 UI 截图。主文件的精简参数通过 event_id 关联完整原始事件，focus 文件直接包含详细参数。','',
            '## 宿主时间与限制','',
            f'完整 trace 运行及流式编码耗时 {trace["host_simulation_seconds"]:.3f} s。主扫描在多个宿主进程并行运行，单点记录约 {min(r["host_simulation_seconds"] for r in rows):.1f}–{max(r["host_simulation_seconds"] for r in rows):.1f} s；这些墙钟时间不代表设备时间，也不是受控的逐周期/事件驱动加速比。','',
            '本轮没有全模型数值生成、官方权重装载或新 batch 的 SSM 校准。成本使用白皮书聚合峰值、Cube/Vec 效率及显式字节数估计；通用写回比例、FP32 吞吐、candidate-gather、源端队列和树形电路预约仍有近似。调度按提交顺序保守预约，不回填已经预约的空隙，可能高估排队。容量结果验证的是显式预算与当前合成场景，不代表真实编译器逐张量生命周期已经验收。','',
            '复现入口、参数替换和 trace 定位方法见仓库 comparison/README.zh.md。模型、硬件、来源、代码哈希和依赖版本随运行保存；大型 trace 位于 outputs，不提交到 Git。']
    (out/'report.zh.md').write_text('\n'.join(lines)+'\n')
    with (out/'memory_per_core.csv').open('w') as f:
        fields=['card','core','weights','index_prefix','reserved','total'];w=csv.DictWriter(f,fields);w.writeheader()
        for card in range(64):w.writerows({'card':card,**r} for r in m['per_core'])
    official=Path('.references/DeepInfer/doc/images/decode_pareto_ascend.png')
    if official.exists():shutil.copy(official,out/'950dt_official.png')
    shutil.copytree(ROOT/'configs/comparison',out/'configs',dirs_exist_ok=True)
    shutil.copy(ROOT/'comparison/assumptions.zh.md',out/'assumptions.zh.md')
    files=[*sorted((ROOT/'comparison').glob('*.py')),*sorted((ROOT/'configs/comparison').glob('*')),ROOT/'tools/run_comparison.py']
    provenance={'branch':trace['branch'],'git_head':trace['git_head'],'python':platform.python_version(),'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'seed':1017,'timestamp_policy':'user date 2026-12-02; host timing separate','requirements':(ROOT/'comparison/requirements.txt').read_text()}
    (out/'manifest.json').write_text(json.dumps(provenance,indent=2))
    with tarfile.open(out/'repro_sources.tar.gz','w:gz') as tar:
        for p in files:tar.add(p,arcname=str(p.relative_to(ROOT)))
if __name__=='__main__':
    import sys
    write(sys.argv[1])
