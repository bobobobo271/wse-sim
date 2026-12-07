"""Audit the B64 SRAM latency-only run and compare the pinned DeepInfer figure."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from verify_dataflow_comparison import audit_resources, audit_phases, audit_direct_bytes, hardware_changes


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--baseline', type=Path, default=Path('outputs/fixed_ep64_hbm_direct'))
    a=p.parse_args(); out=a.run.resolve(); old=read(a.baseline/'b64/summary.json'); new=read(out/'b64/summary.json')
    refpath=ROOT/'configs/comparison/950dt_digitized.json'; reference=read(refpath)
    ref=next(r for r in reference['points'] if r['b_per_dp']==64)
    changes=hardware_changes(old['hardware'],new['hardware'])
    checks={'only_sram_latency_changed':changes=={'sram_first_ticks':{'baseline':660,'optimized':0}},
            'same_workload':old['workload_ledger']==new['workload_ledger'],
            'same_measured_workload':old['measured_workload_ledger']==new['measured_workload_ledger'],
            'same_event_count':old['events']==new['events'],
            'same_static_memory':old['memory']==new['memory'],
            'completed_and_drained':new['all_services_drained'] and new['model_ticks']>0,
            'same_model_reference':old['source_metadata']==new['source_metadata']==reference['source']}
    for field in ('ep','attention_dp_per_instance','enp','batch_total','b_per_rank','cp','cross_card_tp','pp','tau','scheduling_policy','pipeline_policy','dataflow_policy'):
        checks['same_'+field]=old[field]==new[field]
    checks['b64_global4096']=new['b_per_rank']==64 and new['batch_total']==4096
    checks['measurement_window']=len(new['iteration_end_ticks'])==2 and new['model_ticks']==new['iteration_end_ticks'][1]-new['iteration_end_ticks'][0]
    checks['tps_accounting']=abs(new['T_step_seconds']-new['model_ticks']/66e9)<1e-12 and abs(new['X_tokens_s_user']-3.25/new['T_step_seconds'])<1e-10 and abs(new['Y_tokens_s_card']-64*new['X_tokens_s_user'])<1e-8
    checks['source_snapshot']=all(sha(out/'source_snapshot'/f)==h for f,h in new['code_sha256'].items())
    checks['resource_work_conserved']=old['resource_stats_two_iterations'].keys()==new['resource_stats_two_iterations'].keys() and all(all(row[field]==new['resource_stats_two_iterations'][key][field] for field in ('bytes','flops','events')) for key,row in old['resource_stats_two_iterations'].items())
    checks['compute_and_writeback_service_unchanged']=all(row['busy_ticks']==new['resource_stats_two_iterations'][key]['busy_ticks'] for key,row in old['resource_stats_two_iterations'].items() if key.endswith(('/Vec','/Cube','/MEM')))
    audits={'resources':audit_resources(new),'phases':audit_phases(new),'direct_bytes':audit_direct_bytes(new)}
    for key, audit in audits.items():checks[key]=not audit['violations']
    verification={'passed':all(checks.values()),'checks':checks,'hardware_changes':changes,'audits':audits,
                  'scope':'event-model completion, work and resource conservation; not checkpoint numeric or SSM timing validation',
                  'all_runtime_capacity_verified':False}
    save(out/'verification.json',verification)
    if not verification['passed']:raise ValueError({k:v for k,v in checks.items() if not v})
    metrics=[]
    for label,r in [('WSE SRAM 10 ns',old),('WSE SRAM 0 ns',new)]:
        metrics.append({'name':label,'step_ms':r['T_step_seconds']*1000,'tokens_s_user':r['X_tokens_s_user'],'tokens_s_card':r['Y_tokens_s_card'],'host_seconds':r['host_simulation_seconds'],'mode':'analytical event model'})
    metrics.append({'name':'DeepInfer 950DT B64','step_ms':3.25/ref['tokens_per_s_per_user']*1000,'tokens_s_user':ref['tokens_per_s_per_user'],'tokens_s_card':ref['tokens_per_s_per_card'],'host_seconds':None,'mode':'official figure digitized; step inferred from tau/user TPS'})
    comparison={'metrics':metrics,'step_reduction_percent':100*(1-new['T_step_seconds']/old['T_step_seconds']),
                'tps_gain_percent':100*(new['Y_tokens_s_card']/old['Y_tokens_s_card']-1),
                '950dt_over_wse_card_tps':ref['tokens_per_s_per_card']/new['Y_tokens_s_card'],
                'wse_over_950dt_card_tps':new['Y_tokens_s_card']/ref['tokens_per_s_per_card'],
                'reference':ref,'same_user_speed_comparison':None,
                'same_user_speed_note':'single WSE point is outside the digitized reference user-speed range; no extrapolation',
                'baseline_summary_sha256':sha(a.baseline/'b64/summary.json'),'summary_sha256':sha(out/'b64/summary.json'),'reference_sha256':sha(refpath)}
    save(out/'comparison.json',comparison);save(out/'950dt_digitized.json',reference)
    with (out/'performance.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    refs=reference['points']; ax=axs[0]
    ax.errorbar([r['tokens_per_s_per_user'] for r in refs],[r['tokens_per_s_per_card'] for r in refs],xerr=[r['x_error_bound'] for r in refs],yerr=[r['y_error_bound'] for r in refs],fmt='o-',color='#a36b25',label='950DT official figure (digitized)')
    for i,r in enumerate(metrics[:2]):
        ax.scatter(r['tokens_s_user'],r['tokens_s_card'],s=75,marker=['x','o'][i],label=r['name'])
    ax.scatter(ref['tokens_per_s_per_user'],ref['tokens_per_s_per_card'],s=140,facecolors='none',edgecolors='black',label='950DT B64')
    ax.set(xlabel='tokens/s/user',ylabel='tokens/s/card',xlim=(0,None),ylim=(0,None),title='64 cards, 128K context, nextn=3, tau=3.25')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axs[1]; bars=ax.bar(['WSE 10 ns','WSE 0 ns','950DT B64'],[r['step_ms'] for r in metrics],color=['#8c9ca7','#377da6','#a36b25'])
    ax.bar_label(bars,fmt='%.3f ms',padding=3);ax.set(ylabel='Step time (ms)',title='Same B64 / global 4096 requests');ax.set_ylim(0,max(r['step_ms'] for r in metrics)*1.15)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'deepseek_comparison.{ext}',dpi=150)
    plt.close(fig)
    table='\n'.join(f"|{r['name']}|{r['step_ms']:.3f}|{r['tokens_s_user']:.3f}|{r['tokens_s_card']:.3f}|" for r in metrics)
    text=f'''# B64：取消SRAM首响应后的完整decode对比

本轮完成64卡、每卡64请求（全局4096），128K上下文，共享前缀126976、私有后缀4096，nextn=3、tau=3.25；3层draft、40层主干及输出阶段全部执行。一轮完整预热后测量一轮，所有服务排空。

|版本|Step（ms）|tokens/s/user|tokens/s/card|
|---|---:|---:|---:|
{table}

相对原10 ns配置，Step变化{-comparison['step_reduction_percent']:+.3f}%，吞吐变化{comparison['tps_gain_percent']:+.3f}%。950DT同B64的每卡吞吐约为本次WSE预测的{comparison['950dt_over_wse_card_tps']:.3f}倍。

## 控制变量与证据范围

硬件配置仅将 `sram_first_ticks` 从660改为0；两处原来硬编码660的服务现在统一读取该配置。SRAM操作和HBM直连端点中的SRAM首响应均取消；HBM首响应200 ns、每卡10 TB/s、SRAM每核1 TB/s、MEM写回启动成本、核成本、网络及Calendar参数保持原样。EP64、Attention owner-DP64、ENP64，跨卡TP/CP/PP=1，固定组映射不变。命令使用显式覆盖参数，不改默认hardware.json。

部署、算子工作量、逐资源字节/计算量/事件数、静态容量、完整阶段依赖及服务带宽上界已核对，见 `verification.json`。物理服务资源统计覆盖预热与测量两轮；性能指标只取第二轮。生产快模仍是原有解析事件成本，不把SSM完整反量化时间塞进Vec资源，原生小块取消串行首响应的收益不能直接套用于此整机流水。

DeepInfer参考固定commit `700814822b63fd04b73146b7deb346380cd90351`。数值来自官方PNG坐标提取，并非原始测试日志；B64误差界约±{ref['x_error_bound']:.3f} tokens/s/user、±{ref['y_error_bound']:.3f} tokens/s/card。其Step由3.25除以读图user吞吐推导，横纵轴独立读图会有轻微比例差。当前只新增一个WSE点，不外推同user速度的曲线优势。

核执行成本仍有待与等价SSM融合实现校准；路由采用seed1017的确定性均衡近似。静态SRAM容量通过不等于全部运行时临时布局已验证，LM head临时布局的既有范围限制继续保留。

本轮宿主仿真耗时{new['host_simulation_seconds']:.3f}秒；这是宿主时间，与表中的设备模拟时间分开。只输出全64卡阶段trace，不重新采集单层全物理资源trace。

## 复现

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \\
  --batch-per-rank 64 --scheduler gap_backfill --pipeline expert_streaming \\
  --dataflow local_pipeline --sram-first-ticks 0 --no-trace \\
  --output outputs/fixed_ep64_sram0_reproduce
```

![对比图](deepseek_comparison.png)
'''
    (out/'report_zh.md').write_text(text)
    manifest=read(out/'run_manifest.json');manifest.update(status='completed_verified',summary_sha256=sha(out/'b64/summary.json'),verification_sha256=sha(out/'verification.json'))
    save(out/'run_manifest.json',manifest)
    print(json.dumps(comparison,indent=2))


if __name__=='__main__':main()
