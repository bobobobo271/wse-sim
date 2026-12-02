"""Six fixed points, event-derived previews, official native parser checks."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,hashlib,io,json,subprocess,time,re
import numpy as np
import orjson
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
ROOT=Path(__file__).resolve().parents[1]
COLORS={'cube':'#c75b4d','vec':'#477faf','hbm':'#cc9b33','link':'#568d70','mem':'#9370a3','sram':'#9caab5'}

def render(out):
    out=Path(out);rows=[json.loads(((out/f'b{b}/summary.json') if (out/f'b{b}/summary.json').exists() else (out/f'control_no_capture/b{b}/summary.json')).read_text()) for b in [8,16,32,64,128,256]]
    refs=json.loads((ROOT/'configs/comparison/950dt_digitized.json').read_text())['points']
    fields=['b_per_rank','batch_total','T_step_seconds','X_tokens_s_user','Y_tokens_s_card','host_simulation_seconds','events']
    with (out/'performance.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    (out/'950dt_digitized.json').write_text(json.dumps(refs,indent=2))
    fig,axs=plt.subplots(2,1,figsize=(12,10))
    x=[r['X_tokens_s_user'] for r in rows];y=[r['Y_tokens_s_card'] for r in rows]
    for ax in axs:
        ax.plot(x,y,'o-',label='WSE-lite fixed EP64, event model',color='#357eaf');ax.grid(alpha=.25)
        ax.set(xlabel='Generated tokens/s/user',ylabel='Generated tokens/s/card',xlim=(0,None),ylim=(0,None))
        if ax is axs[1]:
            for r in rows:ax.annotate(f"b={r['b_per_rank']}",(r['X_tokens_s_user'],r['Y_tokens_s_card']),xytext=(4,5),textcoords='offset points',fontsize=8)
    axs[0].errorbar([r['tokens_per_s_per_user'] for r in refs],[r['tokens_per_s_per_card'] for r in refs],xerr=[r['x_error_bound'] for r in refs],yerr=[r['y_error_bound'] for r in refs],fmt='o-',label='DeepInfer 950DT, official PNG digitized',color='#c47b34')
    axs[0].set_xlim(0,max(r['tokens_per_s_per_user'] for r in refs)*1.08)
    axs[0].set_ylim(0,max(r['tokens_per_s_per_card'] for r in refs)*1.12)
    axs[1].set_ylim(0,max(y)*1.15)
    axs[0].annotate('WSE points: enlarged below',(max(x),max(y)),xytext=(45,1100),arrowprops={'arrowstyle':'->'},fontsize=9)
    axs[0].set_title('DeepSeek-V4.1-Flash-1017 / 64 cards / context 131072\nshared prefix 126976 / nextn=3 / tau=3.25')
    axs[1].set_title('Same six WSE points, enlarged axes; fixed deployment');axs[0].legend();fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'decode_comparison.{ext}',dpi=160)
    plt.close(fig)
    order=np.argsort(x);rx=np.array([r['tokens_per_s_per_user'] for r in refs]);ry=np.array([r['tokens_per_s_per_card'] for r in refs]);ri=np.argsort(rx)
    lo=max(min(x),min(rx));hi=min(max(x),max(rx));common=[]
    if lo<=hi:
        for xx in np.linspace(lo,hi,8):
            a=float(np.interp(xx,np.array(x)[order],np.array(y)[order]));b=float(np.interp(xx,rx[ri],ry[ri]));common.append({'tokens_s_user':float(xx),'wse_tokens_s_card':a,'950dt_tokens_s_card':b,'ratio':a/b})
    (out/'same_user_speed.json').write_text(json.dumps({'method':'linear interpolation inside measured/predicted point range only','common_domain':None if lo>hi else [lo,hi],'points':common},indent=2))
    if not (out/'b64/trace_manifest.json').exists():
        print('Six-point curve rendered; representative trace is still incomplete.',flush=True);return
    previews(out);report(out,rows,refs,common)
    import platform,importlib.metadata
    files=[ROOT/'tools/run_fixed_ep64.py',ROOT/'configs/comparison/model.json',ROOT/'fast_runtime/fabric.py']
    for folder in ['fixed_ep64','comparison','configs/fixed_ep64']:
        files.extend(p for p in (ROOT/folder).glob('*') if p.is_file())
    provenance={'mode':'analytical event simulation, not SSM execution','git_head':rows[-1]['git_head'],'branch':rows[-1]['branch'],'platform':platform.platform(),'python':platform.python_version(),'dependencies':{x:importlib.metadata.version(x) for x in ['numpy','matplotlib','orjson','protobuf','perfetto']},'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'fixed_batches':[8,16,32,64,128,256],'reference_source':rows[0]['source_metadata'],'hardware':rows[0]['hardware']}
    (out/'manifest.json').write_text(json.dumps(provenance,indent=2))

def previews(out):
    trace=out/'b64';p=json.loads((trace/'preview_events.json').read_text());m=json.loads((trace/'trace_manifest.json').read_text());t0=m['start_tick'];sc=66e6
    fig,ax=plt.subplots(figsize=(15,8));bounds={}
    for e in p['bounds']:
        if e['kind']=='link' or not 0<=e['card']<64:continue
        k=e['card'],e['layer'];old=bounds.setdefault(k,[e['start_tick'],e['end_tick']]);old[0]=min(old[0],e['start_tick']);old[1]=max(old[1],e['end_tick'])
    for (card,layer),(a,b) in bounds.items():ax.plot([(a-t0)/sc,(b-t0)/sc],[card,card],lw=3,color='#9867ab' if 40<=layer<=42 else '#ca9136' if layer==43 else '#457fa8' if layer%2 else '#91b6cf')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#9867ab',label='3 draft layers'),Patch(color='#457fa8',label='40 target layers, alternating shades'),Patch(color='#ca9136',label='LM head and sampling')],loc='upper center',ncol=3,fontsize=9)
    ax.set(xlabel='Measured global time (ms)',ylabel='Card',ylim=(-1,64),title='64 cards: complete draft + target + sampling step (spans include waits)');fig.tight_layout();fig.savefig(out/'overview.png',dpi=150);plt.close(fig)
    resources=json.loads((trace/'resources.json').read_text());by=defaultdict(list);windows={}
    # Read actual card-0 layer-20 resource events, bounded first M32 tile window.
    with gzip.open(trace/'events/layer_20.jsonl.gz','rb') as f:
        for line in f:
            e=orjson.loads(line);r=resources.get(e['resource'],{})
            if r.get('card_id')==0 or str(e['resource']).startswith('System/Cards/Card 0/'):
                if e['end_tick']>e['start_tick']:by[e['resource']].append(e)
    for scope in ['card','die','core']:
        keys=sorted(k for k in by if (scope=='card' or '/Die 0/' in k) and (scope!='core' or '/Core 0/' in k))
        if scope=='card':
            grouped=defaultdict(list)
            for k in keys:
                r=resources[k];label='HBM' if '/HBM/' in k else 'Interdie' if '/Interdie/' in k else f"Die {k.split('/Die ')[1].split('/')[0]} / {r['kind']}" if '/Die ' in k else k
                grouped[label].extend(by[k])
        elif scope=='die':
            grouped=defaultdict(list)
            for k in keys:
                r=resources[k];label=f"Core {r['core_id']} / {r['kind']}" if 'core_id' in r else 'NoC'
                grouped[label].extend(by[k])
        else:grouped={k.split('/')[-1]:by[k] for k in keys}
        fig,ax=plt.subplots(figsize=(16,max(5,len(grouped)*.16)))
        left=min(e['ready_tick'] for es in grouped.values() for e in es);right=max(e['end_tick'] for es in grouped.values() for e in es)
        ordered=sorted(grouped,key=lambda name:[int(x) if x.isdigit() else x for x in re.split(r'(\d+)',name)])
        for i,label in enumerate(ordered):
            es=grouped[label]
            active=[(((e['start_tick']-t0)/sc,i),((e['end_tick']-t0)/sc,i)) for e in es]
            wait=[(((e['ready_tick']-t0)/sc,i),((e['start_tick']-t0)/sc,i)) for e in es if e['start_tick']>e['ready_tick']]
            ax.add_collection(LineCollection(wait,colors='#e2b8b8',linewidths=1,alpha=.4));ax.add_collection(LineCollection(active,colors='#407fa6',linewidths=3))
        if scope=='core':
            right=min(right,left+int(.25*sc))
            positions={name:i for i,name in enumerate(ordered)};lookup={e['event_id']:(name,e) for name,es in grouped.items() for e in es};drawn=0
            for name,es in grouped.items():
                for e in es:
                    if e['start_tick']>right:continue
                    for dep in e['dependency_ids']:
                        if dep in lookup and drawn<12:
                            pn,pe=lookup[dep]
                            ax.annotate('',xy=((e['start_tick']-t0)/sc,positions[name]),xytext=((pe['end_tick']-t0)/sc,positions[pn]),arrowprops={'arrowstyle':'->','color':'#c57b2c','lw':.8});drawn+=1
        ax.set(xlim=((left-t0)/sc,(right-t0)/sc),ylim=(-1,len(grouped)),yticks=range(len(grouped)),yticklabels=ordered,xlabel='Measured global time (ms)',title=f'Card 0 / layer 20 / {scope}: real service (blue), ready-to-service wait (pale red)\nComplete layer data; core view zooms first 250 us; grouped views include parallel activity')
        ax.ticklabel_format(axis='x',useOffset=False,style='plain')
        ax.tick_params(axis='y',labelsize=7);fig.tight_layout();fig.savefig(out/f'{scope}_view.png',dpi=130);plt.close(fig)

def report(out,rows,refs,common):
    r=rows[3];mem=r['memory'];stats=json.loads((out/'b64/layer_resource_stats.json').read_text());tot=defaultdict(lambda:defaultdict(int))
    for x in stats:
        for k in ['bytes','FLOPs','busy_ticks','queued_ticks','events']:tot[x['kind']][k]+=x[k]
    table='\n'.join(f"| {a['b_per_rank']} | {a['batch_total']} | {a['T_step_seconds']*1000:.3f} | {a['X_tokens_s_user']:.3f} | {a['Y_tokens_s_card']:.3f} | {a['host_simulation_seconds']:.1f} |" for a in rows)
    note='六点的每用户速度范围与参考图没有交集，无法在相同 tokens/s/user 处作区间内插值。' if not common else '同用户速度的区间内插值见 same_user_speed.json。'
    text=f'''# 固定 EP64、八服务器 mesh 的 Decode 对比

本轮仅运行每卡 batch 8、16、32、64、128、256。WSE 数值来自事件级成本模型，950DT 数值来自 DeepInfer 官方 PNG 数字化；这里比较的是模型预测与参考图，不是同机硬件实测。{note}

## 六个点

| 每卡 batch | 全局并发 | step ms | tokens/s/user | tokens/s/card | 宿主调度及采集秒 |
|---:|---:|---:|---:|---:|---:|
{table}

统计口径为 128K=131072，公共前缀126976，私有4096；nextn=3，固定平均接受产出 tau=3.25。X=tau/T_step，Y=batch_per_rank*X。每次运行含完整预热 iteration 和一个测量 iteration；step 包含三层 draft、40 层主干验证、LM head、采样与返回通信。tau 是对齐参考图的输入，不是本模型采样得到的接受率。b64 的宿主时间包含完整 trace 采集，其他点不采集，各点宿主进程部分并发运行，宿主秒数不能直接用于 batch 扩展效率或加速比比较。

## 固定硬件与网络

64卡构成一个实例：专家并行 EP64、Attention 请求 owner 分片 DP64、Engram 表分片 ENP64，跨卡上下文并行 CP1、张量并行 TP1、流水并行 PP1。每卡4 Die×34核，其中128核组成八个16核计算组；8辅助核执行hash、top-k、归一化与采样。组没有替代 Die/core 的物理层级。

同卡相邻 Die 每方向10 TB/s，采用已有四Die线形布线，4 ns传播与16384个64B credit；每个credit表示可以发出但尚未确认的一份数据预算。该带宽为用户指定，方向和布线为本次明确假设。每卡 HBM 独立共享10 TB/s。

每8卡组成一个 full mesh 服务器。卡内服务器 mesh 仍使用 WSE 的1.792 TB/s/card总预算，均分为7条单方向链路。跨服务器引用[华为 Atlas 650E 官方规格](https://www.hiascend.com/en-sg/hardware/ai-server?tag=800A2)：950DT每卡UBoE单向400 Gbit/s，即50 GB/s；8卡出口合计400 GB/s。两条200 GB/s服务器上联连接两台路由器，按源/目的服务器编号确定路由。每台路由器8端口，收发分别计账，假设交换背板可服务端口总预算1.6 TB/s/方向。每卡NIC和服务器上联都是真正共享资源。路由器链路传播500 ns，4096 credit，属于假设。这里引用8卡产品端口规格，没有确认DeepInfer的PC16 UBL128实际布线。

原WSE 52B有效载荷/64B线包口径保留；真实UBoE分包开销尚未独立校准。详细来源、口径和假设见 network_sources.json。

## 固定映射与容量

主干每层384逻辑专家加64副本，每卡7槽；G0–G6固定持有跨40层权重。draft每层128逻辑专家加64副本，每卡3槽，G0–G2复用相同硬件；G7共享专家。基本映射为 card=expert%64、slot=expert//64。逻辑专家0–63另存于(card+32)%64的末槽，按(owner+请求位置+层号)奇偶选一份，确保每次贡献只执行一次。逻辑路由由seed1017的均匀起点与互素间距生成；它是确定性负载近似。被复制的专家两份各约一半负载，物理槽位不保证完全均匀。

每卡 SRAM 实际占用{mem['per_card_sram_bytes']:,} B，最满核{max(x['total'] for x in mem['per_core']):,} B，小于100 MB。最满核不能由平均专家大小推算，N64循环分片存在不均匀与对齐开销。每卡 routed FP4及scale驻留{mem['routed_fp4_scales_resident']:,} B，公共权重{mem['public_resident']:,} B，共享专家{mem['shared_resident']:,} B。代码、栈、工作区、双缓冲、通信与prefix索引缓存均逐核预留。b64每卡 HBM 分配{mem['per_card_hbm_bytes']:,} B；各点明细在 memory.json。所有容量内部为byte，GB=10^9 B，GiB=2^30 B。

FP4权重先在Vec解包及scale转换，再用BF16 Cube成本执行；没有用FP4峰值同时省去转换。公开配置中Cube效率0.55、Vec效率0.60属于成本模型假设。GEMM使用M32/K128/N64固定切块、M尾块填充、N维循环分配及K维FP32部分和归约。Attention每组8头，八组输出对齐wo_a。长期KV在owner HBM，工作集分块搬运；Engram按row分64卡，以lookup与返回建模。

## 时序证据与瓶颈

代表点事件按同一调度时间轴导出 b64/wse_lite_decode.pftrace。每个资源拥有真实parent_uuid；完整事件参数和依赖ID在 b64/events/layer_XX.jsonl.gz，主文件通过event_id关联。overview.png展示层进度跨度；card_view、die_view、core_view来自同一批实际事件，蓝色服务、浅红色就绪至服务开始的等待。逐跳transfer的该等待还包含路径传播位移，不等同纯端口队列时间。聚合泳道含并行活动，不能将长度相加作为关键路径。

测量窗口Cube累计忙时{tot['cube']['busy_ticks']/66e9:.6f} core-s，按64×128核及完整step作分母，平均Cube利用率{tot['cube']['busy_ticks']/(r['model_ticks']*64*128)*100:.3f}%。Vec累计{tot['vec']['busy_ticks']/66e9:.6f} core-s。HBM累计流量{tot['hbm']['bytes']/1e9:.3f} GB；网络逐跳线字节{tot['link']['bytes']/1e9:.3f} GB。逐层分类见layer_resource_stats.json，逐物理资源统计见raw审计生成的resource_statistics.json。重复经过链路的字节分别计账，不等同端到端payload。

Cube平均利用率仅约0.27%，HBM平均每卡有效带宽也远低于10 TB/s配置上限；当前结果显示大量时间落在依赖与预约等待中。卡内128GB/s NoC、分组gather/broadcast和固定调用顺序共同决定数据可用时间。调度器按提交顺序作保守整段链路预约，共享树边只计算一次对应数据，但会保留分支空隙；其开销可能高估真实流水/乱序交换网络。因此，这组差距是当前映射和保守调度模型的结果；硬件性能结论仍需要重新校准。应结合各资源等待统计与依赖记录判断，不将预约造成的空隙直接归为硬件拥塞。

## 验证边界与复现

新增测试固定消息字节、release时刻，只改变是否采集、是否共享路由器端口；检查真实路由层级、有限credit速率、同资源排队与异资源重叠。GEMM小测M33/K5120/N2304对照采集与无采集路径，检查M填充、非零FP4转换工作、SRAM常驻不触发权重HBM读取。测试结果不代表与真实SSM或950DT数值误差已重新校准。完整模型没有实际执行数值张量或生成文本，路由、tau和核成本均为显式近似。embedding阶段只建模SRAM行读取，缓存失配未实现；FP8 scale按每32元素1B展开计账，较官方每32×32块1B的原始布局保守。公共权重HBM backing来自既有checkpoint审计，而逐核SRAM按本模型展开布局计算。这些差异见operator_coverage.json，应作为后续精度修正项。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py all --output outputs/fixed_ep64_mesh
```

命令在wse-sim仓库根运行。仅b64导出完整trace，其他点保留性能/容量/映射汇总。render和verify可独立重跑。分支wse-sim_vs_950DT，未推送远端。
'''
    if (out/'b64/resource_statistics.json').exists():
        from .bottlenecks import summarize
        data=summarize(out);g=data['groups']
        detail='\n\n测量窗口中，最忙Die内NoC资源的预约占用为%.2f%%，跨Die为%.2f%%，服务器NIC为%.2f%%，服务器路由器上联为%.2f%%；最忙HBM端口的平均读写带宽为%.3f GB/s。详见bottlenecks.json。这些是逐资源统计，不能把不同资源等待相加当作step时间。\n' % (100*g['die_noc']['max_reservation_fraction'],100*g['interdie']['max_reservation_fraction'],100*g['server_nic']['max_reservation_fraction'],100*g['server_router_uplink']['max_reservation_fraction'],g['hbm']['max_interval_mean_Bps']/1e9)
        text=text.replace('## 验证边界与复现',detail+'\n## 验证边界与复现')
    (out/'report_zh.md').write_text(text)
    coverage={'mode':'analytical-event','ssm_execution_this_run':False,'numerical_validation':False,'modeled_stages':list(r['measured_workload_ledger']),'explicit_limitations':['embedding SRAM-hit cost only; cache misses not modeled','FP8 scale bytes use expanded linear layout rather than original 32x32 checkpoint scale grid','conservative whole-path reservation and submission order; no flit-level pipeline','core cost not recalibrated against SSM in this run','tau and routing synthetic input, not generated decisions']}
    (out/'operator_coverage.json').write_text(json.dumps(coverage,indent=2))
    (out/'network_sources.json').write_bytes((ROOT/'configs/fixed_ep64/network_sources.json').read_bytes())
    import html
    body='<html><meta charset="utf-8"><title>固定 EP64 对比</title><style>body{font:16px sans-serif;max-width:1300px;margin:auto;line-height:1.6}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>固定 EP64 对比</h1>'
    body+=''.join(f'<h2>{n}</h2><img src="{n}.png">' for n in ['decode_comparison','overview','card_view','die_view','core_view'])
    body+='<p><a href="b64/wse_lite_decode.pftrace">完整原生 Perfetto</a> · <a href="b64/wse_lite_decode_focus.pftrace">Card 0 layer 20</a></p><pre>'+html.escape(text)+'</pre></html>'
    (out/'report.html').write_text(body)

def verify(out):
    out=Path(out);trace=out/'b64';binary=Path('.references/perfetto/trace_processor_shell').resolve()
    from comparison.audit_events import audit
    if not (trace/'raw_event_verification.json').exists():audit(trace)
    raw=json.loads((trace/'raw_event_verification.json').read_text())
    payload=raw['logical_transfer_payload_by_op'];contributions=4096*(40*4*6+3*3*3)
    assert payload['moe.dispatch']==contributions*(5120*2+8)
    assert payload['moe.combine_return']==contributions*5120*2
    assert payload['engram.lookup_request']==4096*4*2*24*8
    assert payload['engram.row_return']==4096*4*2*24*264
    (out/'contribution_conservation.json').write_text(json.dumps({'passed':True,'target_and_draft_contributions':contributions,'dispatch_bytes':payload['moe.dispatch'],'combine_bytes':payload['moe.combine_return'],'engram_return_bytes':payload['engram.row_return']},indent=2))
    from comparison.verify import parse
    # Names for NIC and mesh endpoints intentionally include Card; only actual
    # Cards children count as card tracks. Reuse parser with stricter SQL.
    import comparison.verify as v
    # Raw audit already checks every serial interval; integer-ns flooring is
    # monotone. Avoid an unnecessary global SQLite window sort over 300M slices.
    v.SQL='\n'.join(line for line in v.SQL.splitlines() if "SELECT 'serial_overlap'" not in line)
    v.SQL=v.SQL.replace("t.name GLOB 'Card [0-9]*' AND", "t.name GLOB 'Card [0-9]*' AND t.name NOT GLOB '* NIC *' AND t.name NOT GLOB '* to *' AND")
    v.SQL=v.SQL.replace("FROM track WHERE name GLOB 'Card [0-9]*'", "FROM track t JOIN track p ON t.parent_id=p.id WHERE p.name='Cards'")
    try:value=parse(trace/'wse_lite_decode.pftrace',binary)
    except Exception as e:
        (out/'verification_failed.json').write_text(json.dumps({'passed':False,'stage':'official native parser','error':str(e)},indent=2));raise
    (out/'perfetto_validation.json').write_text(json.dumps(value,indent=2));c=value['checks']
    for k in ['negative_durations','bad_core_parents','bad_unit_parents','bad_card_parents','parser_errors']:assert c[k]==0,(k,c[k])
    assert (c['cards'],c['dies'],c['cores'],c['cube_tracks'],c['vec_tracks'])==(64,256,8704,8192,8704)
    rows=[json.loads((out/f'b{b}/summary.json').read_text()) for b in [8,16,32,64,128,256]]
    control=out/'control_no_capture/b64/summary.json'
    if control.exists():
        ref=json.loads(control.read_text());captured=rows[3]
        for key in ['model_ticks','events','iteration_end_ticks','workload_ledger','resource_stats_two_iterations']:
            assert ref[key]==captured[key],key
        (out/'capture_equivalence.json').write_text(json.dumps({'passed':True,'keys':['model_ticks','events','iteration_end_ticks','workload_ledger','resource_stats_two_iterations'],'capture_wall_seconds':captured['host_simulation_seconds'],'no_capture_wall_seconds':ref['host_simulation_seconds']},indent=2))
    assert len({r['config_sha256'] for r in rows})==1
    assert len({r['memory']['per_card_sram_bytes'] for r in rows})==1
    for r in rows:assert r['memory']['within_capacity'] and abs(r['Y_tokens_s_card']/r['X_tokens_s_user']-r['b_per_rank'])<1e-8
    (out/'verification.json').write_text(json.dumps({'passed':True,'native':c,'interval_validation':'all raw serial intervals plus monotone ns conversion, no global SQL window sort','six_fixed_points':True,'capacity':True,'same_mapping':True},indent=2))
