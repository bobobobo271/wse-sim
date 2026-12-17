"""Build a portable, self-contained comparison from the remote result set."""
import argparse
import json
import hashlib
from pathlib import Path


def report(root):
    def get(p):
        return json.loads(p.read_bytes())
    matrix=get(root/'calibration.json')
    cases=[('../moe_fp8_20261217/aligned','原互联 · 原核'),('fabric','翻倍互联 · 原核'),
           ('peOld','翻倍互联 · 四 PE 原峰值'),('peSSM','翻倍互联 · 四 PE 调整峰值')]
    data=[]
    for name,title in cases:
        path=root/name
        comparison=get(path/'comparison.json')
        summary=get(path/'summary.json')
        checks=get(path/'verification.json')
        assert checks['passed']
        digest=hashlib.sha256((path/'summary.json').read_bytes()).hexdigest()
        assert comparison['summary_sha256']==checks['summary_sha256']==digest
        hw=summary['hardware']
        units=summary['resource_utilization']['whole_system_unit_busy']
        row=dict(name=name,title=title,**comparison['wse_lite'],front5=comparison['front5_envelope_ms'],
                 draft=comparison['draft_all_cards_done_ms'],drain=comparison['final_drain_after_layer39_last_card_ms'],
                 first=comparison['target_first_card_ready_ms'],checks=len(checks['checks']),
                 units={k:round(100*v['fraction'],4) for k,v in units.items()},
                 fabric_gbps=hw['server_uplink_wire_Bps']/1e9,sha256=digest)
        if name.startswith('pe'):
            audit=get(path/'lane_audit.json')
            assert audit['sha256']==digest and len(audit['layers'])==5 and all(x['exclusive'] for x in audit['layers'])
            row['capture_events']=sum(x['events'] for x in audit['layers'])
        data.append(row)
    ref=comparison['deepinfer_950dt']
    latency=ref['step_ms_inferred']
    tps=ref['tokens_s_card']
    result=dict(cases=data,reference=ref)
    (root/'compare.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    rows=''
    for i,d in enumerate(data):
        delta='—' if not i else f"{d['step_ms']-data[i-1]['step_ms']:+.4f}"
        path=d['name']
        rows+=f"""<tr><td>{d['title']}</td><td><b>{d['step_ms']:.6f}</b></td><td>{delta}</td>
        <td>{d['front5']:.4f}</td><td>{d['tokens_s_card']:,.1f}</td><td>{d['tokens_s_card']/tps-1:+.2%}</td>
        <td>{d['host_seconds']/60:.1f}</td><td><a href="{path}/resource_timeline.html">硬件</a> ·
        <a href="{path}/front5_timeline.html">阶段</a> · <a href="{path}/verification.json">校验</a></td></tr>"""
    matrix_rows=''
    for name,label in [('load_store','加载与存储'),('fp4_fp8_cube','FP4 转 FP8 后矩阵乘'),('kv_qk','KV 转 BF16 后注意力打分'),
                       ('softmax','Softmax'),('rmsnorm','RMSNorm'),('top2','第二大值'),('unequal','不同任务量的矩阵乘')]:
        a,b=[matrix['chains'][name+'_'+str(n)]['window'] for n in [1,4]]
        matrix_rows+=f'<tr><td>{label}</td><td>{a:,}</td><td>{b:,}</td></tr>'
    table=''
    for u,title in [('Cube','矩阵乘'),('Vec.FMA','向量乘加'),('Vec.INT','整数、转换和选择'),
                    ('Vec.LNEXP','指数和相关运算'),('FrontEnd','共享发射'),('TLSU.Load','加载发射'),
                    ('TLSU.Store','存储发射'),('CellReg','寄存器端口')]:
        table+=f'<tr><td>{u}　{title}</td>'+''.join(f"<td>{r['units'][u]:.2f}%</td>" for r in data[2:])+'</tr>'
    base,net,split,last=[r['step_ms'] for r in data]
    link='https://github.com/deepseek-ai/DeepInfer/blob/'+comparison['reference_source']['deepinfer_commit']+'/doc/images/decode_pareto_ascend.png'
    direction='低' if last<latency else '高'
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四 PE 与互联带宽对 Decode 的影响</title>
<style>body{{margin:0 auto;padding:4vw;max-width:1130px;background:#f6f8fa;color:#19314a;font:16px/1.75 system-ui}}
h1,h2{{line-height:1.35}} h2{{margin-top:2em}}a{{color:#095e92}}section{{overflow:auto}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white;white-space:nowrap}}
th,td{{padding:9px 11px;border-bottom:1px solid #dce5ee;text-align:right}}th{{background:#173456;color:white;font-size:14px}}
td:first-child,th:first-child{{text-align:left}}small{{color:#46627c}}strong{{color:#076e63}}nav{{display:flex;gap:1.5em;flex-wrap:wrap}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:28px}}</style>
<small>DeepSeek V4.1-Flash-1017　/　64 卡　/　910B1 离散事件仿真</small>
<h1>互联翻倍与每核四个处理单元对 Decode 的影响</h1>
<p>只改互联，整步少用 <strong>{base-net:.3f} ms</strong>。采用四个独立排队的处理单元（PE）并保留原整核峰值后，耗时变化 {split-net:+.3f} ms。再调整峰值与专家矩阵周期，整步为 <strong>{last:.6f} ms</strong>，比 950DT 的读图估值{direction} {abs(last/latency-1):.2%}。</p>
<nav><a href="peSSM/resource_timeline.html">调整峰值版硬件泳道</a><a href="peOld/resource_timeline.html">原峰值版硬件泳道</a><a href="#core">核级校准</a><a href="compare.json">结果数据</a></nav>
<h2>整步对照</h2><section><table><tr><th>配置</th><th>整步 ms</th><th>比上一行 ms</th><th>前五层 ms</th><th>每卡 token/s</th><th>比 950DT 吞吐</th><th>仿真分钟</th><th>原始记录</th></tr>
{rows}<tr><td>DeepInfer 950DT</td><td>≈{latency:.4f}</td><td>—</td><td>—</td><td>≈{tps:,.1f}</td><td>基准</td><td>—</td><td><a href="{link}">官方曲线</a></td></tr></table></section>
<p>每卡 64 个请求，全局 4,096 个请求，专家并行度 64。上下文长度 131,072，共享前缀 126,976。每步含 3 个草稿阶段、40 层主干、采样及状态更新。按每请求每步平均输出 3.25 个 token 折算。WSE 从冷态开始，等所有服务完成。950DT 取官方稳态图，每卡读数误差约 ±37.4 token/s，时延由每用户吞吐反推。两者的测量窗口不同。</p>
<p>前五层按主干第 0 层最早就绪到第 4 层最后完成计时。硬件泳道覆盖 0 号卡及其关联链路，阶段图覆盖 64 卡。调整峰值版共检查 {data[-1]['capture_events']:,} 条事件。<a href="peSSM/lane_audit.json">逐层资源检查</a></p>
<h2>硬件条件</h2>
<p>每台服务器 8 卡。同机任意两卡单向带宽由 56 增至 112 GB/s。每卡跨机网卡与整台服务器共享出口各由 448 增至 896 GB/s。八卡同时均分出口时每卡 112 GB/s。每卡四个芯粒两两直连，每对每方向 10 TB/s，片内链路 128 GB/s。</p>
<p>每卡 136 个核，1.65 GHz，片上静态存储器（SRAM）共 22 GB、220 TB/s。专家和稠密权重常驻，冷数据后端每卡独享 1 TB 固态盘，假设读取带宽 32 GB/s、延迟 40 微秒，主机到设备带宽 384 GB/s。沿用前版的热 KV、Engram 和预取策略，无高带宽显存（HBM）访问。</p>
<div class="grid"><section><h2>整步平均资源占用率</h2><table><tr><th>资源</th><th>四 PE 原峰值</th><th>调整峰值</th></tr>{table}</table>
<p>共享端口按 8,704 个核统计，私有资源按 34,816 个 PE 统计，含辅助核。原峰值版沿用整核成本，调整版每 PE 的 BF16、FP8、FP4、FP32 峰值分别为每周期 2,048、4,096、16,384、1,024 次浮点运算。FP8 峰值较原配置减半，向量宽度增至 32 路。</p></section>
<section id="core"><h2>核级算子链窗口，单位为周期</h2><table><tr><th>SuperScalarModel 探针</th><th>单 PE</th><th>四 PE</th></tr>{matrix_rows}</table>
<p>记录第一个加载到最后一次存储的窗口。除末行外，每个 PE 各处理一份相同的 32×32 数据，四 PE 总任务量为四倍。末行单 PE 做四次乘法，四 PE 分别做一至四次。向量归一化用全 1 输入、单位增益和零偏置，第二大值用每行 1 至 32 的整数检验，不含索引排序。<a href="calibration.json">原始周期与误差</a></p></section></div>
<h2>校准适用范围</h2>
<p>SuperScalarModel 的 34 组 BF16、FP8 矩阵测试均通过数值检查。K 固定为 128，M 取 16 或 32，N 覆盖 4 至 64。按矩阵缓冲区占用周期比较，最大误差 {matrix['buffer_max_error']:.2%}。在四 PE 上，1,024 个 FP4 权重转 FP8 各用 19 周期。专家矩阵乘用 FP8 输入和 FP32 累加，调整版按 K128 分块累加周期。原始记录中嵌套的 cube_model 仍沿用了旧描述，实际计时使用顶层 pe_cost_model 指定的分块周期。原生 FP4 另用预排布权重和专用加载补丁测试，M32 通过，M16 数值不符，未用于专家计时。</p>
<p>四 PE 版按每个共享发射端口和每次寄存器读写各一个周期估计。通用矩阵任务默认四个 PE 等分，转换任务按分块分配。前五层约 90.4% 的计算组启用四个 PE。每个 PE 按 256 KiB 寄存器容量配置，专家分块检查容量，通用算子尚未模拟全部寄存器生命周期和溢出。复合向量算子按主执行单元归类。未校准算子仍用矩阵 55%、向量 60% 的效率假设。10% 的误差目标目前仅在上述矩阵缓冲区周期上完成验证，完整算子链和整步仍需进一步校准。</p>
</html>"""
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            if tag=='a':
                url=dict(attrs)['href']
                if not url.startswith(('#','https:')):
                    assert (root/url).is_file(),url
    Links().feed(html)
    (root/'index.html').write_text(html)
    print([(d['title'],d['step_ms']) for d in data])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    report(p.parse_args().root)
