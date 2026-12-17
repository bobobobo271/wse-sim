"""Offline EP64 precision comparison from validated summaries and front-five captures."""
import argparse
import json
from pathlib import Path


def render(folder):
    data = json.loads((folder/'precision_comparison.json').read_bytes())
    if not data['passed']:
        raise ValueError('Compare and verify both full runs before rendering')
    old,new,ref = (data[key] for key in ('bf16','fp8','deepinfer_950dt'))
    c = json.loads((folder/'comparison.json').read_bytes())
    if c['summary_sha256']!=new['summary_sha256']:
        raise ValueError('The comparison and capture must belong to the same step')
    summary = json.loads((folder/'summary.json').read_bytes())
    note = ''
    if 'BF16 Cube after explicit FP4 unpack' in summary['estimate_mode'] and summary['hardware'].get('routed_expert_fp8'):
        note = ('<small>原始摘要的 estimate_mode 沿用了旧版 BF16 说明。'
                '本轮路由专家精度以 hardware.routed_expert_fp8 和逐事件核验为准。'
                '原始摘要保留运行时内容，后续版本已修正说明。</small>')
    plot = ('https://github.com/deepseek-ai/DeepInfer/blob/'+c['reference_source']['deepinfer_commit']
            +'/doc/images/decode_pareto_ascend.png')
    layers = [(a*1000,b*1000,(a-b)*1000) for a,b in zip(old['layer_ms'],new['layer_ms'],strict=True)]
    peak = max(abs(x[2]) for x in layers) or 1
    bars,detail = [],[]
    for i,(a,b,delta) in enumerate(layers):
        height = abs(delta)/peak*48
        top = 50-height if delta>=0 else 50
        name = 'gain' if delta>=0 else 'loss'
        title = f'第 {i} 层，BF16 为 {a:.2f} μs，FP8 为 {b:.2f} μs，节省 {delta:+.2f} μs'
        bars.append(f'<button data-info="{title}" title="{title}" aria-label="{title}">'
                    f'<i class="{name}" style="height:{height}%;top:{top}%"></i><span>{i}</span></button>')
        detail.append(f'<tr><td>{i}</td><td>{a:.2f}</td><td>{b:.2f}</td><td>{delta:+.2f}</td></tr>')
    phases = []
    for label,key in zip(('草稿及其输出','主干 0–4','主干 5–9','主干 10–19','主干 20–29',
                          '主干 30–39','末层完成后至排空'),old['segment_ms'],strict=True):
        a,b = old['segment_ms'][key],new['segment_ms'][key]
        phases.append(f'<tr><td>{label}</td><td>{a:.6f}</td><td>{b:.6f}</td><td>{a-b:+.6f}</td></tr>')
    def total(run,key):
        return sum(x[key] for x in run['captured_card0'])
    def change(key):
        return 1-total(new,key)/total(old,key)
    example = [x['captured_card0'][0]['examples']['expert.gate'] for x in (old,new)]
    a,b = example
    segments = ''.join(phases)
    direction = '低' if data['card_tps_vs_950dt_pct']<0 else '高'
    page = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>路由专家 FP8 · 一步 Decode 对比</title>
<style>
*{{box-sizing:border-box}}body{{background:#f5f7fa;color:#192f43;font:15px/1.65 system-ui,sans-serif;margin:0}}
main{{margin:auto;max-width:1060px;padding:30px 5% 60px}}header{{color:#435f75;font-size:14px}}
h1{{font-size:clamp(25px,4vw,36px);line-height:1.35;margin:.4em 0}}h2{{margin:1.4em 0 .4em;font-size:21px}}
a{{color:#1356a0;text-underline-offset:3px}}nav{{display:flex;flex-wrap:wrap;gap:10px;margin:20px 0}}
nav a{{border:1px solid #99afc1;border-radius:6px;padding:7px 16px;text-decoration:none;background:white}}
nav a:first-child{{background:#145694;color:white}}.box{{overflow:auto;border:1px solid #dae2ea;border-radius:8px;background:white}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:9px 15px;border-bottom:1px solid #e1e7ee}}th:first-child,td:first-child{{text-align:left}}
tr:last-child td{{border:0}}th{{color:#425d73;background:#ebf0f6;font-size:14px}}.on{{background:#e0f4ef;color:#075b51;font-weight:650}}
p,summary{{margin:9px 0}}summary{{cursor:pointer;color:#1356a0}}small{{display:block;margin-top:8px;color:#536b80;font-size:13px}}
#bars{{display:flex;min-width:700px;height:188px;margin:10px 12px 32px;background:linear-gradient(transparent 49.6%,#98abbd 50%,transparent 50.4%)}}
button{{flex:1;padding:0;position:relative;cursor:pointer;background:none;border:0;color:#52697b;font-size:11px}}
button:hover,button:focus{{background:#e8f1fc}}i,span{{position:absolute;left:10%;width:80%}}span{{top:100%}}
.gain{{background:#13806e}}.loss{{background:#c45a32}}#info{{padding:6px 14px;color:#183b5c;background:#e7eef7}}
</style><main>
<header>DeepSeek-V4.1-Flash-1017　/　64 卡专家并行（EP64）　/　每卡 64 请求</header>
<h1>专家改用 FP8 后，一步解码耗时 {new['step_ms']:.3f} ms</h1>
<p>与相同四芯粒全互联的 BF16 版本相比，整步节省 <b>{data['saved_ms']:.6f} ms</b>，延迟降低 {data['latency_reduction_pct']:.2f}%，每卡吞吐提高 {data['throughput_increase_pct']:.2f}%。与 DeepInfer 的 950DT 曲线相比，每卡吞吐{direction} {abs(data['card_tps_vs_950dt_pct']):.2f}%。</p>
<nav><a href="resource_timeline.html">前五层硬件泳道 · 第 0 卡</a><a href="front5_timeline.html">64 卡阶段总览</a><a href="#trace">事件核验</a></nav>
<div class="box"><table><tr><th>方案</th><th>整步 ms</th><th>主干前五层 ms</th><th>每卡 token/s</th></tr>
<tr><td>WSE · BF16 专家</td><td>{old['step_ms']:.6f}</td><td>{old['front5_ms']:.6f}</td><td>{old['card_tokens_s']:,.1f}</td></tr>
<tr class="on"><td>WSE · FP8 专家</td><td>{new['step_ms']:.6f}</td><td>{new['front5_ms']:.6f}</td><td>{new['card_tokens_s']:,.1f}</td></tr>
<tr><td>DeepInfer · 950DT</td><td>约 {ref['step_ms_inferred']:.3f}</td><td>未公布</td><td>约 {ref['tokens_s_card']:,.1f} ± {c['reference_b64']['y_error_bound']:.1f}</td></tr></table></div>
<small>WSE 在 910B1 上各仿真一个冷启动解码步。950DT 为<a href="{plot}">公开稳态曲线</a>读数，延迟按 3.25 ÷ 每用户每秒输出数反推。横、纵坐标独立读图，吞吐比和延迟比有少量差异。</small>
<h2>哪几层节省了时间</h2>
<p>纵轴为 BF16 耗时减去 FP8 耗时，绿色向上表示节省，橙色向下表示增加。选中柱子可查看两版耗时，最大绝对差为 {peak:.2f} 微秒。</p>
<div class="box"><div id="bars">{''.join(bars)}</div><div id="info" aria-live="polite"></div></div>
<small>第 0 层从首卡就绪起算，其他层取相邻两层末卡完成时刻的差。各卡错峰执行，前五层窗口和草稿末尾有重叠。</small>
<details><summary>展开 40 层逐层结果</summary><div class="box"><table><tr><th>主干层</th><th>BF16 μs</th><th>FP8 μs</th><th>节省 μs</th></tr>{''.join(detail)}</table></div></details>
<h2>从草稿到采样写回</h2>
<div class="box"><table><tr><th>相邻完成时刻之间的区间</th><th>BF16 ms</th><th>FP8 ms</th><th>节省 ms</th></tr>{segments}</table></div>
<small>此表按末卡完成时刻分段，各段相加等于整步。主干 0–4 从草稿末卡完成起算，和上方前五层窗口的起点不同。</small>
<h2 id="trace">硬件泳道里能看到哪些变化</h2>
<p>第 0 卡前五层共有 {total(new,'expert_cube_calls'):,} 条路由专家矩阵计算事件。逐条核验激活、权重读取和计算耗时后，矩阵单元（Cube）的专家累计忙时减少 {change('expert_cube_ticks'):.2%}，门控激活多播的源端读取量减少 {change('swiglu_multicast_bytes'):.2%}。不同核可以同时工作，忙时总和与整步延迟分开统计。</p>
<p>以第 0 层 Gate 投影的 32×512×64 分块为例，输入从 {a['a_bytes']:,} 降至 {b['a_bytes']:,} 字节，展开后权重从 {a['b_bytes']:,} 降至 {b['b_bytes']:,} 字节，计算服务时间从 {a['ticks']/66:.2f} 降至 {b['ticks']/66:.2f} 纳秒。FP8 每 32 个值额外使用一个字节存缩放因子。矩阵单元仍有固定启动开销。</p>
<p>整步中，全部矩阵单元的平均忙时占比从 {old['unit_busy']['Cube']:.2%} 变为 {new['unit_busy']['Cube']:.2%}，向量单元从 {old['unit_busy']['Vec']:.2%} 变为 {new['unit_busy']['Vec']:.2%}。最忙的服务器共享端口线速利用率从 {old['peak_wire']['server_shared_port']:.2%} 变为 {new['peak_wire']['server_shared_port']:.2%}。</p>
<h2>对照条件与依据</h2>
<p>4,096 个并发请求，上下文 131,072 个位置，含 126,976 个共享前缀位置。每步含 3 层草稿、40 层主干、输出投影、采样及写回。按 75% 名义接受率，每请求每步计 3.25 个输出 token。</p>
<p>无高带宽内存（HBM）。每卡片上静态随机存储器（SRAM）22 GB、220 TB/s，独享 1 TB 主机固态盘和 384 GB/s 主机到设备带宽。四芯粒两两直连，每对每方向 10 TB/s。两次运行的逐核放置、键值缓存（KV）计数、共享专家工作量和 {new['expert_rows']:,} 行专家贡献一致。</p>
<p>路由专家的 4 位浮点权重先展开为 8 位，Gate、Up、Down 采用 FP8 × FP8 乘法、FP32 累加，输出转回 BF16。主干保留已量化输入，草稿收到 BF16 后在本地量化。门控激活后计入跨核拼齐缩放分组、重新量化和多播。矩阵计算效率仍假设为 55%。结果来自时序模型，未验证数值输出。</p>
<p>服务器运行仿真耗时 {new['host_seconds']/60:.1f} 分钟，整步通过 {new['checks']} 项检查。<a href="precision_comparison.json">逐项对比数据</a> · <a href="verification.json">整步验收</a> · <a href="summary.json">原始摘要</a> · <a href="front5_resource_capture/manifest.json">采集清单</a></p>
{note}
</main><script>
const items=document.querySelectorAll('#bars button');
for(const item of items)for(const event of ['focus','pointerenter','click'])item.addEventListener(event,()=>document.getElementById('info').textContent=item.dataset.info);
items[0].click();
</script></html>"""
    (folder/'index.html').write_text(page)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    render(parser.parse_args().run)
