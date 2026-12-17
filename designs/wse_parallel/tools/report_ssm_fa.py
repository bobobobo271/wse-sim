"""Offline FA report using the measured events and saved native scheduler rows."""
import json
import sys
from pathlib import Path
from statistics import mean
from html import escape


def pct(x):
    return f'{100*x:.3f}%'


def chart(sample, run, thread):
    lanes = []
    start = min(t for s,o,t,d,p in sample['events'] if p==thread and s.startswith('CUBE'))
    for s,o,t,d,p in sample['events']:
        if p==thread and not s.startswith('TLSU'):
            lanes.append(('SSM  '+s,o,t-start,d))
    predicted = [(s.split('/')[-1],o,t,d) for s,o,t,d in run['timeline']
                 if f'/PE {thread}/' in s and not s.endswith('CellReg')]
    origin = min(t for s,o,t,d in predicted)
    lanes.extend(('WSE  '+s,o,t-origin,d) for s,o,t,d in predicted)
    names = sorted(set(s for s,o,t,d in lanes))
    scale = 1000/3300
    h = 40+len(names)*29
    svg = [f'<svg viewBox="0 0 1210 {h}" style="min-width:940px;width:100%">']
    for x in range(0,3300,500):
        u = 185+x*scale
        svg.append(f'<path d="M{u},23 V{h}" stroke="#d1deea"/><text x="{u}" y="16">{x}</text>')
    for j,name in enumerate(names):
        y = 29+29*j
        svg.append(f'<text x="0" y="{y+15}">{name}</text>')
        for s,o,t,d in lanes:
            if s!=name:
                continue
            color = '#156784' if 'CUBE' in s.upper() else '#cc7628'
            x = 185+t*scale
            title = escape(f'{s} · {o} · {t:g}–{t+d:g} · {d:g} cycles')
            svg.append(f'<g><title>{title}</title><rect x="{x}" y="{y}" rx="2" width="{d*scale}" height="21" fill="{color}"/>')
            if d>350:
                svg.append(f'<text x="{x+5}" y="{y+15}" fill="white">{o} · {d:g}</text>')
            svg.append('</g>')
    return ''.join(svg)+'</svg>'


def render(root):
    def load(label):
        return json.loads((root/label).read_bytes())
    phases = ['dev','probe','holdout','retry','repair','final']
    groups,links,commands = [],[],[]
    for k, expected in zip(phases,[30,28,56,4,4,48]):
        rows = load(k+'.json')
        samples = load(k+'/samples.json')['samples']
        assert len(rows)==len(samples)==expected
        assert [r['case'] for r in rows]==[x['case'] for x in samples]
        passed = sum(r['passed'] for r in rows)
        links.append(f'<a href="{k}.json">{k} · {passed}/{len(rows)}</a>　<a href="{k}/samples.json">事件</a>')
        shapes = list(dict.fromkeys(x['case'].split('_')[0] for x in rows))
        pes = sorted({x['pes'] for x in rows})
        assert len(shapes)*len(pes)==expected
        commands.append(f'python3 tests/ssm_fa.py "$SSM/bin/gfsim.original" "$D/{k}" --shapes '
                        + ' '.join(shapes)+' --pes '+' '.join(map(str,pes))+f' --seed {rows[0]["seed"]} --jobs 10')
        if k=='final':
            assert passed==expected and pes==[1,2,3,4]
    def tr(name, group):
        stats = ''.join(f'<td>{pct(fn(x[c] for x in group))}</td>'
                        for c in ['error_core','error_total'] for fn in (mean,max))
        return f'<tr><th>{name}</th><td>{len(group)}</td>{stats}</tr>'
    for d in (64,128,256,512):
        groups.append(tr(f'头维度 {d}', [x for x in rows if x['d']==d]))
    groups.append(tr('全部',rows))
    items = []
    for x in sorted(rows,key=lambda x:-x['error_core']):
        fields = [x['rows'],x['d'],f"{x['blocks']} × {x['n']}",x['v'],x['pes'],
                  ' / '.join(map(str,x['actual'])),int(x['pred']),pct(x['error_core']),
                  x['total'],int(x['total_pred']),pct(x['error_total']),pct(x['dense'])]
        items.append('<tr>'+''.join(f'<td>{f}</td>' for f in fields)+'</tr>')
    key = '8,512,32,32,2_4'
    sample = next(x for x in samples if x['case']==key)
    run = next(x for x in rows if x['case']==key)
    charts = ''.join(f'<div id="t{i}" {"" if i==0 else "hidden"}>{chart(sample,run,i)}</div>' for i in range(4))
    mx = lambda k: max(x[k] for x in rows)
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FlashAttention · 四 PE 周期校准</title>
<style>
body{{max-width:1160px;margin:auto;padding:22px;background:#f1f5f7;color:#152e43;font:16px/1.7 system-ui}}
header,section{{padding:20px 26px;border-radius:12px;margin-bottom:18px;background:white}}header{{background:#102f46;color:white}}
h1,h2{{line-height:1.3;margin:9px 0 16px}}h1{{font-size:30px}}h2{{font-size:22px}}
a,b{{color:#00665e}}header strong{{color:#89e2cf}}nav{{margin-bottom:16px}}nav a{{margin-right:19px}}
div,pre{{overflow:auto}}pre{{padding:12px;background:#f3f7fa}}small{{color:#9ae5e2}}
table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{padding:7px 9px;text-align:right;border-bottom:1px solid #dae3ea}} th:first-child{{text-align:left}}
thead th{{background:#e7eff4;position:sticky;top:0}} tr:hover{{background:#eef7f6}}
svg{{font:13px system-ui}}rect:hover{{fill:#0aab85}}select{{padding:6px}}
</style>
<header><small>WSE-SIM　/　910B1　/　BF16　/　2026-12-17</small>
<h1>FlashAttention 核级周期校准</h1>
固定周期模型，按最终分块方案复测 <strong>48/48 项通过</strong>。执行窗口最大误差 {pct(mx('error_core'))}，含读写最大误差 {pct(mx('error_total'))}。此前 4×16 的一组多线程配置有数值错误或断言，改为 2×32 后单独复核。</header>
<nav><a href="#result">最终结果</a><a href="#timeline">对照泳道</a><a href="#fail">失败与重测</a><a href="#data">逐项周期</a><a href="#method">测试条件</a></nav>
<section id="result"><h2>哪些配置达到了 10% 目标</h2>
<p>以 SuperScalarModel（SSM）的原版 gfsim 为参照，逐个处理单元（PE）执行一条分块注意力流水。先算查询和键的点积 QKᵀ，再更新行最大值和归一化分母，将概率权重与值矩阵相乘（PV），最后合并并归一化输出。所有中间分数都留在寄存器里。</p>
<div><table><thead><tr><th>最终验收</th><th>项数</th><th>执行平均误差</th><th>执行最大误差</th><th>含读写平均误差</th><th>含读写最大误差</th></tr></thead>{''.join(groups)}</table></div>
<p>12 组形状各测 1 到 4 个活动 PE，输入种子 58109。头维度 512 的 20 项中，8 行输入补齐为 32 行。输出只测 32 或 64 列的一个分块。实际 DeepSeek 解码还包含稀疏选取、长序列、完整 512 列输出及跨核合并，沿用已有分阶段调度。</p></section>
<section id="timeline"><h2>四 PE 双块流水</h2>
<p>每个 PE 有 8 行有效查询，头维度 512，键和值共 64 个位置，分两块，每块 32 个。输出取 32 列。各泳道以同一线程的首条矩阵运算为零点，单位为核周期。蓝色是矩阵运算，橙色是向量运算。悬停查看起止周期。</p>
<select aria-label="逻辑线程" onchange="for(let i=0;i&lt;4;i++)document.getElementById('t'+i).hidden=i!=this.value">
<option value="0">线程 0</option><option value="1">线程 1</option><option value="2">线程 2</option><option value="3">线程 3</option></select>
{charts}
<p>线程 0 的第二块打分在第 1254 周期启动，第一块向量计算在第 1381 周期开始。直接累加矩阵缓冲区和向量指令的占用时长会得到 3888 周期，实际执行窗口为 3078 周期。模型将矩阵发射间隔和流水收尾分开计费，得到 {run['pred']:g} 周期。图中 WSE 显示主要执行资源，前端及寄存器开销已计入预测。</p>
<p>SSM 的矩阵缓冲区编号和向量槽编号可以不同，以上按 STID（软件线程编号）配对。含读写的 SSM 窗口为 {run['total']} 周期，同条件预测 {run['total_pred']:g} 周期。按 WSE 每卡 220 TB/s 由 136 核均分、首访固定开销为零计算，独立面板预测为 {run['wse']:.2f} 周期。后一个数字采用不同存储配置，单独列出。</p></section>
<section id="fail"><h2>原始失败和分块调整</h2>
<p>开发阶段 57/58 项通过。首次固定参数验证 53/56 项通过。失败集中在 8 行、头维度 128、输出 32 列、4 块各 16 个位置。双线程和三线程出现数值偏差，四线程复现 <a href="holdout/8,128,16,32,4_4/log">TEMP source was replaced before SRC_SEL</a> 断言，发生在 SSM 的 VecTop.cpp。该记录定位到临时寄存器读取阶段，根因仍待确认。</p>
<p>复用相同的查询、键和值及种子 13487、43241，改成 2 块各 32 个位置，8/8 项通过。分块改变了 BF16 舍入位置，所以重新比较数值。最终验收只覆盖列出的分块方案。早期探索的其他四块宽行和更多分块仍有失败，例如 <a href="preload/samples.json">预加载实验</a> 和 <a href="barrier/samples.json">块间同步实验</a>，不计入最终通过数。</p></section>
<section id="data"><h2>全部 48 项，按执行误差降序</h2>
<div style="max-height:500px"><table><thead><tr>{''.join('<th>'+h+'</th>' for h in ['有效行','头维度','块数 × 列','输出列','PE','SSM 各线程','预测','执行误差','含读写','预测','总误差','数值误差'])}</tr></thead>{''.join(items)}</table></div></section>
<section id="method"><h2>测试条件与复核</h2>
<p>核频率 1.65 GHz。原版 gfsim 的 fourpe 配置，关闭片上系统模拟和随机延时，默认延时 30 周期。每个 PE 的输入相互独立，地址相隔 1 MiB。单 PE 关闭集群，2 或 3 PE 使用条件分支。数据在计算前预加载，查询采用 M32、键和值采用 N8 布局。矩阵输入为 BF16，累加和在线归一化使用 FP32，指数权重转为 BF16 后计算 PV。无掩码。</p>
<p>每个 PE 从首条矩阵缓冲事件开始计到最后一条向量指令完成，以 SSM 周期为分母，取各线程的最大绝对相对误差。含读写从首个 TLOAD 到最后一个 TSTORE，用独立 SSM 访存拟合项。表中均值按用例等权计算。两个窗口均须 ≤ 10%。</p>
<p>输入在 [−1,1] 上按 1/16 间隔随机取值。数值列为有效行与双精度完整注意力的相对二范数误差，最大 {pct(mx('dense'))}，阈值 1%。相对逐块 BF16 参考的最大误差 {pct(mx('numeric'))}，阈值 0.5%。全矩阵最大绝对误差 {mx('absolute'):.7f}，阈值 0.003。</p>
<p>{'　'.join(links)}</p><p><a href="holdout.sha256">冻结代码摘要</a>　<a href="regression.log">33 项回归</a>　<a href="dev/8,128,16,32,4_4/log">开发阶段断言</a></p>
<details><summary>910B1 复核命令</summary><p>从 designs/wse_parallel 目录执行，使用已构建原生调度器的 Python 环境。SSM 指向模拟器目录，D 为新输出目录。开发和首次验证含失败，检查程序会返回非零状态。</p>
<pre>export PYTHONPATH="$PWD:$PYTHONPATH" WSE_NATIVE_SCHEDULER=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{escape(chr(10).join(commands))}
python3 tools/check_ssm_fa.py "$D" dev probe holdout
python3 tools/check_ssm_fa.py "$D" retry repair final</pre>
gfsim SHA-256<pre>{load('final/samples.json')['binary']}</pre></details></section></html>"""


if __name__=='__main__':
    folder=Path(sys.argv[1])
    (folder/'index.html').write_text(render(folder),encoding='utf-8')
