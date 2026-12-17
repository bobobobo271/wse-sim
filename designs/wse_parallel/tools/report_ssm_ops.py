"""Render an offline report from completed 910B1 samples. No model execution."""
import argparse
import json
from pathlib import Path
from statistics import mean
from html import escape

NAMES = dict(add='逐元素加法', mul='逐元素乘法', sum='行求和', cast='FP32 → BF16',
             fp4_fp8='FP4 → FP8', swiglu='SwiGLU', softmax='Softmax', rmsnorm='RMSNorm')
SPLITS = ('fit', 'blind', 'final', 'accept', 'holdout', 'grid', 'extra')


def pct(x):
    return f'{100*x:.3f}%'


def shape(r):
    return r['op'], r['physical'], r['pes']


def render(root):
    def load(file):
        return json.loads((root/file).read_bytes())
    rows, links, commands = [], [], []
    hashes = set()
    for k in SPLITS:
        result, raw = load(k+'.json'), load(k+'/samples.json')
        hashes.add(result['binary'])
        assert raw['binary'] == result['binary'] and raw['generator'] == result['generator']
        samples = {r['case']: r for r in raw['samples']}
        assert len(samples) == len(result['rows']) == result['count']
        for r in result['rows']:
            x = samples[r['case']]
            assert x['numeric'] and x['execution'] == r['actual_vec'] and x['cycles'] == r['actual']
            assert r['passed'] == (max(r['err'], r['err_vec']) <= .10)
            rows.append(dict(r, split=k, numeric=max(x['errors'])))
        cols = sorted({x['n'] for x in samples.values()})
        pes = sorted({x['pes'] for x in samples.values()})
        seed, = {x['seed'] for x in samples.values()}
        links.append(f'<a href="{k}.json">{k} · {len(samples)} 项</a> / <a href="{k}/samples.json">原始事件</a>')
        commands.append(f'python3 tests/ssm_vector_ops.py "$SSM/bin/gfsim.original" "$D/{k}" '
                        f'--cols {" ".join(map(str, cols))} --pes {" ".join(map(str, pes))} --seed {seed} --jobs 12')
    binary, = hashes
    assert len(rows) == len({(x['op'], x['n'], x['pes']) for x in rows}) == 2016
    dev = [r for r in rows if r['split'] in SPLITS[:4]]
    test = [r for r in rows if r['split'] not in SPLITS[:4]]
    trained = set(map(shape, dev))
    novel = [r for r in test if shape(r) not in trained]
    initial = [r for r in test if r['split'] == 'holdout']
    ok = sum(r['passed'] for r in rows)
    for r in rows:
        r['novel'] = shape(r) not in trained
    def cells(group):
        return (f"<td>{sum(x['passed'] for x in group)} / {len(group)}</td>"
                f"<td>{len(set(map(shape, group)))}</td>" +
                ''.join(f'<td>{pct(fn(r[key] for r in group))}</td>'
                        for key in ('err_vec','err') for fn in (mean,max)))
    def row(name, group):
        return f'<tr><th>{name}</th>{cells(group)}</tr>'
    header = '<tr><th>样本</th><th>通过 / 总数</th><th>物理组合</th><th>执行均值</th><th>执行最大</th><th>含读写均值</th><th>含读写最大</th></tr>'
    groups = ''.join(row(label, rs) for label,rs in [
        ('开发与修正',dev),('首轮留出',initial),('冻结后全部',test),
        ('其中新物理组合',novel),('全部',rows)])
    ops = ''.join(row(label,[x for x in test if x['op']==op]) for op,label in NAMES.items())
    worst = ''
    for label,key in [('向量执行','err_vec'),('含读写','err')]:
        r = max(test,key=lambda x:x[key])
        a,b = (r['actual_vec'],r['predicted_vec']) if key=='err_vec' else (r['actual'],r['predicted'])
        worst += f"<p>{label}最大误差 <b>{pct(r[key])}</b>，{NAMES[r['op']]}，逻辑列宽 {r['n']}，物理列宽 {r['physical']}，{r['pes']} PE。SSM 为 {a} 周期，预测 {b:g} 周期。</p>"
    summary = '全部通过' if ok==len(rows) else f'{len(rows)-ok} 项超出阈值'
    examples = [r for r in dev if r['op']=='swiglu' and r['n']==32 and r['pes']==4]
    sample, = examples
    src = json.dumps([[r['split'],r['op'],r['n'],r['physical'],r['pes'],r['actual_vec'],
                       r['predicted_vec'],r['err_vec'],r['actual'],r['predicted'],r['err'],
                       r['numeric'],r['novel']] for r in sorted(rows,key=lambda r:-max(r['err'],r['err_vec']))],
                     separators=(',',':'))
    options = ''.join(f'<option value="{k}">{v}</option>' for k,v in NAMES.items())
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>四 PE 核 · 8 项向量算子校准</title>
<style>
body{{background:#f5f7fa;color:#142c45;margin:0 auto;max-width:1140px;padding:25px;font:16px/1.7 system-ui}}
header{{padding:26px 32px;background:#11334b;color:white;border-radius:15px}}
h1,h2{{line-height:1.35}} h1{{font-size:30px}} small{{color:#82e2d4}} a,b{{color:#006959}}
section{{background:white;padding:10px 24px;margin:18px 0;border-radius:12px}}
div,pre{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #dae4eb;text-align:right;padding:7px}}th:first-child{{text-align:left}}
tr:first-child,thead th{{background:#e5eff2}}tr:hover{{background:#f0f6fc}}
thead th{{position:sticky;top:0}}select,button{{padding:7px;margin:0 8px 10px 0}} pre{{background:#ecf3f7;padding:12px}}
.bad{{color:#a52c23;font-weight:bold}}nav a{{margin-right:20px}}nav{{padding-top:12px}}
</style>
<header><small>WSE-SIM　/　910B1　/　2026-12-17</small>
<h1>四 PE 核的向量算子校准</h1>
{len(rows)} 个用例，{summary}。固定参数后，{len(test)} 个用例的向量执行最大误差为 {pct(max(x['err_vec'] for x in test))}，计入读写为 {pct(max(x['err'] for x in test))}。
</header><nav><a href="#scope">验收范围</a><a href="#result">分算子结果</a><a href="#apply">模型修改</a><a href="#samples">逐项记录</a><a href="#source">复核</a></nav>
<section id="scope"><h2>验收范围</h2>
<p>以 SuperScalarModel（SSM）原版 gfsim 的事件为参照。每个活动处理单元（PE）独立处理 32 行，逻辑列宽从 4 到 128，步长 2。每个算子覆盖 63 种列宽和 1 至 4 个活动 PE。每项先核对数值，再检查两个周期误差是否都 ≤ 10%。</p>
<div><table>{header}{groups}</table></div>
<p>开发阶段用前四批修正模型。首轮留出和后两批补测共用同一份冻结参数。按算子、补齐后的物理列宽、活动 PE 数去重后，冻结组有 {len(set(map(shape,novel)))} 个开发阶段未见过的组合。各行有包含关系。均值按用例等权计算。</p>
<p>向量执行从每个 PE 第一条向量指令开始，到该 PE 最后一条完成，取各 PE 中最大的绝对相对误差。含读写从首次 TLOAD 开始到最后一次 TSTORE 完成。计时不含结果验证。相对误差的分母均为 SSM 周期。</p>
<p><b>两种存储条件要分开看。</b>含读写误差使用针对 SSM 独立核配置拟合的读写模型，包括行对齐、并发排队和写回尾段。WSE 运行时仍使用每卡 220 TB/s 的片上静态存储器（SRAM）与自身调度。10% 结论限于这里的算子和测试条件，未覆盖整核混合争用、整层或完整解码。</p></section>
<section id="result"><h2>冻结参数后的分算子结果</h2><div><table>{header}{ops}</table></div>{worst}
<p>以开发组的 4 PE、每 PE 32×32 为例，SwiGLU 门控激活的 SSM 执行时间为 {'、'.join(map(str, sample['actual_vec']))} 周期，模型每个 PE 估计 {sample['predicted_vec']:g} 周期。SSM 含读写为 {sample['actual']} 周期，对应预测 {sample['predicted']:g} 周期。按每卡 136 核均分 SRAM 带宽、首访开销设为零，独立 WSE 算子预测是 {sample['wse_cycles']:g} 周期。最后一个数只用于说明存储配置差异。</p></section>
<section id="apply"><h2>哪些成本进入了实际仿真</h2>
<p>四 PE 的 SSM 配置按启动成本和补齐后的物理列数计算执行时间，已包含块内依赖。校准过的块不再乘通用向量效率折扣。专家和共享专家的 SwiGLU 按每核元素数拆给四个 PE，按 BF16 格式每个输出写 2 字节。专家输出转换按尾块大小计费，256 个元素从 45 改为 21 周期。16 行部分和加法按相同元素数折算，1024 个元素的 FP4 转 FP8 保持 19 周期。</p>
<p>乘法、行求和、Softmax 概率归一化和 RMSNorm 均方根归一化提供独立模板。长行归约还要处理跨块合并、同步和中间结果，真实注意力和 5120 维归一化保留原路径。这里也未单独验证 TopK 排序或矩阵与向量混跑。</p>
<p>保留修正前的结果。<a href="round1.json">窄块 302/320</a> 促使修正短归约、转换启动和读写成本。<a href="wide1.json">宽块 149/160</a> 有 11 项 FP4 转换的含读写周期被低估。<a href="accept1.json">宽行 337/352</a> 有 15 项乘法和转换受对齐影响。后者对超过 64 列且行宽不是 32 字节整数倍的 FP32 输入采用 1.075 倍经验修正，只用于 SSM 独立读写。</p></section>
<section id="samples"><h2>逐项记录</h2>
<select id="batch"><option value="new">冻结后</option><option value="novel">新物理组合</option><option value="all">全部</option><option value="dev">开发</option></select>
<select id="op"><option value="">全部算子</option>{options}</select>
<select id="pe"><option value="">全部 PE 数</option><option>1</option><option>2</option><option>3</option><option>4</option></select>
<span id="num"></span><div style="max-height:490px"><table><thead><tr><th>批次</th><th>算子</th><th>列宽</th><th>物理列</th><th>PE</th><th>SSM 执行</th><th>预测</th><th>执行误差</th><th>SSM 总计</th><th>预测</th><th>总误差</th><th>数值误差</th></tr></thead><tbody id="body"></tbody></table></div>
<p>按两个窗口中的较大误差降序排列。周期预测列对应 SSM 的独立核配置。数值误差取所有输出中的最大值。</p></section>
<section id="source"><h2>条件与复核</h2>
<p>1.65 GHz，每周期 40 个调度刻度。SSM 采用 fourpe 配置，关闭片上系统模拟和随机延时，默认延时 30 周期。单 PE 关闭集群并配置单线程，2 或 3 PE 通过条件分支停用其余线程。各 PE 使用独立地址，前两批间隔 16 KiB，其余 32 KiB。冻结前后的运行命令、事件、输入种子与文件摘要见对应记录。</p>
<p>输入为 −2 至 2 之间间隔 1/8 的单精度浮点数（FP32）。加法、乘法、行求和、FP32 转 16 位浮点数（BF16）及独立的 4 位转 8 位浮点转换要求逐元素相符。FP4 采用 E2M1 编码、单位缩放，排除负零。SwiGLU 和先减最大值的 Softmax 输出 BF16，容差 0.8%。RMSNorm 使用单位增益和 ε=10⁻⁶，输出 FP32，容差 0.01%。数值相对误差分母下限 10⁻⁷。</p>
<p>加法、求和、SwiGLU、Softmax、RMSNorm 补到 2 的幂次列。Softmax 填 −100，其他填零，RMSNorm 使用原始列数。乘法和 BF16 转换在 64 列内补到 4 的倍数，宽行使用实际偶数列。FP4 按 4 列补齐并逐项验证编码。</p>
<p>{'　'.join(links)}</p><p><a href="holdout.sha256">冻结代码摘要</a>　<a href="regression.log">回归日志</a>　gfsim SHA-256</p><pre>{binary}</pre>
<details><summary>910B1 复核命令与版本差异</summary><p>从 designs/wse_parallel 目录执行，SSM 指向配好原版二进制的目录，D 指向新的输出目录。预先构建原生调度器。当前生成器统一使用 32 KiB 间隔，复跑前两批时地址与历史版本有差异。只复核保存的结果时，D 指向本目录，运行最后两条命令。</p>
<pre>export PYTHONPATH="$PWD:$PYTHONPATH" WSE_NATIVE_SCHEDULER=1 OMP_NUM_THREADS=1
{escape(chr(10).join(commands))}
python3 tools/check_ssm_ops.py "$D" --final
python3 tools/check_ssm_grid.py "$D"</pre></details></section>
<script>
const data={src}, get=id=>document.getElementById(id), pct=x=>(x*100).toFixed(3)+'%';
function draw(){{
 const mode=get('batch').value,op=get('op').value,pe=get('pe').value;
 const rows=data.filter(r=>{{
 const fresh=['holdout','grid','extra'].includes(r[0]);
 return (!op||op===r[1])&&(!pe||Number(pe)===r[4])&&
 (mode==='all'||(mode==='novel'?r[12]:mode==='new'?fresh:!fresh));
 }});
 get('num').textContent=rows.length+' 项';
 get('body').innerHTML=rows.map(r=>'<tr>'+r.slice(0,12).map((v,i)=>'<td class="'+([7,10].includes(i)&&v>.1?'bad':'')+'">'+([7,10].includes(i)?pct(v):i===11?(100*v).toPrecision(3)+'%':v)+'</td>').join('')+'</tr>').join('');
}}
document.querySelectorAll('select').forEach(el=>el.onchange=draw);draw();
</script></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    folder = parser.parse_args().root
    (folder/'index.html').write_text(render(folder), encoding='utf-8')
