"""Render a standalone Chinese calibration report using recorded traces only."""
from pathlib import Path
import json
import sys

root=Path(sys.argv[1])
data=json.loads((root/'summary.json').read_text())
rows=data['rows']
labels={'fit':'拟合','tail':'尾块复测','shape':'新形状','retry':'修正复测','seed':'换输入','panel':'首组','repeat':'同形换权重'}
traces={}
table=[]
for r in rows:
    path=r['path']
    k=r['k']
    label={'fa':f"FA · {k} / {r['block']}",'moe':f"专家短链 · K{k}",
           'gate':'Gate + Up · '+path[-2:],'down':'Down · '+path[-2:]}[r['stage']]
    assert r['ok']
    traces[path]=[label+' · '+str(r['seed']),json.loads((root/path/'result.json').read_text())['events']]
    items=[label,labels[r['group']],r['seed'],f"{r['actual']:,}",f"{r['predicted']:,}",
           *[f'{x:.3%}' for x in r['error']],f"{r['relative']:.7%}",r['peak'],r['both'],r['same']]
    table.append('<tr>'+''.join(f'<td>{x}</td>' for x in items)+'</tr>')
print(len(table),'rows')
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepSeek 单核校准 | 长序列注意力与完整专家</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f9;color:#132d45;margin:0;font:16px/1.7 system-ui,sans-serif}
main{max-width:1270px;margin:auto;padding:24px}header{background:#112c43;color:white;padding:28px 6%}
h1{font-size:clamp(24px,3vw,37px);line-height:1.3}h2{font-size:23px;margin-top:0}
nav a{color:#86e4db;margin-right:22px}section{background:white;border-radius:10px;padding:22px;margin:16px 0}
b{color:#007066}p{max-width:1050px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:7px;border-bottom:1px solid #dce4ea}th{background:#e7eef3;position:sticky;top:0}td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#f5f8fa}canvas{width:100%;height:416px}select,button{font:inherit;border:1px solid #aaa;border-radius:6px;background:white;padding:4px;color:inherit}
#hint{font:14px/1.6 monospace;background:#edf4f7;min-height:36px;padding:6px}code{word-break:break-all}input{vertical-align:middle}summary{cursor:pointer}small{color:#4c6274}
</style><header>WSE · 无 HBM 版本　/　910B1　/　2026-12-17
<h1>长序列注意力与完整专家的四处理单元校准</h1>
<nav><a href="#fa">注意力</a><a href="#expert">专家</a><a href="#timeline">硬件泳道</a><a href="#samples">逐项误差</a><a href="#boundary">条件与复现</a></nav></header>
<main><section><h2>校准范围</h2>
<p>使用 SuperScalarModel（SSM）逐指令仿真作为参照。快速核模型按分块预测周期。整段时间的最大相对误差为 <b>@TOTAL@</b>，单线程执行窗口为 <b>@SPAN@</b>。这两个数都包括拟合样本。只统计首次通过的新形状（FA 的 195、387 和短链 K=1536），整段最大误差为 <b>@HOLD@</b>。</p>
<p>实测记录来自 SSM 的独立存储配置。每个程序用四个线程发射指令，处理单元（PE）集群配置了四个 Cube 矩阵单元和四个 Vector 向量单元。真实执行单元编号取自泳道。测试使用合成输入和权重，验证数值和时序。完整专家的跨组衔接在主机完成。</p></section>
<section id="fa"><h2>FlashAttention（FA）覆盖全部 512 列</h2>
<p>每次取 8 个查询头，头维 512。矩阵按 32 行执行，后 24 行查询补零，只校验前 8 行。四线程共用相同的查询和键，各算 128 列值。每块执行 QKᵀ、带缩放的在线 softmax 和概率乘 V。中间最大值、分母和输出写回后再读，尾块无效分数加 −10000。概率转 BF16（16 位脑浮点）后再乘 V。</p>
<div class="scroll"><table><tr><th>有效键值位置</th><th>块宽</th><th>块数</th><th>SSM 周期</th><th>预测周期</th><th>最多并发 Cube</th><th>矩阵与向量重叠周期</th></tr>
@FA@</table></div>
<p>在 644 个位置时，块宽由 32 改为 64，检查点从 20 次降到 10 次，整段缩短 25.82%。虽然四线程都执行了矩阵乘法，64 宽的矩阵事件都落在 CUBE_0 轨道上。仅凭线程数推断并行度会高估这个用例。</p>
<p>131 和 643 用于估计首块与增量周期。132 和 644 只改变尾块有效长度和随机输入。另取 195 和 387 验证不同块数。12 次计算相对独立分块参考的最大 L₂ 误差为 0.2061%，相对双精度稠密注意力为 0.1649%。</p></section>
<section id="expert"><h2>混合专家（MoE）中的一个完整路由专家</h2>
<p>输入 32×5120。Gate 和 Up 各有 2304 列。权重从 4 位浮点 FP4 转到 8 位浮点 FP8，按 32 个元素一组配独立的指数缩放值。矩阵指令 TMATMULMX 在 E4M3 格式下执行，部分和按块累加。SwiGLU 激活计算 Gate × sigmoid(Gate) × Up，舍入到 BF16，每行每 32 列根据绝对值最大值选择二次幂缩放，再量化为 FP8。Down 消费所有 2304 个通道并产生 5120 列。</p>
<div class="scroll"><table><tr><th>执行边界</th><th>组数</th><th>每组 SSM 周期</th><th>每组预测</th><th>每组矩阵与向量重叠</th><th>其中同线程重叠</th></tr>
<tr><td>Gate、Up、激活和再量化</td><td>18</td><td>231,373</td><td>231,612</td><td>1,807</td><td>164</td></tr>
<tr><td>Down（每组 128 列）</td><td>40</td><td>52,327</td><td>52,327</td><td>115</td><td>0</td></tr>
<tr><td>连续短链 K=5120</td><td>独立对照</td><td>232,183</td><td>232,152</td><td>1,886</td><td>166</td></tr></table></div>
<p><b>完整专家逐组串行合计 6,257,794 周期，预测 6,262,096 周期，误差 0.069%。</b>按 1.65 GHz 折算约 3.793 ms。18 组各输出 128 列，主机拼接 SSM 导出的 FP8 编码和缩放值，再按 Down 的读取布局重排。后 40 组使用同一份激活和各自的权重。统计不含主机重排、跨组搬运和调度，也没有假定跨组重叠。Down 单组使用首组标定值，其余组只验证不同权重下的稳定性。</p>
<p>完整激活与量化参考逐元素相同，最终输出的相对 L₂ 误差为 0.00000573%。保持权重、输入和 BF16 舍入不变，省去激活再量化，最终输出差异为 2.614%。这是合成输入上的数值差异。</p>
<p>连续短链用一个可执行程序串起全部算子，四个线程各自处理 32 列中间值和 32 列输出。K 表示输入维度。该对照检查相邻阶段重叠，周期另列，不加入完整专家。完整形状与短链都先转换权重再做矩阵乘法，因而两类单元同时占用的时间很短。</p></section>
<section id="timeline"><h2>按实际资源查看泳道</h2>
<p>蓝色为张量访存单元（TLSU）的加载，紫色为写回，橙色为 Cube，绿色为 Vector。上下四条访存行按线程分组。计算行按 SSM 资源编号分组。横向放大后拖动位置条，指向色块查看线程和起止周期。</p>
<select id="case"></select>　放大 <input id="zoom" type="range" min="0" max="10" value="0">　位置 <input id="pos" type="range" max="10000" value="0"> <button id="reset">全程</button>
<canvas id="chart"></canvas><div id="hint">指向一条指令查看详情</div>
<small>同一行的多个队列槽允许重叠。短事件最小画宽为 1 像素。显示的是指令占用区间，加载区间包含排队等待。</small></section>
<section id="samples"><h2>逐项验收 · @COUNT@ 份记录</h2>
<p>周期误差 = |预测 / SSM − 1|。整段从第一条张量加载起算，截止最后一条张量写回完成，排除标量导出。执行窗口从各线程首个计算事件到末个计算事件，含中间的等待。Cube、Vector 两列分别比较各线程 BUF、SLOT 占用时长之和，允许不同槽同时计时。三项线程指标都取四线程中的最大误差。四项周期误差分别要求低于 10%，每个线程相对量化或分块参考的 L₂ 误差须小于 0.5%。</p>
<p>数值列展示拼接输出的相对 L₂ 误差。并发列按同一时刻有活动的不同 Cube 编号计数。重叠列取全部 Cube 区间并集与全部 Vector 区间并集的交集。同线程列进一步要求两种事件的 STID（线程编号）相同。两列都是从记录算出的周期，未用于拟合并发预测。</p>
<div class="scroll" style="max-height:490px"><table><thead><tr><th>形状或组号</th><th>用途</th><th>种子</th><th>SSM</th><th>预测</th><th>整段</th><th>执行窗口</th><th>Cube</th><th>Vector</th><th>数值</th><th>并发</th><th>重叠</th><th>同线程</th></tr></thead><tbody>@TABLE@</tbody></table></div></section>
<section id="boundary"><h2>测试条件与已知限制</h2>
<p>910B1 只运行仿真程序。SSM 使用 fourpe.conf，threadCount=4、stdPeCount=1、pe_cluster_count=4、cube_core_num=4、vec_core_num=4。关闭 SoC 和随机延时，独立访存默认延迟为 30 周期，线程间地址步长为 1 MiB。WSE 的 22 GB 片上静态存储和 220 TB/s 带宽由系统调度器单独计时。这里的时间包含 SSM 的访存排队，未写入 64 卡解码主路径。</p>
<details open><summary>失败记录与有条件的修正</summary>
<p>初版专家在 K=1024 一次性输入时出现数值错误，改为每 512 个元素累加一次。K=2048 增加投影同步后通过。K=3072 原始相对误差 63.93%，增加投影同步后仍为 96.43%，改在权重转换每 512 行后同步，两组输入均通过。@RETRY@</p>
<p>完整 Gate 和 Up 首版的 18 组在线程 1 上都出现错误。投影前重新转换最后一个 32×32 的 Up 权重块，保持其余输入不变，结果通过。额外转换和同步已计时。这是对特定指令顺序的规避措施，触发机制仍待定位。失败运行单独保存，未混入通过率。</p></details>
<details><summary>公式与复现</summary>
<p>FA 令 B 为键值位置数除以块宽后向上取整，32 宽预测 28815 + 31090 × (B − 1)，64 宽预测 47550 + 43510 × (B − 1)。仅覆盖尾块有掩码的测试布局。连续短链在 K ≤ 512 时取 max(1900, 53K − 290)，其余取 round(44.6K + 3800)。Gate 组在短链基础上扣减 540 周期，Down 按同形状复用 52327 周期。模型的执行窗口和资源公式见 wse_sim/model/stream_cost.py。</p>
<p>在远端仓库根目录设置 PYTHONPATH 为仓库根目录，并准备 SuperScalarModel 和 NumPy。calibration/ssm_stream.py 接受模拟器、输出目录、fa 或 moe、长度、分块宽、每线程输出宽、种子、偏移量 0。calibration/ssm_expert_full.py 接受模拟器、空输出目录、并发进程数 18。使用 calibration/check_stream_cost.py 对结果目录验收，calibration/replay_stream_images.py 重建每个可执行映像并核对散列。每份 result.json 保留命令、随机种子、映像摘要及事件，values.npz 保留输出和参考。</p>
<p>gfsim.original SHA-256 <code>@SHA@</code></p></details></section></main>
<script>
const data=@DATA@;
const el=id=>document.getElementById(id), sel=el('case'), cv=el('chart'), zoom=el('zoom'), pos=el('pos');
for(const [k,[label]] of Object.entries(data))sel.add(new Option(label,k));
sel.value='f_fa_644_64_128_2917_0';
let boxes=[];
function draw(){
 const events=data[sel.value][1], w=cv.clientWidth,h=416, ratio=window.devicePixelRatio||1;
 cv.width=w*ratio;cv.height=h*ratio;
 const g=cv.getContext('2d');g.scale(ratio,ratio);
 const start=Math.min(...events.map(e=>e[2])), end=Math.max(...events.map(e=>e[2]+e[3]));
 const len=(end-start)/2**zoom.value,left=start+(end-start-len)*pos.value/10000;
 const x=t=>92+(w-112)*(t-left)/len;boxes=[];
 g.font='12px monospace';
 for(let i=0;i<16;i++){
   let y=28+i*24;
   g.fillStyle=i%2?'#f1f4f7':'#f8fafb';g.fillRect(90,y,w-105,21);
   g.fillStyle='#173855';g.fillText(['Load T','Store T','Cube ','Vector '][i>>2]+(i%4),6,y+15);
 }
 const ticks=Math.max(2,Math.floor((w-112)/115));
 for(let j=0;j<=ticks;j++){
  const t=left+len*j/ticks;
  g.fillStyle='#536879';g.fillText(Math.round(t).toLocaleString(),x(t)-(j===ticks?47:10),18);
  g.fillStyle='#d4dde4';g.fillRect(x(t),25,1,388);
 }
 for(const [track,op,t,d,tid] of events){
  if(t+d<left||t>left+len)continue;
  let type=track.startsWith('CUBE')?2:track.startsWith('VECTOR')?3:track.includes('STORE')?1:0;
  let id=type<2?tid:Number(track.split('_')[1]),y=30+24*(type*4+id);
  let a=Math.max(92,x(t)),b=Math.min(w-20,Math.max(x(t+d),a+1));
  g.fillStyle=['#3e80c1','#8454ac','#dc7324','#008777'][type];g.fillRect(a,y,b-a,17);
  boxes.push([a,b,y,track+'  /  '+op+'  /  STID '+tid+'  /  '+t+' – '+(t+d)+'  /  '+d+' cycles']);
 }
 el('hint').textContent='显示 '+Math.round(left)+' – '+Math.round(left+len)+' 周期，放大 '+2**zoom.value+' 倍';
}
cv.onmousemove=e=>{
 let found=boxes.filter(([a,b,y])=>e.offsetX>=a&&e.offsetX<=b&&e.offsetY>=y&&e.offsetY<y+17);
 if(found.length)el('hint').textContent=found.slice(-3).map(b=>b[3]).join(' | ');
};
sel.onchange=el('reset').onclick=()=>{zoom.value=pos.value=0;draw()};
zoom.oninput=pos.oninput=window.onresize=draw;draw();
</script></html>"""
fa=[]
for r in rows[:8]:
    items=(r['k'],r['block'],-(-r['k']//r['block']),f"{r['actual']:,}",f"{r['predicted']:,}",r['peak'],r['both'])
    fa.append('<tr>'+''.join(f'<td>{x}</td>' for x in items)+'</tr>')
subs=dict(FA=''.join(fa),TABLE=''.join(table),DATA=json.dumps(traces,ensure_ascii=False,separators=(',',':')),
          COUNT=str(len(rows)),SHA=data['binary'],TOTAL=f"{max(r['error'][0] for r in rows):.2%}",
          SPAN=f"{max(r['error'][1] for r in rows):.2%}",
          HOLD=f"{max(r['error'][0] for r in rows if r['group']=='shape'):.3%}",
          RETRY="K=4096 首次运行线程 0 输出全零，整段周期误差仅 0.52%，按数值标准判失败。改为每转换 512 行同步一次，原输入和另一组输入都通过。只改投影同步的对照仍有 74.92% 的数值误差。")
for key,value in subs.items():
    page=page.replace('@'+key+'@',value)
(root/'index.html').write_text(page,encoding='utf-8')
