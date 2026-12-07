#!/usr/bin/env python3
"""Offline bounded trace viewer and static preview from actual scheduler events."""
import argparse,json,gzip,sys
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
FONT=FontProperties(fname='/System/Library/Fonts/Supplemental/Arial Unicode.ttf')

def render(trace,out):
    trace=Path(trace);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((trace/'manifest.json').read_text());events=json.loads((trace/'preview_events.json').read_text())
    group=[e for e in events if e.get('expert_group')==0 and e.get('expert_tile',99)<3]
    leases=defaultdict(lambda:[10**30,0])
    for e in group:
        k=e['expert_buffer_bank'],e['expert_tile'];v=leases[k];v[0]=min(v[0],e['start_tick']);v[1]=max(v[1],e['end_tick'])
    left=min(v[0] for v in leases.values());right=max(v[1] for v in leases.values())
    selected=[e for e in group if '/Core 0/' in e['resource'] or '/HBM/' in e['resource']]
    names=['HBM','SRAM','Vec','Cube','MEM','bank 0','bank 1'];fig,ax=plt.subplots(figsize=(14,5))
    colors=['#c77939','#348778']
    for e in selected:
        key=e['resource'];lane='HBM' if '/HBM/' in key else key.rsplit('/',1)[-1]
        if lane not in names:continue
        a,b=e['start_tick']/66e3,e['end_tick']/66e3
        ax.broken_barh([(a,b-a)],(names.index(lane)-.32,.64),facecolors=colors[e['expert_buffer_bank']])
    for (bank,tile),(a,b) in leases.items():
        ax.broken_barh([(a/66e3,(b-a)/66e3)],(names.index(f'bank {bank}')-.32,.64),facecolors=colors[bank],alpha=.35,edgecolors='#444',linewidth=.6)
        ax.text((a+b)/2/66e3,names.index(f'bank {bank}'),f'M32 tile {tile}',ha='center',va='center',fontsize=10)
    ax.set(xlim=(left/66e3,right/66e3),yticks=range(len(names)),yticklabels=names,xlabel='Model time (us, isolated layer starts at 0)')
    slot_count=manifest['hardware'].get('comm_slots',1)
    ax.set_title(f'{slot_count}个通信槽 · Card0 / G0 / Core0 · 前三个M32块\n计算和搬运条来自资源服务事件，bank条覆盖从首次服务到输出完成的区间',fontproperties=FONT,fontsize=13)
    ax.grid(axis='x',alpha=.25);fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'pipeline_preview.{ext}',dpi=150)
    plt.close(fig)
    data=[{'id':e['event_id'],'r':e['resource'],'op':e['op_name'],'a':e['start_tick']/66e3,'b':e['end_tick']/66e3,'ready':e['ready_tick']/66e3,'bank':e.get('expert_buffer_bank',-1),'tile':e.get('expert_tile',-1),'group':e.get('expert_group',-1),'bytes':e['bytes'],'deps':e['dependency_ids']} for e in events]
    html='''<!doctype html><meta charset="utf-8"><title>WSE 当前流水与配置</title>
<style>body{font:15px system-ui;background:#f3f6fa;color:#193047;margin:24px}h1{font-size:25px}section{background:white;padding:18px;border-radius:12px;margin:18px 0}img{width:100%;height:auto}button,input,select{padding:6px;margin:4px}canvas{background:#fff;border:1px solid #cbd5df;cursor:grab}pre{white-space:pre-wrap;max-height:240px;overflow:auto}a{color:#176395}.note{color:#a65b20}#wrap{overflow:auto}</style>
<h1>64卡 WSE：当前mesh拓扑、参数与流水</h1>
<p>EP64 · 每卡batch64 · 全局4096 · context131072 · nextn3 / tau3.25 · expert_streaming。</p>
<section><h2>硬件拓扑与容量</h2><p>每个SRAM独立收发，经mesh和共享I/O路由。四个Die共享卡级HBM、NIC和mesh预算；路由器中转不占用其他核的SRAM。</p><img src="hardware_topology.png"><img src="server_port_budget.png"><img src="hardware_die_core.png"><p><a href="case_parameters.json">完整参数JSON</a></p></section>
<section><h2>当前实现的独立第0层窗口</h2>
<p class="note">全部64卡参与仿真，原生trace保留Card0及关联外部链路。此处网页进一步筛选Core0、Core16、Core118和HBM。起点为独立层的0，无前层排队；不是完整40层运行的截取。未采集资源不显示为空闲。</p>
<p><a href="../layer0_trace/layer0_card0.pftrace">下载原生Perfetto trace</a> · <a href="../layer0_trace/events.jsonl.gz">原始事件</a> · <a href="../layer0_trace/manifest.json">范围及哈希</a>。可在Perfetto UI打开.pftrace，沿System / Cards / Card0 / Die / Core展开。</p>
<img src="pipeline_preview.png">
<label>范围<select id="scope"><option value="all">已采集的全部预览轨道</option><option value="/Core 0/" selected>Core0</option><option value="/Core 16/">Core16</option><option value="/Core 118/">Core118 / shared expert</option><option value="/HBM/">HBM</option></select></label>
<label>算子过滤<input id="filter" placeholder="如 expert 或 attention"></label><label><input type="checkbox" id="waits">显示排队</label><label><input type="checkbox" id="flows" checked>选中事件依赖</label>
<button id="fit">适配所选事件</button><button id="expert">Core0专家窗口</button><br>
<label>开始/us<input id="start" type="number" step="1"></label><label>结束/us<input id="end" type="number" step="1"></label><button id="apply">应用</button>
<p>滚轮缩放；拖动平移；点击事件查看ID、字节和依赖。橙/绿分别表示缓冲槽0/1，蓝色为其他阶段。依赖生产者不在预览中时，请查原始trace。</p>
<div id="wrap"><canvas id="cv" width="1500" height="300"></canvas></div><pre id="detail">点击事件查看详情。</pre></section>
<script>const data=__DATA__;const maxT=__MAX__;let lo=0,hi=maxT,chosen=null,hit=[],drag=null;const cv=document.querySelector('#cv'),ctx=cv.getContext('2d'),lookup=new Map(data.map(e=>[e.id,e]));const $=x=>document.querySelector('#'+x);let shown=[];
function rows(){let s=$('scope').value,f=$('filter').value.toLowerCase();return data.filter(e=>(s==='all'||e.r.includes(s))&&e.op.toLowerCase().includes(f))}
function draw(){shown=rows();let lanes=[...new Set(shown.map(e=>e.r))].sort();cv.height=Math.max(160,60+lanes.length*32);ctx.clearRect(0,0,cv.width,cv.height);hit=[];const left=290,w=cv.width-left-15,x=t=>left+(t-lo)/(hi-lo)*w;ctx.font='12px system-ui';
for(let j=0;j<lanes.length;j++){ctx.fillStyle=j%2?'#f4f7fa':'#fff';ctx.fillRect(0,35+j*32,cv.width,32);ctx.fillStyle='#234';ctx.fillText(lanes[j].replace('System/Cards/Card 0/',''),8,56+j*32)}
for(let i=0;i<=8;i++){let xx=left+i*w/8;ctx.strokeStyle='#dce3ea';ctx.beginPath();ctx.moveTo(xx,30);ctx.lineTo(xx,cv.height);ctx.stroke();ctx.fillStyle='#234';ctx.fillText((lo+(hi-lo)*i/8).toFixed(2),xx-18,20)}
for(const e of shown){if(e.b<lo||e.a>hi)continue;let y=40+lanes.indexOf(e.r)*32,a=Math.max(left,x(e.a)),b=Math.min(cv.width-15,x(e.b));if($('waits').checked&&e.a>e.ready){ctx.fillStyle='#f4dddd';ctx.fillRect(Math.max(left,x(e.ready)),y+7,Math.max(0,a-Math.max(left,x(e.ready))),9)}ctx.fillStyle=e.bank===0?'#c77939':e.bank===1?'#348778':'#3e80b4';ctx.fillRect(a,y,Math.max(1,b-a),22);if(chosen===e.id){ctx.strokeStyle='#111';ctx.lineWidth=2;ctx.strokeRect(a,y,Math.max(1,b-a),22)}hit.push({a,b:Math.max(a+2,b),y,e})}
if(chosen!==null&&$('flows').checked){let e=lookup.get(chosen),dest=hit.find(h=>h.e.id===chosen);if(dest){ctx.strokeStyle='#8336aa';ctx.lineWidth=1;for(const dep of e.deps){let src=hit.find(h=>h.e.id===dep);if(!src)continue;ctx.beginPath();ctx.moveTo(src.b,src.y+11);ctx.lineTo(dest.a,dest.y+11);ctx.stroke();ctx.beginPath();ctx.moveTo(dest.a-5,dest.y+7);ctx.lineTo(dest.a,dest.y+11);ctx.lineTo(dest.a-5,dest.y+15);ctx.stroke()}}}
$('start').value=lo.toFixed(3);$('end').value=hi.toFixed(3)}
function fit(){let r=rows();if(r.length){lo=Math.min(...r.map(e=>e.a));hi=Math.max(...r.map(e=>e.b))+1}draw()}
$('fit').onclick=fit;$('apply').onclick=()=>{lo=+$('start').value;hi=Math.max(lo+.001,+$('end').value);draw()};for(const k of ['scope','filter','waits','flows'])$(k).onchange=draw;
$('expert').onclick=()=>{$('scope').value='/Core 0/';$('filter').value='expert';fit()};
cv.onwheel=e=>{e.preventDefault();let q=Math.max(0,Math.min(1,(e.offsetX-290)/(cv.width-305))),at=lo+q*(hi-lo),span=(hi-lo)*(e.deltaY>0?1.25:.8);lo=Math.max(0,at-q*span);hi=lo+span;draw()};cv.onmousedown=e=>drag={x:e.offsetX,lo,hi};cv.onmousemove=e=>{if(!drag)return;let d=(e.offsetX-drag.x)*(drag.hi-drag.lo)/(cv.width-305);lo=Math.max(0,drag.lo-d);hi=lo+drag.hi-drag.lo;draw()};window.onmouseup=()=>drag=null;
cv.onclick=e=>{let h=hit.find(h=>e.offsetX>=h.a&&e.offsetX<=h.b&&e.offsetY>=h.y&&e.offsetY<=h.y+22);if(h){chosen=h.e.id;$('detail').textContent=JSON.stringify(h.e,null,2);draw()}};fit();</script>'''
    reference = manifest.get('reference_full_run')
    if reference:
        import html as html_util
        import os
        start=html.index('<section><h2>硬件拓扑与容量')
        end=html.index('</section>',start)+len('</section>')
        full_path=Path(reference['path'])
        full_trace=html_util.escape(os.path.relpath(full_path.parent.parent/'views/decode_phases.pftrace',out))
        html=html[:start]+f'''<section><h2>采集范围</h2><p>完整一步为 {reference['step_ms']:.3f} ms。下方是同配置下独立复跑的第0层，时长 {manifest['layer_ms']:.3f} ms。通信区使用 {slot_count} 槽。</p><p>SRAM轨表示模型中的端口读写和端点服务，MEM轨表示计算阶段的写回。原生Trace也包含HBM、片上网络、跨Die和卡间链路。</p><p><a href="{full_trace}">完整一步的阶段Trace</a></p></section>'''+html[end:]
        html=html.replace('64卡 WSE：当前mesh拓扑、参数与流水','64卡 WSE：第0层详细资源泳道')
    elif manifest.get('hbm_connectivity') == 'direct_per_core_sram':
        start=html.index('<section><h2>硬件拓扑与容量')
        end=html.index('</section>',start)+len('</section>')
        html=html[:start]+'<section><h2>硬件拓扑与容量</h2><p>HBM直接连接136个核SRAM，共享10 TB/s/card；SRAM之间仍走mesh和共享跨Die/跨卡端口。详细参数与假设见下图。</p><img src="../hbm_direct_topology.png"><p><a href="../hbm_direct_topology.svg">拓扑SVG</a> · <a href="../views/index.html">完整运行的阶段流水</a></p></section>'+html[end:]
        html=html.replace('64卡 WSE：当前mesh拓扑、参数与流水','64卡 WSE：HBM直连与实际单层流水')
    if trace.resolve() != (out/'../layer0_trace').resolve():
        import html as html_util
        import os
        relative_trace=html_util.escape(os.path.relpath(trace,out))
        html=html.replace('href="../layer0_trace/',f'href="{relative_trace}/')
    html=html.replace('__DATA__',json.dumps(data,separators=(',',':'))).replace('__MAX__',str(manifest['layer_ms']*1000))
    summary=trace.parent/'b64/summary.json'
    if summary.exists():
        full=json.loads(summary.read_text())
        panel=f'''<section><h2>完整decode单点结果</h2><p>完整40层主干、3层draft及输出阶段；一次预热后测量一次，全部服务排空：{full['all_services_drained']}。</p><p>Step {full['T_step_seconds']*1000:.3f} ms · {full['X_tokens_s_user']:.3f} tokens/s/user · {full['Y_tokens_s_card']:.3f} tokens/s/card · 宿主耗时 {full['host_simulation_seconds']:.2f} s。</p><p>完整运行关闭详细trace；下方时间线来自独立单层运行。事件级成本模型，本轮未重新做SSM指令级校准。</p><a href="../b64/summary.json">完整summary</a> · <a href="../report_zh.md">中文报告</a> · <a href="../verification.json">验证结果</a></section>'''
        html=html.replace('<section><h2>硬件拓扑与容量',panel+'<section><h2>硬件拓扑与容量')
    (out/'index.html').write_text(html)
    (out/'preview_manifest.json').write_text(json.dumps({'source':str(trace.resolve()),'layer_ms':manifest['layer_ms'],'preview_events':len(events),'plot_window_tick':[left,right],'scope':manifest['scope']},indent=2))
    print('Rendered offline viewer:',out/'index.html')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace',required=True);p.add_argument('--output',required=True);a=p.parse_args();render(a.trace,a.output)
