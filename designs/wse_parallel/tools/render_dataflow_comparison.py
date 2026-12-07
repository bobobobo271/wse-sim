#!/usr/bin/env python3
"""Render completed EP64 phase envelopes; never invent physical unit busy time.

Input phase_events are scheduler-produced ready_tick/complete_tick records from
the complete run. This renderer does not simulate, infer issue times, or fill
unobserved work. Both warm and measured iterations remain on the global clock.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TICKS_PER_MS = 66_000_000
SCOPE = ('Full 64-card decode phase envelopes: ready-to-complete includes waits; '
         'not Cube/Vec/NoC service or physical-resource busy intervals. '
         'Unrecorded embedding, Engram, normalization and sampling are not shown as idle.')
COLORS = {'Attention': '#397eac', 'MoE': '#d18a40', 'LM head': '#398573'}


def phase_kind(name):
    if name.startswith('Attention'):
        return 'Attention'
    if name.startswith('MoE'):
        return 'MoE'
    if 'lm_head' in name:
        return 'LM head'
    raise ValueError(f'Unknown recorded phase: {name}')


def load_events(result):
    if not result.get('all_services_drained'):
        raise ValueError('Only completed, drained runs may be rendered')
    raw = result.get('phase_events')
    if not raw:
        raise ValueError('summary has no phase_events; refusing to estimate a timeline')
    boundaries = [0, *result['iteration_end_ticks']]
    if len(boundaries) != 3:
        raise ValueError('Expected one warm and one measured iteration')
    events = []
    seen = set()
    for i, e in enumerate(raw):
        e = dict(e)
        for key in ('card', 'layer', 'iteration', 'ready_tick', 'complete_tick'):
            if not isinstance(e[key], int):
                raise ValueError(f'Non-integer phase field {key}')
        it = e['iteration']
        if not (0 <= e['card'] < 64 and it in (0, 1)):
            raise ValueError(f'Invalid card/iteration: {e}')
        if not boundaries[it] <= e['ready_tick'] <= e['complete_tick'] <= boundaries[it+1]:
            raise ValueError(f'Phase outside its iteration: {e}')
        kind = phase_kind(e['name'])
        identity = (it, e['card'], e['layer'], e['name'])
        if identity in seen:
            raise ValueError(f'Duplicate phase: {identity}')
        seen.add(identity)
        e.update(event_id=i, phase=kind, interval_semantics='ready-to-complete including waits',
                 clock_domain='global', tick_ns=1/66,
                 track=f'System/Cards/Card {e["card"]}/Phases/{kind}')
        events.append(e)
    for it in (0, 1):
        for card in range(64):
            for kind in ('Attention', 'MoE'):
                layers = {e['layer'] for e in events if e['iteration'] == it and e['card'] == card and e['phase'] == kind}
                if layers != set(range(43)):
                    raise ValueError(f'Incomplete {kind} coverage: iteration{it}/card{card}: {sorted(layers)}')
            heads = {e['name'].split()[0] for e in events if e['iteration'] == it and e['card'] == card and e['phase'] == 'LM head'}
            if heads != {'dspark.lm_head', 'target.lm_head'}:
                raise ValueError(f'Incomplete LM heads: iteration{it}/card{card}')
    # These exact boundaries are certified by OptimizedWorkload.moe: its input
    # is this card's Attention result. Do not infer other edges from chronology.
    attention = {(e['iteration'], e['card'], e['layer']): e for e in events if e['phase'] == 'Attention'}
    flows = []
    for e in events:
        if e['phase'] == 'MoE':
            producer = attention[e['iteration'], e['card'], e['layer']]
            if producer['complete_tick'] != e['ready_tick']:
                raise ValueError('Recorded Attention/MoE dependency boundary does not match')
            flows.append({'flow_id': e['event_id'] + 1, 'producer_id': producer['event_id'],
                          'consumer_id': e['event_id'], 'tick': e['ready_tick']})
    return events, flows, boundaries


def write_traces(out, events, flows, boundaries):
    from comparison.native_trace import Writer
    resources = {'System': {'name': 'WSE decode phases — envelopes include waits', 'parent': None, 'kind': 'system'},
                 'System/Cards': {'name': 'Cards', 'parent': 'System', 'kind': 'group'},
                 'System/Iterations': {'name': 'Warm and measured iterations', 'parent': 'System', 'kind': 'logical'},
                 'System/Phase dependencies': {'name': 'Phase completion markers', 'parent': 'System', 'kind': 'logical'}}
    chrome = [{'ph': 'M', 'name': 'process_name', 'pid': 0, 'args': {'name': 'Iteration bounds'}}]
    native = Writer(out / 'decode_phases.pftrace')
    for it, label in enumerate(('Warm iteration', 'Measured iteration')):
        start, end = boundaries[it:it+2]
        args = {'iteration': it, 'ready_tick': start, 'complete_tick': end, 'scope': SCOPE}
        native.event('System/Iterations', label, start, end, args, resources)
        chrome.append({'ph': 'X', 'name': label, 'cat': 'iteration', 'pid': 0, 'tid': 0,
                       'ts': start/66000, 'dur': (end-start)/66000, 'args': args})
    tids = {'Attention': 1, 'MoE': 2, 'LM head': 3}
    for card in range(64):
        base = f'System/Cards/Card {card}'
        resources[base] = {'name': f'Card {card}', 'parent': 'System/Cards', 'kind': 'card'}
        resources[base+'/Phases'] = {'name': 'Phase envelopes — not unit busy', 'parent': base, 'kind': 'logical'}
        resources[f'System/Phase dependencies/Card {card}'] = {'name': f'Card {card}', 'parent': 'System/Phase dependencies', 'kind': 'logical'}
        chrome.append({'ph': 'M', 'name': 'process_name', 'pid': card+1, 'args': {'name': f'Card {card} — phase envelopes'}})
        for phase, tid in tids.items():
            resources[base+'/Phases/'+phase] = {'name': phase, 'parent': base+'/Phases', 'kind': 'phase'}
            chrome.append({'ph': 'M', 'name': 'thread_name', 'pid': card+1, 'tid': tid, 'args': {'name': phase}})
    incoming = {f['consumer_id']: f for f in flows}
    by_id = {e['event_id']: e for e in events}
    for e in events:
        it, card = e['iteration'], e['card']
        label = f'{"draft" if 40 <= e["layer"] < 43 else "target"} L{e["layer"]} {e["phase"]}'
        args = {k: v for k, v in e.items() if k != 'track'}
        f = incoming.get(e['event_id'])
        if f:
            producer = by_id[f['producer_id']]
            native.event(f'System/Phase dependencies/Card {card}', 'Attention complete', f['tick'], f['tick'],
                         {'event_id': f['producer_id'], 'consumer_event_id': f['consumer_id'], 'original_tick': f['tick']},
                         resources, outgoing=[f['flow_id']])
            chrome.extend([
                {'ph': 's', 'cat': 'phase_dependency', 'name': 'Attention → MoE', 'id': str(f['flow_id']),
                 'pid': card+1, 'tid': tids[producer['phase']], 'ts': f['tick']/66000},
                {'ph': 'f', 'bp': 'e', 'cat': 'phase_dependency', 'name': 'Attention → MoE', 'id': str(f['flow_id']),
                 'pid': card+1, 'tid': tids[e['phase']], 'ts': f['tick']/66000}])
        native.event(e['track'], label, e['ready_tick'], e['complete_tick'], args, resources,
                     incoming=[f['flow_id']] if f else [])
        chrome.append({'ph': 'X', 'cat': 'warm_phase_envelope' if it == 0 else 'measured_phase_envelope',
                       'name': label, 'pid': card+1, 'tid': tids[e['phase']],
                       'ts': e['ready_tick']/66000, 'dur': (e['complete_tick']-e['ready_tick'])/66000, 'args': args})
    native.close()
    (out/'decode_phases.chrome.json').write_text(json.dumps({'displayTimeUnit': 'ms', 'traceEvents': chrome,
        'metadata': {'scope': SCOPE, 'original_time_unit': '1/66 ns', 'chrome_time_unit': 'microseconds'}}, separators=(',', ':')))
    (out/'phase_events.json').write_text(json.dumps({'scope': SCOPE, 'iteration_boundaries_ticks': boundaries,
        'events': events, 'flows': flows}, separators=(',', ':')))
    return len(resources)


def plot(out, baseline, optimized, events, boundaries, labels=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key, label, scale in zip(axes,
            ('T_step_seconds', 'X_tokens_s_user', 'Y_tokens_s_card'),
            ('Step time (ms)', 'tokens/s/user', 'tokens/s/card'), (1000, 1, 1)):
        values = [baseline[key]*scale, optimized[key]*scale]
        ax.bar(labels or ['r37 baseline', 'Direct HBM + dataflow'], values, color=['#8997a3', '#398573'])
        for i, val in enumerate(values):
            ax.text(i, val, f'{val:.3f}', ha='center', va='bottom')
        ax.set_title(label); ax.set_ylim(0, max(values)*1.18); ax.grid(axis='y', alpha=.2)
    fig.suptitle('Fixed budgets / EP64 / b64 per card / 4096 requests / nextn3 / tau3.25')
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(out/f'performance_comparison.{ext}', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(16, 12))
    for card in range(64):
        for phase in COLORS:
            spans = [(e['ready_tick']/TICKS_PER_MS, (e['complete_tick']-e['ready_tick'])/TICKS_PER_MS)
                     for e in events if e['iteration'] == 1 and e['card'] == card and e['phase'] == phase]
            ax.broken_barh(spans, (card-.39, .78), facecolors=COLORS[phase], label=phase if card == 0 else None)
    ax.set(xlim=(boundaries[1]/TICKS_PER_MS, boundaries[2]/TICKS_PER_MS), ylim=(63.8, -.8),
           yticks=range(0,64,4), xlabel='Global model time (ms)', ylabel='Card')
    ax.set_title('Measured full decode: ready-to-complete phase envelopes, including waits\n'
                 'Unrecorded gaps are not physical idle; no Cube/Vec/NoC busy intervals are shown')
    ax.legend(loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.0)); ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(out/f'decode_phase_overview.{ext}', dpi=150)
    plt.close(fig)


HTML = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>完整 Decode 阶段时序</title>
<style>body{font:15px system-ui;margin:24px;background:#f2f5f8;color:#183044}section{background:white;border-radius:10px;padding:18px;margin:16px 0}h1{font-size:25px}.note{color:#96551d}button,select,input{padding:6px;margin:4px}img{width:100%;height:auto}table{border-collapse:collapse}td,th{padding:8px 18px;border-bottom:1px solid #d8e0e7;text-align:right}td:first-child,th:first-child{text-align:left}#wrap{overflow:auto;max-height:760px;border:1px solid #bac9d5}canvas{display:block;background:white;cursor:grab}pre{white-space:pre-wrap;overflow:auto;max-height:260px}a{color:#166ca0}</style>
<h1>64 卡完整 Decode：HBM直连与数据流优化</h1><p>固定容量与带宽，修正HBM连接 · EP64 · 每卡 batch64 · 全局4096 · context131072 · nextn3 / tau3.25。</p>
<p><a href="../hbm_direct_topology.svg">HBM直连拓扑图</a> · <a href="../report_zh.md">中文报告</a> · <a href="../verification.json">验证结果</a> · <a href="../layer0_views/index.html">独立第0层物理资源流水</a></p><section><h2>性能对比</h2>__TABLE__<p>模型时间与宿主运行时间分别统计；每个配置一次完整预热、一次完整测量。吞吐采用固定tau假设。</p><img src="performance_comparison.png"></section>
<section><h2>完整运行的阶段时序</h2><p class="note">来自本次完整仿真的 phase_events：覆盖64卡、40层主干、3层draft和两类LM head。区间从输入依赖就绪到阶段完成，包含排队与等待，不能当作物理核/执行单元忙时。未单独记录的embedding、Engram、norm及采样间隔不表示空闲。</p>
<p>保留原始全局时间，预热和测量不拼接、不归零。默认显示测量轮。<a href="decode_phases.pftrace">原生Perfetto</a> · <a href="decode_phases.chrome.json">Chrome Trace JSON</a> · <a href="phase_events.json">原始阶段数据及依赖</a> · <a href="manifest.json">范围与哈希</a></p>
<label>轮次<select id="iteration"><option value="1" selected>测量轮</option><option value="0">预热轮</option><option value="all">全部</option></select></label>
<label>卡<select id="card"><option value="all">全部64卡</option></select></label>
<label>层<select id="layer"><option value="all">全部</option><option value="draft">Draft 40–42</option><option value="target">主干 0–39</option></select></label>
<label>阶段<select id="phase"><option value="all">全部</option><option>Attention</option><option>MoE</option><option>LM head</option></select></label>
<label><input type="checkbox" id="expand">展开每卡阶段轨道</label><button id="fit">适配当前选择</button><br>
<label>开始/ms<input id="start" type="number" step=".01"></label><label>结束/ms<input id="end" type="number" step=".01"></label><button id="apply">应用</button>
<p>蓝色Attention，橙色MoE，绿色LM head；预热轮浅色。滚轮缩放、拖动平移、点击区间查看原始tick与事件编号。紫色标记只表示记录中完全匹配的Attention完成→MoE就绪依赖。</p>
<div id="wrap"><canvas id="cv" width="1600" height="900"></canvas></div><pre id="detail">选择阶段查看详情；ready_tick不是执行单元issue时间。</pre>
<details><summary>全部64卡测量轮静态总览</summary><img src="decode_phase_overview.png"></details></section>
<script>const payload=__DATA__,events=payload.events,flows=payload.flows,bounds=payload.boundaries,colors={Attention:'#397eac',MoE:'#d18a40','LM head':'#398573'},byId=new Map(events.map(e=>[e.event_id,e]));
const $=id=>document.getElementById(id),cv=$('cv'),ctx=cv.getContext('2d');let lo=bounds[1]/66e6,hi=bounds[2]/66e6,chosen=null,hit=[],drag=null,moved=false;
for(let i=0;i<64;i++)$('card').add(new Option('Card '+i,String(i)));for(let i=0;i<44;i++)$('layer').add(new Option(i===43?'输出阶段43':'Layer '+i,String(i)));
function filtered(){return events.filter(e=>($('iteration').value==='all'||e.iteration===+$('iteration').value)&&($('card').value==='all'||e.card===+$('card').value)&&($('phase').value==='all'||e.phase===$('phase').value)&&($('layer').value==='all'||($('layer').value==='draft'?e.layer>=40&&e.layer<43:$('layer').value==='target'?e.layer<40:e.layer===+$('layer').value)))}
function lane(e){return $('expand').checked?e.card*3+['Attention','MoE','LM head'].indexOf(e.phase):e.card}
function draw(){const rows=filtered(),lanes=[...new Set(rows.map(lane))].sort((a,b)=>a-b),index=new Map(lanes.map((v,i)=>[v,i]));cv.height=Math.max(140,50+lanes.length*29);ctx.clearRect(0,0,cv.width,cv.height);hit=[];const left=210,width=cv.width-left-20,x=t=>left+(t-lo)/(hi-lo)*width;ctx.font='12px system-ui';ctx.lineWidth=1;
lanes.forEach((v,j)=>{ctx.fillStyle=j%2?'#f4f7fa':'#fff';ctx.fillRect(0,35+j*29,cv.width,29);ctx.fillStyle='#183044';const label=$('expand').checked?'Card '+Math.floor(v/3)+' / '+['Attention','MoE','LM head'][v%3]:'Card '+v;ctx.fillText(label,8,54+j*29)});
for(let i=0;i<=10;i++){const xx=left+i*width/10;ctx.strokeStyle='#dbe3ea';ctx.beginPath();ctx.moveTo(xx,30);ctx.lineTo(xx,cv.height);ctx.stroke();ctx.fillStyle='#183044';ctx.fillText((lo+(hi-lo)*i/10).toFixed(3),xx-22,20)}
for(const e of rows){const start=e.ready_tick/66e6,end=e.complete_tick/66e6;if(end<lo||start>hi)continue;const y=39+index.get(lane(e))*29,a=Math.max(left,x(start)),b=Math.min(cv.width-20,x(end));ctx.globalAlpha=e.iteration===0?.45:.95;ctx.fillStyle=colors[e.phase];ctx.fillRect(a,y,Math.max(.5,b-a),21);ctx.globalAlpha=1;if(chosen===e.event_id){ctx.strokeStyle='#111';ctx.lineWidth=2;ctx.strokeRect(a,y,Math.max(1,b-a),21);ctx.lineWidth=1}hit.push({a,b:Math.max(a+1,b),y,e});}
if(chosen!==null){const f=flows.find(f=>f.consumer_id===chosen||f.producer_id===chosen);if(f){const a=hit.find(h=>h.e.event_id===f.producer_id),b=hit.find(h=>h.e.event_id===f.consumer_id);if(a&&b){ctx.strokeStyle='#8e429d';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(a.b,a.y+10);ctx.lineTo(b.a,b.y+10);ctx.stroke();ctx.beginPath();ctx.moveTo(b.a-5,b.y+6);ctx.lineTo(b.a,b.y+10);ctx.lineTo(b.a-5,b.y+14);ctx.stroke();ctx.lineWidth=1}}}
if(!rows.length){ctx.fillStyle='#96551d';ctx.fillText('当前筛选没有已记录阶段。',20,70)}$('start').value=lo.toFixed(6);$('end').value=hi.toFixed(6)}
function fit(){const rows=filtered();if(rows.length){lo=rows.reduce((v,e)=>Math.min(v,e.ready_tick/66e6),Infinity);hi=rows.reduce((v,e)=>Math.max(v,e.complete_tick/66e6),0);if(hi===lo)hi=lo+.001;}draw()}
for(const id of ['iteration','card','layer','phase'])$(id).onchange=fit;$('expand').onchange=draw;$('fit').onclick=fit;$('apply').onclick=()=>{const a=+$('start').value,b=+$('end').value;if(Number.isFinite(a)&&Number.isFinite(b)&&b>a){lo=a;hi=b;draw()}};
cv.onwheel=e=>{e.preventDefault();const q=Math.min(1,Math.max(0,(e.offsetX-210)/(cv.width-230))),at=lo+q*(hi-lo),span=Math.max(.00001,(hi-lo)*(e.deltaY>0?1.25:.8));lo=Math.max(0,at-q*span);hi=lo+span;draw()};cv.onmousedown=e=>{drag={x:e.offsetX,lo,hi};moved=false;};cv.onmousemove=e=>{if(!drag)return;const dx=e.offsetX-drag.x;if(Math.abs(dx)>3)moved=true;const d=dx*(drag.hi-drag.lo)/(cv.width-230);lo=Math.max(0,drag.lo-d);hi=lo+drag.hi-drag.lo;draw()};window.addEventListener('mouseup',()=>drag=null);
cv.onclick=e=>{if(moved)return;const h=hit.find(h=>e.offsetX>=h.a&&e.offsetX<=h.b&&e.offsetY>=h.y&&e.offsetY<=h.y+21);if(h){chosen=h.e.event_id;const deps=flows.filter(f=>f.consumer_id===chosen||f.producer_id===chosen);$('detail').textContent=JSON.stringify({...h.e,duration_ms:(h.e.complete_tick-h.e.ready_tick)/66e6,exact_phase_dependencies:deps},null,2);draw()}};draw();</script></html>'''


def render(baseline_path, optimized_path, out):
    from verify_dataflow_comparison import read_case, audit_hardware, hardware_changes
    baseline_path, baseline = read_case(baseline_path)
    optimized_path, optimized = read_case(optimized_path)
    out = Path(out)
    hardware_audit = audit_hardware(baseline['hardware'], optimized['hardware'])
    sram_control = hardware_changes(baseline['hardware'], optimized['hardware']) == {
        'sram_first_ticks': {'baseline': 660, 'optimized': 0}}
    if sram_control:
        hardware_audit.update(violations=[], allowed_changed_paths=['sram_first_ticks'],
                              scope='only SRAM first response 660 -> 0 ticks')
    if hardware_audit['violations']:
        raise ValueError(f'Unexpected hardware changes: {hardware_audit["violations"]}')
    expected = {'b_per_rank': 64, 'batch_total': 4096, 'ep': 64, 'attention_dp_per_instance': 64,
                'enp': 64, 'cp': 1, 'cross_card_tp': 1, 'pp': 1, 'tau': 3.25}
    for label, result in [('baseline', baseline), ('optimized', optimized)]:
        for key, value in expected.items():
            if result.get(key) != value:
                raise ValueError(f'{label} {key}={result.get(key)}; expected {value}')
    events, flows, boundaries = load_events(optimized)
    out.mkdir(parents=True, exist_ok=True)
    tracks = write_traces(out, events, flows, boundaries)
    plot(out, baseline, optimized, events, boundaries,
         ['SRAM first 10 ns', 'SRAM first 0 ns'] if sram_control else None)
    fields = [('Step / ms', 'T_step_seconds', 1000), ('tokens/s/user', 'X_tokens_s_user', 1),
              ('tokens/s/card', 'Y_tokens_s_card', 1), ('宿主运行 / s', 'host_simulation_seconds', 1)]
    table = '<table><tr><th>指标</th><th>基线</th><th>HBM直连＋数据流优化</th></tr>' + ''.join(
        f'<tr><td>{label}</td><td>{baseline[key]*scale:.3f}</td><td>{optimized[key]*scale:.3f}</td></tr>'
        for label, key, scale in fields) + '</table>'
    payload = json.dumps({'events': events, 'flows': flows, 'boundaries': boundaries}, separators=(',', ':')).replace('<', chr(92)+'u003c')
    html = HTML
    if sram_control:
        table = table.replace('HBM直连＋数据流优化', 'SRAM首响应0 ns').replace('<th>基线</th>', '<th>SRAM首响应10 ns</th>')
        html = html.replace('64 卡完整 Decode：HBM直连与数据流优化', '64 卡完整 Decode：取消SRAM首响应')
        html = html.replace('固定容量与带宽，修正HBM连接', '固定容量与带宽，SRAM首响应10 ns→0 ns')
        html = html.replace('<a href="../hbm_direct_topology.svg">HBM直连拓扑图</a> · ', '')
        html = html.replace(' · <a href="../layer0_views/index.html">独立第0层物理资源流水</a>', ' · <a href="../deepseek_comparison.png">DeepInfer 950DT对比</a>')
    (out/'index.html').write_text(html.replace('__TABLE__', table).replace('__DATA__', payload))
    manifest = {'scope': SCOPE, 'phase_count': len(events), 'exact_attention_to_moe_flows': len(flows),
        'cards': list(range(64)), 'attention_moe_layers_each_iteration': list(range(43)), 'iterations': {'0': 'warm', '1': 'measured'},
        'iteration_boundaries_ticks': boundaries, 'time': {'original_tick_ns': 1/66, 'native_unit': 'integer ns, floor(tick/66)',
        'chrome_unit': 'microseconds', 'html_unit': 'global milliseconds', 'origin_shift': 0},
        'native_tracks': tracks, 'hardware_equal': hardware_audit['identical'], 'hardware_audit': hardware_audit, 'checks': {'phase_bounds': True, 'full_card_layer_coverage': True,
        'attention_to_moe_boundary_matches': True, 'completed_and_drained': True},
        'inputs': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in (baseline_path, optimized_path)},
        'files_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name != 'manifest.json'}}
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({'output': str(out.resolve()), 'phases': len(events), 'flows': len(flows), 'scope': SCOPE}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', default='outputs/fixed_ep64_mesh_56g/b64/summary.json')
    parser.add_argument('--optimized', default='outputs/fixed_ep64_hbm_direct/b64/summary.json')
    parser.add_argument('--output', default='outputs/fixed_ep64_hbm_direct/views')
    args = parser.parse_args()
    render(args.baseline, args.optimized, args.output)
