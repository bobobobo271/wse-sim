"""Render the first five target layers from the recorded B64 phase events."""
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'b64' / 'summary.json'

PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WSE-lite Decode · 前五层泳道</title>
<style>
:root {color-scheme:light;--ink:#16273a;--muted:#53667b;--border:#d6e0eb;
       --attn:#245baf;--moe:#127260}
* {box-sizing:border-box}
body {margin:0;background:#f1f5fa;color:var(--ink);font:14px/1.5 system-ui,sans-serif}
main {max-width:1480px;margin:auto;padding:24px clamp(12px,3vw,40px)}
h1 {font-size:clamp(22px,3vw,31px);margin:0 0 4px}
p {margin:8px 0;color:var(--muted)}
a {color:#194f9b}
section {background:white;border:1px solid var(--border);border-radius:10px;margin-top:16px;padding:14px}
.tools,.legend {display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px}
.legend {margin:10px 0;color:var(--muted)}
input,button,select {font:inherit}
button,select {background:#fff;color:var(--ink);border:1px solid #aebed0;border-radius:5px;padding:5px 9px}
button {cursor:pointer}
button:hover {background:#ecf3fe}
.swatch {display:inline-block;width:14px;height:9px;border-radius:2px;margin-right:5px}
#window {margin:0;color:var(--muted);font-variant-numeric:tabular-nums}
#viewport {border:1px solid var(--border);overflow:auto;max-height:60vh;border-radius:6px}
#axis {display:block;position:sticky;top:0;z-index:1;background:#f8fbff}
#lanes {display:block;touch-action:pan-y}
.event {cursor:pointer;outline:none}
.event:hover rect,.event:focus rect,.event.selected rect {stroke:#07172a;stroke-width:2}
.dragging,.dragging .event {cursor:grabbing}
svg text {font:12px system-ui;pointer-events:none}
#detail {min-height:44px;margin:8px 0 0;font-variant-numeric:tabular-nums}
footer {margin-top:16px;color:var(--muted)}
summary {cursor:pointer}
code {overflow-wrap:anywhere}
</style>
<main>
<h1>DeepSeek-V4.1-Flash-1017 · 前五层 Decode 泳道</h1>
<p>64 卡 · 每卡 batch=64 · 全局 4096 请求 · 128K 上下文 · 完整一步 __STEP_MS__ ms</p>
<p><a href="resource_timeline.html">打开可展开的 Die、Core 和硬件单元泳道 →</a></p>
<section aria-label="交互式阶段泳道">
<div class="tools">
  <label>主干层 <select id="layer"><option value="all">第 0–4 层</option></select></label>
  <label>卡 <select id="card"><option value="all">全部 64 卡</option></select></label>
  <button id="in" type="button">放大</button><button id="out" type="button">缩小</button>
  <button id="left" type="button" aria-label="向早期平移">←</button>
  <button id="right" type="button" aria-label="向后期平移">→</button>
  <button id="fit" type="button">适应窗口</button>
  <span id="window"></span>
</div>
<div class="legend">
  <span><i class="swatch" style="background:var(--attn)"></i>Attention</span>
  <span><i class="swatch" style="background:var(--moe)"></i>MoE</span>
  <span>条上数字是层号。点击事件查时间，拖动平移，⌘/Ctrl + 滚轮缩放。</span>
</div>
<div id="viewport"><svg id="axis" height="34" aria-hidden="true"></svg><svg id="lanes" aria-label="每卡 Attention 与 MoE 的记录区间"></svg></div>
<p id="detail" aria-live="polite">点击一个阶段查看开始、完成和持续时间。</p>
</section>
<footer>
  <p>横轴以完整 Decode 步的开始为零点，保留各卡错峰。条长为阶段就绪至完成的时间，包含等待。第 1 层 Engram 在 Attention 之前单独计时。</p>
  <p>此图展示阶段级记录。<a href="../../layer0_views/index.html">第 0 层 Cube、Vec 与搬运细节</a>来自同配置的独立单层捕获，使用自己的时间零点。</p>
  <p><a href="../b64/summary.json">原始仿真记录</a> · <a href="decode_phases.pftrace">完整一步 Perfetto 阶段 Trace</a></p>
  <details><summary>数据校验信息</summary><p>原始 summary.json SHA-256 <code>__HASH__</code></p></details>
</footer>
</main>
<script id="phase-data" type="application/json">__DATA__</script>
<script>
const $ = id => document.getElementById(id);
const events = JSON.parse($('phase-data').textContent);
const svgNS = 'http://www.w3.org/2000/svg';
const viewport = $('viewport'), axis = $('axis'), lanes = $('lanes');
const rowHeight = 27, labelWidth = 73, rightPad = 14, ticksPerMs = 66000000;
const phaseNames = ['Attention', 'MoE'];
const phaseColors = ['#245baf', '#127260'];
for (let i = 0; i < 5; i++) $('layer').add(new Option('第 ' + i + ' 层', i));
for (let i = 0; i < 64; i++) $('card').add(new Option('Card ' + i, i));

let visible = [], cards = [], limitLo, limitHi, lo, hi, selected = null, drag = null;
const fmt = (tick, places = 3) => (tick / ticksPerMs).toFixed(places);
function add(parent, tag, attrs, label) {
  const node = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (label !== undefined) node.textContent = label;
  parent.append(node);
  return node;
}
function filter() {
  const layer = $('layer').value, card = $('card').value;
  visible = events.filter(e => (layer === 'all' || e[1] === Number(layer)) &&
                               (card === 'all' || e[0] === Number(card)));
  cards = [...new Set(visible.map(e => e[0]))];
  limitLo = Math.min(...visible.map(e => e[3]));
  limitHi = Math.max(...visible.map(e => e[4]));
  selected = null;
  $('detail').textContent = '点击一个阶段查看开始、完成和持续时间。';
  viewport.scrollTop = 0;
  fit();
}
function fit() {
  lo = limitLo;
  hi = limitHi;
  draw();
}
function range(left, span) {
  span = Math.min(limitHi - limitLo, Math.max(1000, span));
  lo = Math.max(limitLo, Math.min(left, limitHi - span));
  hi = lo + span;
  draw();
}
const plotWidth = () => viewport.clientWidth - labelWidth - rightPad;
function zoom(factor, anchor = 0.5) {
  const span = (hi - lo) * factor;
  range(lo + anchor * (hi - lo - span), span);
}
function draw() {
  const width = viewport.clientWidth, plot = plotWidth(), height = cards.length * rowHeight;
  if (plot <= 0) return;
  const x = t => labelWidth + (t - lo) / (hi - lo) * plot;
  axis.setAttribute('width', width);
  lanes.setAttribute('width', width);
  lanes.setAttribute('height', height);
  axis.replaceChildren();
  lanes.replaceChildren();
  $('window').textContent = fmt(lo) + ' – ' + fmt(hi) + ' ms · ' + cards.length + ' 卡';
  const axisSteps = Math.min(8, Math.max(2, Math.floor(plot / 95)));
  const places = Math.max(2, Math.ceil(-Math.log10((hi - lo) / ticksPerMs / axisSteps)) + 1);
  const rowIndex = new Map(cards.map((c, i) => [c, i]));
  for (const [i, card] of cards.entries()) {
    const y = i * rowHeight;
    add(lanes, 'rect', {x:0,y,width,height:rowHeight,fill:i%2 ? '#f3f7fc' : '#ffffff'});
    add(lanes, 'text', {x:10,y:y + 18,fill:'#43546a'}, 'Card ' + card);
  }
  for (let i = 0; i <= axisSteps; i++) {
    const t = lo + (hi - lo) * i / axisSteps;
    add(lanes, 'line', {x1:x(t),x2:x(t),y1:0,y2:height,stroke:'#dce4ee'});
    add(axis, 'text', {x:x(t),y:21,'text-anchor':i === axisSteps ? 'end' : i === 0 ? 'start' : 'middle',
                        fill:'#354b63'}, fmt(t, places));
  }
  add(axis,'text',{x:10,y:21,fill:'#43546a'},'ms');
  for (const e of visible) {
    const [card, layer, phase, start, end] = e;
    if (end <= lo || start >= hi) continue;
    const a = x(Math.max(lo,start)), b = x(Math.min(hi,end));
    const y = rowIndex.get(card) * rowHeight + 4;
    const description = `Card ${card} · 第 ${layer} 层 · ${phaseNames[phase]} · ${fmt(start,6)} → ${fmt(end,6)} ms · 耗时 ${fmt(end-start,6)} ms`;
    const item = add(lanes,'g',{class:selected === e ? 'event selected' : 'event',role:'button',
                                tabindex:0,'aria-label':description,'data-event':e.slice(0,3).join('/')});
    add(item,'title',{},description);
    add(item,'rect',{x:a,y,width:Math.max(0.6,b-a),height:19,rx:3,fill:phaseColors[phase]});
    if (b-a >= 17) add(item,'text',{x:a+5,y:y+14,fill:'white'},layer);
    const select = () => {
      lanes.querySelector('.selected')?.classList.remove('selected');
      selected = e;
      item.classList.add('selected');
      $('detail').textContent = description;
    };
    item.onclick = select;
    item.onkeydown = ev => {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); select(); }
    };
  }
}
$('layer').onchange = $('card').onchange = filter;
$('fit').onclick = fit;
$('in').onclick = () => zoom(0.5);
$('out').onclick = () => zoom(2);
$('left').onclick = () => range(lo - (hi - lo) * 0.45, hi - lo);
$('right').onclick = () => range(lo + (hi - lo) * 0.45, hi - lo);
viewport.addEventListener('wheel', ev => {
  if (!ev.ctrlKey && !ev.metaKey) return;
  ev.preventDefault();
  const x = ev.clientX - lanes.getBoundingClientRect().left;
  zoom(ev.deltaY < 0 ? 0.8 : 1.25, Math.max(0, Math.min(1, (x-labelWidth)/plotWidth())));
}, {passive:false});
lanes.addEventListener('pointerdown',ev => {
  if (ev.button !== 0 || hi - lo >= limitHi - limitLo) return;
  drag = {id:ev.pointerId, x:ev.clientX, lo, span:hi-lo, moved:false};
});
lanes.addEventListener('pointermove',ev => {
  if (!drag || drag.id !== ev.pointerId) return;
  const dx = ev.clientX - drag.x;
  if (!drag.moved && Math.abs(dx) < 5) return;
  if (!drag.moved) {
    drag.moved = true;
    lanes.setPointerCapture(ev.pointerId);
    lanes.classList.add('dragging');
  }
  range(drag.lo - dx * drag.span / plotWidth(), drag.span);
});
function stopDrag() { drag = null; lanes.classList.remove('dragging'); }
window.addEventListener('pointerup',stopDrag);
window.addEventListener('pointercancel',stopDrag);
new ResizeObserver(draw).observe(viewport);
filter();
</script>
</html>
"""


def main():
    raw = SOURCE.read_bytes()
    source = json.loads(raw)
    if (source['batch_total'], source['b_per_rank'], source['warmup_iterations']) != (4096, 64, 0):
        raise ValueError('Expected the full B64 run with no warmup')
    phases = {'Attention ready-to-complete': 0, 'MoE ready-to-complete': 1}
    events = sorted(
        [row['card'], row['layer'], phases[row['name']], row['ready_tick'], row['complete_tick']]
        for row in source['phase_events']
        if 0 <= row['layer'] < 5 and row['name'] in phases and row['iteration'] == 0
    )
    keys = Counter(tuple(event[:3]) for event in events)
    expected = {(card, layer, phase): 1 for card in range(64)
                for layer in range(5) for phase in range(2)}
    if keys != expected or any(not 0 <= e[3] < e[4] <= source['iteration_end_ticks'][0] for e in events):
        raise ValueError('Missing, duplicated, or invalid phase interval')
    html = (PAGE.replace('__HASH__', hashlib.sha256(raw).hexdigest())
            .replace('__STEP_MS__', f"{source['T_step_seconds'] * 1000:.3f}")
            .replace('__DATA__', json.dumps(events, separators=(',', ':'))))
    output = HERE / 'front5_timeline.html'
    output.write_text(html, encoding='utf-8')
    print(f'{output} ({len(events)} phase intervals)')


if __name__ == '__main__':
    main()
