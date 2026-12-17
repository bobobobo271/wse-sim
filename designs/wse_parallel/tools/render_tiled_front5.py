"""Render the existing offline viewers with one new five-layer capture."""
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import runpy


def show_unobserved_pes(page):
    # This capture records exclusive whole-core resources only. Empty PE lanes
    # must never enter the parent interval union or be interpreted as idle.
    replacements = {
        '<div class="legend" id="legend"></div>': (
            '<div class="legend" id="legend"></div>\n'
            '<p>PE（核内处理单元）按四 PE 参考组织显示。Cube 和 Vec 使用整核聚合事件，'
            '本次捕获没有逐 PE 事件。</p>'
        ),
        '    for (const child of node.children) populate(child);': '''    for (const child of node.children) populate(child);
    if (/^Core \\d+$/.test(node.name)) {
      for (let pe=0; pe<4; pe++) {
        const name = 'PE ' + pe;
        node.children.push({name, path:node.path+'/'+name, children:[], events:[], unobserved:true});
      }
    }''',
        '    btn.append(arrow, shownName);': (
            "    btn.append(arrow, shownName + (n.unobserved ? ' · 未采集' : ''));"
        ),
        '    const detail = !n.children.length;': '''    if (n.unobserved) {
      ctx.fillStyle = '#52647a';
      ctx.font = '12px system-ui';
      ctx.textAlign = 'left';
      ctx.fillText('未采集逐 PE 事件', 10, y+12);
      continue;
    }
    const detail = !n.children.length;''',
        "  if(rows[row]?.n.children.length) { labels.children[row].click(); return; }": '''  if(rows[row]?.n.children.length) { labels.children[row].click(); return; }
  const lane = rows[row]?.n;
  if (lane?.unobserved) {
    $('detail').textContent = lane.path + ' · 无逐 PE 事件。无法从整核泳道判断其工作或空闲。';
    return;
  }''',
        "    ' B　'+flops.toLocaleString()+' FLOPs　依赖 '": (
            "    ' B　'+flops.toLocaleString()+(/\\.(fp4_unpack_scale|fp4_to_fp8|swiglu_mxfp8_pack|kv_unpack_scale)$/.test(meta.ops[op])\n"
            "      ? ' 估算 Vec 操作　依赖 ' : ' FLOPs　依赖 ')"
        ),
    }
    for marker, replacement in replacements.items():
        if page.count(marker) != 1:
            raise ValueError(f'Unsupported hardware viewer template near {marker!r}')
        page = page.replace(marker, replacement)
    return page


def expert_view(page):
    """Locate a real captured FP8 operation on its hardware lane in the active layer."""
    page = page.replace('· 无 HBM ·','· 路由专家 FP8 · 无 HBM ·')
    page = page.replace('<span id="window"', '''<label>专家操作 <select id="expert-op">
  <option value="expert.gate.panel_accumulate">Gate 矩阵乘</option>
  <option value="expert.up.panel_accumulate">Up 矩阵乘</option>
  <option value="expert.down.panel_accumulate">Down 矩阵乘</option>
  <option value="expert.gate.fp4_to_fp8">权重 FP4 → FP8</option>
  <option value="expert.swiglu_mxfp8_pack">SwiGLU 后量化</option>
  </select></label><button id="expert-jump" disabled>定位首个事件</button>
  <span id="window"''')
    page = page.replace('<p id="scope"></p>', '''<p id="scope"></p>
<p>路由专家的矩阵单元（Cube）使用 FP8 × FP8 输入、FP32 累加。向量单元（Vec）展开 FP4 权重，并在门控激活后重新量化。每 32 个数共享一个缩放因子。</p>''')
    page = page.replace('  roots = [];', "  $('expert-jump').disabled = true;\n  roots = [];")
    page = page.replace('    roots = makeTree(events);', r"""
    roots = makeTree(events);
    const first = new Map();
    const targets = new Set(Array.from($('expert-op').options, opt => opt.value));
    for (const e of events) {
      const op = meta.ops[e[4]];
      if (e[5] < 0 || !targets.has(op)) continue;
      if (!first.has(op) || e[1] < first.get(op)[1]) first.set(op,e);
    }
    $('expert-jump').disabled = false;
    $('expert-jump').onclick = () => {
      const event = first.get($('expert-op').value);
      if (!event) { $('detail').textContent = '本层未采集到所选事件。'; return; }
      const [path,start,end,ready,op,id] = event;
      const parts = meta.paths[path].split('/').slice(2);
      for (let i=1;i<parts.length;i++) expanded.add(parts.slice(0,i).join('/'));
      selected = event;
      setRows();
      const row = rows.findIndex(({n}) => n.path===parts.join('/'));
      scroll.scrollTop = Math.max(0,row-3)*rowHeight;
      const margin = Math.max(33000,(end-start)*3);
      range(start-margin,2*margin+end-start);
      $('detail').textContent = meta.paths[path]+' · '+meta.ops[op]+' · 事件 #'+id+
        '\n开始 '+format(start)+' ms　完成 '+format(end)+' ms　服务 '+format(end-start)+
        ' ms　排队 '+format(start-ready)+' ms';
    };
""")
    return page


def render(run, templates, *, hide_pe=False):
    raw = (run/'summary.json').read_bytes()
    summary = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    capture = run/'front5_resource_capture'
    meta = json.loads((capture/'manifest.json').read_text())
    if (meta['reference_sha256']!=digest or len(meta['layer_events'])!=5 or
            not all(meta['layer_events']) or not summary['all_services_drained']):
        raise ValueError('Incomplete or mismatched capture')
    phases = {'Attention ready-to-complete':0,'MoE ready-to-complete':1}
    events = sorted([r['card'],r['layer'],phases[r['name']],r['ready_tick'],r['complete_tick']]
                    for r in summary['phase_events']
                    if r['name'] in phases and r['iteration']==0 and 0<=r['layer']<5)
    expected = {(c,l,p):1 for c in range(64) for l in range(5) for p in range(2)}
    if Counter(tuple(e[:3]) for e in events)!=expected or any(
            not 0<=e[3]<e[4]<=summary['model_ticks'] for e in events):
        raise ValueError('Incomplete or invalid phase events')
    full_step = summary.get('full_step', False)
    no_hbm = summary['hardware'].get('no_hbm', False)
    heading = '完整一步 __STEP_MS__ ms' if full_step else 'Matmul 分块 · 前五层 __STEP_MS__ ms'
    if no_hbm:
        heading = '无 HBM · 整步 __STEP_MS__ ms' if full_step else '无 HBM · 前五层 __STEP_MS__ ms'
    direct = summary['hardware'].get('interdie_topology')=='direct_full_mesh'
    if direct:
        heading = '四芯粒全互联 · '+heading
    fp8 = summary['hardware'].get('routed_expert_fp8')
    pe_model=summary['hardware'].get('pe_model')
    if pe_model:
        hide_pe=False
        heading = ('四 PE 原峰值 · ' if pe_model=='split' else '四 PE 调整峰值 · ')+heading
    if fp8:
        heading = '路由专家 FP8 · '+heading
    zero = '以完整 Decode 步的开始为零点' if full_step else '以主干第 0 层运行开始为零点'
    phase = runpy.run_path(str(templates/'render_front5_timeline.py'))['PAGE']
    phase = (phase.replace('完整一步 __STEP_MS__ ms',heading)
             .replace('以完整 Decode 步的开始为零点',zero)
             .replace('此图展示阶段级记录。<a href="../../layer0_views/index.html">第 0 层 Cube、Vec 与搬运细节</a>来自同配置的独立单层捕获，使用自己的时间零点。',
                      '阶段记录与硬件泳道来自同一次运行。逐轨事件覆盖 Card 0 和与其相连的卡间链路。')
             .replace('<a href="../b64/summary.json">原始仿真记录</a> · <a href="decode_phases.pftrace">完整一步 Perfetto 阶段 Trace</a>',
                      '<a href="summary.json">本次仿真记录</a> · <a href="front5_resource_capture/manifest.json">硬件采集清单</a>')
             .replace('__STEP_MS__',f"{summary['model_ticks']/66e6:.3f}")
             .replace('__HASH__',digest).replace('__DATA__',json.dumps(events,separators=(',',':'))))
    (run/'front5_timeline.html').write_text(phase)
    pe_tracks = {i for i,path in enumerate(meta['paths']) if '/PE ' in path}
    data = []
    for layer in range(5):
        payload = (capture/f'layer_{layer}.jsonl.gz').read_bytes()
        if hide_pe and pe_tracks:
            rows = [row for row in gzip.decompress(payload).splitlines(keepends=True)
                    if int(row[1:row.index(b',')]) not in pe_tracks]
            meta['layer_events'][layer] = len(rows)
            payload = gzip.compress(b''.join(rows),compresslevel=1,mtime=0)
        packed = base64.b64encode(payload).decode('ascii')
        data.append(f'<script id="blob-{layer}" type="application/octet-stream">{packed}</script>')
    hw = (templates/'resource_timeline.template.html').read_text()
    if not full_step:
        hw = hw.replace('时间零点为完整 Decode 开始','时间零点为主干第 0 层运行开始')
    if no_hbm:
        host_requests = [row for row in summary['no_hbm']['host_requests']
                         if row['card']==0 and row.get('engram_layer',1)==1]
        meta['ssd_requests'] = {str(row['query_first']): row for row in host_requests
                                if row['op'] == 'engram.lookup'}
        meta['kv_restores'] = [row for row in host_requests if row['op'] == 'kv.l2_prefix_restore']
        meta['engram_hot_waves'] = [row for row in summary['no_hbm'].get('engram_hot_waves',())
                                    if row['card']==0 and row.get('engram_layer',1)==1]
        hw = (hw.replace("const types = ['Cube','Vec','SRAM','MEM','HBM','NoC','Interdie','Interconnect'];",
                         "Object.assign(colors, {SSD:'#bf473c', Gather:'#986b28', H2D:'#4566bb'});\n"
                         "const types = ['Cube','Vec','SRAM','SSD','Gather','H2D','NoC','Interdie','Interconnect'];")
                .replace("new Set(['Card 0'])", "new Set(['Card 0','Card 0/Host'])")
                .replace('· 硬件泳道', '· 无 HBM · 硬件泳道'))
        kv_details = '''
<details>
  <summary>Card 0 · L2 冷 KV 前缀恢复</summary>
  <div id="kv-restores"></div>
</details>''' if meta['kv_restores'] else ''
        hw = hw.replace('<div class="legend" id="legend"></div>', '''
<div class="legend" id="legend"></div>
<details>
  <summary>Card 0 · Engram 查表搬运批次</summary>
  <div id="ssd-requests"></div>
</details>'''+kv_details)
        hw = hw.replace("const scroll = $('scroll')", '''
const ssd = $('ssd-requests');
for (const wave of meta.engram_hot_waves.length ? meta.engram_hot_waves : Object.values(meta.ssd_requests)) {
  const row = document.createElement('p');
  const request = meta.ssd_requests[wave.query_first];
  const hits = wave.hot_rows === undefined ? '' : ' · SRAM 热行 ' + wave.hot_rows + ' · SSD 冷行 ' + wave.cold_rows;
  const disk = request ? ' · ' + request.pages + ' 个冷页 · SSD ' + request.physical_bytes.toLocaleString() + ' B' +
    ' · H2D ' + request.payload_bytes.toLocaleString() + ' B · SSD 完成 ' +
    (request.ssd_end_tick / 66000000).toFixed(6) + ' ms · H2D 完成 ' +
    (request.h2d_end_tick / 66000000).toFixed(6) + ' ms' : '';
  row.textContent = '查询 ' + wave.query_first + '–' + (wave.query_first + 31) + hits + disk +
    ' · SRAM 就绪 ' + (wave.sram_ready_tick / 66000000).toFixed(6) + ' ms';
  ssd.append(row);
}
for (const request of meta.kv_restores) {
  const row = document.createElement('p');
  const first = request.history_row_first;
  row.textContent = 'L' + request.issue_layer + ' 发起 · 历史行 ' + first + '–' +
    (first + request.history_row_count - 1) + ' · ' + request.pages + ' 页 · SSD ' +
    request.physical_bytes.toLocaleString() + ' B · H2D ' + request.payload_bytes.toLocaleString() +
    ' B · 首个裸片 SRAM 就绪 ' + (request.sram_ready_tick / 66000000).toFixed(6) + ' ms';
  $('kv-restores').append(row);
}
const scroll = $('scroll')''')
    hw = (hw
            .replace('独立第 0 层 Perfetto 文件','硬件采集清单')
            .replace('../../layer0_trace/layer0_card0.pftrace','front5_resource_capture/manifest.json')
            .replace('· 硬件泳道','· Matmul 分块硬件泳道')
            .replace('__META__',json.dumps(meta,ensure_ascii=False).replace('<','\\u003c')))
    if direct:
        hw = hw.replace('· 无 HBM ·','· 四芯粒全互联 · 无 HBM ·')
        hw = hw.replace('<p id="scope"></p>', '''<p id="scope"></p>
<p>展开 Card 0 → Interdie 查看跨芯粒传输。Die 0 to Die 3 表示两端进出口之间的单向链路。
Die 0 IO R0 TX 表示芯粒 0 的核 0 发往本地进出口的通道，RX 为接收方向。核编号按芯粒从 0 开始。</p>''')
    if not hide_pe and not pe_tracks:
        hw = show_unobserved_pes(hw)
    if pe_tracks:
        notice = ('<p>PE（核内处理单元）轨展示按 SuperScalarModel 校准后，仿真分给各 PE 的转换工作。'
                  '整核 Vec 轨包含这些区间和仍按整核建模的其他操作。单条 PE 轨的空白只表示此处没有已拆分的转换事件。'
                  '统计整核忙时请使用 Vec 轨。</p>')
        if pe_model:
            title = '原整核峰值' if pe_model=='split' else 'SuperScalarModel 峰值与专家矩阵周期'
            notice = (f'<p>每核四个处理单元（PE），采用{title}。展开 Core → PE 可查看矩阵和向量执行，CellReg 记录寄存器读写。'
                      'FrontEnd 负责发射，TLSU.Load 和 TLSU.Store 记录共享加载与存储端口的发射，实际搬运计入 SRAM。'
                      '向量复合算子按主要执行单元归类，发射与寄存器访问各按一个周期估算。</p>')
            hw=hw.replace("const types = ['Cube','Vec',",
                """Object.assign(colors, {'Vec.FMA':'#00775f','Vec.INT':'#7057ba','Vec.LNEXP':'#be4c58',
                    'CellReg':'#668192','TLSU.Load':'#bb7834','TLSU.Store':'#a16376','FrontEnd':'#465471'});
const types = ['Cube','Vec.FMA','Vec.INT','Vec.LNEXP','CellReg','FrontEnd','TLSU.Load','TLSU.Store',""")
            hw=hw.replace('· Matmul 分块硬件泳道', f'· 四 PE · {title} · 硬件泳道')
            # Decode in chunks to avoid retaining a second copy of millions of JSON rows.
            start=hw.index('    const raw = await new Response(deflated)')
            end=hw.index('    if (events.length',start)
            hw=hw[:start]+"""    const reader = deflated.pipeThrough(new TextDecoderStream()).getReader();
    const events = [];
    let rest = '';
    while (true) {
      const {value,done} = await reader.read();
      if (ticket !== requested) { await reader.cancel(); return; }
      if (done) break;
      const lines = (rest+value).split('\\n');
      rest = lines.pop();
      for (const line of lines) if(line) events.push(JSON.parse(line));
    }
    if (rest) events.push(JSON.parse(rest));
""" + hw[end:]
        if not hide_pe:
            hw = (hw.replace('<div class="legend" id="legend"></div>',
                             '<div class="legend" id="legend"></div>'+notice)
                  .replace('meta.paths[path]+\' · \'+meta.ops[op]+\' · 事件 #\'+id,',
                           'meta.paths[path]+\' · \'+meta.ops[op]+'
                           '(id < 0 ? \' · 模型分片，整核事件 #\'+Math.floor((-1-id)/4) : \' · 事件 #\'+id),'))
        hw = (hw.replace('· Matmul 分块硬件泳道','· SSM Vector 校准硬件泳道')
              .replace("    ' B　'+flops.toLocaleString()+' FLOPs　依赖 '+(deps.length?",
                       "    ' B　'+flops.toLocaleString()+"
                       "(/\\.(fp4_unpack_scale|fp4_to_fp8|swiglu_mxfp8_pack|kv_unpack_scale)$/.test(meta.ops[op]) ? ' 估算 Vec 操作　' : ' FLOPs　')+"
                       "'依赖 '+(deps.length?"))
    if fp8:
        hw = expert_view(hw)
    (run/'resource_timeline.html').write_text(hw.replace('__BLOBS__','\n'.join(data)))
    print(f'{run}: {len(events)} phases, {sum(meta["layer_events"]):,} resource events')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--templates',type=Path,required=True)
    parser.add_argument('--hide-pe',action='store_true',help='Show only whole-core compute tracks')
    args=parser.parse_args()
    render(args.run.resolve(),args.templates.resolve(),hide_pe=args.hide_pe)
