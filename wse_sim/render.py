"""Render the two offline timelines for a calibrated no-HBM run."""
import base64
from collections import Counter
import hashlib
import json


def render(run, templates):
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
    h = summary['hardware']
    if not (h.get('no_hbm') and h.get('pe_model') == 'ssm'
            and h.get('interdie_topology') == 'direct_full_mesh' and h.get('routed_expert_fp8')):
        raise ValueError('Timeline requires the calibrated no-HBM four-PE profile')
    label = '整步' if full_step else '前五层'
    origin = '完整 Decode 步的开始' if full_step else '主干第 0 层运行开始'
    phase = (templates / 'phase.html').read_text()
    phase = (phase.replace('__STEP__', f"{label} {summary['model_ticks']/66e6:.3f} ms")
             .replace('__ORIGIN__', origin).replace('__HASH__', digest)
             .replace('__DATA__', json.dumps(events, separators=(',', ':'))))
    (run / 'front5_timeline.html').write_text(phase)

    # Only Card 0's first Engram layer is covered by the hardware view.
    host = summary['no_hbm']
    requests = [row for row in host['host_requests']
                if row['card'] == 0 and row.get('engram_layer', 1) == 1]
    meta['ssd_requests'] = {str(row['query_first']): row for row in requests
                            if row['op'] == 'engram.lookup'}
    meta['kv_restores'] = [row for row in requests if row['op'] == 'kv.l2_prefix_restore']
    meta['engram_hot_waves'] = [row for row in host.get('engram_hot_waves', ())
                                if row['card'] == 0 and row.get('engram_layer', 1) == 1]
    hw = (templates / 'resource.html').read_text()
    hw = hw.replace('__ORIGIN__', '完整 Decode 开始' if full_step else origin)
    hw = hw.replace('__META__', json.dumps(meta, ensure_ascii=False).replace('<', '\\u003c'))
    before, after = hw.split('__BLOBS__')
    # Stream one compressed layer at a time instead of joining all five in memory.
    with (run / 'resource_timeline.html').open('w', encoding='utf-8') as page:
        page.write(before)
        for layer in range(5):
            if layer:
                page.write('\n')
            page.write(f'<script id="blob-{layer}" type="application/octet-stream">')
            with (capture / f'layer_{layer}.jsonl.gz').open('rb') as stream:
                while chunk := stream.read(3 * 1024 * 1024):
                    page.write(base64.b64encode(chunk).decode('ascii'))
            page.write('</script>')
        page.write(after)
    print(f'{run}: {len(events)} phases, {sum(meta["layer_events"]):,} resource events')
