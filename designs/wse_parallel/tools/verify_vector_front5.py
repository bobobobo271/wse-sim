import argparse, base64, collections, gzip, hashlib, json, re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('baseline',type=Path)
parser.add_argument('run',type=Path)
a=parser.parse_args()
before,after=[json.loads((p/'summary.json').read_text()) for p in (a.baseline,a.run)]
assert before['hardware']=={k:v for k,v in after['hardware'].items() if k!='ssm_vector'}
assert before['reference_sha256']==after['reference_sha256']
assert before['pipeline']['contribution_rows']==after['pipeline']['contribution_rows']==5*64*256*6
assert before['memory']==after['memory']
assert after['all_services_drained']
for report in (before,after):
    assert collections.Counter((r['card'],r['layer'],r['name']) for r in report['phase_events']) == {
        (c,l,n):1 for c in range(64) for l in range(5)
        for n in ('Attention ready-to-complete','MoE ready-to-complete')
    }
    assert all(r['ready_tick']<r['complete_tick']<=report['model_ticks'] for r in report['phase_events'])
assert hashlib.sha256((a.run/'vector_probe.json').read_bytes()).hexdigest()==after['hardware']['ssm_vector']['probe_sha256']
html=(a.run/'resource_timeline.html').read_text()
embedded=dict(re.findall(r'<script id="blob-(\d+)" type="application/octet-stream">([^<]+)</script>',html))

def verify(directory, calibrated):
    capture=directory/'front5_resource_capture'
    meta=json.loads((capture/'manifest.json').read_text())
    assert hashlib.sha256((directory/'summary.json').read_bytes()).hexdigest()==meta['reference_sha256']
    results=[]
    for layer,n in enumerate(meta['layer_events']):
        shard=capture/f'layer_{layer}.jsonl.gz'
        if calibrated:
            assert base64.b64decode(embedded[str(layer)])==shard.read_bytes()
        info=collections.defaultdict(lambda:[0,0,0])
        physical=collections.defaultdict(list)
        parents={}
        workers=collections.defaultdict(list)
        vec='System/Cards/Card 0/Die 0/Core 0/Vec'
        count=0
        with gzip.open(shard,'rt') as f:
            for line in f:
                tr,s,t,r,op,e,b,w,deps=json.loads(line)
                name=meta['ops'][op]
                path=meta['paths'][tr]
                assert 0<=r<=s<t
                if path==vec:
                    key=('fp4' if name.endswith('.fp4_unpack_scale') else 'kv' if
                         name=='attention.kv_unpack_scale' else 'cast' if
                         name.endswith('.output_cast') else 'other')
                    v=info[key]; v[0]+=1;v[1]+=t-s;v[2]+=s-r
                if '/PE ' in path:
                    core,part=path.rsplit('/PE ',1)
                    parent,pe=divmod(-1-e,4)
                    assert pe==int(part.split('/')[0]) and b==w==0
                    workers[parent].append((core,s,t,r,op,tuple(deps),pe))
                elif calibrated and path.endswith('/Vec') and (
                        name.endswith(('.fp4_unpack_scale','.output_cast')) or
                        name=='attention.kv_unpack_scale'):
                    parents[e]=(path.removesuffix('/Vec'),s,t,r,op,tuple(deps))
                physical[tr].append((s,t))
                count+=1
        assert count==n
        assert all(all(prev[1]<=following[0] for prev,following in zip(spans,spans[1:]))
                   for spans in map(sorted,physical.values()))
        assert parents.keys()==workers.keys()
        for e, fragments in workers.items():
            c,s,t,r,op,deps=parents[e]
            assert len(fragments)==len({x[-1] for x in fragments}) and max(x[2] for x in fragments)==t
            assert all((c,s,r,op,deps)==(x[0],x[1],x[3],x[4],x[5]) and x[2]<=t for x in fragments)
        results.append(dict(physical_or_model_rows=count,worker_rows=sum(map(len,workers.values())),
                            core0={k:dict(events=v[0],busy_us=v[1]/66000,ready_queue_us=v[2]/66000)
                                   for k,v in info.items()}))
    return results

x,y=verify(a.baseline,False),verify(a.run,True)
def split(report):
    end=0; out=[]
    for l in report['layers']:
        out.append((l['end_tick']-end)/66e6);end=l['end_tick']
    return out
result=dict(baseline_layer_ms=split(before),calibrated_layer_ms=split(after),
            baseline_ms=before['model_ticks']/66e6,calibrated_ms=after['model_ticks']/66e6,
            baseline_host_s=before['host_seconds'],calibrated_host_s=after['host_seconds'],
            baseline_capture=x,calibrated_capture=y,calibration=after['hardware']['ssm_vector'],
            contributions=after['pipeline']['contribution_rows'],
            panel_pairs=[before['layers'][-1]['panel']['pairs'],after['layers'][-1]['panel']['pairs']])
(a.run/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if not k.endswith('capture')},indent=2))
