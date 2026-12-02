"""Verify generated artifacts using official Trace Processor CLI, no RPC server."""
from pathlib import Path
import csv,hashlib,io,json,subprocess,time

SQL="""
SELECT 'slices' AS check_name, COUNT(*) AS value FROM slice
UNION ALL SELECT 'negative_durations',COUNT(*) FROM slice WHERE dur<0
UNION ALL SELECT 'flows',COUNT(*) FROM flow
UNION ALL SELECT 'cards',COUNT(*) FROM track WHERE name GLOB 'Card [0-9]*'
UNION ALL SELECT 'dies',COUNT(*) FROM track WHERE name GLOB 'Die [0-9]*'
UNION ALL SELECT 'cores',COUNT(*) FROM track WHERE name GLOB 'Core [0-9]*'
UNION ALL SELECT 'cube_tracks',COUNT(*) FROM track WHERE name='Cube'
UNION ALL SELECT 'vec_tracks',COUNT(*) FROM track WHERE name='Vec'
UNION ALL SELECT 'bad_core_parents',COUNT(*) FROM track t LEFT JOIN track p ON t.parent_id=p.id WHERE t.name GLOB 'Core [0-9]*' AND (p.name NOT GLOB 'Die [0-9]*' OR p.id IS NULL)
UNION ALL SELECT 'bad_unit_parents',COUNT(*) FROM track t LEFT JOIN track p ON t.parent_id=p.id WHERE t.name IN ('Cube','Vec','MEM','SRAM') AND (p.name NOT GLOB 'Core [0-9]*' OR p.id IS NULL)
UNION ALL SELECT 'bad_card_parents',COUNT(*) FROM track t LEFT JOIN track p ON t.parent_id=p.id WHERE t.name GLOB 'Card [0-9]*' AND (p.name!='Cards' OR p.id IS NULL)
UNION ALL SELECT 'serial_overlap',COUNT(*) FROM (SELECT s.ts,LAG(s.ts+s.dur) OVER(PARTITION BY s.track_id ORDER BY s.ts,s.id) AS previous_end FROM slice s JOIN track t ON t.id=s.track_id WHERE s.dur>0 AND t.name!='System') WHERE ts<previous_end
UNION ALL SELECT 'iteration_duration_ns',dur FROM slice WHERE name='Speculative decode iteration'
UNION ALL SELECT 'parser_errors',COALESCE(SUM(value),0) FROM stats WHERE severity='error' AND value>0;
"""

def parse(path,binary):
    begin=time.perf_counter()
    result=subprocess.run([str(binary),'--full-sort',str(path),'-Q',SQL],capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr)
    stats={r['check_name']:int(r['value']) for r in csv.DictReader(io.StringIO(result.stdout))}
    return {'file':str(path),'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'checks':stats,'host_parse_seconds':time.perf_counter()-begin,'stdout':result.stdout,'stderr':result.stderr}

def verify(out):
    out=Path(out);binary=Path('.references/perfetto/trace_processor_shell').resolve()
    parsed={}
    for name in ['main','focus']:
        cached=out/f'perfetto_validation_{name}.json'
        path=out/'trace'/('wse_lite_decode.pftrace' if name=='main' else 'wse_lite_decode_focus.pftrace')
        if cached.exists():
            value=json.loads(cached.read_text())
            if value['sha256']!=hashlib.file_digest(path.open('rb'),'sha256').hexdigest():value=parse(path,binary)
        else:value=parse(path,binary)
        cached.write_text(json.dumps(value,indent=2));parsed[name]=value
    main,focus=parsed['main'],parsed['focus']
    m=json.loads((out/'trace/trace_manifest.json').read_text());c=main['checks']
    for k in ['negative_durations','bad_core_parents','bad_unit_parents','bad_card_parents','serial_overlap','parser_errors']:assert c[k]==0,(k,c[k])
    assert c['cards']==64 and c['dies']==256 and c['cores']==8704
    assert c['cube_tracks']==c['vec_tracks']==8704
    assert c['flows']>0 and abs(c['iteration_duration_ns']-m['T_step_ticks']/66)<1
    assert m['active_cores']==8704 and set(range(44)).issubset(m['layers'])
    rows=json.loads((out/'candidates.json').read_text())
    captured=json.loads((out/'trace/summary.json').read_text())
    same=[r for r in rows if r['batch_total']==captured['batch_total'] and r['ep']==captured['ep'] and r['optimized']==captured['optimized']]
    assert len(same)==1 and same[0]['model_ticks']==captured['model_ticks']
    assert same[0]['events']==captured['events']
    assert same[0]['workload_ledger']==captured['workload_ledger']
    assert same[0]['resource_stats_two_iterations']==captured['resource_stats_two_iterations']
    for r in rows:
        assert abs(r['Y_tokens_s_card']-r['X_tokens_s_user']*r['batch_total']/64)<1e-8
        assert r['memory']['within_capacity']
    (out/'verification.json').write_text(json.dumps({'passed':True,'trace_processor_version':subprocess.check_output([str(binary),'--version'],text=True).strip(),'all_candidates':len(rows),'capture_replay_exact':True,'native_checks':c},indent=2))
    print('Verified native hierarchy, intervals, flows, capacity and exact capture/summary replay.',flush=True)
