"""Compare complete no-HBM runs including the decompressed Card 0 event streams."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def fingerprint(run, legacy=False):
    summary = (run / 'summary.json').read_bytes()
    result = json.loads(summary)
    capture = run / 'front5_resource_capture'
    manifest = json.loads((capture / 'manifest.json').read_bytes())
    digest = hashlib.sha256(summary).hexdigest()
    if manifest.pop('reference_sha256') != digest:
        raise ValueError(f'{run}: capture does not belong to this summary')
    if not result['all_services_drained'] or not result['hardware']['no_hbm']:
        raise ValueError(f'{run}: expected a drained no-HBM simulation')
    counts = manifest['layer_events']
    if len(counts) != 5 or not all(counts):
        raise ValueError(f'{run}: expected five nonempty capture files')
    streams = []
    for layer, count in enumerate(counts):
        sha = hashlib.sha256()
        rows = 0
        with gzip.open(capture / f'layer_{layer}.jsonl.gz','rb') as src:
            for chunk in iter(lambda: src.read(1 << 20), b''):
                sha.update(chunk)
                rows += chunk.count(b'\n')
        if rows != count:
            raise ValueError(f'{run}: expected {count} records for layer {layer}, got {rows}')
        streams.append(sha.hexdigest())
    placement = hashlib.sha256((run / 'sram_placement.json').read_bytes()).hexdigest()
    elapsed = result.pop('host_seconds')
    result.pop('source_sha256')
    # The input reference changed from a legacy bundle to model.json.
    # Always report both hashes. Only normalize known metadata in migration mode.
    if legacy:
        h = result['hardware']
        for key in ('hbm_ports', 'hbm_arbitration'):
            h['status'].pop(key, None)
        h.pop('hbm_ports_per_card', None)
        h.pop('hbm_pipeline_first_access', None)
        h['tile_source'] = h['tile_source'].split(' ')[-1]
        for old, new in {'moe_dispatch_pair_hbm': 'moe_dispatch_pair_reads', 'moe_dispatch_pair_store_hbm': 'moe_dispatch_pair_stores', 'moe_dispatch_four_way_hbm': 'moe_dispatch_four_way_reads'}.items():
            if old in h:
                h[new] = h.pop(old)
        for field in ('pipeline_stats', 'pipeline'):
            if field in result:
                result[field] = {k.replace('dispatch_hbm_', 'dispatch_backing_'): v
                                 for k, v in result[field].items()}
        if result.get('direct_hbm_stats') == result['no_hbm']['sram_backing']:
            for key in ('direct_hbm_stats', 'hbm_connectivity', 'hbm_service_policy'):
                result.pop(key, None)
    return result, manifest, streams, placement, elapsed, digest


def compare(reference, candidate, legacy=False):
    a, ma, sa, pa, ta, ha = fingerprint(reference, legacy)
    b, mb, sb, pb, tb, hb = fingerprint(candidate, legacy)
    refs = [r['reference_sha256'] for r in (a, b)]
    if legacy:
        expected = ['2cfbc8dcf4fe1c497d7d65f21f86fbfcfee609e2ea47d1a4ac82e204933cd341',
                    '2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809']
        if refs != expected:
            raise ValueError('Unknown migration inputs')
        b['reference_sha256'] = a['reference_sha256']
    changed = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
    mismatch = [i for i in range(5) if sa[i] != sb[i]]
    return dict(migration=legacy, input_hashes=refs, passed=not changed and not mismatch and ma == mb and pa == pb,
                changed_summary_fields=changed, ignored_summary_fields=['host_seconds','source_sha256'],
                manifest_match=ma == mb, placement_match=pa == pb, changed_trace_layers=mismatch,
                reference_summary_sha256=ha, candidate_summary_sha256=hb,
                reference_seconds=ta, candidate_seconds=tb, speedup=ta/tb,
                events=b['events'], model_ticks=b['model_ticks'], model_ms=b['model_ticks']/66e6,
                stages=len(b.get('stage_boundaries',b['layers'])),
                captured_rows=mb['layer_events'], trace_sha256=sb)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('--from-d7f4699', action='store_true', help='normalize only the published pre-release metadata')
    args = parser.parse_args()
    report = compare(args.reference,args.candidate,args.from_d7f4699)
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['passed'] else 1)
