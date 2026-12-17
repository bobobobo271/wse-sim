"""Compare complete no-HBM runs including the decompressed Card 0 event streams."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def fingerprint(run):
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
    return result, manifest, streams, placement, elapsed, digest


def compare(reference, candidate):
    a, ma, sa, pa, ta, ha = fingerprint(reference)
    b, mb, sb, pb, tb, hb = fingerprint(candidate)
    changed = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
    mismatch = [i for i in range(5) if sa[i] != sb[i]]
    return dict(passed=not changed and not mismatch and ma == mb and pa == pb,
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
    args = parser.parse_args()
    report = compare(args.reference,args.candidate)
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['passed'] else 1)
