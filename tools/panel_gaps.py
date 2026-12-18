"""Measure idle intervals between consecutive same-projection Cube operations.

Only actual time neighbours within one layer on the same PE count. Classify
the part before FrontEnd readiness by the last visible input, not by the
submission order. This is a local wait diagnostic, not end-to-end attribution.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path


PROJECTIONS = tuple('expert.' + name for name in ('gate', 'up', 'down'))
BASE = 1 << 48


def summarize(lanes, issues, inputs):
    stats = {p: Counter() for p in PROJECTIONS}
    for lane in lanes.values():
        prev_end, prev_op = 0, None
        for start, end, op, issue in sorted(lane):
            if start < prev_end or end <= start:
                raise ValueError('Invalid Cube interval or overlapping reservations')
            if op is not None:
                row = stats[op]
                row['busy'] += end-start
                row['calls'] += 1
                if op == prev_op:
                    ready, deps = issues[issue]
                    if ready > start:
                        raise ValueError('Cube began before issue was ready')
                    edge = max(ready, prev_end)
                    row['adjacent'] += 1
                    row['gap'] += start-prev_end
                    row['issue_to_cube'] += start-edge
                    if edge > prev_end:
                        latest = {inputs[d][1] for d in deps if d in inputs and inputs[d][0] == ready}
                        reason = next(iter(latest)) if len(latest)==1 else 'tied' if latest else 'other'
                        row[reason] += edge-prev_end
            prev_end, prev_op = end, op
    return stats


def layer_gaps(job):
    root, layer = job
    manifest = json.loads((root/'manifest.json').read_bytes())
    cubes = {i for i,p in enumerate(manifest['paths']) if p.endswith('/Cube')}
    targets = {p+'.panel_accumulate':p for p in PROJECTIONS}
    sources = {p+'.'+suffix:reason for p in PROJECTIONS for suffix,reason in
               [('panel_a_read','activation'), ('panel_b_ready','weight'),
                ('output_write','writeback'), ('panel_accumulate.TLSU.Store','accumulator'),
                ('m16_acc_write','tail'), ('m16_partial_write','tail')]}
    rows = defaultdict(list)
    issues, inputs = {}, {}
    count = 0
    with gzip.open(root/f'layer_{layer}.jsonl.gz','rb') as data:
        for line in data:
            pid,start,end,ready,op,eid,_,_,deps = json.loads(line)
            name = manifest['ops'][op]
            count += 1
            if pid in cubes:
                # core.emit assigns the FrontEnd the base ID of the PE bundle.
                rows[pid].append((start,end,targets.get(name),eid-(eid-BASE)%32))
            elif name in sources:
                inputs[eid] = (end,sources[name])
            elif name.endswith('.panel_accumulate.FrontEnd'):
                issues[eid] = ready,deps
    if count != manifest['layer_events'][layer]:
        raise ValueError('Truncated capture')
    return summarize(rows,issues,inputs)


def analyze(run, workers):
    root = run/'front5_resource_capture'
    manifest = json.loads((root/'manifest.json').read_bytes())
    digest = hashlib.sha256((run/'summary.json').read_bytes()).hexdigest()
    if manifest['reference_sha256'] != digest or len(manifest['layer_events']) != 5:
        raise ValueError('Expected a matching five-layer capture')
    with ProcessPoolExecutor(workers) as pool:
        layers = list(pool.map(layer_gaps, [(root,i) for i in range(5)]))
    total = {p:sum((r[p] for r in layers), Counter()) for p in PROJECTIONS}
    return dict(summary_sha256=digest, scope=manifest['scope'],
                units='sum of PE ticks except calls and adjacent, 66000 ticks/us',
                attribution='last visible direct operand until issue ready, then issue to Cube start',
                total=total, layers=layers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1,6), default=3)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run,args.workers), indent=2))
