"""Prepare the verified B64 views and their source records for a Git commit."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path('snapshot/ep64-b64/latest')
VIEWS = ('front5_timeline.html', 'resource_timeline.html')


def prepare(run):
    summary = (run/'summary.json').read_bytes()
    digest = hashlib.sha256(summary).hexdigest()
    result = json.loads(summary)
    verification = json.loads((run/'verification.json').read_bytes())
    comparison = json.loads((run/'comparison.json').read_bytes())
    capture = run/'front5_resource_capture/manifest.json'
    manifest = json.loads(capture.read_bytes())
    if (not result.get('full_step') or result.get('b_per_rank') != 64
            or not verification.get('passed')
            or verification['summary_sha256'] != digest
            or comparison['summary_sha256'] != digest
            or manifest['reference_sha256'] != digest
            or len(manifest['layer_events']) != 5 or not all(manifest['layer_events'])):
        raise ValueError('Select a verified full B64 step with all five captured layers')

    views = {name: (run/name).read_text() for name in VIEWS}
    if any(digest not in html for html in views.values()):
        raise ValueError('Both HTML views must come from the selected run')
    report = (run/'comparison.zh.md').read_text()
    for name in VIEWS:
        report = report.replace(f']({name})', f'](../../../{name})')

    target = ROOT/SNAPSHOT
    target.mkdir(parents=True, exist_ok=True)
    for name in ('summary.json', 'comparison.json', 'verification.json'):
        shutil.copyfile(run/name, target/name)
    shutil.copyfile(capture, target/'manifest.json')
    (target/'comparison.zh.md').write_text(report)
    for name, html in views.items():
        html = html.replace('href="summary.json"', f'href="{SNAPSHOT}/summary.json"')
        html = html.replace('href="front5_resource_capture/manifest.json"',
                            f'href="{SNAPSHOT}/manifest.json"')
        (ROOT/name).write_text(html)
    print(f'Prepared both B64 views for {digest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    prepare(parser.parse_args().run)
