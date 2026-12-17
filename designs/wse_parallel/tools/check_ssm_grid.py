"""Exhaustive M32 even-width acceptance, extending the frozen holdout checker."""
import argparse
import json
from pathlib import Path
from tools.check_ssm_ops import OPS, check


def main(root):
    runs = [json.loads((root / (label + '.json')).read_bytes())
            for label in ('fit', 'blind', 'final', 'accept', 'holdout')]
    runs.append(check(root, 'grid', [10, 18, 26, 34, 38, 42, 50, 54, 58, 66,
                                     74, 78, 86, 90, 98, 102, 110, 114, 122], [1, 2, 3, 4]))
    runs.append(check(root, 'extra', [8, 12, 24, 32, 48, 64], [2, 3]))
    assert len({d['binary'] for d in runs}) == 1
    expected = {(op, n, pes) for op in OPS for n in range(4, 129, 2) for pes in range(1, 5)}
    for d in runs:
        for row in d['rows']:
            expected.remove((row['op'], row['n'], row['pes']))
    assert not expected
    print('M32', sum(d['passed'] for d in runs), '/', sum(d['count'] for d in runs))
    if any(d['passed'] != d['count'] for d in runs):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
