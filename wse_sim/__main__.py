"""Run the calibrated no-HBM EP64 batch-64 decode simulation."""
import argparse
import gc
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['full', 'front5', 'analyze'],
                        help='full step, standalone target prefix, or recheck an existing run')
    parser.add_argument('--output', type=Path, required=True, help='run directory')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions must be enabled for timing checks')
    output = args.output.resolve()
    if args.mode != 'analyze':
        os.environ.update(WSE_NATIVE_SCHEDULER='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        gc.set_threshold(50000, 50, 100)
        from .config import source_hashes, workload
        from .decode import run_front5, run_full_step

        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error('Use an empty output directory for a new run')
        output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        full = args.mode == 'full'
        w, h, raw = workload(full, output)
        hashes = source_hashes()
        if full:
            run_full_step(w, h, raw, output, True, hashes, started)
        else:
            run_front5(w, h, raw, output, hashes, started)
        del w

    import json
    from .audit import audit
    from .render import render
    from .report import report

    result = json.loads((output / 'summary.json').read_bytes())
    if result.get('full_step'):
        report(output)
    render(output, Path(__file__).resolve().parent / 'templates')
    audit(output)
    print(f"{result['model_ticks'] / 66e6:.6f} ms · {output}")


if __name__ == '__main__':
    main()
