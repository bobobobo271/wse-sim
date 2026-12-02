"""Measure a standalone bundle replay using Python's portable resource API.

This avoids macOS time -l's restricted kern.clockrate sysctl. The runtime root
can select a frozen implementation; it is imported before the public CLI.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import runpy
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    runtime = args.runtime_root.resolve() if args.runtime_root else project
    sys.path.insert(0, str(runtime))
    from fast_runtime import driver, engine, record

    paths = (Path(module.__file__).resolve() for module in (driver, engine, record))
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    args.output.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        str(project / "tools/run_decode.py"),
        "simulate",
        "--backend",
        "event-cost",
        "--bundle",
        str(args.bundle.resolve()),
        "--output",
        str(args.output.resolve()),
    ]
    start = time.perf_counter()
    runpy.run_path(sys.argv[0], run_name="__main__")
    elapsed = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {
        "wall_seconds": elapsed,
        "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "user_seconds": usage.ru_utime,
        "system_seconds": usage.ru_stime,
        "runtime_sha256": provenance,
        "bundle_manifest_sha256": hashlib.sha256(
            (args.bundle / "index.sha256.json").read_bytes()
        ).hexdigest(),
        "scope": "whole standalone process peak RSS; CLI load/simulate timings reported separately; no render",
    }
    (args.output / "replay_host_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
