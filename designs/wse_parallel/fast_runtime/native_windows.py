"""Record the native single-thread WSE windows used by reference_windows."""

import argparse
import json
import subprocess
from pathlib import Path


def run(runner, out):
    out.mkdir(parents=True, exist_ok=True)
    for payload in (52052, 520052):
        for sources in ([0], [0, 2]):
            stem = f"{len(sources)}src-{payload}"
            path = out / (stem + ".txt")
            path.write_text(
                f"1 3 1 {len(sources)}\n"
                + "".join(
                    f"{i} {src} {payload} 1 1\n1\n{src} 1\n"
                    for i, src in enumerate(sources)
                )
            )
            command = [str(runner), str(path), "0", "batch", "no-trace"]
            runs = [json.loads(subprocess.check_output(command)) for _ in range(4)]
            (out / (stem + ".json")).write_text(
                json.dumps(
                    {"command": command, "warmup": runs[0], "samples": runs[1:]},
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.runner.resolve(), args.output)
