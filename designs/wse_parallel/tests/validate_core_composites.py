"""Run every production mHC placement and uninterrupted Engram band reference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "score", "all"))
    for name in ("ssm", "binary", "output", "decode-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument(
        "--case",
        choices=("b1", "b8"),
        action="append",
        help="score selected decode cases",
    )
    args = parser.parse_args()
    tests = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=True)

    def run(command, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as stream:
            stream.write(shlex.join(map(str, command)) + "\n")
            stream.flush()
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)

    if args.mode in ("native", "all"):
        tasks = [
            (
                tests / "mhc_composite_pipeline.py",
                args.output / "mhc" / "lane72-cal",
                ["--first-lane", "72", "--seed", "1017", "--latency", "660"],
            )
        ]
        tasks.append(
            (
                tests / "mhc_composite_pipeline.py",
                args.output / "mhc" / "lane72-unseen",
                ["--first-lane", "72", "--seed", "1087", "--latency", "1320"],
            )
        )
        for lane in (72, 123, 1, 128, 134, 127, 117, 124, 114, 135, 125, 129, 119):
            controls = [("input", 660)]
            if lane in (72, 123):
                controls.append(("response", 1320))
            for tag, latency in controls:
                directory = args.output / "mhc" / f"lane{lane}-{tag}"
                tasks.append(
                    (
                        tests / "mhc_composite_pipeline.py",
                        directory,
                        ["--first-lane", str(lane), "--latency", str(latency)],
                    )
                )
        for panels in (5, 6):
            for tag, latency in (("input", 660), ("response", 1320)):
                directory = args.output / "engram" / f"band{panels}-{tag}"
                tasks.append(
                    (
                        tests / "engram_band_pipeline.py",
                        directory,
                        ["--panels", str(panels), "--latency", str(latency)],
                    )
                )
        for panels, tag, seed, latency in (
            (6, "cal", 1017, 660),
            (5, "unseen", 1087, 1320),
        ):
            tasks.append(
                (
                    tests / "engram_band_pipeline.py",
                    args.output / "engram" / f"band{panels}-{tag}",
                    [
                        "--panels",
                        str(panels),
                        "--seed",
                        str(seed),
                        "--latency",
                        str(latency),
                    ],
                )
            )

        def execute(task):
            script, directory, fields = task
            if (directory / "validation.json").exists():
                # score independently revalidates provenance, outputs and events.
                return str(directory)
            if directory.exists():
                raise FileExistsError(
                    f"reference is incomplete or still running: {directory}; "
                    "preserve its files and use a fresh output directory"
                )
            command = [
                sys.executable,
                str(script),
                "--ssm",
                str(args.ssm),
                "--binary",
                str(args.binary),
                "--output",
                str(directory),
                *fields,
            ]
            print("RUN", directory, flush=True)
            run(command, directory.with_suffix(".log"))
            print("PASS", directory, flush=True)
            return str(directory)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(execute, tasks))
        (args.output / "native_runs.json").write_text(
            json.dumps({"completed": results, "jobs": args.jobs}, indent=2) + "\n"
        )
    if args.mode in ("score", "all"):
        for case in args.case or ("b1", "b8"):
            root = args.decode_root
            bundle = root / f"{case}-final/bundle"
            evidence = []
            for name in ("mhc", "engram"):
                prefix = "mhc_composite" if name == "mhc" else "engram_band"
                output = args.output / f"{name}-{case}"
                # Large B8 plans use bounded batch GC policy, as the decode CLI.
                command = [
                    sys.executable,
                    "-c",
                    "import gc,runpy,sys;gc.disable();p=sys.argv.pop(1);runpy.run_path(p,run_name='__main__')",
                    str(tests / (prefix + "_accuracy.py")),
                    "--bundle",
                    str(bundle),
                    "--references",
                    str(args.output / name),
                    "--output",
                    str(output),
                ]
                run(command, args.output / f"{name}-{case}.log")
                evidence.append(output / (prefix + "_accuracy.json"))
            previous = json.loads(
                (root / f"inventory-{case}/operator_inventory.json").read_text()
            )
            command = shlex.split(previous["offline_report_reproduction"])
            command[0] = sys.executable
            command[command.index("--output") + 1] = str(
                args.output / f"inventory-{case}"
            )
            for path in evidence:
                command.extend(("--evidence", str(path)))
            run(
                [
                    sys.executable,
                    "-c",
                    "import gc,runpy,sys;gc.disable();p=sys.argv.pop(1);runpy.run_path(p,run_name='__main__')",
                    *command[1:],
                ],
                args.output / f"inventory-{case}.log",
            )
            run(
                [
                    sys.executable,
                    str(tests.parent / "tools/render_core_accuracy.py"),
                    "--inventory",
                    str(args.output / f"inventory-{case}/operator_inventory.json"),
                    "--output",
                    str(args.output / f"inventory-{case}/accuracy_report.html"),
                ],
                args.output / f"render-{case}.log",
            )


if __name__ == "__main__":
    # PYTHONPATH is supplied by the repository's pinned toolchain entrypoint.
    if "PYTHONPATH" not in os.environ:
        raise SystemExit(
            "set PYTHONPATH to pypto/python and the WSE frontend/kernels/tests/tools directories"
        )
    main()
