"""Verify that host instrumentation preserves native execution and event order."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from fast_runtime.driver import sha, write


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    command = read(args.validation)["native_command"]
    args.output.mkdir(parents=True, exist_ok=True)
    expected = read(Path(command[2] + ".summary.json"))
    baseline = None
    results = []
    for name, binary, profile in (
        ("baseline", command[0], False),
        ("disabled", str(args.binary.resolve()), False),
        ("enabled", str(args.binary.resolve()), True),
    ):
        stem = args.output / name
        argv = [binary, command[1], str(stem), *command[3:]]
        env = dict(os.environ)
        env.pop("WSE_PROBE_HOST_BY_OP", None)
        env.pop("WSE_PROBE_DISABLE_SYSTEM_TRACE", None)
        if profile:
            env["WSE_PROBE_HOST_BY_OP"] = "1"
        with stem.with_suffix(".log").open("w") as stream:
            subprocess.run(
                argv, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
            )
        summary = read(stem.with_suffix(".summary.json"))
        if summary != expected:
            raise ValueError("instrumentation changed native completion or results")
        outputs = {
            path.name.removeprefix(name): sha(path)
            for path in args.output.glob(name + ".core*.bin")
        }
        hashes = {
            suffix: sha(stem.with_suffix(suffix))
            for suffix in (".events.jsonl", ".core_config.json")
        }
        identity = {"outputs": outputs, "trace_and_config": hashes}
        if baseline is None:
            baseline = identity
        if not outputs or identity != baseline:
            raise ValueError("instrumentation changed output bytes or ordered events")
        if profile:
            meters = read(stem.with_suffix(".host_profile.json"))["rows"]
            for core in summary["cores"]:
                rows = [r for r in meters if r["core"] == core["id"]]
                for field in ("work_calls", "xfer_calls"):
                    if sum(r[field] for r in rows) != core["cycles"]:
                        raise ValueError("host profile lost or duplicated a core edge")
        results.append({"mode": name, "command": argv, **identity})
    write(
        args.output / "validation.json",
        {
            "passed": True,
            "conditions": read(args.validation),
            "checks": [
                "identical numeric outputs",
                "identical retired statistics and drain",
                "byte-identical ordered native events",
                "each core edge counted exactly once",
            ],
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
