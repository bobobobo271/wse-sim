#!/usr/bin/env python3
"""Build and time the actual SSM wait class against two header revisions.

Uses the configured SSM compiler/flags/full link closure. Original, deadline
(single advance), and deadline (jump) get one warmup followed by alternating
paired samples. Only the component loop is timed; compare payload identity,
completion order/times, and finite-slot retention before reporting speedup.
The --baseline-header must be captured before changing that component.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shlex
import statistics
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--baseline-header", type=Path, required=True)
    p.add_argument("--candidate-header", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batches", type=int, default=1000000)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    build = a.ssm.resolve() / "build"
    flags = {
        k: shlex.split(v)
        for k, v in (
            line.split(" = ", 1)
            for line in (build / "TimingSim/CMakeFiles/model_lib.dir/flags.make")
            .read_text()
            .splitlines()
            if " = " in line
        )
    }
    link = shlex.split((build / "CMakeFiles/wse_ssm_probe.dir/link.txt").read_text())
    if sum(x.endswith(".o") for x in link) != 1:
        raise ValueError("unexpected probe object list")
    commands, hashes = [], {}
    for name, header in [
        ("original", a.baseline_header),
        ("deadline", a.candidate_header),
    ]:
        header = header.resolve()
        hashes[str(header)] = hashlib.sha256(header.read_bytes()).hexdigest()
        obj, binary = a.output / (name + ".o"), a.output / name
        cmd = (
            [link[0]]
            + flags["CXX_DEFINES"]
            + flags["CXX_INCLUDES"]
            + flags["CXX_FLAGS"]
        )
        cmd += ['-DWSE_WAIT_PIPE_HEADER="' + str(header) + '"']
        if name == "deadline":
            cmd += ["-DWSE_EVENT_PIPE"]
        cmd += ["-c", str(a.source.resolve()), "-o", str(obj)]
        commands.append(cmd)
        subprocess.run(cmd, cwd=build, check=True)
        cmd = [str(obj) if word.endswith(".o") else word for word in link]
        cmd[cmd.index("-o") + 1] = str(binary)
        commands.append(cmd)
        subprocess.run(cmd, cwd=build, check=True)
        if platform.system() == "Darwin":
            subprocess.run(["codesign", "-f", "-s", "-", str(binary)], check=True)
        hashes[str(binary)] = hashlib.sha256(binary.read_bytes()).hexdigest()
    hashes[str(a.source.resolve())] = hashlib.sha256(a.source.read_bytes()).hexdigest()
    (a.output / "build.json").write_text(
        json.dumps({"commands": commands, "sha256": hashes}, indent=2) + "\n"
    )
    modes = [("original", []), ("deadline", []), ("jump", ["jump"])]
    rows, golden = [], None
    for repetition in range(-1, a.repeats):
        for mode, args in modes if repetition % 2 else list(reversed(modes)):
            binary = a.output / ("original" if mode == "original" else "deadline")
            cmd = [str(binary), str(a.batches)] + args
            v = json.loads(subprocess.check_output(cmd))
            key = {k: v[k] for k in ["checksum", "pop_count", "model_advances"]}
            if golden is None:
                golden = key
            if key != golden:
                raise AssertionError(f"component event mismatch: {mode}")
            rows.append(dict(mode=mode, repetition=repetition, argv=cmd, **v))
            (a.output / "samples.json").write_text(json.dumps(rows, indent=2) + "\n")
    medians = {
        m: statistics.median(
            r["host_seconds"] for r in rows if r["mode"] == m and r["repetition"] >= 0
        )
        for m, _ in modes
    }
    result = {
        "passed": True,
        "conditions": __doc__,
        "canonical": golden,
        "median_seconds": medians,
        "speedup": {m: medians["original"] / v for m, v in medians.items()},
        "records": rows,
    }
    (a.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
