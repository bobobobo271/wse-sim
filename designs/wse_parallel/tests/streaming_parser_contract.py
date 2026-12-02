#!/usr/bin/env python3
"""Compare official text parsing with bounded-AST parsing on an actual model IR.

Same source, inputs and lowering configuration: require identical printed IR,
ELF and instruction/source mapping. The supplied origin must be a real bundle.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from pypto import ir, language as pl
from lower_graph import DTYPES, GraphLowering
from streaming_parser import parse_generated_program


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    source = (args.core / "source.py").read_text()
    graph = json.loads((args.core / "graph.json").read_text())
    tensors = {t["tensor_id"]: t for t in graph["tensors"]}
    files = {
        int(a): args.core / f
        for a, f in (
            line.split()
            for line in (args.core / "initial_memory.tsv").read_text().splitlines()
        )
    }
    outputs, timings = {}, {}
    for name, parse in (
        ("official", pl.parse_program),
        ("bounded_ast", parse_generated_program),
    ):
        start = time.monotonic()
        program = parse(source)
        timings[name] = {"host_parse_seconds": time.monotonic() - start}
        data = {}
        for parameter in program.get_function("kernel").params:
            tensor = tensors[parameter.name]
            size = (int(np.prod(tensor["shape"])) * DTYPES[tensor["dtype"]][1] + 7) // 8
            raw = files[tensor["address"]].read_bytes()[:size]
            data[parameter.name] = (
                np.frombuffer(raw, dtype="<f4").reshape(tensor["shape"])
                if tensor["dtype"] == "FP32"
                else raw
            )
        directory = args.output / name
        start = time.monotonic()
        GraphLowering(
            program,
            args.ssm,
            data,
            directory,
            code_start=graph["code_start"],
            backing_bytes=graph["backing_bytes"],
        ).lower()
        timings[name]["host_lower_seconds"] = time.monotonic() - start
        outputs[name] = {
            "printed_ir": hashlib.sha256(ir.python_print(program).encode()).hexdigest(),
            **{
                f: hashlib.sha256((directory / f).read_bytes()).hexdigest()
                for f in ("kernel.elf", "instructions.json", "graph.json")
            },
        }
    passed = outputs["official"] == outputs["bounded_ast"]
    report = {
        "passed": passed,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "hashes": outputs,
        "host_times": timings,
        "condition": __doc__,
    }
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
