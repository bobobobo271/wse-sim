#!/usr/bin/env python3
"""Actual SSM argmax: tail padding, checkpoint vocabulary, cross-group ties.

Seed1017 gives finite nonzero FP32 logits. Equal maxima at255/256/last require
the exact INT32 token255. This is a token-selection operator test, not decode.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate
from token_graph import append_argmax
from quant_graph import cast


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--binary", type=Path)
    p.add_argument("--stage", choices=("all", "export", "run", "verify"), default="all")
    a = p.parse_args()
    bundle = a.output / "bundle"
    counts = (513, 129280)
    if a.stage in ("all", "export"):
        rng = np.random.default_rng(1017)
        s, data, expected = Source(), {}, []
        output = s.param("output_buffer", (2, 1))
        data[output] = np.zeros((2, 1), np.float32)
        for row, count in enumerate(counts):
            name = "vocab" + str(count)
            value = rng.integers(-65536, 65536, (1, count)).astype(np.float32) / 1024
            value[0, [255, 256, count - 1]] = 128.0
            data[name] = value
            s.param(name, (1, count))
            token = append_argmax(s, name + "_token", name, count)
            fp = cast(s, name + "_result", token, "FP32")
            output = s.op(
                "result" + str(row), f"pl.assemble({output}, {fp}, [{row}, 0])", (2, 1)
            )
            expected.append(int(np.argmax(value)))
        data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
        source = s.render(output, "LinearTokenArgmax")
        GraphLowering(pl.parse_program(source), a.ssm, data, bundle / "core0").lower()
        (bundle / "core0/source.py").write_text(source)
        (bundle / "core0/expected.bin").write_bytes(np.array(expected, "<f4").tobytes())
        (bundle / "runtime.txt").write_text(
            "scope token_argmax_operator\nmax_cycles 12000000\ntick_limit 480000001\nabsolute_tolerance 0\nrelative_tolerance 0\n"
        )
        (bundle / "decision.json").write_text(
            json.dumps(
                {
                    "precision": "mixed diagnostic",
                    "operator_precision": "FP32 logits, INT32 token",
                    "model_acceptance": False,
                    "counts": counts,
                    "seed": 1017,
                    "expected": expected,
                    "tie_break": "lowest token ID",
                    "finite_logits_required": True,
                },
                indent=2,
            )
            + "\n"
        )
        (bundle / "hashes.json").write_text(
            json.dumps(
                {
                    str(f.relative_to(bundle)): hashlib.sha256(
                        f.read_bytes()
                    ).hexdigest()
                    for f in sorted(bundle.rglob("*"))
                    if f.is_file()
                },
                indent=2,
            )
            + "\n"
        )
        validate(bundle)
    if a.stage == "export":
        return
    run = {}
    if a.stage != "verify":
        binary = a.binary or a.ssm / "bin/wse_ssm_probe_shared_checked"
        cmd = [str(binary), str(bundle), str(a.output / "execution"), "660", "4", "1"]
        start = time.monotonic()
        with (a.output / "run.log").open("w") as log:
            completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        run = {
            "argv": cmd,
            "returncode": completed.returncode,
            "host_run_seconds": time.monotonic() - start,
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        }
        (a.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    values = {}
    for count in counts:
        path = a.output / f"execution.core0.tensor_vocab{count}_token.bin"
        values[str(count)] = int(np.fromfile(path, "<i4")[0]) if path.exists() else None
    summary_path = a.output / "execution.summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    passed = (
        all(v == 255 for v in values.values())
        and summary.get("numeric_equal", False)
        and run.get("returncode", 0) == 0
    )
    report = {
        "passed": passed,
        "scope": "token selection only",
        "actual_tokens": values,
        "expected_token": 255,
        "integer_tolerance": 0,
        "seed": 1017,
        "summary": summary,
        "run": run,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
