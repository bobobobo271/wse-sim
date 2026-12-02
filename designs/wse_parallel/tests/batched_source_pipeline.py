#!/usr/bin/env python3
"""B8 concurrent request-owner layer 2 integration, not full decode acceptance.

Eight independent nonzero residuals use the same synthetic model weights.
Each request owns its attention/KV on card ID; routed weights have one backing
per expert, expert_id % 8. Real PyPTO statements are interleaved before lowering
so the eight owner streams can run concurrently in one native coupled system.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate
from source_layer_pipeline import make_case
from layer_pipeline import export as layer_case
from partition_graph import export as partition
from attention_pipeline import verify_outputs


def export(a):
    s = Source()
    data, oracle, shared, statements, checks, records = {}, {}, {}, [], [], []
    outputs = []
    rng = np.random.default_rng(a.seed + 123)
    for request in range(8):
        extra, reference, source, selected = make_case(
            a.seed, a.quantized_moe, return_builder=True
        )
        residual = rng.integers(-15, 16, (4, 32)).astype(np.float32) / 32
        values, expected, experts, fragment = layer_case(
            None,
            a.ssm,
            seed=a.seed,
            layer_id=2,
            extra_data=extra,
            reference_fn=reference,
            source_fn=source,
            initial_hidden=residual,
            return_case=True,
            quantized_moe=a.quantized_moe,
        )
        bindings = {}
        for declaration in fragment.params:
            name = declaration.split(":", 1)[0]
            if re.fullmatch(r"expert\d+_w[123](?:_packed|_scales)?", name):
                if name in shared:
                    bindings[name] = shared[name]
                    old, new = data[shared[name]], values[name]
                    if isinstance(old, bytes):
                        assert old == new, "request changed shared expert backing"
                    else:
                        assert np.array_equal(
                            old, new
                        ), "request changed expert weights"
        begin = len(s.lines)
        names = s.import_fragment(fragment, f"request{request}_layer2_", bindings)
        statements.append(s.lines[begin:])
        del s.lines[begin:]
        for declaration in fragment.params:
            name = declaration.split(":", 1)[0]
            if name not in bindings and name not in fragment.constants:
                data[names[name]] = values[name]
                if re.fullmatch(r"expert\d+_w[123](?:_packed|_scales)?", name):
                    shared[name] = names[name]
        for name, value in expected.items():
            oracle[names[name]] = value
        checks.extend(
            [
                {"tensor": names["router_ranks"], "producer": names["routing_weights"]},
                {"tensor": names["index_ranks"], "producer": names["index_ranks"]},
            ]
        )
        outputs.append(names["layer_output"])
        records.append(
            {
                "request_id": request,
                "owner_card": request,
                "experts": experts,
                "selected_kv": list(selected),
                "position": 127,
                "kv_source": 2,
                "version_after": 128,
            }
        )
    s.lines = [
        line
        for group in itertools.zip_longest(*statements)
        for line in group
        if line is not None
    ]
    combined = s.param("batch_output_buffer", (8, 132))
    data[combined] = np.zeros((8, 132), np.float32)
    for request, value in enumerate(outputs):
        combined = s.op(
            f"batch_output_{request}",
            f"pl.assemble({combined}, {value}, [{request}, 0])",
            (8, 132),
        )
    expected_output = np.concatenate([oracle[name] for name in outputs], axis=0)
    oracle[combined] = expected_output
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    code = s.render(combined, "BatchedSourceLayer")
    root = a.output / "frontend/bundle"
    core = root / "core0"
    GraphLowering(
        pl.parse_program(code),
        a.ssm,
        data,
        core,
        code_start=0x9000000,
        backing_bytes=256 << 20,
    ).lower()
    (root / "backing_bytes.txt").write_text(str(256 << 20) + "\n")
    (core / "source.py").write_text(code)
    (core / "expected.bin").write_bytes(expected_output.astype("<f4").tobytes())
    (root / "runtime.txt").write_text(
        "scope b8_source_layer2_diagnostic\nmax_cycles 16000000\n"
        "tick_limit 640000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    np.savez(root / "oracle.npz", **oracle)
    decision = {
        "precision": "mixed diagnostic",
        "model_acceptance": False,
        "seed": a.seed,
        "batch_size": 8,
        "context_len": 127,
        "layer": 2,
        "requests": records,
        "device_decision_checks": checks,
        "moe_precision": "packed quantized" if a.quantized_moe else "FP32",
        "shared_routed_weights": shared,
        "not_yet_covered": ["40-layer B8 decode", "full shape", "checkpoint precision"],
    }
    (root / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    (root / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(root.rglob("*"))
                if f.is_file()
            },
            indent=2,
        )
        + "\n"
    )
    validate(root)
    partition(root, a.output / "bundle", a.ssm)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--quantized-moe", action="store_true")
    p.add_argument("--stage", choices=("export", "run", "all"), default="all")
    a = p.parse_args()
    if a.stage != "run":
        export(a)
    if a.stage == "export":
        return
    command = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(a.output / "bundle"),
        str(a.output / "execution"),
        "660",
        "4",
        "8",
    ]
    with (a.output / "run.log").open("w") as log:
        done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    checks = verify_outputs(a.output) if done.returncode == 0 else {}
    report = {
        "pass": done.returncode == 0
        and bool(checks)
        and all(x["pass"] for x in checks.values()),
        "returncode": done.returncode,
        "argv": command,
        "checks": checks,
        "full_model_acceptance": False,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
