#!/usr/bin/env python3
"""B8 real 40-layer PyPTO composition with stable request owners and EP8.

Reduced shape, declared mixed precision. The independent functional programs
produce decisions; device gates check them before consuming routing or tokens.
Routed expert weights are shared across requests and steps at one address.
"""
import argparse
import itertools
import json
from pathlib import Path
import re
import subprocess
import time
from types import SimpleNamespace

import numpy as np
from reduced_decode_pipeline import functional_case, verify_execution
from packed_kv_pipeline import Source, GraphLowering
from partition_graph import export as partition
from streaming_parser import parse_generated_program
from artifact_io import digest as file_digest


def export(a):
    s = Source()
    data, oracle, shared = {}, {}, {}
    blocks, checks, layers, tokens, results, final_values = [], [], [], [], [], []
    for request in range(8):
        args = SimpleNamespace(**vars(a), initial_token=5 + request)
        f, values, expected, decisions, records, chosen, final, output = (
            functional_case(args)
        )
        bindings = {}
        for declaration in f.params:
            name = declaration.split(":", 1)[0]
            match = re.search(
                r"(?:^|_)layer(\d+)_expert(\d+)_(w[123](?:_packed|_scales)?)$", name
            )
            engram = re.search(
                r"(?:^|_)layer(\d+)_eg_(engram_table(?:_scales)?)$", name
            )
            if not match and not engram:
                continue
            key = (
                f"layer{match[1]}_expert{match[2]}_{match[3]}"
                if match
                else f"layer{engram[1]}_eg_{engram[2]}"
            )
            if key not in shared:
                dtype = re.search(r"pl\.(\w+)\]$", declaration)[1]
                s.param(key, f.shapes[name], dtype)
                data[key] = values[name]
                shared[key] = {
                    "owner_card": int(match[2]) % 8 if match else "row-sharded",
                    "shape": list(f.shapes[name]),
                    "dtype": dtype,
                }
            else:
                old, new = data[key], values[name]
                equal = (
                    old == new if isinstance(old, bytes) else np.array_equal(old, new)
                )
                if not equal:
                    raise ValueError("request/step changed shared model weight: " + key)
            bindings[name] = key
        begin = len(s.lines)
        names = s.import_fragment(f, f"request{request}_", bindings)
        blocks.append(s.lines[begin:])
        del s.lines[begin:]
        for declaration in f.params:
            name = declaration.split(":", 1)[0]
            if name not in bindings and name not in f.constants:
                data[names[name]] = values[name]
        oracle.update({names[name]: value for name, value in expected.items()})
        checks.extend(
            dict(
                check, tensor=names[check["tensor"]], producer=names[check["producer"]]
            )
            for check in decisions
        )
        layers.extend(
            dict(
                record,
                request_id=request,
                owner_card=request,
                output=names[record["output"]],
            )
            for record in records
        )
        tokens.append(chosen)
        results.append(names[output])
        final_values.append(final)
        print(
            json.dumps(
                {
                    "functional_request": request,
                    "layers": len(records),
                    "oracle_tokens": chosen,
                }
            ),
            flush=True,
        )
    s.lines = [
        line
        for group in itertools.zip_longest(*blocks)
        for line in group
        if line is not None
    ]
    result = s.param("final_buffer", (8, 64))
    data[result] = np.zeros((8, 64), np.float32)
    for request, value in enumerate(results):
        result = s.op(
            f"final_logits{request}",
            f"pl.assemble({result}, {value}, [{request}, 0])",
            (8, 64),
        )
    final = np.concatenate(final_values, axis=0)
    oracle[result] = final
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    source = s.render(result, "BatchedDecode40")
    bundle = a.output / "frontend/bundle"
    core = bundle / "core0"
    backing, code = (1536 << 20, 1024 << 20) if a.steps == 3 else (512 << 20, 384 << 20)
    if a.quantized_moe:
        backing, code = (8 << 30, 4 << 30) if a.steps == 3 else (2 << 30, 1536 << 20)
    elif a.packed_swa:
        backing, code = (
            (2 << 30, 1536 << 20) if a.steps == 3 else (1024 << 20, 768 << 20)
        )
    GraphLowering(
        parse_generated_program(source),
        a.ssm,
        data,
        core,
        code_start=code,
        backing_bytes=backing,
        observations=oracle.keys(),
    ).lower()
    (bundle / "backing_bytes.txt").write_text(str(backing) + "\n")
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(final.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope b8_reduced_40_layer_mixed_diagnostic\nmax_cycles 400000000\ntick_limit 16000000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    np.savez(bundle / "oracle.npz", **oracle)
    decision = {
        "precision": "mixed diagnostic",
        "model_acceptance": False,
        "mhc_post_semantics": "official-input-axis-reduction-v1",
        "seed": a.seed,
        "batch_size": 8,
        "intra_card_tp": getattr(a, "tensor_parallel", 1),
        "sram_placement": getattr(a, "sram_placement", "assigned-core"),
        "routed_expert_count": getattr(a, "experts", 16),
        "context_len": a.context_len,
        "decode_steps": a.steps,
        "layer": "all40",
        "layers": layers,
        "initial_tokens": list(range(5, 13)),
        "oracle_tokens": tokens,
        "request_owners": list(range(8)),
        "shared_routed_weights": {k: v for k, v in shared.items() if "_expert" in k},
        "shared_engram_tables": {k: v for k, v in shared.items() if "_eg_" in k},
        "device_decision_checks": checks,
        "swa_precision": (
            "packed FP8 + E8M0 per32" if a.packed_swa else "FP32 diagnostic"
        ),
        "moe_precision": (
            "FP4 routed / FP8 shared" if a.quantized_moe else "FP32 diagnostic"
        ),
        "mode": "functional_decision_replay_with_device_token_feedback",
        "not_yet_covered": [
            "full shape",
            "checkpoint precision",
            "136-core per-card mapping",
            "checkpoint prefill",
        ],
    }
    (bundle / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(bundle)): file_digest(f)
                for f in sorted(bundle.rglob("*"))
                if f.is_file()
            },
            indent=2,
        )
        + "\n"
    )
    # partition() validates the complete origin before copying or mapping it.
    partition(bundle, a.output / "bundle", a.ssm)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--context-len", type=int, default=127)
    p.add_argument("--steps", type=int, choices=(1, 3), default=3)
    p.add_argument("--quantized-moe", action="store_true")
    p.add_argument("--packed-swa", action="store_true")
    p.add_argument("--tensor-parallel", type=int, choices=(1, 2), default=1)
    p.add_argument(
        "--sram-placement",
        choices=("assigned-core", "card-pool"),
        default="assigned-core",
    )
    p.add_argument("--stage", choices=("export", "run", "verify", "all"), default="all")
    p.add_argument("--binary", type=Path)
    p.add_argument("--experts", type=int, choices=(16, 384), default=16)
    a = p.parse_args()
    if a.stage in ("all", "export"):
        export(a)
    if a.stage == "export":
        return
    if a.stage != "verify":
        binary = a.binary or a.ssm / "bin/wse_ssm_probe"
        cmd = [
            str(binary),
            str(a.output / "bundle"),
            str(a.output / "execution"),
            "660",
            "4",
            str(8 * a.tensor_parallel),
        ]
        start = time.monotonic()
        with (a.output / "run.log").open("w") as log:
            done = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        (a.output / "run-record.json").write_text(
            json.dumps(
                {
                    "argv": cmd,
                    "returncode": done.returncode,
                    "host_run_seconds": time.monotonic() - start,
                    "binary_sha256": file_digest(binary),
                },
                indent=2,
            )
            + "\n"
        )
        if done.returncode:
            raise SystemExit(done.returncode)
    report = verify_execution(a.output)
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
