#!/usr/bin/env python3
"""Native eight-card high-address routing and the reserved MMIO boundary.

A32x32 expert7 tensor starts just before the MMIO page, forcing the allocator
to skip it. Card0 executes a real add, reading expert7 HBM above256MiB. Gate
writes must remain separate, with exact outputs and all responses drained.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from partition_graph import export
from generated_input import GeneratedInput


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--binary", type=Path)
    p.add_argument("--generated-input", action="store_true")
    p.add_argument("--data-start", type=lambda x: int(x, 0), default=0x0FFFFF00)
    p.add_argument("--code-start", type=lambda x: int(x, 0), default=384 << 20)
    p.add_argument("--backing-bytes", type=lambda x: int(x, 0), default=512 << 20)
    a = p.parse_args()
    s = Source()
    s.param("expert7_w1", (32, 32))
    s.param("bias", (32, 32))
    s.op("output", "pl.add(expert7_w1, bias)", (32, 32))
    rng = np.random.default_rng(1017)
    data = {
        name: rng.integers(-7, 8, (32, 32)).astype(np.float32) / 8
        for name in ("expert7_w1", "bias")
    }
    generated = GeneratedInput("fp32-dyadic-v1", 1017)
    if a.generated_input:
        data["expert7_w1"] = np.frombuffer(generated.bytes(4096), dtype="<f4").reshape(
            32, 32
        )
    expected = data["expert7_w1"] + data["bias"]
    if a.generated_input:
        data["expert7_w1"] = generated
    source = s.render("output", "WideAddress")
    bundle = a.output / "frontend/bundle"
    GraphLowering(
        pl.parse_program(source),
        a.ssm,
        data,
        bundle / "core0",
        data_start=a.data_start,
        code_start=a.code_start,
        backing_bytes=a.backing_bytes,
    ).lower()
    (bundle / "core0/source.py").write_text(source)
    (bundle / "core0/expected.bin").write_bytes(expected.astype("<f4").tobytes())
    np.savez(bundle / "oracle.npz", output=expected)
    (bundle / "backing_bytes.txt").write_text(str(a.backing_bytes) + "\n")
    (bundle / "runtime.txt").write_text(
        "scope high_address_mmio_contract\nmax_cycles 1000000\ntick_limit 40000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "FP32 diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "layer": "address_contract",
                "device_decision_checks": [{"tensor": "output", "producer": "output"}],
                "synthetic_generator": "fp32-dyadic-v1" if a.generated_input else None,
            },
            indent=2,
        )
        + "\n"
    )
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(bundle)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(bundle.rglob("*"))
                if f.is_file()
            },
            indent=2,
        )
        + "\n"
    )
    export(bundle, a.output / "bundle", a.ssm)
    cmd = [
        str(a.binary or a.ssm / "bin/wse_ssm_probe_wide_mmio"),
        str(a.output / "bundle"),
        str(a.output / "execution"),
        "660",
        "4",
        "8",
    ]
    with (a.output / "run.log").open("w") as log:
        run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    events = [
        json.loads(x)
        for x in (a.output / "execution.events.jsonl").read_text().splitlines()
    ]
    graph = json.loads((a.output / "bundle/workload.json").read_text())
    tensor = next(t for t in graph["tensors"] if t["tensor_id"] == "expert7_w1")
    reads = [
        e
        for e in events
        if e["kind"] == "request"
        and e.get("is_read")
        and tensor["address"] <= e["address"] < tensor["address"] + tensor["bytes"]
    ]
    gates = [e for e in events if e["kind"] == "op_complete"]
    summary = (
        json.loads((a.output / "execution.summary.json").read_text())
        if run.returncode == 0
        else {}
    )
    correct = bool(reads) and all(
        e["resource_router"] == 1156 and e["storage_tier"] == "hbm" for e in reads
    )
    passed = (
        run.returncode == 0
        and correct
        and bool(gates)
        and summary.get("drained", False)
    )
    report = {
        "passed": passed,
        "argv": cmd,
        "returncode": run.returncode,
        "high_hbm_read_requests": len(reads),
        "data_address": tensor["address"],
        "backing_bytes": a.backing_bytes,
        "synthetic_generator": "fp32-dyadic-v1" if a.generated_input else None,
        "expected_hbm_router": 1156,
        "all_high_reads_correct": correct,
        "gate_completions": len(gates),
        "summary": summary,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
