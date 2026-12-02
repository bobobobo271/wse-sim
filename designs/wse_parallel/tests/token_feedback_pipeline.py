#!/usr/bin/env python3
"""Device argmax -> INT32 token -> dynamic embedding lookup, three steps.

This isolates the loop-carried control path; it is not a 40-layer model test.
Only the initial token is an input. All subsequent indices are SSM outputs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from packed_kv_pipeline import Source, GraphLowering, validate
from index_graph import append_ranks
from quant_graph import cast
from compressor_pipeline import mm
from attention_pipeline import rms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(1017)
    embedding = rng.integers(-15, 16, (64, 32)).astype(np.float32) / 16
    head = rng.integers(-15, 16, (32, 64)).astype(np.float32) / 16
    s = Source()
    s.param("embedding", (64, 32))
    s.param("head", (32, 64))
    s.param("initial_token", (1, 1), "INT32")
    gamma = s.constant("gamma", (1, 32), [[1.0] * 32])
    ids = s.constant("vocab_ids", (64, 1), [[float(i)] for i in range(64)])
    zero = s.constant("zeros", (64, 1), [[0.0] for _ in range(64)])
    tensor = "initial_token"
    token = 5
    tokens = []
    expected_logits = None
    for step in range(3):
        prefix = f"step{step}"
        index = s.op(prefix + "_index", f"pl.read({tensor}, [0, 0])", (1, 1))
        selected = s.op(
            prefix + "_embedding", f"pl.view(embedding, [1, 32], [{index}, 0])", (1, 32)
        )
        normalized = s.rms(prefix + "_normalized", selected, gamma)
        logits = s.op(prefix + "_logits", f"pl.matmul({normalized}, head)", (1, 64))
        ranks = append_ranks(s, prefix + "_ranks", logits, 64)
        chosen = s.select(prefix + "_choice", ranks, zero, ids, zero, 0)
        row = s.op(
            prefix + "_row", f"pl.transpose({chosen}, axis1=0, axis2=1)", (1, 64)
        )
        total = s.op(prefix + "_token_fp32", f"pl.row_sum({row})", (1, 1))
        tensor = cast(s, prefix + "_token", total, "INT32")
        expected_logits = mm(
            rms(embedding[token : token + 1], np.ones((1, 32), np.float32)), head
        )
        token = int(np.argmax(expected_logits))
        tokens.append(token)
    if len(set(tokens)) < 2:
        raise ValueError("test data produced a degenerate token loop")
    data = {
        "embedding": embedding,
        "head": head,
        "initial_token": np.array([5], "<i4").tobytes(),
    } | {k: np.array(v, np.float32) for k, v in s.constants.items()}
    source = s.render(logits, "TokenFeedback")
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected_logits.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope token_feedback_control\nmax_cycles 3000000\ntick_limit 120000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "initial_token": 5,
                "oracle_tokens": tokens,
                "mode": "device_generated_tokens",
            },
            indent=2,
        )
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
    )
    validate(bundle)
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(bundle),
        str(a.output / "execution"),
        "660",
        "4",
        "1",
    ]
    with (a.output / "run.log").open("w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    checks = {"logits": completed.returncode == 0}
    actual = []
    for step, token in enumerate(tokens):
        path = a.output / f"execution.core0.tensor_step{step}_token.bin"
        value = int(np.fromfile(path, "<i4")[0]) if path.exists() else None
        actual.append(value)
        checks[f"token{step}"] = value == token
    report = {
        "pass": all(checks.values()),
        "checks": checks,
        "argv": cmd,
        "seed": 1017,
        "initial_token": 5,
        "expected_tokens": tokens,
        "actual_tokens": actual,
        "input_tokens_supplied": 1,
        "logits_tolerance": {"absolute": 2e-5, "relative": 2e-5},
        "token_tolerance": 0,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
