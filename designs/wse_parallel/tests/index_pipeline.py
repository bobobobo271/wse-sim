#!/usr/bin/env python3
"""Packed full-scan indexer: real two-head quantized score and top-k ranks."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from packed_kv_pipeline import Source, GraphLowering, validate
from quant_pipeline import oracle
from mx_quant_pipeline import reference as quant
from attention_pipeline import inputs, rms
from compressor_pipeline import mm
from index_graph import append_indexer


def reference(data, old_keys, latent, qr, x):
    def bf(x):
        return oracle(x, "BF16")

    if latent is None:
        keys, kpacked, kscale = old_keys, b"", b""
    else:
        k = bf(rms(bf(mm(latent, data["index_wk"])), data["index_gamma"]))
        key, kpacked, kscale = quant(mm(k, data["index_key_rope"]), "FP4")
        keys = np.concatenate([old_keys, key], axis=0)
    q = bf(mm(qr, data["index_wq"])).reshape(2, 32)
    weights = bf(bf(mm(x, data["index_weights_proj"])) * np.float32(0.125))
    score = np.zeros((1, len(keys)), np.float32)
    for h in range(2):
        query = quant(mm(q[h : h + 1], data["index_rope"]), "FP4")[0]
        dot = bf(mm(query, keys.T))
        term = bf(np.maximum(dot, 0) * weights[:, h : h + 1])
        score = bf(score + term)
    ranks = np.empty((len(keys), 1), np.float32)
    order = np.lexsort((np.arange(len(keys)), -score[0]))
    ranks[order, 0] = np.arange(len(keys))
    return ranks, score, kpacked, kscale, keys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--position", type=int, default=127)
    p.add_argument("--ratio", type=int, choices=(1, 2), default=2)
    a = p.parse_args()
    count = (a.position + 1) // a.ratio
    if (a.position + 1) % a.ratio or not 1 < count <= 256:
        p.error("this append test requires a completed group and 2..256 positions")
    rng = np.random.default_rng(1017)

    def values(shape):
        return oracle(rng.integers(-31, 32, shape).astype(np.float32) / 64, "BF16")

    old, old_packed, old_scale = quant(values((count - 1, 32)), "FP4")
    data = {
        "x": values((1, 32)),
        "qr": values((1, 32)),
        "latent": values((1, 32)),
        "index_wk": values((32, 32)),
        "index_wq": values((32, 64)),
        "index_weights_proj": values((32, 2)),
        "index_gamma": np.ones((1, 32), np.float32),
        "index_rope": inputs(1017, a.position)["rope"],
        "index_key_rope": inputs(1017, a.position + 1 - a.ratio)["rope"],
        "index_cache": old_packed + bytes(16),
        "index_scales": old_scale + bytes(1),
    }
    ranks, scores, kpacked, kscale, keys = reference(
        data, old, data["latent"], data["qr"], data["x"]
    )
    s = Source()
    for name in ("x", "qr", "latent"):
        s.param(name, (1, 32))
    output, cache, scales = append_indexer(
        s, "index", "x", "qr", "latent", a.position, a.ratio, count
    )
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    source = s.render(output, "FullScanIndex")
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(ranks.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope index_full_scan\nmax_cycles 3000000\ntick_limit 120000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "context_len": a.position,
                "ratio": a.ratio,
                "selected": sorted(np.argsort(ranks[:, 0])[:8].tolist()),
                "tie_break": "lower position first",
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
    checks = {"ranks": completed.returncode == 0}
    for name, value in [
        (cache, old_packed + kpacked),
        (scales, old_scale + kscale),
        ("index_keys", keys.astype("<f4").tobytes()),
        ("index_scores_fp32", scores.astype("<f4").tobytes()),
    ]:
        path = a.output / ("execution.core0.tensor_" + name + ".bin")
        if name == "index_scores_fp32":
            checks[name] = path.exists() and np.array_equal(
                np.fromfile(path, "<f4"), np.frombuffer(value, "<f4")
            )
        else:
            checks[name] = path.exists() and path.read_bytes() == value
    report = {
        "pass": all(checks.values()),
        "checks": checks,
        "argv": cmd,
        "seed": 1017,
        "tolerance": 0,
        "score_signed_zero": "positive and negative IEEE zero compare numerically equal; packed storage remains byte-exact",
        "valid_positions": count,
        "index_heads": 2,
        "index_dim": 32,
        "topk": 8,
        "implementation": "reference full scan; device ranks; no candidate bandwidth saving",
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
