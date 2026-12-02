#!/usr/bin/env python3
"""Reduced layer 2: mHC, source KV/index, sparse attention and complete MoE.

This integrates packed KV/index state; dense/expert arithmetic is still the
explicit FP32 diagnostic. It is not checkpoint-precision decode acceptance.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from attention_pipeline import reference as window_reference, run, verify_outputs
from compressor_pipeline import mm, reference_latent
from packed_kv_pipeline import reference as kv_quant
from mx_quant_pipeline import reference as index_quant
from index_pipeline import reference as index_reference
from quant_pipeline import oracle
from layer_pipeline import export
from layer_graph import layer_source
from source_attention_graph import source_extra


def rope(position):
    # Locked inference/config.json: compressed base=160000, YaRN factor=16,
    # original length=65536, beta_fast=32, beta_slow=1; reduced rotary dim=8.
    rd = 8
    base = 160000.0
    original = 65536
    factor = 16

    def corrected(rotations):
        return (
            rd * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))
        )

    low = max(math.floor(corrected(32)), 0)
    high = min(math.ceil(corrected(1)), rd - 1)
    result = np.eye(32, dtype=np.float32)
    for j in range(rd // 2):
        frequency = base ** (-2 * j / rd)
        smooth = 1 - min(1, max(0, (j - low) / max(high - low, 1e-3)))
        angle = position * (frequency / factor * (1 - smooth) + frequency * smooth)
        c, ss = np.float32(math.cos(angle)), np.float32(math.sin(angle))
        k = 32 - rd + j * 2
        result[k : k + 2, k : k + 2] = [[c, ss], [-ss, c]]
    return result


def make_case(
    seed=1017,
    quantized_moe=False,
    return_builder=False,
    packed_swa=False,
    tensor_parallel=1,
    expert_count=16,
):
    rng = np.random.default_rng(seed + 30)

    def values(shape):
        return oracle(rng.integers(-31, 32, shape).astype(np.float32) / 64, "BF16")

    data = {
        "compressor_wkv": values((32, 32)),
        "compressor_wgate": values((32, 32)),
        "compressor_gamma": np.ones((1, 32), np.float32),
        "index_wk": values((32, 32)),
        "index_wq": values((32, 64)),
        "index_weights_proj": values((32, 2)),
        "index_gamma": np.ones((1, 32), np.float32),
        "index_rope": rope(127),
        "index_key_rope": rope(126),
        "compressed_rope": rope(126),
        "rope": rope(127),
        "inverse_rope": rope(127).T.copy(),
    }
    history = values((127, 32))
    projected = mm(history, data["compressor_wkv"])
    scores = mm(history, data["compressor_wgate"])
    data.update(
        compressor_kv_state=projected[[126, 125]],
        compressor_score_state=scores[[126, 125]],
    )
    kv_rows = []
    kv_bytes = []
    kv_scales = []
    index_rows = []
    index_bytes = []
    index_scales = []
    from attention_pipeline import rms

    for j in range(63):
        latent = reference_latent(
            projected[2 * j : 2 * j + 2],
            scores[2 * j : 2 * j + 2],
            data["compressor_gamma"],
        )
        k = oracle(
            rms(oracle(mm(latent, data["index_wk"]), "BF16"), data["index_gamma"]),
            "BF16",
        )
        row, packed, scale = index_quant(mm(k, rope(2 * j)), "FP4")
        index_rows.append(row)
        index_bytes.append(packed)
        index_scales.append(scale)
        row, packed, scale = kv_quant(mm(latent, rope(2 * j)))
        kv_rows.append(row)
        kv_bytes.append(packed)
        kv_scales.append(scale)
    data.update(
        compressed_cache=b"".join(kv_bytes) + bytes(32),
        compressed_scales=b"".join(kv_scales) + bytes(4),
        index_cache=b"".join(index_bytes) + bytes(32),
        index_scales=b"".join(index_scales) + bytes(2),
    )
    selected = []

    def reference(d, position):
        if position != 127:
            raise ValueError("initial source-layer integration case is position127")
        trace = window_reference(d, position, packed_swa)
        x = trace["normalized"]
        bx = oracle(x, "BF16")
        latent = reference_latent(
            np.concatenate(
                [data["compressor_kv_state"][:1], mm(bx, data["compressor_wkv"])],
                axis=0,
            ),
            np.concatenate(
                [data["compressor_score_state"][:1], mm(bx, data["compressor_wgate"])],
                axis=0,
            ),
            data["compressor_gamma"],
        )
        ranks, index_scores, _, _, keys = index_reference(
            data, np.concatenate(index_rows, axis=0), latent, trace["qr"], x
        )
        selected[:] = sorted(np.argsort(ranks[:, 0])[:8].tolist())
        newest = kv_quant(mm(latent, data["compressed_rope"]))[0]
        compressed = np.concatenate([*kv_rows, newest], axis=0)
        combined = np.concatenate([trace["kv_updated"], compressed[selected]], axis=0)
        trace.update(
            compressor_step_latent=latent,
            index_ranks=ranks,
            index_scores_fp32=index_scores,
            index_keys=keys,
            attention_kv=combined,
            kt=combined.T.copy(),
        )
        parts = []
        for h in range(2):
            p = f"h{h}"
            score = mm(trace[p + "rot"], combined.T)
            scaled = score * np.float32(32**-0.5)
            mx = scaled.max(axis=1, keepdims=True)
            exp = np.exp((scaled - mx).astype(np.float64)).astype(np.float32)
            den = exp.astype(np.float64).sum(-1, keepdims=True) + np.exp(
                (d[f"sink{h}"] - mx).astype(np.float64)
            )
            prob = (exp / den).astype(np.float32)
            weighted = mm(prob, combined)
            unrot = mm(weighted, d["inverse_rope"])
            part = mm(unrot, d[f"woa{h}"])
            trace.update(
                {
                    p + "scores": score,
                    p + "scaled": scaled,
                    p + "prob": prob,
                    p + "weighted": weighted,
                    p + "unrot": unrot,
                    p + "projected": part,
                }
            )
            parts.append(part)
        trace["output"] = mm(np.concatenate(parts, axis=1), d["wob"])
        return trace

    def source(experts, position):
        return layer_source(
            experts,
            position,
            lambda s, x, qr: source_extra(s, x, qr, position, selected),
            return_constants=True,
            quantized_moe=quantized_moe,
            return_builder=return_builder,
            packed_swa=packed_swa,
            tensor_parallel=tensor_parallel,
            expert_count=expert_count,
        )

    return data, reference, source, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--position", type=int, default=127)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--stage", choices=["all", "export"], default="all")
    p.add_argument("--quantized-moe", action="store_true")
    p.add_argument("--packed-swa", action="store_true")
    p.add_argument("--ep8", action="store_true")
    p.add_argument("--tensor-parallel", type=int, choices=(1, 2), default=1)
    p.add_argument("--binary", type=Path)
    p.add_argument("--experts", type=int, choices=(16, 384), default=16)
    p.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    a = p.parse_args()
    if a.position != 127:
        raise ValueError("source layer diagnostic currently initializes position127")
    data, reference, source, selected = make_case(
        a.seed,
        a.quantized_moe,
        packed_swa=a.packed_swa,
        tensor_parallel=a.tensor_parallel,
        expert_count=a.experts,
    )
    frontend = a.output / "frontend" if a.ep8 else a.output
    export(
        frontend,
        a.ssm,
        extra_data=data,
        reference_fn=reference,
        source_fn=source,
        layer_id=2,
        seed=a.seed,
        quantized_moe=a.quantized_moe,
        packed_swa=a.packed_swa,
        tensor_parallel=a.tensor_parallel,
        expert_count=a.experts,
    )
    if a.ep8:
        from partition_graph import export as partition

        partition(frontend / "bundle", a.output / "bundle", a.ssm)
    (a.output / "source_state.json").write_text(
        json.dumps(
            {
                "layer": 2,
                "kv_source": 2,
                "index_source": 2,
                "ratio": 2,
                "position": 127,
                "group_rope_position": 126,
                "valid_before": 63,
                "valid_after": 64,
                "selected": selected,
                "index_implementation": "full scan",
                "precision": "packed KV/index; FP32 attention; "
                + (
                    "FP4 routed/FP8 shared MoE with FP8 activations, BF16 outputs"
                    if a.quantized_moe
                    else "FP32 MoE diagnostic"
                ),
            },
            indent=2,
        )
        + "\n"
    )
    if a.stage == "all":
        if a.ep8:
            cmd = [
                str(a.binary or a.ssm / "bin/wse_ssm_probe"),
                str(a.output / "bundle"),
                str(a.output / "execution"),
                "660",
                str(a.workers),
                str(8 * a.tensor_parallel),
            ]
            with (a.output / "run.log").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            report = {"pass": False, "returncode": result.returncode, "argv": cmd}
            if result.returncode == 0:
                checks = verify_outputs(a.output, a.output / "bundle")
                if a.quantized_moe:
                    with np.load(a.output / "bundle/oracle.npz") as oracle:
                        for name in oracle.files:
                            if name == "moe_output" or (
                                name.endswith("_output")
                                and name.startswith(("expert", "shared"))
                            ):
                                actual = np.fromfile(
                                    a.output / f"execution.core0.tensor_{name}.bin",
                                    dtype="<f4",
                                )
                                checks[name]["pass"] = bool(
                                    np.array_equal(actual, oracle[name].ravel())
                                )
                                checks[name]["comparison"] = "exact BF16 values"
                report.update(
                    {
                        "pass": bool(checks)
                        and all(x["pass"] for x in checks.values()),
                        "checks": checks,
                    }
                )
        else:
            report = run(a.output, a.ssm)
        (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        if not report["pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
