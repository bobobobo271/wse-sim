"""Full dense-shard SSM execution with independent checkpoint-order arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np

from dense_projection_graph import source
from mx_quant_pipeline import reference as mx
from owner_core_pipeline import execute
from quant_linear_pipeline import encode_weights
from quant_pipeline import oracle, packed_oracle


def fixture(seed, k, n, precision, column_offset):
    if not 0 <= column_offset < 32:
        raise ValueError("column offset must identify an offset within a scale block")
    rng = np.random.default_rng(seed)
    x = rng.integers(-31, 32, (1, k)).astype(np.float32) / 32
    x *= np.exp2(rng.integers(-2, 3, (1, k // 32))).repeat(32, axis=1)
    padded = (column_offset + n + 31) // 32 * 32
    weight = rng.integers(-31, 32, (padded, k)).astype(np.float32) / 32
    factors = np.exp2(rng.integers(-2, 3, (padded // 32, k // 32)))
    weight *= factors.repeat(32, axis=0).repeat(32, axis=1)
    selected = slice(column_offset, column_offset + n)
    graph, program, out = source(k, n, precision)
    if precision == "bf16":
        data = {
            "activation": packed_oracle(x, "BF16"),
            "weight": packed_oracle(weight[selected].T.copy(), "BF16"),
        }
        # Both operands are dyadic BF16-exact; all products and tested sums
        # stay exact in FP32, independent of the native CUBE reduction tree.
        expected = (
            x.astype(np.float64) @ weight[selected].astype(np.float64).T
        ).astype(np.float32)
    else:
        _, ac, asc = mx(x, "FP8E4M3FN")
        _, wc, wsc = encode_weights(weight, "FP8E4M3FN")
        words = np.frombuffer(wc, np.uint8).reshape(padded, k)
        scales = np.frombuffer(wsc, np.uint8).reshape(padded // 32, k // 32)
        expanded_scales = scales.repeat(32, axis=0)[selected].T.copy()
        data = {
            "activation": ac,
            "activation_scales": asc,
            "weight": words[selected].T.copy().tobytes(),
            "weight_scales": expanded_scales.tobytes(),
        }
        # Encode/decode oracle supplies rounded FP8 values without applying scales.
        af = np.exp2(np.frombuffer(asc, np.uint8).astype(np.int32) - 127).astype(
            np.float32
        )
        wf = np.exp2(expanded_scales.astype(np.int32) - 127).astype(np.float32)
        av = oracle(x / af.repeat(32).reshape(1, k), "FP8E4M3FN")
        wv = oracle(weight[selected] / wf.T.repeat(32, axis=1), "FP8E4M3FN")
        expected = np.zeros((1, n), np.float32)
        for block in range(k // 32):
            part = slice(block * 32, (block + 1) * 32)
            dot = (
                av[:, part].astype(np.float64) @ wv[:, part].astype(np.float64).T
            ).astype(np.float32)
            expected += (dot * af[block]) * wf[block]
    data.update(
        {name: np.asarray(value, np.float32) for name, value in graph.constants.items()}
    )
    return (
        program,
        out,
        data,
        packed_oracle(expected, "BF16"),
        {"k": k, "n": n, "precision": precision, "column_offset": column_offset},
        "<u2",
    )


def check_outputs(root):
    info = json.loads((root / "validation.json").read_text())
    _, out, data, expected, _, _ = fixture(
        info["seed"], info["k"], info["n"], info["precision"], info["column_offset"]
    )
    core = root / "reference/core0"
    initial = dict(
        line.split() for line in (core / "initial_memory.tsv").read_text().splitlines()
    )
    tensors = json.loads((root / "bundle/workload.json").read_text())["tensors"]
    for tensor in tensors:
        if tensor["tensor_id"] in data:
            value = data[tensor["tensor_id"]]
            value = value.tobytes() if hasattr(value, "tobytes") else value
            if (core / initial[str(tensor["address"])]).read_bytes()[
                : len(value)
            ] != value:
                raise ValueError(
                    "dense native operand differs from independent block-scale fixture"
                )
    if (root / f"execution.core0.tensor_{out}.bin").read_bytes() != expected:
        raise ValueError(
            "dense projection differs from checkpoint K32 accumulation order"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("k", "n"):
        p.add_argument("--" + key, required=True, type=int)
    p.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    p.add_argument("--column-offset", type=int, default=7)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--latency", type=int, default=660)
    args = p.parse_args()
    args.kernel = "dense-projection"
    execute(
        args, *fixture(args.seed, args.k, args.n, args.precision, args.column_offset)
    )
