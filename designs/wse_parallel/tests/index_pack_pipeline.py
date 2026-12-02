"""Full native index/source packing with independent complex-number oracles."""

import argparse
import json
from pathlib import Path

import numpy as np

from index_pack_graph import query_source, source_pack
from mx_quant_pipeline import reference as mx_reference
from owner_core_pipeline import execute
from packed_kv_pipeline import reference as kv_reference
from quant_pipeline import oracle, packed_oracle
from rope_fixture import frequencies


def rotate(values, cos, sin):
    out = values.copy()
    out[:, -64:] = (out[:, -64:].copy().view(np.complex64) * (cos + 1j * sin)).view(
        np.float32
    )
    return oracle(out, "BF16")


def fixture(seed, role, position, ratio):
    rng = np.random.default_rng(seed)
    frequency_position = position if role == "query" else position + 1 - ratio
    if role == "source" and (position + 1) % ratio:
        raise ValueError("incomplete compressed group must not launch source packing")
    cos, sin = frequencies(frequency_position, True)
    if role == "query":
        graph, source, out, scales = query_source()
        x = rng.integers(-63, 64, (32, 128)).astype(np.float32) / 32
        _, codes, factors = mx_reference(rotate(x, cos, sin), "FP4")
        data = {"query": packed_oracle(x, "BF16")}
        additional = {scales: factors}
    else:
        graph, source, out, outputs = source_pack()
        latent = rng.integers(-63, 64, (1, 512)).astype(np.float32) / 32
        key = rng.integers(-63, 64, (1, 128)).astype(np.float32) / 32
        gamma = rng.integers(16, 49, (1, 128)).astype(np.float32) / 32
        norm = (
            key.astype(np.float64)
            * gamma
            / np.sqrt(np.mean(key.astype(np.float64) ** 2) + 1e-20)
        )
        norm = oracle(norm.astype(np.float32), "BF16")
        _, kc, ks = mx_reference(rotate(norm, cos, sin), "FP4")
        _, codes, scales = kv_reference(rotate(latent, cos, sin))
        data = {
            name: packed_oracle(value, "BF16")
            for name, value in (
                ("latent", latent),
                ("key_projection", key),
                ("gamma", gamma),
            )
        }
        additional = dict(zip(outputs, (scales, kc, ks), strict=True))
    data.update(
        {name: np.asarray(value, np.float32) for name, value in graph.constants.items()}
    )
    data.update(cos=cos, sin=sin)
    return (
        source,
        out,
        data,
        codes,
        {
            "role": role,
            "position": position,
            "ratio": ratio,
            "frequency_position": frequency_position,
        },
        "|u1",
        additional,
    )


def check_outputs(root, role):
    info = json.loads((root / "validation.json").read_text())
    _, out, data, expected, _, _, extra = fixture(
        info["seed"], role, info["position"], info["ratio"]
    )
    workload = json.loads((root / "bundle/workload.json").read_text())
    core = root / "reference/core0"
    initial = dict(
        line.split() for line in (core / "initial_memory.tsv").read_text().splitlines()
    )
    for tensor in workload["tensors"]:
        if tensor["tensor_id"] in data:
            value = data[tensor["tensor_id"]]
            value = value.tobytes() if hasattr(value, "tobytes") else value
            if (core / initial[str(tensor["address"])]).read_bytes()[
                : len(value)
            ] != value:
                raise ValueError(
                    "index/source input differs from independent seeded fixture"
                )
    for name, value in {out: expected, **extra}.items():
        value = value.tobytes() if hasattr(value, "tobytes") else value
        if (root / f"execution.core0.tensor_{name}.bin").read_bytes() != value:
            raise ValueError(
                "index/source native output differs from independent oracle"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--role", choices=("query", "source"), required=True)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--position", type=int, default=127)
    p.add_argument("--ratio", type=int, choices=(1, 2), default=2)
    p.add_argument("--latency", type=int, default=660)
    args = p.parse_args()
    args.kernel = "index-pack-" + args.role
    sample = fixture(args.seed, args.role, args.position, args.ratio)
    execute(args, *sample[:-1], additional=sample[-1])
