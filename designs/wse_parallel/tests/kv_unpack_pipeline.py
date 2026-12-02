"""Native selected-KV decode using independent FP4/E4M3 numerical reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from kv_unpack_graph import source
from owner_core_pipeline import execute
from packed_kv_pipeline import reference
from quant_pipeline import packed_oracle


def fixture(seed, rows):
    rng = np.random.default_rng(seed)
    x = rng.integers(-48, 49, (rows, 512)).astype(np.float32) / 16
    x *= (
        np.exp2(rng.integers(-10, 7, (rows, 32, 1)))
        .astype(np.float32)
        .repeat(16, axis=2)
        .reshape(rows, 512)
    )
    x[0, :16] = 0
    decoded, codes, scales = reference(x)
    return {"codes": codes, "scales": scales}, packed_oracle(decoded, "BF16")


def run(args):
    args.kernel = "kv-unpack"
    program, out = source(args.rows)
    data, expected = fixture(args.seed, args.rows)
    execute(
        args,
        program,
        out,
        data,
        expected,
        {
            "rows": args.rows,
            "width": 512,
            "scale_block": 16,
            "packed_bytes": args.rows * 288,
        },
        "<u2",
    )


def check_outputs(root):
    info = json.loads((root / "validation.json").read_text())
    data, expected = fixture(info["seed"], info["rows"])
    workload = json.loads((root / "bundle/workload.json").read_text())
    core = root / "reference/core0"
    initial = dict(
        line.split() for line in (core / "initial_memory.tsv").read_text().splitlines()
    )
    for tensor in workload["tensors"]:
        if tensor["tensor_id"] in data:
            value = data[tensor["tensor_id"]]
            actual = (core / initial[str(tensor["address"])]).read_bytes()
            if actual[: len(value)] != value:
                raise ValueError(
                    "selected KV input differs from independent seeded fixture"
                )
    if (root / "execution.core0.tensor_kv_bf16.bin").read_bytes() != expected:
        raise ValueError("native selected KV output differs from independent oracle")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--rows", required=True, type=int)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--latency", type=int, default=660)
    run(p.parse_args())
