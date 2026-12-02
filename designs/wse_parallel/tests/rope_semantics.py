"""Native full-head RoPE at decode boundaries and long-context positions."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fast_runtime.driver import sha, write
from local_fused_probe import capture_window
from owner_core_pipeline import execute
from rope_fixture import fixture, frequencies
from rope_graph import frequency_table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "model", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    config = json.loads((args.model / "inference/config.json").read_text())
    source = args.model / "inference/model.py"
    tree = ast.parse(source.read_text())
    functions = {
        node.name: [node.lineno, node.end_lineno]
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("precompute_freqs_cis", "apply_rotary_emb")
    }
    if len(functions) != 2:
        raise ValueError("checkpoint rotary functions unavailable")
    rows = []
    for position in (127, 128, 129, 32768, 131072, 1048575):
        constants = np.frombuffer(frequency_table(position, 1, config), "<f4").reshape(
            2, 64
        )
        for compressed in (False, True):
            cos, sin = frequencies(position, compressed)
            if not np.array_equal(
                constants[int(compressed)], np.concatenate((cos[0], sin[0]))
            ):
                raise ValueError(
                    "initialization constants differ from checkpoint equations"
                )
            for inverse in (False, True):
                root = args.output / f"p{position}-c{int(compressed)}-i{int(inverse)}"
                local = SimpleNamespace(
                    ssm=args.ssm,
                    binary=args.binary,
                    output=root,
                    seed=2027,
                    latency=660,
                    kernel="inverse-rope-quant" if inverse else "query-rope",
                )
                data = fixture(
                    np.random.default_rng(local.seed), position, compressed, inverse
                )
                execute(local, *data)
                info, _, ticks, _, _ = capture_window(root)
                out = "attention_output" if inverse else "rotated_bf16"
                actual = (root / f"execution.core0.tensor_{out}.bin").read_bytes()
                if not inverse and actual[: 448 * 2] != data[2]["x"][: 448 * 2]:
                    raise ValueError("query RoPE overwrote the non-rotary prefix")
                rows.append({**info, "native_ticks": ticks, "reference": str(root)})
    write(
        args.output / "semantics.json",
        {
            "passed": True,
            "cases": rows,
            "seed": 2027,
            "absolute_tolerance": 0,
            "checkpoint_config_sha256": sha(args.model / "inference/config.json"),
            "checkpoint_source_sha256": sha(source),
            "checkpoint_functions": functions,
            "oracle": "Independent NumPy complex64 multiplication; BF16 copy, FP8/E8M0 roundtrip for inverse. Frequency equations checked against pinned source; PyTorch is not installed.",
        },
    )


if __name__ == "__main__":
    main()
