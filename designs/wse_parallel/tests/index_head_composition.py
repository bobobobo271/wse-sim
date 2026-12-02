"""Feed 32 real projected BF16 head weights and native packed dots to the reduction."""

import argparse
import json
from pathlib import Path

import numpy as np

from artifact_io import digest
from compressor_graph import projection_source
from fast_runtime.driver import load, write
from index_graph import reduce_score_source
from owner_core_pipeline import execute, index_fixture
from quant_pipeline import oracle, packed_oracle


def run(args):
    plan = load(args.bundle)
    # Re-indexing the layer-20 backing at position 128 on card 3.
    tag = (3, 1, 24)
    ops = [
        op
        for op in plan["operations"]
        if (op["request"], op["step"], op["layer"]) == tag
    ]
    (join,) = [op for op in ops if op["name"] == "index.weights"]
    (dot,) = [op for op in ops if op["name"] == "index.score"]
    width = dot["valid_positions"]
    (placement,) = [
        row
        for row in json.loads((args.bundle / "tensor_placement.json").read_text())
        if row["tensor_id"] == join["tp_tensor"]
    ]
    if width != 129 or not join["native_index_projection"] or join["card"] != 3:
        raise ValueError("requires B8, context 127 and at least two steps")
    gathers = [op for op in ops if op["name"] == "index.weights.gather_store"]
    if len(gathers) != 32 or len({op["source_core"] for op in gathers}) != 32:
        raise ValueError("expected 32 distinct physical projection lanes")
    seed = 42017
    rng = np.random.default_rng(seed)
    x = rng.integers(-15, 16, (1, 5120)).astype(np.float32) / 32
    weights = rng.integers(-19, 20, (5120, 32)).astype(np.float32) / 64
    ref = oracle(
        (x.astype(np.float64) @ weights.astype(np.float64)).astype(np.float32), "BF16"
    )
    work = args.output
    source, out = projection_source(5120, 1, "BF16")
    if source != (args.bundle / "composites/ir/index_projection_weight.py").read_text():
        raise ValueError("projection source differs from production")
    received = bytearray(64)
    seen = set()
    stages = []

    def native(kernel, folder, text, tensor, data, expected, metadata):
        job = argparse.Namespace(
            **{
                **vars(args),
                "output": work / folder,
                "kernel": kernel,
                "input_features": 5120,
                "latency": 660,
                "seed": seed,
            }
        )
        execute(job, text, tensor, data, expected, metadata, "<u2")
        info = json.loads((job.output / "validation.json").read_text())
        summary = json.loads((job.output / "execution.summary.json").read_text())
        if not (
            info["numeric_exact"]
            and summary["drained"]
            and summary["retired_insts"]
            and summary["retired_blocks"]
            and not summary["stop_code"]
            and summary["sent"] == summary["received"]
        ):
            raise ValueError("projection composition used an incomplete native window")
        stages.append(
            {
                "folder": folder,
                "elf_sha256": info["elf_sha256"],
                "output_sha256": info["output_sha256"],
                **metadata,
            }
        )
        return (job.output / f"execution.core0.tensor_{tensor}.bin").read_bytes()

    for op in gathers:
        physical = op["source_core"]
        lane = (physical - placement["first_core"]) % 136
        (dest,) = op["output_rows"]
        if lane >= 32 or dest in seen or not 0 <= dest < 32:
            raise ValueError("invalid cyclic return slot")
        seen.add(dest)
        actual = native(
            "index-proj-1-bf16",
            f"core{physical}",
            source,
            out,
            {
                "hidden": packed_oracle(x, "BF16"),
                "weights": packed_oracle(weights[:, lane : lane + 1], "BF16"),
            },
            packed_oracle(ref[:, lane : lane + 1], "BF16"),
            {"lane": physical, "column": lane, "returned_slot": dest},
        )
        received[2 * dest : 2 * dest + 2] = actual
    if bytes(received) != packed_oracle(ref, "BF16"):
        raise ValueError(
            "gathered head order or values differ from the full BF16 projection"
        )

    # Derive the independent score oracle from the signed packed operands and scales.
    dot_source, dot_name, dot_inputs, gold, _, _ = index_fixture(
        np.random.default_rng(seed), "index-dot", width
    )
    if (
        dot_source
        != (args.bundle / f"composites/ir/{dot['local_witness']}.py").read_text()
    ):
        raise ValueError("packed dot source differs from production")
    dots = native(
        "index-dot", "dot", dot_source, dot_name, dot_inputs, gold, {"width": width}
    )
    scores = (
        (np.frombuffer(gold, "<u2").astype(np.uint32) << 16)
        .view(np.float32)
        .reshape(32, width)
    )
    weighted = oracle(np.maximum(scores, 0) * oracle(ref.T / 64, "BF16"), "BF16")
    expected = packed_oracle(
        weighted.astype(np.float64).sum(0).astype(np.float32), "BF16"
    )
    _, text, tensor = reduce_score_source(width)
    if (
        text
        != (args.bundle / f"composites/ir/index_native_reduce_{width}.py").read_text()
    ):
        raise ValueError("reduction source differs from production")
    native(
        "index-reduce",
        "reduce",
        text,
        tensor,
        {"weights": bytes(received), "scores": dots},
        expected,
        {"width": width},
    )
    write(
        work / "composition.json",
        {
            "scope": "offline functional composition of native kernels via planned gather slots",
            "source_manifest_sha256": digest(args.bundle / "index.sha256.json"),
            "request_step_layer": tag,
            "seed": seed,
            "sram_first_ticks": 660,
            "stages": stages,
            "positions_checked": width,
            "passed": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "ssm", "binary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
