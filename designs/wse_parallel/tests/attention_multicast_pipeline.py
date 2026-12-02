"""Run D512 online attention heads joined by one native KV multicast."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from packed_kv_pipeline import GraphLowering, Source
from partition_graph import export
from quant_graph import cast
from quant_pipeline import oracle as convert, packed_oracle
from sparse_attention_graph import append_sparse_attention
from sparse_attention_pipeline import reference


def build(root, ssm, lanes):
    rng = np.random.default_rng(1017)
    shape = (64, 512)
    kv = convert(rng.integers(-31, 32, shape).astype(np.float32) / 32, "BF16")
    q = convert(
        rng.integers(-31, 32, (len(lanes), 512)).astype(np.float32) / 32, "BF16"
    )
    sinks = (np.resize(np.array([0.25, -0.5], np.float32), len(lanes)))[:, None]
    expected = reference(q, kv, sinks)
    program, inputs, oracle = Source(), {}, {}
    destinations, consumers, final = [], [], []
    tile_bytes = kv.size * 2
    for i in range(len(lanes)):
        head = Source()
        head.param("kv", shape, "BF16")
        head.param("query", (1, 512), "BF16")
        head.param("sink", (1, 1))
        q32 = cast(head, "query_fp32", "query", "FP32")
        kv32 = cast(head, "kv_fp32", "kv", "FP32")
        out = append_sparse_attention(head, "attention", q32, kv32, "sink")
        names = program.import_fragment(head, f"head_tp{i}_")
        inputs[names["query"]] = packed_oracle(q[i : i + 1], "BF16")
        inputs[names["kv"]] = packed_oracle(kv, "BF16") if not i else bytes(tile_bytes)
        inputs[names["sink"]] = sinks[i : i + 1]
        oracle[names[out]] = expected[i : i + 1]
        final.append(names[out])
        if i:
            destinations.append(names["kv"])
            consumers.append(names[kv32])

    inputs.update(
        {name: np.array(value, np.float32) for name, value in program.constants.items()}
    )
    origin = root / "frontend/bundle"
    core = origin / "core0"
    text = program.render(final[0], "AttentionHeads")
    GraphLowering(
        pl.parse_program(text),
        ssm,
        inputs,
        core,
        code_start=128 << 20,
        backing_bytes=256 << 20,
        observations=final,
    ).lower()
    (core / "source.py").write_text(text)
    (core / "expected.bin").write_bytes(oracle[final[0]].astype("<f4").tobytes())
    (origin / "backing_bytes.txt").write_text(f"{256 << 20}\n")
    (origin / "runtime.txt").write_text(
        "scope attention_kv_multicast\nmax_cycles 3000000\ntick_limit 120000001\n"
    )
    np.savez(origin / "oracle.npz", **oracle)
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "native_active_cards": 1,
                "intra_card_tp": len(lanes),
                "physical_core_lanes": lanes,
                "seed": 1017,
                "sram_placement": "assigned-core",
                "sram_copies": [
                    {
                        "source": "head_tp0_kv",
                        "destinations": destinations,
                        "before": consumers,
                        "traffic_class": 1,
                    }
                ],
                "device_decision_checks": [{"tensor": n, "producer": n} for n in final],
            }
        )
    )
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file()
            }
        )
    )
    bundle = root / "bundle"
    export(origin, bundle, ssm)
    return bundle, oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("ssm", "binary", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--other-lane", type=int, choices=(1, 34))
    placement.add_argument("--lanes", type=int, nargs="+")
    args = parser.parse_args()
    lanes = args.lanes or [0, args.other_lane or 34]
    if (
        len(lanes) < 2
        or len(lanes) != len(set(lanes))
        or lanes[0] != 0
        or any(not 0 <= i < 136 for i in lanes)
    ):
        parser.error("use at least two distinct lanes in 0..135, starting at lane 0")
    bundle, expect = build(args.output, args.ssm, lanes)
    cmd = [
        str(args.binary),
        str(bundle),
        str(args.output / "execution"),
        "660",
        "1",
        str(len(lanes)),
        "event",
    ]
    with (args.output / "run.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    for name, value in expect.items():
        output = args.output / f"execution.core0.tensor_{name}.bin"
        if output.read_bytes() != value.astype("<f4").tobytes():
            raise ValueError("native multicast attention differs from oracle")
    (args.output / "validation.json").write_text(
        json.dumps(
            {
                "seed": 1017,
                "lanes": lanes,
                "argv": cmd,
                "compared_outputs": list(expect),
                "binary_sha256": digest(args.binary),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
