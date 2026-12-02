"""Read both actual native quantizer outputs in a new native decode program."""

import argparse
import json
from pathlib import Path

import numpy as np

from artifact_io import digest
from attention_graph import Source
from fast_runtime.driver import write
from mx_quant_pipeline import reference
from owner_core_pipeline import execute
from quant_graph import read_mx
from quant_pipeline import packed_oracle


def run(args):
    samples = []
    for width in (1280, 5120, 8192):
        original = args.references / f"k{width}/input"
        workload = json.loads((original / "bundle/workload.json").read_text())
        (tensor,) = (t for t in workload["tensors"] if t["tensor_id"] == "x")
        core = original / "reference/core0"
        initial = dict(
            line.split()
            for line in (core / "initial_memory.tsv").read_text().splitlines()
        )
        x = np.fromfile(core / initial[str(tensor["address"])], "<u2", count=width)
        x = (x.astype(np.uint32) << 16).view(np.float32).reshape(1, width)
        gold, _, _ = reference(x, "FP8E4M3FN")
        source = Source()
        codes = source.param("codes", (1, width), "FP8E4M3FN")
        scales = source.param("scales", (1, width // 32), "UINT8")
        out = read_mx(source, "decoded", codes, scales, 1, width, output_dtype="BF16")
        data = {k: np.asarray(v, np.float32) for k, v in source.constants.items()}
        inputs = {}
        for name, tensor_name in (
            ("codes", "activation_packed"),
            ("scales", "activation_scales"),
        ):
            file = original / f"execution.core0.tensor_{tensor_name}.bin"
            data[name] = file.read_bytes()
            inputs[name] = digest(file)
        job = argparse.Namespace(
            **{
                **vars(args),
                "output": args.output / f"k{width}",
                "seed": 1059,
                "latency": 660,
                "input_features": width,
                "kernel": "activation-decode",
            }
        )
        execute(
            job,
            source.render(out, "ReadPackedActivation", "BF16"),
            out,
            data,
            packed_oracle(gold, "BF16"),
            {"width": width},
            "<u2",
        )
        result = json.loads((job.output / "execution.summary.json").read_text())
        if (
            result["stop_code"]
            or not result["drained"]
            or not result["retired_insts"]
            or not result["retired_blocks"]
            or result["sent"] != result["received"]
        ):
            raise ValueError("activation consumer failed to retire and drain")
        samples.append(
            {
                "width": width,
                "input_sha256": inputs,
                "output_sha256": digest(
                    job.output / f"execution.core0.tensor_{out}.bin"
                ),
                "retired_insts": result["retired_insts"],
                "retired_blocks": result["retired_blocks"],
            }
        )
    write(
        args.output / "roundtrip.json",
        {
            "passed": True,
            "scope": "native pack output consumed by independent native unpack program",
            "samples": samples,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "references", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(parser.parse_args())
