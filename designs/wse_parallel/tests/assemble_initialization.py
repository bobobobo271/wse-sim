"""Reject publication of incomplete tensors while allowing row-wise construction."""

import argparse
import json
from pathlib import Path

from pypto import language as pl

from attention_graph import Source
from lower_graph import GraphLowering


def run(args):
    results = []
    for mode in ("partial_return", "partial_read", "overlap"):
        s = Source()
        row = s.param("row", (1, 128), "FP4")
        out = s.op("buffer", "pl.create_tensor([2, 128], dtype=pl.FP4)", (2, 128))
        out = s.op("first", f"pl.assemble({out}, {row}, [0, 0])", (2, 128))
        if mode == "overlap":
            out = s.op("overlap", f"pl.assemble({out}, {row}, [0, 0])", (2, 128))
        if mode == "partial_read":
            out = s.op("copy", f"pl.reshape({out}, [1, 256])", (1, 256))
        try:
            GraphLowering(
                pl.parse_program(s.render(out, "Partial", "FP4")),
                args.ssm,
                {"row": bytes([0x72] * 64)},
                args.output / mode,
            ).lower()
        except ValueError as error:
            if "initializ" not in str(error):
                raise
            results.append({"mode": mode, "rejected": str(error)})
        else:
            raise AssertionError("uninitialized elements became observable")
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "validation.json").write_text(
        json.dumps({"passed": True, "checks": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args())
