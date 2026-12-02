"""Three native SWA updates with producer bytes carried across program launches."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from artifact_io import digest
from fast_runtime.driver import write
from local_fused_probe import capture_window
from owner_core_pipeline import execute
from quant_pipeline import packed_oracle
from window_fixture import decode, pack, ring
from window_graph import append_source, unpack_source


def run(args):
    rows = []
    for compressed in (False, True):
        rng = np.random.default_rng(args.seed)
        gamma = rng.integers(16, 49, (1, 512)).astype(np.float32) / 32
        _, codes, scales = ring(rng)
        gold_codes, gold_scales = bytearray(codes), bytearray(scales)
        previous = None
        for position in (127, 128, 129):
            root = args.output / f"c{int(compressed)}-p{position}"
            slot = position % 128

            def launch(
                role, sample, root=root, compressed=compressed, position=position
            ):
                local = argparse.Namespace(
                    **{
                        **vars(args),
                        "output": root / role,
                        "kernel": "window-" + role,
                        "latency": 660,
                    }
                )
                execute(local, *sample[:-1], additional=sample[-1])
                _, summary, ticks, _, _ = capture_window(local.output)
                rows.append(
                    {
                        "compressed": compressed,
                        "position": position,
                        "role": role,
                        "reference": str(local.output),
                        "ticks": ticks,
                        "retired_insts": summary["retired_insts"],
                        "retired_blocks": summary["retired_blocks"],
                        "inputs_sha256": {
                            name: hashlib.sha256(
                                value if isinstance(value, bytes) else value.tobytes()
                            ).hexdigest()
                            for name, value in sample[2].items()
                        },
                        "validation_sha256": digest(local.output / "validation.json"),
                    }
                )
                return lambda name: (
                    local.output / f"execution.core0.tensor_{name}.bin"
                ).read_bytes()

            sample = pack(rng, position, compressed, gamma)
            native = launch("pack", sample)
            # The DUT gets bytes read from native outputs, never the oracle row.
            row, exp = native("window_packed"), native("window_scales")
            gold_codes[slot * 512 : (slot + 1) * 512] = sample[3]
            gold_scales[slot * 16 : (slot + 1) * 16] = sample[-1]["window_scales"]
            _, source, out, extra = append_source(slot)
            sample = (
                source,
                out,
                {
                    "codes": row,
                    "scales": exp,
                    "ring_codes": codes,
                    "ring_scales": scales,
                },
                bytes(gold_codes),
                {
                    "slot": slot,
                    "position": position,
                    "previous_native_append": previous,
                },
                "|u1",
                {extra: bytes(gold_scales)},
            )
            native = launch("append", sample)
            codes, scales = native("updated_codes"), native("updated_scales")
            previous = str(root / "append")
            graph, source, out = unpack_source()
            data = {
                name: np.asarray(value, np.float32)
                for name, value in graph.constants.items()
            }
            data.update(ring_codes=codes, ring_scales=scales)
            gold = packed_oracle(decode(bytes(gold_codes), bytes(gold_scales)), "BF16")
            launch(
                "unpack",
                (
                    source,
                    out,
                    data,
                    gold,
                    {
                        "rows": 128,
                        "width": 512,
                        "position": position,
                        "native_append": previous,
                    },
                    "<u2",
                    {},
                ),
            )
    write(
        args.output / "composition.json",
        {
            "passed": True,
            "seed": args.seed,
            "positions": [127, 128, 129],
            "latency_ticks": 660,
            "absolute_tolerance": 0,
            "scope": "Two rotary frequency modes, fixed gamma, native pack/append/unpack; nonzero persistent ring; all code, scale and BF16 bytes checked",
            "samples": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2027)
    run(parser.parse_args())
