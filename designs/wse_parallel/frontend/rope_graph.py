"""Checkpoint adjacent-pair RoPE: FP32 complex arithmetic, BF16 copy back."""

from attention_graph import Source
from quant_graph import cast, append_mx_quant


def frequency_table(position, steps, config):
    """Initialization-only FP32 rows, matching checkpoint precompute_freqs_cis."""
    import math
    import numpy as np

    rows = []
    dim = config["rope_head_dim"]
    for pos in range(position, position + steps):
        for compressed in (False, True):
            base = config["compress_rope_theta" if compressed else "rope_theta"]
            f = 1 / np.power(
                np.float32(base), np.arange(0, dim, 2, dtype=np.float32) / dim
            )
            if compressed:

                def corrected(rotations, base=base):
                    return (
                        dim
                        * math.log(
                            config["original_seq_len"] / (rotations * 2 * math.pi)
                        )
                        / (2 * math.log(base))
                    )

                low = max(math.floor(corrected(config["beta_fast"])), 0)
                high = min(math.ceil(corrected(config["beta_slow"])), dim - 1)
                ramp = np.clip(
                    (np.arange(dim // 2, dtype=np.float32) - low)
                    / max(high - low, 1e-3),
                    0,
                    1,
                )
                f = f / config["rope_factor"] * ramp + f * (1 - ramp)
            angle = np.float32(pos) * f
            rows.append(np.concatenate((np.cos(angle), np.sin(angle))))
    return np.asarray(rows, dtype="<f4").tobytes()


def append_rope(s, value, width=512, rotary=64, inverse=False):
    if width < rotary or rotary % 2:
        raise ValueError("RoPE requires complete adjacent pairs")
    s.param("cos", (1, rotary // 2))
    s.param("sin", (1, rotary // 2))
    tail = s.op(
        "tail", f"pl.view({value}, [1, {rotary}], [0, {width-rotary}])", (1, rotary)
    )
    tail = cast(s, "tail_fp32", tail, "FP32")
    pairs = s.op("pairs", f"pl.reshape({tail}, [{rotary//2}, 2])", (rotary // 2, 2))
    rows = s.op(
        "pair_rows", f"pl.transpose({pairs}, axis1=0, axis2=1)", (2, rotary // 2)
    )
    real = s.op("real", f"pl.view({rows}, [1, {rotary//2}], [0, 0])", (1, rotary // 2))
    imag = s.op("imag", f"pl.view({rows}, [1, {rotary//2}], [1, 0])", (1, rotary // 2))
    for name, part, trig in (
        ("ac", real, "cos"),
        ("bd", imag, "sin"),
        ("ad", real, "sin"),
        ("bc", imag, "cos"),
    ):
        s.op(name, f"pl.mul({part}, {trig})", (1, rotary // 2))
    s.op("rotated_real", f"pl.{'add' if inverse else 'sub'}(ac, bd)", (1, rotary // 2))
    s.op(
        "rotated_imag",
        "pl.sub(bc, ad)" if inverse else "pl.add(ad, bc)",
        (1, rotary // 2),
    )
    s.op("join_real", "pl.assemble(pair_rows, rotated_real, [0, 0])", (2, rotary // 2))
    s.op("join_imag", "pl.assemble(join_real, rotated_imag, [1, 0])", (2, rotary // 2))
    s.op("rotated_pairs", "pl.transpose(join_imag, axis1=0, axis2=1)", (rotary // 2, 2))
    s.op("rotated_tail", f"pl.reshape(rotated_pairs, [1, {rotary}])", (1, rotary))
    tail = cast(s, "rounded_tail", "rotated_tail", "BF16")
    out = s.op(
        "rotated_bf16", f"pl.assemble({value}, {tail}, [0, {width-rotary}])", (1, width)
    )
    if inverse:
        value = cast(s, "rotated_fp32", out, "FP32")
        value, _, _ = append_mx_quant(s, "quantized", value, "FP8E4M3FN")
        out = cast(s, "attention_output", value, "BF16")
    return out


def rope_graph(width=512, rotary=64, inverse=False):
    s = Source()
    value = s.param("x", (1, width), "BF16")
    out = append_rope(s, value, width, rotary, inverse)
    return s, out


def rope_source(width=512, rotary=64, inverse=False):
    s, out = rope_graph(width, rotary, inverse)
    return s.render(out, classname="HeadRoPE", output_dtype="BF16"), out
