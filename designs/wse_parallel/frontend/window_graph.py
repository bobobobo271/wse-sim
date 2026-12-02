"""Production SWA: BF16 RMSNorm/RoPE, packed backing update and decode."""

from attention_graph import Source
from quant_graph import append_mx_pack, cast, read_mx
from rope_graph import append_rope


def pack_source():
    s = Source(norm_eps=1e-20)
    s.param("projection", (1, 512), "BF16")
    s.param("gamma", (1, 512), "BF16")
    x = cast(s, "projection_fp32", "projection", "FP32")
    gamma = cast(s, "gamma_fp32", "gamma", "FP32")
    x = s.rms("normalized", x, gamma)
    x = cast(s, "normalized_bf16", x, "BF16")
    x = append_rope(s, x)
    x = cast(s, "rotated_fp32", x, "FP32")
    codes, scales, _ = append_mx_pack(s, "window", x, "FP8E4M3FN")
    return (
        s,
        s.render(codes, "WindowPack", "FP8E4M3FN", additional=[(scales, "UINT8")]),
        codes,
        scales,
    )


def append_source(slot):
    if not 0 <= slot < 128:
        raise ValueError("SWA slot outside 128-row ring")
    s = Source()
    s.param("codes", (1, 512), "FP8E4M3FN")
    s.param("scales", (1, 16), "UINT8")
    s.param("ring_codes", (128, 512), "FP8E4M3FN")
    s.param("ring_scales", (128, 16), "UINT8")
    scales = s.op(
        "updated_scales", f"pl.assemble(ring_scales, scales, [{slot}, 0])", (128, 16)
    )
    codes = s.op(
        "updated_codes", f"pl.assemble(ring_codes, codes, [{slot}, 0])", (128, 512)
    )
    return (
        s,
        s.render(codes, "WindowAppend", "FP8E4M3FN", additional=[(scales, "UINT8")]),
        codes,
        scales,
    )


def unpack_source():
    s = Source()
    codes = s.param("ring_codes", (128, 512), "FP8E4M3FN")
    scales = s.param("ring_scales", (128, 16), "UINT8")
    out = read_mx(s, "window_bf16", codes, scales, 128, 512, output_dtype="BF16")
    return s, s.render(out, "WindowUnpack", "BF16"), out
