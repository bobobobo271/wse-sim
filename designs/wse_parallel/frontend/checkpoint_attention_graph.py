"""Parameterized checkpoint attention with declared packed weights and rounding.

Shapes are logical dimensions. Extra compressed KV is supplied by the caller's
device compressor/index/gather graph; this module owns this layer's SWA ring.
"""

from dataclasses import dataclass
from quant_graph import cast, append_mx_quant, read_mx
from quant_moe_graph import linear
from sparse_attention_graph import append_sparse_attention


@dataclass(frozen=True)
class AttentionShape:
    hidden: int = 5120
    heads: int = 64
    head_dim: int = 512
    q_rank: int = 1280
    o_rank: int = 1024
    groups: int = 8
    rope_dim: int = 64
    window: int = 128

    def validate(self):
        if (
            min(
                self.hidden,
                self.heads,
                self.head_dim,
                self.q_rank,
                self.o_rank,
                self.groups,
            )
            < 1
            or self.heads % self.groups
            or any(
                x % 32 for x in (self.hidden, self.head_dim, self.q_rank, self.o_rank)
            )
            or not 0 < self.rope_dim <= self.head_dim
            or self.rope_dim % 2
            or self.window != 128
        ):
            raise ValueError("invalid checkpoint attention dimensions/alignment")


def bf16_value(s, name, value):
    return cast(s, name, cast(s, name + "_bf16", value, "BF16"), "FP32")


def rotate(s, name, value, matrix, rotary_dim):
    rows, dim = s.shapes[value]
    tail = s.op(
        name + "_tail",
        f"pl.view({value}, [{rows}, {rotary_dim}], [0, {dim-rotary_dim}])",
        (rows, rotary_dim),
    )
    rotated = s.op(
        name + "_rotated", f"pl.matmul({tail}, {matrix})", (rows, rotary_dim)
    )
    rotated = bf16_value(s, name + "_rounded", rotated)
    # The new SSA version replaces only the tail. No later reader consumes
    # the unrotated input version; the dependency remains explicit in IR.
    return s.op(
        name, f"pl.assemble({value}, {rotated}, [0, {dim-rotary_dim}])", (rows, dim)
    )


def append_attention(s, shape, position, x, extra_kv=None):
    shape.validate()
    d, h, hd, qr, rank, groups = (
        shape.hidden,
        shape.heads,
        shape.head_dim,
        shape.q_rank,
        shape.o_rank,
        shape.groups,
    )
    if s.shapes[x] != (1, d) or position < 127:
        raise ValueError("one request and a full initial SWA window required")
    for name, dims in {
        "gamma": (1, d),
        "qgamma": (1, qr),
        "kvgamma": (1, hd),
        "rope": (shape.rope_dim, shape.rope_dim),
        "inverse_rope": (shape.rope_dim, shape.rope_dim),
        "sinks": (h, 1),
    }.items():
        s.param(name, dims)
    normalized = bf16_value(s, "normalized", s.rms("norm_acc", x, "gamma"))
    qa = linear(s, "wqa", normalized, "FP8E4M3FN", qr)
    query_latent = bf16_value(s, "qr", s.rms("qr_acc", qa, "qgamma"))
    query = linear(s, "wqb", query_latent, "FP8E4M3FN", h * hd)
    query = s.op("queries", f"pl.reshape({query}, [{h}, {hd}])", (h, hd))
    query = rotate(s, "query_rotated", query, "rope", shape.rope_dim)
    kv = linear(s, "wkv", normalized, "FP8E4M3FN", hd)
    kv = bf16_value(s, "kv_normalized", s.rms("kv_norm_acc", kv, "kvgamma"))
    kv = rotate(s, "kv_rotated", kv, "rope", shape.rope_dim)
    _, packed, scales = append_mx_quant(s, "kv_quantized", kv, "FP8E4M3FN")
    s.param("cache_packed", (128, hd), "FP8E4M3FN")
    s.param("cache_scales", (128, hd // 32), "UINT8")
    updated = s.op(
        "cache_packed_updated",
        f"pl.assemble(cache_packed, {packed}, [{position%128}, 0])",
        (128, hd),
    )
    scale = s.op("kv_scale_row", f"pl.reshape({scales}, [1, {hd//32}])", (1, hd // 32))
    scale_update = s.op(
        "cache_scales_updated",
        f"pl.assemble(cache_scales, {scale}, [{position%128}, 0])",
        (128, hd // 32),
    )
    selected = read_mx(s, "window_kv", updated, scale_update, 128, hd)
    if extra_kv is not None:
        extra = extra_kv(s, normalized, query_latent)
        count, width = s.shapes[extra]
        if width != hd:
            raise ValueError("compressed KV head dimension mismatch")
        joined = s.constant(
            "kv_join_buffer",
            (128 + count, hd),
            [[0.0] * hd for _ in range(128 + count)],
        )
        joined = s.op(
            "kv_window_joined",
            f"pl.assemble({joined}, {selected}, [0, 0])",
            (128 + count, hd),
        )
        selected = s.op(
            "kv_selected",
            f"pl.assemble({joined}, {extra}, [128, 0])",
            (128 + count, hd),
        )
    output = append_sparse_attention(s, "sparse", query, selected, "sinks")
    output = rotate(s, "unrotated", output, "inverse_rope", shape.rope_dim)
    group_width = h // groups * hd
    grouped = s.op(
        "output_groups",
        f"pl.reshape({output}, [{groups}, {group_width}])",
        (groups, group_width),
    )
    grouped, _, _ = append_mx_quant(s, "output_quantized", grouped, "FP8E4M3FN")
    assembled = s.constant(
        "group_output_buffer", (1, groups * rank), [[0.0] * (groups * rank)]
    )
    for group in range(groups):
        p = f"woa{group}"
        weight = s.param(p + "_weight", (rank, group_width), "BF16")
        weight = cast(s, p + "_decoded", weight, "FP32")
        weight = s.op(
            p + "_transposed",
            f"pl.transpose({weight}, axis1=0, axis2=1)",
            (group_width, rank),
        )
        value = s.op(
            p + "_input",
            f"pl.view({grouped}, [1, {group_width}], [{group}, 0])",
            (1, group_width),
        )
        value = s.op(p + "_acc", f"pl.matmul({value}, {weight})", (1, rank))
        value = bf16_value(s, p + "_output", value)
        assembled = s.op(
            p + "_joined",
            f"pl.assemble({assembled}, {value}, [0, {group*rank}])",
            (1, groups * rank),
        )
    return linear(s, "wob", assembled, "FP8E4M3FN", d)
