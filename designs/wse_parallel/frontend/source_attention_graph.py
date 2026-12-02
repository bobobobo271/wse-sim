"""Compressed KV/index source block, consumed by the ordinary attention graph."""

from compressor_graph import (
    append_compressor,
    append_compressed_kv,
    read_compressed_row,
)
from index_graph import append_indexer, selection_flag


def source_extra(s, x, qr, position, selected, capacity=65):
    s.param("compressor_kv_state", (2, 32))
    s.param("compressor_score_state", (2, 32))
    s.param("compressed_cache", (capacity, 32), "FP4")
    s.param("compressed_scales", (capacity, 2), "FP8E4M3FN")
    s.param("compressed_rope", (32, 32))
    latent, _, _ = append_compressor(
        s,
        "compressor_step",
        x,
        position,
        2,
        "compressor_kv_state",
        "compressor_score_state",
    )
    ranks, _, _ = append_indexer(s, "index", x, qr, latent, position, 2, capacity)
    cache, scales = "compressed_cache", "compressed_scales"
    if latent is not None:
        _, cache, scales = append_compressed_kv(
            s,
            "compressed",
            latent,
            "compressed_rope",
            cache,
            scales,
            position,
            2,
            capacity,
        )
    output = s.constant(
        "selected_kv_buffer", (len(selected), 32), [[0.0] * 32 for _ in selected]
    )
    for row, slot in enumerate(selected):
        flag = selection_flag(s, f"select{slot}", ranks, slot, len(selected))
        decoded = read_compressed_row(s, f"selected{slot}", cache, scales, slot)
        masked = s.op(f"selected{slot}_masked", f"pl.mul({decoded}, {flag})", (1, 32))
        output = s.op(
            f"selected{slot}_joined",
            f"pl.assemble({output}, {masked}, [{row}, 0])",
            (len(selected), 32),
        )
    return output
