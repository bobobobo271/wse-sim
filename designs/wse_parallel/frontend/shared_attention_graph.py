"""Reduced shared-source attention state, including source20 re-index users.

Bindings in the enclosing PyPTO program connect one physical cache allocation
to all its consumers. Query/index weights remain layer-specific. The current
candidate path covers short contexts where all available blocks fit top2048.
"""

from compressor_graph import (
    append_compressor,
    append_compressed_kv,
    read_compressed_row,
)
from index_graph import append_indexer, selection_flag


def shared_extra(s, x, qr, position, layer, selected, capacity=130):
    ratio = 2 if layer < 20 else 1
    count = (position + 1) // ratio
    source = layer in (2, 8, 14, 20)
    index_source = layer in (2, 8, 14, 20, 24, 28, 32, 36)
    s.param("compressed_cache", (capacity, 32), "FP4")
    s.param("compressed_scales", (capacity, 2), "FP8E4M3FN")
    cache, scales = "compressed_cache", "compressed_scales"
    latent = None
    if source:
        s.param("compressor_kv_state", (2, 32))
        s.param("compressor_score_state", (2, 32))
        latent, _, _ = append_compressor(
            s,
            "compressor_step",
            x,
            position,
            ratio,
            "compressor_kv_state",
            "compressor_score_state",
        )
    if index_source:
        ranks, _, _ = append_indexer(
            s, "index", x, qr, latent, position, ratio, capacity
        )
    else:
        ranks = s.param("shared_ranks", (count, 1))
    if layer == 20:
        # Official min(candidate_topk_blocks, available_blocks) branch: all
        # available short-context blocks participate. Still execute block max
        # and reachability; no candidate-gather bandwidth saving is claimed.
        blocks = (count + 7) // 8
        if blocks > 2048:
            raise ValueError(
                "candidate top-k beyond the all-available short-context branch"
            )
        padding = s.constant(
            "candidate_padding", (1, blocks * 8), [[float("-inf")] * (blocks * 8)]
        )
        padded = s.op(
            "candidate_scores_padded",
            f"pl.assemble({padding}, index_scores_fp32, [0, 0])",
            (1, blocks * 8),
        )
        matrix = s.op(
            "candidate_score_blocks",
            f"pl.reshape({padded}, [{blocks}, 8])",
            (blocks, 8),
        )
        maximum = s.op("candidate_max", f"pl.row_max({matrix})", (blocks, 1))
        dead = s.constant("candidate_dead", (blocks, 1), [[float("-inf")]] * blocks)
        ones = s.constant("candidate_ones", (blocks, 1), [[1.0]] * blocks)
        zeros = s.constant("candidate_zeros", (blocks, 1), [[0.0]] * blocks)
        s.select("candidate_keep", maximum, dead, ones, zeros, 4)
    if layer > 20 and index_source:
        # Enclosing binding is source20's completed block mask, not a future
        # host decision. All selected rows retain this actual producer edge.
        candidates = s.param("shared_candidates", ((count + 7) // 8, 1))
    else:
        candidates = None
    if latent is not None:
        s.param("compressed_rope", (32, 32))
        _, cache, scales = append_compressed_kv(
            s,
            "compressed",
            latent,
            "compressed_rope",
            cache,
            scales,
            position,
            ratio,
            capacity,
        )
    output = s.constant(
        "selected_kv_buffer", (len(selected), 32), [[0.0] * 32 for _ in selected]
    )
    for row, slot in enumerate(selected):
        flag = selection_flag(s, f"select{slot}", ranks, slot, len(selected))
        if candidates:
            live = s.op(
                f"candidate{slot}",
                f"pl.view({candidates}, [1, 1], [{slot//8}, 0])",
                (1, 1),
            )
            flag = s.op(f"selected{slot}_valid", f"pl.mul({flag}, {live})", (1, 1))
        decoded = read_compressed_row(s, f"selected{slot}", cache, scales, slot)
        masked = s.op(f"selected{slot}_masked", f"pl.mul({decoded}, {flag})", (1, 32))
        output = s.op(
            f"selected{slot}_joined",
            f"pl.assemble({output}, {masked}, [{row}, 0])",
            (len(selected), 32),
        )
    return output
