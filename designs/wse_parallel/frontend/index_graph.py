"""Full-scan checkpoint indexer with MXFP4 key/query storage and exact ranks.

Reduced shape: two index heads of 32 elements. Positions are ranked by the
device, with lower position breaking equal-score ties. Selected-KV consumers
explicitly read these ranks, so a recorded choice cannot release before them.
"""

from quant_graph import append_mx_quant, cast, read_mx


def append_ranks(s, name, scores, count):
    shape = (count, count)
    ones = s.constant(name + "_ones", shape, [[1.0] * count for _ in range(count)])
    zeros = s.constant(name + "_zeros", shape, [[0.0] * count for _ in range(count)])
    ties = s.constant(
        name + "_ties",
        shape,
        [[float(j < i) for j in range(count)] for i in range(count)],
    )
    rows = s.op(name + "_rows", f"pl.mul({ones}, {scores})", shape)
    columns = s.op(name + "_columns", f"pl.transpose({rows}, axis1=0, axis2=1)", shape)
    greater = s.select(name + "_greater", rows, columns, ones, zeros, 4)
    equal = s.select(name + "_equal", rows, columns, ties, zeros, 0)
    precedence = s.op(name + "_precedence", f"pl.add({greater}, {equal})", shape)
    return s.op(name, f"pl.row_sum({precedence})", (count, 1))


def append_indexer(
    s,
    name,
    x,
    qr,
    latent,
    position,
    ratio,
    capacity,
    cache="index_cache",
    scales="index_scales",
):
    count = (position + 1) // ratio
    if not 0 < count <= capacity <= 256:
        raise ValueError("reduced full-scan indexer requires 1..256 valid positions")
    s.param(cache, (capacity, 32), "FP4")
    s.param(scales, (capacity, 1), "UINT8")
    s.param(name + "_wq", (32, 64))
    s.param(name + "_weights_proj", (32, 2))
    s.param(name + "_rope", (32, 32))
    if latent is not None:
        s.param(name + "_wk", (32, 32))
        s.param(name + "_gamma", (1, 32))
        s.param(name + "_key_rope", (32, 32))
        projected = s.op(
            name + "_key_projection", f"pl.matmul({latent}, {name}_wk)", (1, 32)
        )
        projected = cast(s, name + "_key_bf16", projected, "BF16")
        projected = cast(s, name + "_key_fp32", projected, "FP32")
        normalized = s.rms(name + "_key_norm", projected, name + "_gamma")
        normalized = cast(s, name + "_key_norm_bf16", normalized, "BF16")
        normalized = cast(s, name + "_key_norm_fp32", normalized, "FP32")
        rotated = s.op(
            name + "_key_rotated", f"pl.matmul({normalized}, {name}_key_rope)", (1, 32)
        )
        _, packed, scale = append_mx_quant(s, name + "_key_quant", rotated)
        cache = s.op(
            name + "_cache_updated",
            f"pl.assemble({cache}, {packed}, [{position//ratio}, 0])",
            (capacity, 32),
        )
        scales = s.op(
            name + "_scales_updated",
            f"pl.assemble({scales}, {scale}, [{position//ratio}, 0])",
            (capacity, 1),
        )
    packed = s.op(
        name + "_valid_packed", f"pl.view({cache}, {[count,32]}, [0, 0])", (count, 32)
    )
    encoded = s.op(
        name + "_valid_scales", f"pl.view({scales}, {[count,1]}, [0, 0])", (count, 1)
    )
    keys = read_mx(s, name + "_keys", packed, encoded, count, 32)
    kt = s.op(name + "_keys_t", f"pl.transpose({keys}, axis1=0, axis2=1)", (32, count))
    query = s.op(name + "_q_projection", f"pl.matmul({qr}, {name}_wq)", (1, 64))
    query = cast(s, name + "_q_bf16", query, "BF16")
    query = cast(s, name + "_q_fp32", query, "FP32")
    weights = s.op(name + "_weights", f"pl.matmul({x}, {name}_weights_proj)", (1, 2))
    weights = cast(s, name + "_weights_bf16", weights, "BF16")
    weights = cast(s, name + "_weights_fp32", weights, "FP32")
    weights = s.op(name + "_weights_scaled", f"pl.mul({weights}, 0.125)", (1, 2))
    total = None
    for head in range(2):
        h = name + f"_h{head}"
        q = s.op(h + "_q", f"pl.view({query}, [1, 32], [0, {head*32}])", (1, 32))
        rotated = s.op(h + "_rotated", f"pl.matmul({q}, {name}_rope)", (1, 32))
        q, _, _ = append_mx_quant(s, h + "_quant", rotated)
        scores = s.op(h + "_dot", f"pl.matmul({q}, {kt})", (1, count))
        scores = cast(s, h + "_dot_bf16", scores, "BF16")
        scores = cast(s, h + "_dot_fp32", scores, "FP32")
        positive = s.clamp_scalar(h + "_relu", scores, "maxs", 0.0)
        weight = s.op(h + "_weight", f"pl.view({weights}, [1, 1], [0, {head}])", (1, 1))
        weighted = s.op(h + "_weighted", f"pl.mul({positive}, {weight})", (1, count))
        weighted = cast(s, h + "_weighted_bf16", weighted, "BF16")
        weighted = cast(s, h + "_weighted_fp32", weighted, "FP32")
        total = (
            weighted
            if total is None
            else s.op(name + "_scores", f"pl.add({total}, {weighted})", (1, count))
        )
    total = cast(s, name + "_scores_bf16", total, "BF16")
    total = cast(s, name + "_scores_fp32", total, "FP32")
    ranks = append_ranks(s, name + "_ranks", total, count)
    return ranks, cache, scales


def selection_flag(s, name, ranks, slot, topk):
    rank = s.op(name + "_rank", f"pl.view({ranks}, [1, 1], [{slot}, 0])", (1, 1))
    limit = s.constant(name + "_limit", (1, 1), [[float(topk)]])
    one = s.constant(name + "_one", (1, 1), [[1.0]])
    zero = s.constant(name + "_zero", (1, 1), [[0.0]])
    return s.select(name, rank, limit, one, zero, 2)


def append_decode_score(s, count):
    """Packed FP4 query/key dot products, then the reference BF16 boundary."""
    for name, rows in (("q", 32), ("key", count)):
        s.param(name + "_packed", (rows, 128), "FP4")
        s.param(name + "_scales", (rows, 4), "UINT8")
        read_mx(s, name, name + "_packed", name + "_scales", rows, 128)
    key = s.op("key_transposed", "pl.transpose(key, axis1=0, axis2=1)", (128, count))
    dot = s.op("dot", f"pl.matmul(q, {key})", (32, count))
    return cast(s, "score_bf16", dot, "BF16")


def decode_score_source(count):
    from attention_graph import Source

    s = Source()
    out = append_decode_score(s, count)
    return s, s.render(out, "IndexPackedScores", "BF16"), out


def append_score_reduction(s, count, scores):
    """Per-head ReLU, weighted BF16 products, and their BF16 reduction."""
    s.param("weights", (32, 1), "BF16")
    scores = cast(s, "scores_fp32", scores, "FP32")
    weights = cast(s, "weights_fp32", "weights", "FP32")
    s.op("scaled", f"pl.mul({weights}, {1 / 64!r})", (32, 1))
    scaled = cast(s, "scaled_bf16", "scaled", "BF16")
    weights = cast(s, "scaled_fp32", scaled, "FP32")
    flat = s.op(
        "flat_scores", f"pl.reshape({scores}, [1, {32 * count}])", (1, 32 * count)
    )
    positive = s.clamp_scalar("flat_positive", flat, "maxs", 0.0)
    positive = s.op("positive", f"pl.reshape({positive}, [32, {count}])", (32, count))
    weighted = s.op("weighted", f"pl.mul({positive}, {weights})", (32, count))
    rounded = cast(s, "weighted_bf16", weighted, "BF16")
    wide = cast(s, "weighted_fp32", rounded, "FP32")
    t = s.op(
        "weighted_transposed", f"pl.transpose({wide}, axis1=0, axis2=1)", (count, 32)
    )
    summed = s.op("summed", f"pl.row_sum({t})", (count, 1))
    row = s.op("score_row", f"pl.reshape({summed}, [1, {count}])", (1, count))
    return cast(s, "reduced_bf16", row, "BF16")


def reduce_score_source(count):
    from attention_graph import Source

    s = Source()
    scores = s.param("scores", (32, count), "BF16")
    out = append_score_reduction(s, count, scores)
    return s, s.render(out, "IndexHeadReduction", "BF16"), out


def score_reduce_source(count):
    from attention_graph import Source

    s = Source()
    dots = append_decode_score(s, count)
    out = append_score_reduction(s, count, dots)
    return s, s.render(out, "IndexScoreAndReduce", "BF16"), out


def candidate_source(count):
    """All blocks fit the budget. Keep reachable blocks and pin the newest."""
    from attention_graph import Source

    s = Source()
    s.param("scores", (1, count), "BF16")
    blocks = (count + 7) // 8
    width = blocks * 8
    scores = cast(s, "scores_fp32", "scores", "FP32")
    pad = s.constant("pad", (1, width), [[float("-inf")] * width])
    padded = s.op("padded", f"pl.assemble({pad}, {scores}, [0, 0])", (1, width))
    matrix = s.op("blocks", f"pl.reshape({padded}, [{blocks}, 8])", (blocks, 8))
    col = (blocks, 1)
    peak = s.op("peak", f"pl.row_max({matrix})", col)
    dead = s.constant("dead", col, [[float("-inf")]] * blocks)
    ones = s.constant("ones", col, [[1.0]] * blocks)
    zeros = s.constant("zeros", col, [[0.0]] * blocks)
    kept = s.select("kept", peak, dead, ones, zeros, 4)
    newest = s.constant("newest", (1, 1), [[1.0]])
    pinned = s.op("pinned", f"pl.assemble({kept}, {newest}, [{blocks - 1}, 0])", col)
    tiles = s.constant("position_ones", (blocks, 8), [[1.0] * 8 for _ in range(blocks)])
    mask = s.op("block_mask", f"pl.mul({tiles}, {pinned})", (blocks, 8))
    flat = s.op("flat_mask", f"pl.reshape({mask}, [1, {width}])", (1, width))
    out = s.op("candidate_mask", f"pl.view({flat}, [1, {count}], [0, 0])", (1, count))
    return s, s.render(out, "IndexCandidateMask"), out


def apply_candidate_source(count):
    from attention_graph import Source

    s = Source()
    shape = (1, count)
    s.param("scores", shape, "BF16")
    mask = s.param("mask", shape)
    scores = cast(s, "scores_fp32", "scores", "FP32")
    zero = s.constant("zero", shape, [[0.0] * count])
    dead = s.constant("dead", shape, [[float("-inf")] * count])
    masked = s.select("masked", mask, zero, scores, dead, 4)
    out = cast(s, "masked_bf16", masked, "BF16")
    return s, s.render(out, "IndexApplyCandidate", "BF16"), out


def all_positions_source(count):
    """Sorted top-k for k == count, in the backing store's position space."""
    from attention_graph import Source

    s = Source()
    positions = s.constant("positions", (1, count), [list(range(count))])
    out = cast(s, "selected", positions, "INT32")
    return s, s.render(out, "IndexSelectAllPositions", "INT32"), out
