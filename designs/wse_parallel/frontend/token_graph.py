"""Linear-space greedy token selection with deterministic lowest-ID ties.

Finite logits are reduced in 256-column groups, then the group maxima are
reduced recursively. No vocabulary-by-vocabulary rank matrix is materialized.
All comparisons, reductions and the INT32 result execute as native Tile ISA.
"""

from quant_graph import cast
from attention_graph import Source


def append_argmax(s, name, logits, count, *, with_score=False):
    if s.shapes[logits] != (1, count) or not 0 < count < 2**24:
        raise ValueError("argmax requires one finite-logit row and exact FP32 IDs")

    def maximum(value, width, prefix):
        if width <= 256:
            return s.op(prefix, f"pl.row_max({value})", (1, 1))
        groups = (width + 255) // 256
        padded = groups * 256
        if padded != width:
            neutral = s.constant(
                prefix + "_padding", (1, padded), [[-3.4028234663852886e38] * padded]
            )
            value = s.op(
                prefix + "_padded",
                f"pl.assemble({neutral}, {value}, [0, 0])",
                (1, padded),
            )
        value = s.op(
            prefix + "_groups", f"pl.reshape({value}, {[groups, 256]})", (groups, 256)
        )
        value = s.op(prefix + "_maxima", f"pl.row_max({value})", (groups, 1))
        value = s.op(
            prefix + "_row", f"pl.reshape({value}, {[1, groups]})", (1, groups)
        )
        return maximum(value, groups, prefix + "_upper")

    best = maximum(logits, count, name + "_maximum")
    # Keep comparison tiles legal even for the checkpoint vocabulary of129280.
    groups = (count + 255) // 256
    padded = groups * 256
    if padded != count:
        neutral = s.constant(
            name + "_padding", (1, padded), [[-3.4028234663852886e38] * padded]
        )
        logits = s.op(
            name + "_padded", f"pl.assemble({neutral}, {logits}, [0, 0])", (1, padded)
        )
    shape = (groups, 256)
    grouped = s.op(name + "_groups", f"pl.reshape({logits}, {list(shape)})", shape)
    ones = s.constant(name + "_ones", shape, [[1.0] * 256 for _ in range(groups)])
    ids = s.constant(
        name + "_negative_ids",
        shape,
        [
            [
                -float(i * 256 + j) if i * 256 + j < count else -float(count)
                for j in range(256)
            ]
            for i in range(groups)
        ],
    )
    absent = s.constant(
        name + "_absent", shape, [[-float(count)] * 256 for _ in range(groups)]
    )
    bests = s.op(name + "_broadcast_max", f"pl.mul({ones}, {best})", shape)
    chosen = s.select(name + "_equal_max", grouped, bests, ids, absent, 0)
    group_ids = s.op(name + "_group_ids", f"pl.row_max({chosen})", (groups, 1))
    row = s.op(
        name + "_ids_row", f"pl.reshape({group_ids}, {[1, groups]})", (1, groups)
    )
    negative = maximum(row, groups, name + "_lowest")
    value = s.op(name + "_fp32", f"pl.mul({negative}, -1.0)", (1, 1))
    if with_score:
        return best, value
    return cast(s, name, value, "INT32")


def token_shard_source(columns, lanes):
    """Produce a maximum and a global token ID from one cyclic output shard."""
    s = Source()
    logits = s.param("logits", (1, columns))
    offset = s.param("first_token", (1, 1))
    best, index = append_argmax(s, "candidate", logits, columns, with_score=True)
    row = s.op("relative_token", f"pl.mul({index}, {float(lanes)})", (1, 1))
    token = s.op("global_token", f"pl.add({row}, {offset})", (1, 1))
    dest = s.constant("pair_buffer", (1, 2), [[0.0, 0.0]])
    pair = s.op("pair_score", f"pl.assemble({dest}, {best}, [0, 0])", (1, 2))
    out = s.op("candidate_pair", f"pl.assemble({pair}, {token}, [0, 1])", (1, 2))
    return s.render(out, "TokenShard"), out, s.constants


def token_merge_source(lanes, count):
    """Choose the lowest global token ID across all tied maximum scores."""
    s = Source()
    shape = (1, lanes)
    scores = s.param("scores", shape)
    ids = s.param("token_ids", shape)
    max_score = s.op("score_max", f"pl.row_max({scores})", (1, 1))
    # Broadcast the maximum before the elementwise compare for native lowering.
    ones = s.constant("valid_lanes", shape, [[1.0] * lanes])
    maxima = s.op("broadcast_max", f"pl.mul({ones}, {max_score})", shape)
    neg_ids = s.op("negative_ids", f"pl.mul({ids}, -1.0)", shape)
    absent = s.constant("absent", shape, [[-float(count)] * lanes])
    s.select("chosen", scores, maxima, neg_ids, absent, 0)
    chosen = s.op("negative_winner", "pl.row_max(chosen)", (1, 1))
    winner = s.op("winner", f"pl.mul({chosen}, -1.0)", (1, 1))
    out = cast(s, "token", winner, "INT32")
    return s.render(out, "TokenMerge", output_dtype="INT32"), out, s.constants
