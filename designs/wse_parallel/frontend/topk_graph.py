"""Stable device top-k ranks with linear workspace and a declared sentinel.

Selected positions receive ranks0..k-1; every other position receives k.
Scores must be finite and strictly greater than -FLT_MAX, which is reserved
as the removal sentinel. Smallest-ID ties match the routing contract.
"""

from token_graph import append_argmax
from quant_graph import cast


def append_topk_ranks(s, name, scores, count, topk):
    if s.shapes[scores] != (1, count) or not 0 < topk <= count < 2**24:
        raise ValueError("stable top-k requires one finite score row")
    groups = (count + 255) // 256
    padded = groups * 256
    shape = (groups, 256)
    neutral = -3.4028234663852886e38
    buffer = s.constant(name + "_padding", (1, padded), [[neutral] * padded])
    row = s.op(
        name + "_padded", f"pl.assemble({buffer}, {scores}, [0, 0])", (1, padded)
    )
    remaining = s.op(name + "_groups", f"pl.reshape({row}, {list(shape)})", shape)
    ids = s.constant(
        name + "_ids",
        shape,
        [[float(i * 256 + j) for j in range(256)] for i in range(groups)],
    )
    ones = s.constant(name + "_ones", shape, [[1.0] * 256 for _ in range(groups)])
    excluded = s.constant(
        name + "_excluded", shape, [[neutral] * 256 for _ in range(groups)]
    )
    ranks = s.constant(
        name + "_unselected", shape, [[float(topk)] * 256 for _ in range(groups)]
    )
    for rank in range(topk):
        prefix = name + f"_top{rank}"
        row = s.op(
            prefix + "_row", f"pl.reshape({remaining}, {[1, padded]})", (1, padded)
        )
        chosen = append_argmax(s, prefix + "_id", row, padded)
        chosen = cast(s, prefix + "_fp32", chosen, "FP32")
        broadcast = s.op(prefix + "_broadcast", f"pl.mul({ones}, {chosen})", shape)
        value = s.constant(
            prefix + "_rank", shape, [[float(rank)] * 256 for _ in range(groups)]
        )
        ranks = s.select(prefix + "_ranks", ids, broadcast, value, ranks, 0)
        remaining = s.select(prefix + "_remove", ids, broadcast, excluded, remaining, 0)
    row = s.op(name + "_rank_row", f"pl.reshape({ranks}, {[1, padded]})", (1, padded))
    valid = s.op(name + "_valid", f"pl.view({row}, {[1, count]}, [0, 0])", (1, count))
    return s.op(name, f"pl.transpose({valid}, axis1=0, axis2=1)", (count, 1))
