"""Checkpoint sparse-attention numerical order, after device index gathering.

The pinned inference/kernel.py uses 64-position online softmax, FP32 running
statistics, BF16 unnormalized probabilities for PV, and BF16 output. Input
values here are FP32 views of already rounded BF16 Q/KV, not new precision.
"""

from attention_graph import Source
from quant_graph import cast


def append_sparse_attention(
    s, prefix, query, selected_kv, sinks, *, packed_inputs=False
):
    heads, dim = s.shapes[query]
    count, kv_dim = s.shapes[selected_kv]
    if dim != kv_dim or count < 1 or s.shapes[sinks] != (heads, 1):
        raise ValueError("sparse attention Q/KV/sink shape mismatch")
    if packed_inputs:
        query = cast(s, "query_fp32", query, "FP32")
    maximum = s.constant(prefix + "_initial_max", (heads, 1), [[-1e30]] * heads)
    denominator = s.constant(prefix + "_initial_sum", (heads, 1), [[0.0]] * heads)
    accumulated = s.constant(
        prefix + "_initial_output", (heads, dim), [[0.0] * dim for _ in range(heads)]
    )
    for begin in range(0, count, 64):
        valid = min(64, count - begin)
        p = prefix + f"_block{begin//64}"
        values = s.op(
            p + "_kv",
            f"pl.view({selected_kv}, [{valid}, {dim}], [{begin}, 0])",
            (valid, dim),
        )
        if packed_inputs:
            values = cast(s, p + "_kv_fp32", values, "FP32")
        keys = s.op(
            p + "_keys", f"pl.transpose({values}, axis1=0, axis2=1)", (dim, valid)
        )
        scores = s.op(p + "_dot", f"pl.matmul({query}, {keys})", (heads, valid))
        scaled = s.op(p + "_scaled", f"pl.mul({scores}, {dim**-0.5!r})", (heads, valid))
        block_max = s.op(p + "_max", f"pl.row_max({scaled})", (heads, 1))
        current_max = s.select(
            p + "_running_max", maximum, block_max, maximum, block_max, 4
        )
        change = s.op(
            p + "_max_change", f"pl.sub({maximum}, {current_max})", (heads, 1)
        )
        rescale = s.op(p + "_rescale", f"pl.exp({change})", (heads, 1))
        shifted = s.op(
            p + "_shifted", f"pl.sub({scaled}, {current_max})", (heads, valid)
        )
        probability = s.op(p + "_exp", f"pl.exp({shifted})", (heads, valid))
        block_sum = s.op(p + "_sum", f"pl.row_sum({probability})", (heads, 1))
        old_sum = s.op(p + "_old_sum", f"pl.mul({denominator}, {rescale})", (heads, 1))
        denominator = s.op(
            p + "_running_sum", f"pl.add({old_sum}, {block_sum})", (heads, 1)
        )
        probability = cast(s, p + "_prob_bf16", probability, "BF16")
        probability = cast(s, p + "_prob_fp32", probability, "FP32")
        partial = s.op(p + "_pv", f"pl.matmul({probability}, {values})", (heads, dim))
        old_output = s.op(
            p + "_old_output", f"pl.mul({accumulated}, {rescale})", (heads, dim)
        )
        accumulated = s.op(
            p + "_running_output", f"pl.add({old_output}, {partial})", (heads, dim)
        )
        maximum = current_max
    sink_delta = s.op(prefix + "_sink_delta", f"pl.sub({sinks}, {maximum})", (heads, 1))
    sink_exp = s.op(prefix + "_sink_exp", f"pl.exp({sink_delta})", (heads, 1))
    denominator = s.op(
        prefix + "_denominator", f"pl.add({denominator}, {sink_exp})", (heads, 1)
    )
    output = s.op(
        prefix + "_normalized", f"pl.div({accumulated}, {denominator})", (heads, dim)
    )
    output = cast(s, prefix + "_bf16", output, "BF16")
    return cast(s, prefix + "_output", output, "FP32")


def streamed_attention_source(count, dim, heads=1):
    """Use BF16 Q/KV and widen each tile only after it is made available."""
    s = Source()
    query = s.param("query", (heads, dim), "BF16")
    values = s.param("input", (count, dim), "BF16")
    sinks = s.param("sinks", (heads, 1))
    out = append_sparse_attention(
        s, "attention", query, values, sinks, packed_inputs=True
    )
    return s, s.render(out, "StreamedSparseAttention"), out
