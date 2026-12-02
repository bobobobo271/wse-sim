"""Checkpoint-precision reduced MoE: FP4 routed / FP8 shared weight backing.

FP8 activations and packed weights are decoded by real device instructions,
then accumulated by native FP32 CUBE and rounded to BF16 as in linear().
"""

from moe_graph import append_router
from quant_graph import append_mx_quant, cast, read_mx
from engram_graph import decode_block_weight


def packed_weight(s, prefix, kind, input_features, output_features):
    packed = s.param(prefix + "_packed", (output_features, input_features), kind)
    scale_shape = (
        (output_features, input_features // 32)
        if kind == "FP4"
        else (output_features // 32, input_features // 32)
    )
    scales = s.param(prefix + "_scales", scale_shape, "UINT8")
    if kind == "FP4":
        weight = read_mx(
            s, prefix + "_weight", packed, scales, output_features, input_features
        )
        return s.op(
            prefix + "_transposed",
            f"pl.transpose({weight}, axis1=0, axis2=1)",
            (input_features, output_features),
        )
    return decode_block_weight(
        s, prefix + "_weight", packed, scales, output_features, input_features
    )


def linear(s, prefix, x, kind, output_features=32):
    batch, input_features = s.shapes[x]
    if kind not in ("FP4", "FP8E4M3FN") or input_features % 32 or output_features % 32:
        raise ValueError("quantized linear requires complete 32-element scale blocks")
    activation, _, _ = append_mx_quant(s, prefix + "_activation", x, "FP8E4M3FN")
    weight = packed_weight(s, prefix, kind, input_features, output_features)
    result = s.op(
        prefix + "_accumulated",
        f"pl.matmul({activation}, {weight})",
        (batch, output_features),
    )
    result = cast(s, prefix + "_bf16", result, "BF16")
    return cast(s, prefix + "_output", result, "FP32")


def tiled_linear(
    s, prefix, x, kind, output_features, k_tile, n_tile, *, bf16_output=False
):
    """Bounded projection; quantize each K slice once, round after FP32 sums."""
    batch, input_features = s.shapes[x]
    if (
        batch != 1
        or kind not in ("FP4", "FP8E4M3FN")
        or any(
            w <= 0 or w % 32 for w in (input_features, output_features, k_tile, n_tile)
        )
    ):
        raise ValueError(
            "tiled packed linear requires one token and complete scale blocks"
        )
    if bf16_output and output_features != n_tile:
        raise ValueError("direct BF16 writeback requires one output panel")
    activation = []
    for begin in range(0, input_features, k_tile):
        k = min(k_tile, input_features - begin)
        part = s.op(
            f"{prefix}_x_k{begin}", f"pl.view({x}, [1,{k}], [0,{begin}])", (1, k)
        )
        decoded, _, _ = append_mx_quant(
            s, f"{prefix}_activation_k{begin}", part, "FP8E4M3FN"
        )
        activation.append((begin, k, decoded))
    if not bf16_output:
        result = s.constant(
            prefix + "_buffer", (1, output_features), [[0.0] * output_features]
        )
    for begin in range(0, output_features, n_tile):
        n = min(n_tile, output_features - begin)
        accumulated = None
        for start, k, decoded in activation:
            tile = f"{prefix}_n{begin}_k{start}"
            weight = packed_weight(s, tile, kind, k, n)
            partial = s.op(tile + "_matmul", f"pl.matmul({decoded}, {weight})", (1, n))
            accumulated = (
                partial
                if accumulated is None
                else s.op(tile + "_sum", f"pl.add({accumulated}, {partial})", (1, n))
            )
        rounded = cast(s, f"{prefix}_n{begin}_bf16", accumulated, "BF16")
        if bf16_output:
            return rounded
        rounded = cast(s, f"{prefix}_n{begin}_fp32", rounded, "FP32")
        name = (
            prefix + "_output"
            if begin + n == output_features
            else f"{prefix}_n{begin}_joined"
        )
        result = s.op(
            name, f"pl.assemble({result}, {rounded}, [0,{begin}])", (1, output_features)
        )
    return result


def packed_shard_source(k, n, precision, k_tile, n_tile, *, bf16_output=False):
    """One physical output shard with resident BF16 input and packed weights."""
    from attention_graph import Source

    s = Source()
    x = s.param("x", (1, k), "BF16")
    widened = cast(s, "packed_input_fp32", x, "FP32")
    result = tiled_linear(
        s, "packed", widened, precision, n, k_tile, n_tile, bf16_output=bf16_output
    )
    return (
        s,
        s.render(result, "PackedProjectionShard", "BF16" if bf16_output else "FP32"),
        result,
    )


def append_swiglu(s, prefix, gate, up, weight=None):
    """Clamp the two FP32 accumulation views and store one BF16 activation."""
    shape = s.shapes[gate]
    gate = s.clamp_scalar(prefix + "_gate", gate, "mins", 10.0)
    up = s.clamp_scalar(prefix + "_up_low", up, "maxs", -10.0)
    up = s.clamp_scalar(prefix + "_up", up, "mins", 10.0)
    sigmoid = s.sigmoid(prefix + "_sigmoid", gate)
    silu = s.op(prefix + "_silu", f"pl.mul({sigmoid}, {gate})", shape)
    value = s.op(prefix + "_activated", f"pl.mul({silu}, {up})", shape)
    if weight:
        value = s.op(prefix + "_weighted", f"pl.mul({value}, {weight})", shape)
    return cast(s, prefix + "_hidden_bf16", value, "BF16")


def swiglu_source(columns, weighted):
    from attention_graph import Source

    source = Source()
    source.param("gate", (1, columns), "BF16")
    source.param("up", (1, columns), "BF16")
    weight = source.param("weight", (1, 1)) if weighted else None
    gate = cast(source, "gate_fp32", "gate", "FP32")
    up = cast(source, "up_fp32", "up", "FP32")
    result = append_swiglu(source, "swiglu", gate, up, weight)
    return source.render(result, "PackedExpertSwiGLU", "BF16"), result


def expert(s, prefix, x, kind, weight=None, intermediate=32):
    batch, hidden = s.shapes[x]
    gate = linear(s, prefix + "_w1", x, kind, intermediate)
    up = linear(s, prefix + "_w3", x, kind, intermediate)
    value = append_swiglu(s, prefix, gate, up, weight)
    value = cast(s, prefix + "_hidden_fp32", value, "FP32")
    result = linear(s, prefix + "_w2", value, kind, hidden)
    return s.op(
        prefix + "_output", f"pl.reshape({result}, {[batch, hidden]})", (batch, hidden)
    )


def append_quant_moe(s, x, selected, expert_count=16, intermediate=32):
    batch, hidden = s.shapes[x]
    if batch != 1:
        raise ValueError(
            "MoE fragment consumes one request; batch orchestration owns request groups"
        )
    if len(set(selected)) != 6 or any(e < 0 or e >= expert_count for e in selected):
        raise ValueError("six distinct expert decisions required")
    if expert_count == 384:
        for e in range(expert_count):
            for suffix in ("w1", "w2", "w3"):
                out_size, in_size = (
                    (hidden, intermediate) if suffix == "w2" else (intermediate, hidden)
                )
                s.param(f"expert{e}_{suffix}_packed", (out_size, in_size), "FP4")
                s.param(
                    f"expert{e}_{suffix}_scales", (out_size, in_size // 32), "UINT8"
                )
    weights = append_router(s, x, expert_count)
    result = s.constant("routed_zero", (1, hidden), [[0.0] * hidden])
    for e in sorted(selected):
        weight = s.op(
            f"expert{e}_routing_weight", f"pl.view({weights}, [1, 1], [0, {e}])", (1, 1)
        )
        value = expert(s, f"expert{e}", x, "FP4", weight, intermediate)
        result = s.op(f"expert{e}_combined", f"pl.add({result}, {value})", (1, hidden))
    shared = expert(s, "shared", x, "FP8E4M3FN", intermediate=intermediate)
    result = s.op("moe_sum", f"pl.add({result}, {shared})", (1, hidden))
    result = cast(s, "moe_bf16", result, "BF16")
    return cast(s, "moe_output", result, "FP32")
