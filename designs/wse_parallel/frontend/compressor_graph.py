"""Source-owned compressor, state append and packed KV backing operations."""

from quant_graph import cast, append_kv_quant


def append_compressor(
    s, prefix, x, position, ratio, kv_state, score_state, weight_prefix="compressor"
):
    if ratio not in (1, 2):
        raise ValueError("checkpoint compressor ratios are one or two")
    s.param(weight_prefix + "_wkv", (32, 32))
    s.param(weight_prefix + "_gamma", (1, 32))
    bx = cast(s, prefix + "_x_bf16", x, "BF16")
    fx = cast(s, prefix + "_x_fp32", bx, "FP32")
    kv = s.op(prefix + "_projection", f"pl.matmul({fx}, {weight_prefix}_wkv)", (1, 32))
    if ratio == 2:
        s.param(weight_prefix + "_wgate", (32, 32))
        score = s.op(
            prefix + "_gate", f"pl.matmul({fx}, {weight_prefix}_wgate)", (1, 32)
        )
        kv_state = s.op(
            prefix + "_kv_state",
            f"pl.assemble({kv_state}, {kv}, [{position%ratio}, 0])",
            (2, 32),
        )
        score_state = s.op(
            prefix + "_score_state",
            f"pl.assemble({score_state}, {score}, [{position%ratio}, 0])",
            (2, 32),
        )
        if (position + 1) % ratio:
            return None, kv_state, score_state
        transposed = s.op(
            prefix + "_score_transpose",
            f"pl.transpose({score_state}, axis1=0, axis2=1)",
            (32, 2),
        )
        maximum = s.op(prefix + "_gate_max", f"pl.row_max({transposed})", (32, 1))
        shifted = s.op(
            prefix + "_gate_shift", f"pl.sub({transposed}, {maximum})", (32, 2)
        )
        exp = s.op(prefix + "_gate_exp", f"pl.exp({shifted})", (32, 2))
        total = s.op(prefix + "_gate_sum", f"pl.row_sum({exp})", (32, 1))
        prob = s.op(prefix + "_gate_prob", f"pl.div({exp}, {total})", (32, 2))
        transposed_kv = s.op(
            prefix + "_kv_transpose",
            f"pl.transpose({kv_state}, axis1=0, axis2=1)",
            (32, 2),
        )
        weighted = s.op(
            prefix + "_weighted", f"pl.mul({prob}, {transposed_kv})", (32, 2)
        )
        summed = s.op(prefix + "_sum", f"pl.row_sum({weighted})", (32, 1))
        kv = s.op(
            prefix + "_pooled", f"pl.transpose({summed}, axis1=0, axis2=1)", (1, 32)
        )
    bkv = cast(s, prefix + "_pooled_bf16", kv, "BF16")
    fkv = cast(s, prefix + "_pooled_fp32", bkv, "FP32")
    normalized = s.rms(prefix + "_norm", fkv, weight_prefix + "_gamma")
    # Official RMSNorm returns the input dtype. Keep this cast explicit.
    bn = cast(s, prefix + "_norm_bf16", normalized, "BF16")
    normalized = cast(s, prefix + "_latent", bn, "FP32")
    return normalized, kv_state, score_state


def append_compressed_kv(
    s, prefix, latent, rope, cache, scales, position, ratio, capacity
):
    """Index-key consumers must use latent before this post-RoPE quantizer."""
    rotated = s.op(prefix + "_rotated", f"pl.matmul({latent}, {rope})", (1, 32))
    output, packed, scale = append_kv_quant(s, prefix + "_quant", rotated)
    row = s.op(prefix + "_packed_row", f"pl.reshape({packed}, [1, 32])", (1, 32))
    scale_row = s.op(prefix + "_scale_row", f"pl.reshape({scale}, [1, 2])", (1, 2))
    slot = position // ratio
    cache = s.op(
        prefix + "_cache_updated",
        f"pl.assemble({cache}, {row}, [{slot}, 0])",
        (capacity, 32),
    )
    scales = s.op(
        prefix + "_scales_updated",
        f"pl.assemble({scales}, {scale_row}, [{slot}, 0])",
        (capacity, 2),
    )
    return output, cache, scales


def read_compressed_row(s, prefix, cache, scales, slot):
    row = s.op(prefix + "_packed", f"pl.view({cache}, [1, 32], [{slot}, 0])", (1, 32))
    scale = s.op(prefix + "_scale", f"pl.view({scales}, [1, 2], [{slot}, 0])", (1, 2))
    values = cast(s, prefix + "_values", row, "FP32")
    decoded_scales = cast(s, prefix + "_decoded_scale", scale, "FP32")
    grouped = s.op(prefix + "_groups", f"pl.reshape({values}, [2, 16])", (2, 16))
    grouped_scales = s.op(
        prefix + "_group_scale", f"pl.reshape({decoded_scales}, [2, 1])", (2, 1)
    )
    scaled = s.op(prefix + "_scaled", f"pl.mul({grouped}, {grouped_scales})", (2, 16))
    bf = cast(s, prefix + "_bf16", scaled, "BF16")
    fp = cast(s, prefix + "_fp32", bf, "FP32")
    return s.op(prefix, f"pl.reshape({fp}, [1, 32])", (1, 32))


def projection_source(hidden, columns, output_dtype):
    """Native cyclic weight shard, widened from resident BF16 storage."""
    from attention_graph import Source

    s = Source()
    s.param("hidden", (1, hidden), "BF16")
    s.param("weights", (hidden, columns), "BF16")
    x = cast(s, "x", "hidden", "FP32")
    weights = cast(s, "w", "weights", "FP32")
    out = s.op("projection", f"pl.matmul({x}, {weights})", (1, columns))
    if output_dtype == "BF16":
        out = cast(s, "projected_bf16", out, "BF16")
    return s.render(out, "CompressorProjectionShard", output_dtype), out


def pool_norm_source(width, ratio, eps):
    """Projection state in native precision, through BF16 RMSNorm writeback."""
    from attention_graph import Source

    s = Source(norm_eps=eps)
    s.param("gamma", (1, width), "BF16")
    if ratio == 1:
        value = s.param("projection", (1, width), "BF16")
    else:
        row = (1, width)
        s.param("values", (2, width))
        s.param("scores", (2, width))
        for offset in (0, 1):
            for name in ("values", "scores"):
                s.op(
                    f"{name}{offset}",
                    f"pl.view({name}, [1, {width}], [{offset}, 0])",
                    row,
                )
        s.select("peak", "scores0", "scores1", "scores0", "scores1", 4)
        for i in (0, 1):
            s.op(f"shift{i}", f"pl.sub(scores{i}, peak)", row)
            s.op(f"exp{i}", f"pl.exp(shift{i})", row)
        s.op("total", "pl.add(exp0, exp1)", row)
        for i in (0, 1):
            s.op(f"prob{i}", f"pl.div(exp{i}, total)", row)
            s.op(f"weighted{i}", f"pl.mul(values{i}, prob{i})", row)
        pooled = s.op("pooled", "pl.add(weighted0, weighted1)", row)
        value = cast(s, "pooled_bf16", pooled, "BF16")
    x = cast(s, "latent_fp32", value, "FP32")
    gamma = cast(s, "gamma_fp32", "gamma", "FP32")
    out = s.rms("normalized", x, gamma)
    out = cast(s, "latent_bf16", out, "BF16")
    return s.render(out, "CompressorPoolNorm", "BF16"), out
