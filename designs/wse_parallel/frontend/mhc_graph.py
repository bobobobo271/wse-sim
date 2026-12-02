"""Checkpoint mHC coefficient topology in real PyPTO; reduced FP32 gate."""

from attention_graph import Source
from quant_graph import cast


def append_mixes(s, name, residual):
    streams, hidden = s.shapes[residual]
    if streams != 4:
        raise ValueError("checkpoint mHC requires four residual streams")
    width = streams * hidden
    for suffix, shape in {"fn": (width, 24), "base": (1, 24), "scale": (1, 3)}.items():
        s.param(name + "_" + suffix, shape)
    s.op(name + "_flat", f"pl.reshape({residual}, [1, {width}])", (1, width))
    projected = s.op(name + "_linear", f"pl.matmul({name}_flat, {name}_fn)", (1, 24))
    mixed = append_mix_rms(s, name, name + "_flat", projected)
    return append_sinkhorn(s, name, mixed, name + "_base", name + "_scale")


def append_mix_rms(s, name, flat, projected):
    width = s.shapes[flat][1]
    s.op(name + "_sq", f"pl.mul({flat}, {flat})", (1, width))
    s.op(name + "_sum", f"pl.row_sum({name}_sq)", (1, 1))
    s.op(name + "_mean", f"pl.mul({name}_sum, {1/width!r})", (1, 1))
    s.op(name + "_eps", f"pl.add({name}_mean, {s.norm_eps!r})", (1, 1))
    inv = s.unary(name + "_inv", name + "_eps", "rsqrt")
    return s.op(name + "_mix", f"pl.mul({projected}, {inv})", (1, 24))


def mix_rms_source(width, norm_eps):
    s = Source(norm_eps=norm_eps)
    s.param("flat", (1, width))
    s.param("projected", (1, 24))
    out = append_mix_rms(s, "hc", "flat", "projected")
    return s.render(out, "MhcCoefficientRms")


def coefficient_shard_source(hidden):
    width = 4 * hidden
    s = Source()
    s.param("residual", (4, hidden), "BF16")
    s.param("weight", (width, 1))
    wide = cast(s, "residual_fp32", "residual", "FP32")
    s.op("flat", f"pl.reshape({wide}, [1, {width}])", (1, width))
    out = s.op("projection", "pl.matmul(flat, weight)", (1, 1))
    return s.render(out, "MhcCoefficientShard"), out


def coefficient_rms_source(hidden, norm_eps):
    width = 4 * hidden
    s = Source(norm_eps=norm_eps)
    s.param("residual", (4, hidden), "BF16")
    s.param("projected", (1, 24))
    wide = cast(s, "residual_fp32", "residual", "FP32")
    flat = s.op("flat", f"pl.reshape({wide}, [1, {width}])", (1, width))
    out = append_mix_rms(s, "hc", flat, "projected")
    return s.render(out, "MhcCoefficientCorrection"), out


def append_pre_norm(s, hidden):
    s.param("residual", (4, hidden), "BF16")
    s.param("mix", (1, 4))
    s.param("gamma", (1, hidden), "BF16")
    residual = cast(s, "residual_fp32", "residual", "FP32")
    collapsed = s.op("collapse", f"pl.matmul(mix, {residual})", (1, hidden))
    rounded = cast(s, "collapse_bf16", collapsed, "BF16")
    activation = cast(s, "collapse_fp32", rounded, "FP32")
    gamma = cast(s, "gamma_fp32", "gamma", "FP32")
    normalized = s.rms("normalize", activation, gamma)
    return cast(s, "normalized_bf16", normalized, "BF16")


def pre_norm_source(hidden, norm_eps):
    s = Source(norm_eps=norm_eps)
    out = append_pre_norm(s, hidden)
    return s.render(out, "MhcPreNorm", output_dtype="BF16"), out


def append_sinkhorn(s, name, mixed, base, scale):
    """Produce all gates after the shared projection and RMS correction."""
    for j, (part, offset, width) in enumerate(
        [("pre", 0, 4), ("post", 4, 4), ("comb", 8, 16)]
    ):
        p = name + "_" + part
        s.op(p + "_v", f"pl.view({mixed}, [1, {width}], [0, {offset}])", (1, width))
        s.op(
            p + "_base",
            f"pl.view({base}, [1, {width}], [0, {offset}])",
            (1, width),
        )
        s.op(p + "_scale", f"pl.view({scale}, [1, 1], [0, {j}])", (1, 1))
        s.op(p + "_scaled", f"pl.mul({p}_v, {p}_scale)", (1, width))
        s.op(p + "_logits", f"pl.add({p}_scaled, {p}_base)", (1, width))
        if part in ("pre", "post"):
            s.sigmoid(p + "_sigmoid", p + "_logits")
            s.op(
                p,
                f"pl.{'add' if part=='pre' else 'mul'}({p}_sigmoid, {'1e-6' if part=='pre' else '2.0'})",
                (1, width),
            )
    p = name + "_comb"
    s.op(p + "_matrix", f"pl.reshape({p}_logits, [4, 4])", (4, 4))
    s.op(p + "_max", f"pl.row_max({p}_matrix)", (4, 1))
    s.op(p + "_shift", f"pl.sub({p}_matrix, {p}_max)", (4, 4))
    s.op(p + "_exp", f"pl.exp({p}_shift)", (4, 4))
    s.op(p + "_sum", f"pl.row_sum({p}_exp)", (4, 1))
    s.op(p + "_softmax", f"pl.div({p}_exp, {p}_sum)", (4, 4))
    value = s.op(p + "_positive", f"pl.add({p}_softmax, 1e-6)", (4, 4))
    # Exact official order: softmax+eps, column normalization, then 19
    # row/column normalization pairs. This is compile-time unrolling of IR.
    for iteration in range(20):
        if iteration:
            q = p + f"_r{iteration}"
            s.op(q + "_sum", f"pl.row_sum({value})", (4, 1))
            s.op(q + "_eps", f"pl.add({q}_sum, 1e-6)", (4, 1))
            value = s.op(q, f"pl.div({value}, {q}_eps)", (4, 4))
        q = p + f"_c{iteration}"
        s.op(q + "_t", f"pl.transpose({value}, axis1=0, axis2=1)", (4, 4))
        s.op(q + "_sum", f"pl.row_sum({q}_t)", (4, 1))
        s.op(q + "_eps", f"pl.add({q}_sum, 1e-6)", (4, 1))
        s.op(q + "_norm", f"pl.div({q}_t, {q}_eps)", (4, 4))
        value = s.op(q, f"pl.transpose({q}_norm, axis1=0, axis2=1)", (4, 4))
    return name + "_pre", name + "_post", value


def append_post(s, name, output, residual, post, comb):
    hidden = s.shapes[residual][1]
    s.op(name + "_post_t", f"pl.transpose({post}, axis1=0, axis2=1)", (4, 1))
    s.op(name + "_expanded", f"pl.mul({name}_post_t, {output})", (4, hidden))
    # Official hc_post reduces the first hc axis of
    # comb[..., input, output, None] * residual[..., input, None, hidden].
    transposed = s.op(
        name + "_comb_t", f"pl.transpose({comb}, axis1=0, axis2=1)", (4, 4)
    )
    s.op(name + "_residual", f"pl.matmul({transposed}, {residual})", (4, hidden))
    return s.op(name, f"pl.add({name}_expanded, {name}_residual)", (4, hidden))


def post_source(hidden):
    s = Source()
    s.param("residual", (4, hidden), "BF16")
    s.param("sublayer", (1, hidden), "BF16")
    s.param("post", (1, 4))
    s.param("comb", (4, 4))
    residual = cast(s, "residual_fp32", "residual", "FP32")
    sublayer = cast(s, "sublayer_fp32", "sublayer", "FP32")
    mixed = append_post(s, "updated", sublayer, residual, "post", "comb")
    out = cast(s, "updated_bf16", mixed, "BF16")
    return s.render(out, "MhcPostUpdate", output_dtype="BF16"), out


def mhc_source(hidden=32):
    s = Source()
    s.param("residual", (4, hidden))
    s.param("sublayer", (1, hidden))
    _, post, comb = append_mixes(s, "hc", "residual")
    out = append_post(s, "output", "sublayer", "residual", post, comb)
    return s.render(out, "MhcGraph")


def sinkhorn_source():
    s = Source()
    mixed = s.param("mixed", (1, 24))
    base = s.param("base", (1, 24))
    scale = s.param("scale", (1, 3))
    pre, post, comb = append_sinkhorn(s, "hc", mixed, base, scale)
    flat = s.op("matrix_flat", f"pl.reshape({comb}, [1, 16])", (1, 16))
    out = s.constant("out_buffer", (1, 24), [[0.0] * 24])
    for name, offset in ((pre, 0), (post, 4), (flat, 8)):
        out = s.op(name + "_out", f"pl.assemble({out}, {name}, [0, {offset}])", (1, 24))
    return s.render(out, "MhcSinkhorn"), out


def coefficients_composite_source(hidden=5120):
    """All 24 BF16-input coefficient shards, followed by owner RMS and Sinkhorn.

    The explicit names identify device stages for the native multi-core adapter.
    The owner consumes the actual shard results through assemble operations.
    """
    s = Source()
    projections = []
    for column in range(24):
        prefix = f"p{column:02d}_"
        residual = s.param(prefix + "residual", (4, hidden), "BF16")
        weight = s.param(prefix + "weight", (4 * hidden, 1))
        wide = cast(s, prefix + "residual_fp32", residual, "FP32")
        flat = s.op(
            prefix + "flat", f"pl.reshape({wide}, [1, {4 * hidden}])", (1, 4 * hidden)
        )
        projections.append(
            s.op(prefix + "projection", f"pl.matmul({flat}, {weight})", (1, 1))
        )
    projected = s.param("gather_buffer", (1, 24))
    for column, projection in enumerate(projections):
        projected = s.op(
            f"gather_{column}",
            f"pl.assemble({projected}, {projection}, [0, {column}])",
            (1, 24),
        )
    residual = s.param("rms_residual", (4, hidden), "BF16")
    wide = cast(s, "rms_residual_fp32", residual, "FP32")
    flat = s.op("rms_flat", f"pl.reshape({wide}, [1, {4 * hidden}])", (1, 4 * hidden))
    mixed = append_mix_rms(s, "rms", flat, projected)
    base = s.param("sink_base", (1, 24))
    scale = s.param("sink_scale", (1, 3))
    pre, post, comb = append_sinkhorn(s, "sink", mixed, base, scale)
    flat = s.op("sink_matrix_flat", f"pl.reshape({comb}, [1, 16])", (1, 16))
    output = s.param("sink_out_buffer", (1, 24))
    for name, offset in ((pre, 0), (post, 4), (flat, 8)):
        output = s.op(
            name + "_out", f"pl.assemble({output}, {name}, [0, {offset}])", (1, 24)
        )
    return s.render(output, "MhcCompleteCoefficients"), output, projections
