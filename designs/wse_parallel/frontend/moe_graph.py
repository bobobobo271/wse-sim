"""Real PyPTO router and expert graph for validated decision replay.

The replay selects six expert weight sets using the independent functional
execution. Device comparisons recompute all ranks; only device-derived masked
scores produce routing weights. The SYS boundary before expert work gates
consumption on completion of those decisions. CPU/SSM ranks must agree.
"""

from attention_graph import Source


def combine_source(hidden):
    """Owner-local FP32 accumulation of seven complete BF16 expert outputs."""
    from quant_graph import cast

    s = Source()
    shape = (1, hidden)
    names = [f"routed{i}" for i in range(6)] + ["shared"]
    for name in names:
        s.param(name, shape, "BF16")
    total = "0.0"
    for i, name in enumerate(names):
        wide = cast(s, name + "_fp32", name, "FP32")
        total = s.op(f"combine_sum{i}", f"pl.add({wide}, {total})", shape)
    out = cast(s, "combined_bf16", total, "BF16")
    return s.render(out, "ExpertCombine", output_dtype="BF16"), out


def append_router_panel(s, x, weight, prefix=""):
    """Widen one resident BF16 shard and compute its 48 logits."""
    from quant_graph import cast

    a = cast(s, prefix + ("input_fp32" if prefix else "activation_fp32"), x, "FP32")
    b = cast(s, prefix + "weight_fp32", weight, "FP32")
    return s.op(prefix + "logits", f"pl.matmul({a}, {b})", (1, s.shapes[weight][1]))


def append_logit_join(s, storage, panels):
    offset = 0
    for index, part in enumerate(panels):
        name = "router_logits" if index + 1 == len(panels) else f"logits_join{index}"
        storage = s.op(
            name, f"pl.assemble({storage}, {part}, [0, {offset}])", s.shapes[storage]
        )
        offset += s.shapes[part][1]
    return storage


def resident_panel_source(hidden, columns=48):
    s = Source()
    s.param("activation", (1, hidden), "BF16")
    s.param("weight", (hidden, columns), "BF16")
    out = append_router_panel(s, "activation", "weight")
    return s, s.render(out, "ResidentRouterPanel"), out


def resident_owner_source():
    s = Source()
    panels = [s.param(f"panel{i}", (1, 48)) for i in range(8)]
    storage = s.param("logits_buffer", (1, 384))
    logits = append_logit_join(s, storage, panels)
    out = append_router(s, logits, 384, logits=logits, ranks_name="resident_ranks")
    return s, s.render(out, "ResidentRouterOwner"), out


def append_router(s, x, expert_count=16, *, logits=None, ranks_name="router_ranks"):
    if expert_count < 6:
        raise ValueError("router requires at least six experts")
    hidden = s.shapes[x][1]
    for name, shape in {
        "router": (hidden, expert_count),
        "router_bias": (1, expert_count),
        "ones_matrix": (expert_count, expert_count),
        "zeros_matrix": (expert_count, expert_count),
        "tie_precedence": (expert_count, expert_count),
        "rank_limit": (expert_count, 1),
        "zeros_column": (expert_count, 1),
    }.items():
        if name == "router" and logits is not None:
            continue
        if expert_count != 384 or name not in {
            "ones_matrix",
            "zeros_matrix",
            "tie_precedence",
        }:
            s.param(name, shape)
    if logits is None:
        logits = s.op("router_logits", f"pl.matmul({x}, router)", (1, expert_count))
    elif s.shapes[logits] != (1, expert_count):
        raise ValueError("router requires all expert logits")
    s.op("router_exp", f"pl.exp({logits})", (1, expert_count))
    s.op("router_logarg", "pl.add(router_exp, 1.0)", (1, expert_count))
    s.unary("router_softplus", "router_logarg", "log")
    s.unary("router_scores", "router_softplus", "sqrt")
    s.op("router_biased", "pl.add(router_scores, router_bias)", (1, expert_count))
    if expert_count == 384:
        from topk_graph import append_topk_ranks

        append_topk_ranks(s, ranks_name, "router_biased", expert_count, 6)
    else:
        s.op(
            "score_rows",
            "pl.mul(ones_matrix, router_biased)",
            (expert_count, expert_count),
        )
        s.op(
            "score_columns",
            "pl.transpose(score_rows, axis1=0, axis2=1)",
            (expert_count, expert_count),
        )
        s.select(
            "greater", "score_rows", "score_columns", "ones_matrix", "zeros_matrix", 4
        )
        s.select(
            "ties", "score_rows", "score_columns", "tie_precedence", "zeros_matrix", 0
        )
        s.op("precedes", "pl.add(greater, ties)", (expert_count, expert_count))
        s.op(ranks_name, "pl.row_sum(precedes)", (expert_count, 1))
    s.op(
        "scores_column",
        "pl.transpose(router_scores, axis1=0, axis2=1)",
        (expert_count, 1),
    )
    s.select(
        "selected_scores",
        ranks_name,
        "rank_limit",
        "scores_column",
        "zeros_column",
        2,
    )
    s.op(
        "selected_row",
        "pl.transpose(selected_scores, axis1=0, axis2=1)",
        (1, expert_count),
    )
    s.op("weight_sum", "pl.row_sum(selected_row)", (1, 1))
    s.op("weight_eps", "pl.add(weight_sum, 1e-20)", (1, 1))
    s.op("weights_normalized", "pl.div(selected_row, weight_eps)", (1, expert_count))
    return s.op("routing_weights", "pl.mul(weights_normalized, 1.5)", (1, expert_count))


def append_expert(s, name, x, weight=None):
    for suffix, shape in {"w1": (32, 32), "w3": (32, 32), "w2": (32, 32)}.items():
        s.param(name + "_" + suffix, shape)
    s.op(name + "_gate_raw", f"pl.matmul({x}, {name}_w1)", (1, 32))
    s.op(name + "_up_raw", f"pl.matmul({x}, {name}_w3)", (1, 32))
    s.clamp_scalar(name + "_gate", name + "_gate_raw", "mins", 10.0)
    s.clamp_scalar(name + "_up_low", name + "_up_raw", "maxs", -10.0)
    s.clamp_scalar(name + "_up", name + "_up_low", "mins", 10.0)
    s.sigmoid(name + "_sigmoid", name + "_gate")
    s.op(name + "_silu", f"pl.mul({name}_sigmoid, {name}_gate)", (1, 32))
    value = s.op(name + "_activated", f"pl.mul({name}_silu, {name}_up)", (1, 32))
    if weight:
        value = s.op(name + "_weighted", f"pl.mul({value}, {weight})", (1, 32))
    return s.op(name + "_output", f"pl.matmul({value}, {name}_w2)", (1, 32))


def append_moe(s, x, experts, expert_count=16):
    if (
        len(experts) != 6
        or len(set(experts)) != 6
        or any(e < 0 or e >= expert_count for e in experts)
    ):
        raise ValueError("replay requires exactly six distinct validated expert IDs")
    if expert_count == 384:
        # In the checkpoint-count case all shards occupy backing storage,
        # including experts not selected in this particular replay step.
        for e in range(expert_count):
            for suffix in ("w1", "w2", "w3"):
                s.param(f"expert{e}_{suffix}", (32, 32))
    weights = append_router(s, x, expert_count)
    result = append_expert(s, "shared", x)
    for e in experts:
        name = f"expert{e}"
        weight = s.op(
            name + "_routing_weight", f"pl.view({weights}, [1, 1], [0, {e}])", (1, 1)
        )
        value = append_expert(s, name, x, weight)
        result = s.op(name + "_combined", f"pl.add({result}, {value})", (1, 32))
    return result


def moe_source(experts):
    s = Source()
    s.param("x", (1, 32))
    output = append_moe(s, "x", experts)
    return s.render(output, "MoeGraph"), output
