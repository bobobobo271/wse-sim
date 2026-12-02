"""One reduced layer-0 diagnostic: mHC -> attention/KV -> mHC -> MoE -> mHC."""

from attention_graph import Source, append_attention
from mhc_graph import append_mixes, append_post
from moe_graph import append_moe


def layer_source(
    experts,
    position=127,
    extra_kv=None,
    return_constants=False,
    return_builder=False,
    quantized_moe=False,
    packed_swa=False,
    tensor_parallel=1,
    expert_count=16,
):
    s = Source(tensor_parallel=tensor_parallel)
    s.param("residual", (4, 32))
    s.param("pre_mix", (1, 4))
    s.param("ffn_gamma", (1, 32))
    apre, apost, acomb = append_mixes(s, "hc_attn", "residual")
    s.op("attn_input", "pl.matmul(pre_mix, residual)", (1, 32))
    attention = append_attention(s, position, "attn_input", extra_kv, packed_swa)
    intermediate = append_post(
        s, "attention_residual", attention, "residual", apost, acomb
    )
    fpre, fpost, fcomb = append_mixes(s, "hc_ffn", intermediate)
    s.op("ffn_collapsed", f"pl.matmul({apre}, {intermediate})", (1, 32))
    ffn_input = s.rms("ffn_input", "ffn_collapsed", "ffn_gamma")
    if quantized_moe:
        from quant_graph import cast
        from quant_moe_graph import append_quant_moe

        ffn_input = cast(s, "ffn_input_bf16", ffn_input, "BF16")
        ffn_input = cast(s, "ffn_input_rounded", ffn_input, "FP32")
        moe = append_quant_moe(s, ffn_input, experts, expert_count)
    else:
        moe = append_moe(s, ffn_input, experts, expert_count)
    hidden = append_post(s, "layer_hidden", moe, intermediate, fpost, fcomb)
    s.op("layer_flat", f"pl.reshape({hidden}, [1, 128])", (1, 128))
    s.param("layer_output_buffer", (1, 132))
    s.op(
        "layer_with_hidden",
        "pl.assemble(layer_output_buffer, layer_flat, [0, 0])",
        (1, 132),
    )
    s.op("layer_output", f"pl.assemble(layer_with_hidden, {fpre}, [0, 128])", (1, 132))
    if return_builder:
        return s
    source = s.render("layer_output", "LayerGraph")
    return (source, s.constants) if return_constants else source
