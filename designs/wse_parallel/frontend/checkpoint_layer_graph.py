"""One complete layer with checkpoint BF16 boundaries and quantized projections."""

from checkpoint_attention_graph import append_attention, bf16_value
from mhc_graph import append_mixes, append_post
from quant_moe_graph import append_quant_moe


def append_layer(s, shape, position, residual, pre_mix, experts, expert_count=16, intermediate=32, extra_kv=None):
    hidden = shape.hidden
    s.param("ffn_gamma", (1, hidden))
    apre, apost, acomb = append_mixes(s, "hc_attn", residual)
    collapsed = s.op("attn_input_acc", f"pl.matmul({pre_mix}, {residual})", (1, hidden))
    collapsed = bf16_value(s, "attn_input", collapsed)
    attention = append_attention(s, shape, position, collapsed, extra_kv)
    residual = append_post(s, "attention_residual_acc", attention, residual, apost, acomb)
    residual = bf16_value(s, "attention_residual", residual)
    fpre, fpost, fcomb = append_mixes(s, "hc_ffn", residual)
    collapsed = s.op("ffn_collapsed_acc", f"pl.matmul({apre}, {residual})", (1, hidden))
    collapsed = bf16_value(s, "ffn_collapsed", collapsed)
    normalized = bf16_value(s, "ffn_input", s.rms("ffn_norm_acc", collapsed, "ffn_gamma"))
    moe = append_quant_moe(s, normalized, experts, expert_count, intermediate)
    result = append_post(s, "layer_hidden_acc", moe, residual, fpost, fcomb)
    return bf16_value(s, "layer_hidden", result), fpre
