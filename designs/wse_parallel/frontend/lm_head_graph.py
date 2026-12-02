"""FP32 next-token logits from checkpoint-format BF16 vocabulary rows."""

from attention_graph import Source
from mhc_graph import append_pre_norm
from quant_graph import cast


def pack_bf16_vocabulary_rows(rows):
    """Materialize one cyclic shard in K-major order without re-rounding bits."""
    if rows.ndim != 2 or rows.dtype.kind != "u" or rows.dtype.itemsize != 2:
        raise ValueError("expected the checkpoint shard as a matrix of BF16 words")
    return rows.T.astype("<u2", copy=False).tobytes(order="C")


def lm_head_source(hidden, columns):
    source = Source()
    source.param("hidden", (1, hidden), "FP32")
    source.param("weights", (hidden, columns), "BF16")
    out = source.op(
        "logits",
        "pl.matmul(hidden, weights, out_dtype=pl.FP32)",
        (1, columns),
    )
    return source.render(out, "VocabularyShard"), out


def output_norm_source(hidden, norm_eps):
    source = Source(norm_eps=norm_eps)
    rounded = append_pre_norm(source, hidden)
    output = cast(source, "head_activation", rounded, "FP32")
    return source.render(output, "VocabularyHeadInput"), output
