"""Complete index-query pack and coupled compressed-KV/index-key pack."""

from attention_graph import Source
from quant_graph import append_kv_pack, append_mx_pack, cast
from rope_graph import append_rope


def source_frequency_table(position, steps, config):
    from rope_graph import frequency_table

    both = frequency_table(position - 1, steps, config)
    return b"".join(both[step * 512 + 256 : (step + 1) * 512] for step in range(steps))


def key_fragment(normalize):
    s = Source(norm_eps=1e-20)
    x = s.param("projection", (1, 128), "BF16")
    if normalize:
        gamma = s.param("gamma", (1, 128), "BF16")
        x = cast(s, "projection_fp32", x, "FP32")
        gamma = cast(s, "gamma_fp32", gamma, "FP32")
        x = cast(s, "normalized_bf16", s.rms("normalized", x, gamma), "BF16")
    x = append_rope(s, x, width=128)
    x = cast(s, "rotated_fp32", x, "FP32")
    codes, scales, _ = append_mx_pack(s, "packed", x, "FP4")
    return s, codes, scales


def query_source():
    s = Source()
    s.param("query", (32, 128), "BF16")
    for name in ("cos", "sin"):
        s.param(name, (1, 32))
    codes = s.op(
        "query_codes_buffer", "pl.create_tensor([32, 128], dtype=pl.FP4)", (32, 128)
    )
    scales = s.op(
        "query_scales_buffer", "pl.create_tensor([32, 4], dtype=pl.UINT8)", (32, 4)
    )
    for head in range(32):
        row = s.op(
            f"query_head{head}", f"pl.view(query, [1, 128], [{head}, 0])", (1, 128)
        )
        fragment, packed, encoded = key_fragment(False)
        mapped = s.import_fragment(
            fragment, f"h{head}_", {"projection": row, "cos": "cos", "sin": "sin"}
        )
        packed = s.op(
            f"codes{head}", f"pl.reshape({mapped[packed]}, [1, 128])", (1, 128)
        )
        encoded = s.op(
            f"scales{head}", f"pl.reshape({mapped[encoded]}, [1, 4])", (1, 4)
        )
        scales = s.op(
            f"query_scales{head}",
            f"pl.assemble({scales}, {encoded}, [{head}, 0])",
            (32, 4),
        )
        codes = s.op(
            f"query_codes{head}",
            f"pl.assemble({codes}, {packed}, [{head}, 0])",
            (32, 128),
        )
    return (
        s,
        s.render(codes, "IndexQueryPack", "FP4", additional=[(scales, "UINT8")]),
        codes,
        scales,
    )


def source_pack():
    s = Source()
    s.param("key_projection", (1, 128), "BF16")
    s.param("gamma", (1, 128), "BF16")
    s.param("latent", (1, 512), "BF16")
    for name in ("cos", "sin"):
        s.param(name, (1, 32))
    key, kc, ks = key_fragment(True)
    mapped = s.import_fragment(
        key,
        "index_",
        {"projection": "key_projection", "gamma": "gamma", "cos": "cos", "sin": "sin"},
    )
    x = append_rope(s, "latent")
    x = cast(s, "main_fp32", x, "FP32")
    codes, scales, _ = append_kv_pack(s, "main", x, bf16=False)
    outputs = [(scales, "FP8E4M3FN"), (mapped[kc], "FP4"), (mapped[ks], "UINT8")]
    return (
        s,
        s.render(codes, "CompressedSourcePack", "FP4", additional=outputs),
        codes,
        [name for name, _ in outputs],
    )
