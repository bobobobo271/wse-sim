"""Decode complete selected long-KV rows: FP4 plus E4M3 scales per 16 values."""

from attention_graph import Source
from quant_graph import cast


def source(rows):
    if rows <= 0:
        raise ValueError("selected KV decode requires nonempty rows")
    s = Source()
    s.param("codes", (rows, 512), "FP4")
    s.param("scales", (rows, 32), "FP8E4M3FN")
    values = cast(s, "values", "codes", "FP32")
    scales = cast(s, "scale_values", "scales", "FP32")
    values = s.op("groups", f"pl.reshape({values}, [{rows * 32}, 16])", (rows * 32, 16))
    scales = s.op("factors", f"pl.reshape({scales}, [{rows * 32}, 1])", (rows * 32, 1))
    scaled = s.op("scaled", f"pl.mul({values}, {scales})", (rows * 32, 16))
    result = cast(s, "rounded", scaled, "BF16")
    out = s.op("kv_bf16", f"pl.reshape({result}, [{rows}, 512])", (rows, 512))
    return s.render(out, "SelectedKVDecode", "BF16"), out
