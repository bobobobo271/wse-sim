"""Whole output shards with checkpoint FP8 K32 scaled accumulation order."""

from attention_graph import Source
from quant_graph import cast, decode_e8m0


def source(k, n, precision="fp8"):
    if k <= 0 or k % 32 or n <= 0 or precision not in ("fp8", "bf16"):
        raise ValueError("projection requires complete K32 blocks and positive columns")
    s = Source()
    if precision == "bf16":
        a = cast(s, "activation_fp32", s.param("activation", (1, k), "BF16"), "FP32")
        w = cast(s, "weight_fp32", s.param("weight", (k, n), "BF16"), "FP32")
        acc = s.op("accumulated", f"pl.matmul({a}, {w})", (1, n))
    else:
        a = s.param("activation", (1, k), "FP8E4M3FN")
        w = s.param("weight", (k, n), "FP8E4M3FN")
        sa = s.param("activation_scales", (k // 32, 1), "UINT8")
        sw = s.param("weight_scales", (k // 32, n), "UINT8")
        sa = decode_e8m0(s, "activation_scale_fp32", sa)
        sw = s.op(
            "weight_scale_flat", f"pl.reshape({sw}, [{k//32*n}, 1])", (k // 32 * n, 1)
        )
        sw = decode_e8m0(s, "weight_scale_fp32", sw)
        sw = s.op(
            "weight_scale_grid", f"pl.reshape({sw}, [{k//32}, {n}])", (k // 32, n)
        )
        acc = s.constant("zero", (1, n), [[0.0] * n])
        for begin in range(0, k, 32):
            prefix = f"k{begin}"
            av = s.op(
                prefix + "_activation", f"pl.view({a}, [1, 32], [0, {begin}])", (1, 32)
            )
            wv = s.op(
                prefix + "_weight", f"pl.view({w}, [32, {n}], [{begin}, 0])", (32, n)
            )
            av = cast(s, prefix + "_activation_fp32", av, "FP32")
            wv = cast(s, prefix + "_weight_fp32", wv, "FP32")
            dot = s.op(prefix + "_dot", f"pl.matmul({av}, {wv})", (1, n))
            af = s.op(
                prefix + "_activation_scale",
                f"pl.view({sa}, [1, 1], [{begin//32}, 0])",
                (1, 1),
            )
            wf = s.op(
                prefix + "_weight_scale",
                f"pl.view({sw}, [1, {n}], [{begin//32}, 0])",
                (1, n),
            )
            scaled = s.op(prefix + "_scaled_activation", f"pl.mul({dot}, {af})", (1, n))
            scaled = s.op(prefix + "_scaled_weight", f"pl.mul({scaled}, {wf})", (1, n))
            acc = s.op(prefix + "_accumulated", f"pl.add({acc}, {scaled})", (1, n))
    out = cast(s, "projection_bf16", acc, "BF16")
    return s, s.render(out, "DenseProjectionShard", "BF16"), out
