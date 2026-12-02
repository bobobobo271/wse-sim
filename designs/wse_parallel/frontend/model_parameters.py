"""Immutable checkpoint-parameter roles in the reduced functional program.

State, positional RoPE matrices and initialized output buffers are deliberately
absent. Only these parameters may share an allocation across decode steps.
"""

import re


def immutable_parameter(name):
    return name in {
        "gamma",
        "qgamma",
        "kvgamma",
        "ffn_gamma",
        "wqa",
        "wqb",
        "wkv",
        "wob",
        "woa0",
        "woa1",
        "sink0",
        "sink1",
        "router",
        "router_bias",
        "compressor_wkv",
        "compressor_wgate",
        "compressor_gamma",
        "index_wk",
        "index_wq",
        "index_weights_proj",
        "index_gamma",
        "multipliers",
        "engram_table",
        "engram_table_scales",
        "engram_wkv",
        "engram_wkv_scales",
        "engram_q_weight",
        "engram_k_weight",
    } or bool(
        re.fullmatch(
            r"(?:(?:expert\d+|shared)_w[123](?:_packed|_scales)?|hc_(?:attn|ffn)_(?:fn|base|scale))",
            name,
        )
    )
