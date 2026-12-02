"""Resident matrix layout and runs of equivalent output-row shards."""

from itertools import groupby

from .costs import SSM_MODEL
from .router_panel import PANEL_SCRATCH_BYTES

WEIGHTS = {
    "mhc.attention.coefficients": "hc_attn_fn",
    "mhc.ffn.coefficients": "hc_ffn_fn",
    "compressor.projection": "attn.compressor.wkv.weight",
    "compressor.gate": "attn.compressor.wgate.weight",
    "index.key_projection": "attn.indexer.wk.weight",
    "index.weights": "attn.indexer.weights_proj.weight",
    "lm_head": None,
}
TP_DTYPE = {"bf16": ("BF16", 2), "fp32": ("F32", 4)}
MAPPING = "replicated per card, output rows cyclic over 136 cores"
ROUTER_MODEL = "resident-router-tp8-v1"
ROUTER_CORES = 8
ROUTER_MAPPING = "replicated per card, contiguous output panels on eight cores"
ROUTER_BIAS_MAPPING = "replicated per card, text router owner core"


def router_first_core(layer):
    return layer % (136 // ROUTER_CORES) * ROUTER_CORES


def router_staging(hidden, experts, split_panel=False):
    # A BF16 activation copy, FP32 cast results, one logits shard, and the
    # owner's gathered logits. Reserve the owner bound on every active lane.
    shard = experts // ROUTER_CORES
    logits = 256 + PANEL_SCRATCH_BYTES if split_panel else 4 * shard
    used = 2 * hidden + 4 * hidden * (1 + shard) + logits + 4 * experts
    return (used + 63) // 64 * 64


def tensor_id(name, layer):
    suffix = WEIGHTS[name]
    return f"layers.{layer}.{suffix}" if suffix else "head.weight"


def resident_layout(placements, name, layer, shape, dtype, profile):
    if name not in WEIGHTS or dtype not in TP_DTYPE or profile != SSM_MODEL:
        return None
    storage, element_bytes = TP_DTYPE[dtype]
    _, k, n = shape
    p = placements.get(tensor_id(name, layer))
    if (
        p
        and p["tier"] == "SRAM"
        and p["mapping"] == MAPPING
        and p["shape"] == [n, k]
        and p.get("planned_storage_dtype", p["storage_dtype"]) == storage
        and p["row_bytes"] == k * element_bytes
    ):
        return p
    return None


def cyclic_runs(columns, first_core, width=136):
    """Return (first core, core count, columns per core) for the audited layout."""
    q, r = divmod(columns, width)
    counts = (q + ((i - first_core) % width < r) for i in range(width))
    start = 0
    for n, run in groupby(counts):
        length = sum(1 for _ in run)
        if n:
            yield start, length, n
        start += length
