"""Finite row ownership and staging for M32 attention waves.

Each query has its OWN selected KV. A lane handles at most two independent
M8-head matmuls; queries must never be flattened into a shared-K M16 matmul.
Native M8 is supported by tile_codegen.matmul's M<=16 layout.
"""
import math

from .mapping import MAIN, align
from .attention_reductions import INDEX_TOP_K


def row_partitions(rows, lanes=16):
    if not 1 <= rows <= 32 or not 1 <= lanes <= 16:
        raise ValueError('attention wave requires 1..32 rows and 1..16 lanes')
    first = 0
    result = []
    for lane in range(lanes):
        count = rows // lanes + (lane < rows % lanes)
        if count:
            result.append({'lane': lane, 'first': first, 'rows': count})
        first += count
    assert first == rows
    return result


def swa_verification_layout(part, wave_first, *, window=128, positions=4):
    """Old ring rows and current rows share a request-local absolute ordering."""
    request_first = wave_first + part['first']
    origins = {}
    for query in range(request_first,request_first+part['rows']):
        request, verify_pos = divmod(query,positions)
        origins.setdefault(request,verify_pos)
    return tuple((request,old_first,window-old_first) for request,old_first in origins.items())


def projection_exchange(rows, width=4096, lanes=16, element_bytes=2):
    """Column-sharded Q projection -> complete head vectors for owned rows.

Tuples are (source_lane, destination_lane, bytes). Local tuples are retained
for byte conservation; the network route of a local tuple has zero hops.
Every logical element has exactly one source and destination.
"""
    if width <= 0 or width % lanes or element_bytes < 1:
        raise ValueError('uniform projection columns require aligned width')
    columns = width // lanes
    return [(source, p['lane'], p['rows'] * columns * element_bytes)
            for p in row_partitions(rows, lanes) for source in range(lanes)]


def output_exchange(rows, width=4096, lanes=16, element_bytes=2):
    """Owned output rows -> all column-sharded output-projection cores.

Each output projection computes different columns and needs the complete
input rows. Charge these necessary copies, including local pairs for audit.
"""
    if width <= 0 or element_bytes < 1:
        raise ValueError('output width and element size must be positive')
    return [(p['lane'], destination, p['rows'] * width * element_bytes)
            for p in row_partitions(rows, lanes) for destination in range(lanes)]


def attention_bank_layout(bank_stride_bytes=3997696, *, max_rows=32, lanes=16,
                          selected=512, window=128, extra_positions=4):
    """Bound one bank inside the existing 8MB/core two-bank staging region.

The existing separate 4MB/core workspace remains assigned to mHC/norm/index.
This bank explicitly covers packed and widened per-query KV, not a complete
long-term cache. Key/value sharing is across heads of ONE query only.
"""
    parts = row_partitions(max_rows, lanes)
    local_rows = max(p['rows'] for p in parts)
    if min(selected, window, extra_positions) < 0:
        raise ValueError('negative attention position count')
    positions = selected + window + extra_positions
    padded_positions = ((positions + 63) // 64) * 64
    sizes = {
        'hidden_input_bf16': max_rows * 5120 * 2,
        'projection_input_bf16': max_rows * 8192 * 2,
        'queries_bf16': local_rows * 8 * 512 * 2,
        'kv_packed': local_rows * (selected * 288 + (window + extra_positions) * 528),
        'kv_bf16': local_rows * positions * 512 * 2,
        'scores_fp32': local_rows * 8 * padded_positions * 4,
        'probabilities_bf16': local_rows * 8 * padded_positions * 2,
        'head_output_fp32': local_rows * 8 * 512 * 4,
        'hidden_output_bf16': max_rows * 5120 * 2,
        'matmul_tile_scratch': 2 * (32 * 128 * 2 + 128 * 64 * 2 + 32 * 64 * 4),
    }
    fields = {}
    offset = 0
    for name, size in sizes.items():
        offset = align(offset)
        fields[name] = {'offset': offset, 'bytes': size, 'allocated_bytes': align(size)}
        offset += align(size)
    if offset > bank_stride_bytes:
        raise ValueError(f'attention bank needs {offset} B; only {bank_stride_bytes} B available')
    return {'bank_stride_bytes': bank_stride_bytes, 'bank_required_bytes': offset,
            'max_queries_per_lane': local_rows, 'matmul_rows_per_query': 8,
            'fields': fields, 'separate_workspace_bytes': 4000000,
            'release': 'attention output projection and mHC post complete'}


def full_scan_index_layout(bank, workspace_bytes, positions, prefix, *, tiled_score=False,
                           packed_prefix_staging=False, mx_prefix=False, implicit_positions=False):
    """Bind two index waves to existing SRAM without overlapping lifetimes."""
    if not 0 < prefix <= positions:
        raise ValueError('full-scan overlap requires a visible immutable prefix')
    rows = 32
    workers = len(MAIN)
    candidate_record_bytes = 8
    candidate_row = workers * min(512, math.ceil(positions/workers)) * candidate_record_bytes
    prefix_sram = align(math.ceil(prefix*128*2/workers))
    wave_workspace = align(candidate_row) + align(rows*5120*8)
    workspace_need = prefix_sram + 2*wave_workspace
    if packed_prefix_staging:
        packed_prefix = dict(offset=workspace_need,bytes=align(math.ceil(prefix/workers)*68))
        workspace_need += packed_prefix['bytes']
    if implicit_positions and positions != workers * INDEX_TOP_K:
        raise ValueError('implicit positions require one full top-k shard per worker')
    privately_banked = dict(
        query=rows*32*128*2,
        private_keys=math.ceil(rows*(positions-prefix)*128*2/workers),
        scores=math.ceil(rows*positions*4/workers),
        local_candidates=math.ceil(rows*candidate_row/workers),
        score_tile=32*64*4,
    )
    if implicit_positions:
        # The merge reads the score table directly and reconstructs positions.
        # It never writes a separate per-core list in the attention bank.
        privately_banked.pop('local_candidates')
    if mx_prefix:
        # E4M3 values and one E8M0 scale per 32 values, kept separately
        # from the BF16 query consumed by the mixed private key tile.
        privately_banked['query_mx'] = rows*32*(128+4)
    if tiled_score:
        # Two windows of eight FP32 Cube results, reused after Vec consumes them.
        privately_banked['score_tile'] *= 2*8
        # Separate from the residual and candidate workspaces for both waves.
        weights_offsets = [workspace_need, workspace_need+align(rows*32*4)]
        workspace_need += 2*align(rows*32*4)
    end = bank['bank_required_bytes']
    bank_fields = {}
    for name, size in privately_banked.items():
        bank_fields[name] = dict(offset=end,valid_bytes=size)
        end += align(size)
    if workspace_need > workspace_bytes or end > bank['bank_stride_bytes']:
        raise ValueError('two index waves exceed reserved SRAM')
    layout = dict(immutable_prefix_per_core=prefix_sram,
                workspace_bank_offsets=[prefix_sram,prefix_sram+wave_workspace],
                workspace_used=workspace_need,workspace_capacity=workspace_bytes,
                bank_need=end,bank_capacity=bank['bank_stride_bytes'],bank_fields=bank_fields,
                implicit_positions=implicit_positions)
    if packed_prefix_staging:
        layout['packed_prefix_staging'] = packed_prefix
    if tiled_score:
        layout['score_head_weight_offsets'] = weights_offsets
    return layout
