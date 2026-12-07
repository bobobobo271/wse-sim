"""Two finite reductions for the direct-HBM attention dataflow."""

from comparison.topology import router
from .mapping import GROUPS, MAIN, align, columns

INDEX_TOP_K = 512
INDEX_RECORD_BYTES = 8  # FP32 score and uint32 position
OUTPUT_WIDTH = 5120


def index_merge_workspace(rows):
    """Largest per-reducer index allocation within one attention bank."""
    local_shards = len(MAIN) // 4
    retained_lists = local_shards + 4
    return rows * OUTPUT_WIDTH * 8 + retained_lists * INDEX_TOP_K * INDEX_RECORD_BYTES


def hierarchical_index_merge(w, card, rows, local, size, roots, *, implicit_positions=False):
    """Each Die reduces its exact local candidates before the final merge."""
    s = w.s
    die_lanes = len(MAIN) // 4
    row_bytes = INDEX_TOP_K * INDEX_RECORD_BYTES
    input_record_bytes = INDEX_RECORD_BYTES//2 if implicit_positions else INDEX_RECORD_BYTES
    if size != rows * len(MAIN) * INDEX_TOP_K * input_record_bytes:
        raise ValueError('hierarchical merge expects a full scan with 512 candidates per shard')
    placement = w.full_scan_layouts[s.context['layer_id']]
    bank0, bank1 = placement['workspace_bank_offsets']
    if index_merge_workspace(rows) > bank1 - bank0:
        raise ValueError('hierarchical merge exceeds the per-wave workspace')
    workers = tuple(MAIN[die * die_lanes + i] for die in range(4) for i in range(rows))
    inputs = w.candidate_spool(card, size, [local], workers)
    # A complete 512-position shard retains every score. The Die receiver
    # reconstructs each ordinal from the shard number and in-shard offset.
    per_score_ops = 13 if implicit_positions else 12
    die_topk = w.stage(card, 'index.die_merge_topk', [inputs],
                       rows * len(MAIN) * INDEX_TOP_K * per_score_ops, size, cores=workers,
                       output_bytes=4*rows*row_bytes, candidate_scope='one_die_per_row',
                       input_record_bytes=input_record_bytes,
                       positions='shard_start_plus_offset' if implicit_positions else 'explicit_uint32')
    peers = [(src, roots[i % rows]) for i, src in enumerate(workers) if src != roots[i % rows]]
    reads = [s.memory(card, row_bytes, [die_topk], 'index.die_topk_sram_read',
                      hbm=False, core=src) for src, _ in peers]
    arrived = s.tree([(router(card, src), router(card, dst), row_bytes) for src, dst in peers],
                     reads, 'index.die_topk_gather', collective=True)
    writes = [s.memory(card, sum(dst == root for _, dst in peers)*row_bytes,
                       [arrived], 'index.die_topk_sram_write', hbm=False, core=root)
              for root in roots]
    return w.stage(card, 'index.final_merge_topk', [*writes, die_topk],
                   rows * 4 * INDEX_TOP_K * 12, rows*4*row_bytes, cores=roots,
                   output_bytes=rows*row_bytes, candidate_scope='four_dies_per_row',
                   score_order='descending_score_ascending_position')


def wo_b_spool_layout():
    wave_bytes = align(32 * OUTPUT_WIDTH * len(GROUPS) * 4)
    return dict(allocated_bytes=2*wave_bytes, bank_stride_bytes=wave_bytes,
                k_groups=8, k_per_group=1024, storage_dtype='fp32',
                order='bank, group, query row, output column')


def sharded_output_projection(w, card, layer, rows, group_outputs):
    """Project eight input groups locally, then reduce FP32 output columns."""
    parts = [w.gemm(card, 'attention.wo_b', f'{layer}.wo_b.{g}', rows, [ready])
             for g, ready in enumerate(group_outputs)]
    sources = [(shard['core'], rows * sum(valid for _, valid, _ in shard['columns']) * 4)
               for g in range(len(GROUPS)) for shard in w.weights[f'{layer}.wo_b.{g}']['shards']]
    owner_output = w.h.get('attention_owner_projection', False)
    if owner_output:
        # mHC post mixes the four residual streams at the same hidden column.
        # The HBM partial tensor already has every output column for each of
        # the eight K groups, so reduce directly at the existing residual owner.
        width, tail = divmod(OUTPUT_WIDTH, len(MAIN))
        assert not tail
        owners = [(core, width) for core in MAIN]
    else:
        owners = [(core, sum(valid for _, valid, _ in spans)) for core, spans in
                  zip(MAIN, columns(OUTPUT_WIDTH, len(MAIN))) if spans]
    payload = rows * OUTPUT_WIDTH * len(GROUPS) * 4
    scratch = max(rows * width * (len(GROUPS)*4 + 2) for _, width in owners)
    wave_bytes = w.wo_b_layout['bank_stride_bytes']
    if payload > wave_bytes or scratch > w.attention_layout['fields']['projection_input_bf16']['bytes']:
        raise ValueError('split-K output projection exceeds the reserved wave storage')
    meta = dict(tensor_id='attention.wo_b.partial', accumulator_dtype='fp32',
                buffer_offset_bytes=w.s.context['attention_buffer_bank'] * wave_bytes)
    if owner_output:
        meta.update(owner_column_count=width, owner_column_order='MAIN physical core order')
    partial = w.hbm_store(card, payload, parts, 'attention.wo_b_partial_write', sources, **meta)
    available = w.s.direct_read(card, [(core, rows*width*len(GROUPS)*4) for core, width in owners],
                                [partial], 'attention.wo_b_partial_read', **meta)
    reduced = w.stage(card, 'attention.wo_b_partial_reduce', [available],
                      rows * OUTPUT_WIDTH * (len(GROUPS)-1), payload,
                      cores=tuple(core for core, _ in owners), output_bytes=rows*OUTPUT_WIDTH*2, **meta)
    if owner_output:
        return reduced
    root = router(card, MAIN[0])
    gathered = w.s.tree([(router(card, core), root, rows*width*2) for core, width in owners],
                        [reduced], 'attention.hidden_allgather.gather', collective=True)
    return w.s.tree([(root, router(card, core), rows*OUTPUT_WIDTH*2) for core in MAIN],
                    [gathered], 'attention.hidden_allgather.broadcast',
                    broadcast=True, collective=True)
