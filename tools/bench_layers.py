"""Paired EP64 target windows. Compare variants only within the same window."""
import argparse
import gc
import json
import os
from pathlib import Path
import time


def window(w, start, last):
    from wse_sim.decode import resource_utilization

    s = w.s
    s.capture = False
    s.context = dict(iteration_id=1, run_id='target-window')
    w.weight_last_layer = w.index_prefix_prefetch_last_layer = last
    w.route_cursor = 3 + start
    # These boundaries rebuild the selection and need no earlier candidate IDs.
    deps = [s.join('previous.output', []) for _ in range(64)]
    for card, ready in enumerate(deps):
        for first in range(0, 256, 32):
            w.mhc_wave_coefficients[card, 'ffn', first] = ((w.iteration, start - 1), ready)
        if start == 2:
            w.selected_kv_cache.engram_release[card] = ready
    layers = []
    for layer in range(start, last + 1):
        frontier = w.decode_layer_frontier(deps, layer)
        s.advance_frontier(frontier)
        s.context['layer_id'] = layer
        if layer == 14:
            deps = [w.engram(c, d, 256, layer) for c, d in enumerate(deps)]
        attn = [w.attention(c, d, layer, 256, False) for c, d in enumerate(deps)]
        deps = w.moe(attn, 256, False)
        assert w.pipeline_stats['contribution_rows'] == (layer - start + 1)*64*256*6
        end = max(d.end for d in deps)
        layers.append(dict(layer=layer, ready_tick=frontier, end_tick=end,
                           attention_end_tick=max(d.end for d in attn), events=s.count))
        print(json.dumps(layers[-1]), flush=True)
    s.native.publish()
    assert max(s.free.values()) <= end
    storage = w.backing.stats
    assert storage['dense_weights_prefetch_used_bytes'] == storage['dense_weights_prefetch_bytes']
    assert all(not block['pending'] for block in w.layer_weights.blocks.values())
    assert all(row['total'] <= w.h['sram_bytes_per_core'] for row in w.memory['per_core'])
    assert not any('/HBM/' in k for k in s.stats)
    return dict(scope='Prior residuals ready at zero, no earlier contention',
                layers=layers, model_ticks=end, hardware=w.h, workload_ledger=w.ledger,
                events=s.count, memory=w.memory, pipeline=w.pipeline_stats,
                resource_utilization=resource_utilization(s, end), all_services_drained=True,
                panel=w.panel_stats, storage=storage, kv=w.kv_stats, cache=w.selected_kv_cache.stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('start', type=int, choices=[0, 2, 8, 20])
    parser.add_argument('last', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--overlap', action='store_true')
    parser.add_argument('--rotate', action='store_true')
    parser.add_argument('--in-place', action='store_true')
    args = parser.parse_args()
    if (not __debug__ or not args.start <= args.last <= 39 or args.last == 13
            or (args.start == 0 and args.last != 4)):
        parser.error('Use 0–4 or a KV rebuild boundary through L39. Include L14 if issuing L13 Engram.')
    os.environ.update(WSE_NATIVE_SCHEDULER='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    gc.set_threshold(50000, 50, 100)
    from wse_sim.config import source_hashes, workload
    from wse_sim.decode import run_front5

    args.output.mkdir(parents=True)
    start = time.perf_counter()
    w, h, raw = workload(args.start != 0, args.output)
    h['expert_overlap_cast'] = args.overlap
    h['expert_rotate_panels'] = args.rotate
    h['nohbm_read_retained_kv_in_place'] = args.in_place
    hashes = source_hashes()
    if args.start == 0:
        run_front5(w, h, raw, args.output, hashes, start)
        return
    result = window(w, args.start, args.last)
    result.update(source_sha256=hashes, host_seconds=time.perf_counter()-start)
    (args.output/'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
