"""The calibrated 64-card deployment and its pinned workload inputs."""
from hashlib import sha256
import json
from pathlib import Path

from .model.core import configure
from .model.network import enable_die_io, set_ep64_fabric
from .model.storage import (
    CARD_SRAM, CARD_SRAM_RATE, CORE_COUNT, H2D,
    NoHBMWorkload, engram_hot_rows, engram_page_counts,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
# A standalone prefix has no preceding draft or later weight consumers.
FULL_ONLY = (
    'draft_ring_late', 'draft_panels', 'draft_ring', 'draft_weight_prefetch',
    'independent_weight_packets', 'prefetch_weights', 'prefetch_late_weights',
)


def profile(full):
    h = json.loads((DATA / 'profile.json').read_bytes())
    if not h['no_hbm'] or h['hbm_Bps_per_card'] or h['hbm_bytes_per_card']:
        raise ValueError('This release requires a no-HBM profile')
    h.update(sram_bytes_per_core=CARD_SRAM // CORE_COUNT,
             sram_Bps_per_core=CARD_SRAM_RATE // CORE_COUNT,
             sram_Bps_per_card=CARD_SRAM_RATE, h2d_Bps_per_card=H2D,
             ssd_model=json.loads((DATA / 'ssd.json').read_bytes()))
    set_ep64_fabric(h, 112)
    enable_die_io(h)
    configure(h, 'ssm')
    if not full:
        for key in FULL_ONLY:
            h.pop(key)
    return h


def inputs(h, output):
    vector = h['ssm_vector']
    digests = {
        'vector_probe.json': vector['probe_sha256'],
        'native_e8m0_probe.json': vector['native_e8m0_probe_sha256'],
        'fp4_fp8_probe.json': h['routed_expert_fp8']['probe_sha256'],
        'engram_row_trace.json': h['engram_row_trace']['sha256'],
        'engram_hot_rows.json': h['engram_hot_rows']['sha256'],
    }
    for name, expected in digests.items():
        raw = (DATA / name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f'Input digest mismatch: {name}')
        (output / name).write_bytes(raw)
    return (json.loads((output / name).read_bytes())
            for name in ('engram_row_trace.json', 'engram_hot_rows.json'))


def workload(full, output):
    h = profile(full)
    trace, hot = inputs(h, output)
    raw = (DATA / 'model.json').read_bytes()
    h['_driver_route_range'] = range(43) if full else range(3, 8)
    w = NoHBMWorkload(h, json.loads(raw), 4096, True, 'gap_backfill', 'expert_streaming')
    del h['_driver_route_range']
    w.engram_pages = engram_page_counts(trace, h['cards'], 256)
    w.engram_trace = trace['row_offsets_by_card']
    w.engram_hot_rows = engram_hot_rows(hot)
    w.index_prefix_prefetch_last_layer = 39 if full else 4
    if w.s.native is not None and not h.get('moe_balance_server_ports'):
        w.s.native.defer_counters = True
    return w, h, raw


def source_hashes():
    return {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(ROOT.rglob('*'))
            if path.suffix in {'.py', '.pyx', '.json', '.html'}}
