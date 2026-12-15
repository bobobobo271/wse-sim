"""Controlled, single-card replay of L2 page requests using the no-HBM SSD model."""
import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comparison.scheduler import Done, Scheduler, split
from comparison.topology import resources
from fixed_ep64.mapping import AUX
from fixed_ep64.nohbm import CARD_SRAM_RATE, CORE_COUNT, PAGE, SramBacking

ROWS_PER_PAGE = PAGE // 288
PREFIX_ROWS = 126_976//2
PRIVATE_ROWS = (4096+8)//2
N_ROWS = PREFIX_ROWS + 64*PRIVATE_ROWS
WAVE_COUNT = 8
WAVE_GAP = 100 * 66_000
SEED = 1017


def workload(hot):
    """Freeze the previous and current selected row IDs for all three policies."""
    rng = random.Random(SEED)
    histogram = Counter()
    current = []
    for step in range(2):
        for wave in range(WAVE_COUNT):
            sets = []
            for query in range(32):
                request = (wave*32+query)//4
                bound = PREFIX_ROWS + 4096//2
                selected = (rng.sample(range(8192), 384) + rng.sample(range(8192, bound), 128)
                            if hot else rng.sample(range(bound), 512))
                sets.append([row if row < PREFIX_ROWS else row + request*PRIVATE_ROWS for row in selected])
            pages = {row // ROWS_PER_PAGE for rows in sets for row in rows}
            if step == 0:
                histogram.update(row // ROWS_PER_PAGE for rows in sets for row in rows)
            else:
                current.append(pages)
    return tuple(current), [page for page, _ in histogram.most_common()]


def replay(ssd, waves, prior, budget, policy):
    cfg = dict(no_hbm=True, cards=1, sram_first_ticks=0,
               sram_Bps_per_core=CARD_SRAM_RATE//CORE_COUNT, ssd_model=ssd)
    s = Scheduler(cfg, scheduling_policy='gap_backfill')
    resources(s)
    storage = SramBacking(s)
    max_pages = budget//PAGE
    resident = OrderedDict()
    predicted_hits = set()
    prefetched = set()
    elapsed = 0
    waits = []
    transfer_pages = Counter()

    def transfer(pages, ready, name, index):
        pages = set(pages)
        if not pages:
            return Done(-1, ready)
        transfer_pages[name] += len(pages)
        # To charge the H2D worst case for this page cache, transfer every
        # packed row of each fetched page so later hits can use any row.
        payload = len(pages)*ROWS_PER_PAGE*288
        endpoints = [(core, split(payload, len(AUX), i)) for i, core in enumerate(AUX)]
        return storage.host_read(0, endpoints, len(pages), [Done(-1, ready)], name,
                                 query_first=index*32)

    if policy == 'previous-step':
        prefetched = set(prior[:min(max_pages//4, 1024)])
        ready = transfer(prefetched, 0, 'kv.predicted', -1).end
        resident.update((page, ready) for page in sorted(prefetched))

    for index, pages in enumerate(waves):
        exact = (index + 1)*WAVE_GAP
        consumer = exact + WAVE_GAP
        issue = consumer if policy == 'demand' else exact
        missing = pages.difference(resident)
        predicted_hits.update(pages.intersection(prefetched).difference(missing))
        output = transfer(missing, issue, 'kv.exact_missing', index)
        ready = max(consumer, output.end, max((resident[p] for p in pages & resident.keys()), default=0))
        waits.append(ready - consumer)
        elapsed = max(elapsed, ready)
        # The exact wave owns its pinned staging independently of the LRU.
        # A uniform wave can have more pages than fit in a 16 MiB cache.
        live = {page: resident[page] if page in resident else output.end for page in pages}
        for page in sorted(live):
            if page in resident:
                resident.move_to_end(page)
            else:
                if len(resident) == max_pages:
                    resident.popitem(last=False)
                resident[page] = live[page]
        assert len(resident) <= max_pages
        prefetched.intersection_update(resident)

    return dict(policy=policy, sram_page_budget_bytes=budget,
                peak_pinned_layer_reuse_bytes=WAVE_COUNT*32*512*288,
                exact_requested_pages=sum(map(len, waves)), ssd_pages=sum(transfer_pages.values()),
                h2d_bytes=sum(transfer_pages.values())*ROWS_PER_PAGE*288,
                cross_layer_l3_l4_ssd_pages=0,
                predicted_pages=transfer_pages['kv.predicted'],
                predicted_unused_pages=transfer_pages['kv.predicted']-len(predicted_hits),
                wave_wait_us=[t/66_000 for t in waits], elapsed_us=elapsed/66_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssd', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ssd = json.loads(args.ssd.read_text())
    cases = []
    for hot in (False, True):
        waves, prior = workload(hot)
        for cap in (16 << 20, 32 << 20):
            for policy in ('demand', 'exact-early', 'previous-step'):
                cases.append(dict(hot=hot, **replay(ssd, waves, prior, cap, policy)))
        full_bytes = ((N_ROWS + ROWS_PER_PAGE - 1)//ROWS_PER_PAGE) * PAGE
        cases.append(dict(hot=hot, policy='fully-resident', sram_page_budget_bytes=full_bytes,
                          ssd_pages=0, h2d_bytes=0, cross_layer_l3_l4_ssd_pages=0,
                          wave_wait_us=[0]*WAVE_COUNT, elapsed_us=(WAVE_COUNT+1)*WAVE_GAP/66_000))
    args.output.write_text(json.dumps(dict(seed=SEED, ssd=ssd, wave_spacing_us=100,
                                          topk_to_consumer_us=100,
                                          query_positions=256, selected_rows_per_query=512,
                                          synthetic=True, cases=cases), indent=2)+'\n')


if __name__ == '__main__':
    main()
