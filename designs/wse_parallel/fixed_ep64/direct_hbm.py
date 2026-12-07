"""HBM directly services every core SRAM, bypassing the packet NoC.

One persistent card-wide HBM budget is shared by reads and writes. A request
may name several SRAM endpoints. The existing HBM port and those existing
SRAM ports receive one common, non-preemptive lease. Its data service time is
max(total_bytes/HBM_Bps, max(endpoint_bytes/SRAM_Bps)); both existing first-
access latencies are charged once on that same physical timeline.

This is a conservative buffer-free circuit: the HBM producer is paced by
the endpoint consumers, with no implicit queue or intermediate whole-message
buffer. It deliberately holds the ports through the first-access guard and
the slowest endpoint. It does not claim fluid arbitration between concurrent
partial-bandwidth requests. Data becomes consumable only at the returned Done.
Payload bytes are memory bytes, not 52/64-byte NoC wire flits.
"""
from collections import defaultdict
from comparison.scheduler import Done

TICKS_PER_SECOND = 66_000_000_000


def _ceil_service(nbytes, rate):
    """Integer arithmetic for the configured integer byte/s rates."""
    if not isinstance(rate, int) or rate <= 0:
        raise ValueError('direct HBM requires positive integer byte/s rates')
    return (nbytes * TICKS_PER_SECOND + rate - 1) // rate


class DirectHBM:
    def __init__(self, scheduler):
        self.s = scheduler
        self.count = 0
        self.stats = dict(read_requests=0, write_requests=0, read_bytes=0,
                          write_bytes=0, endpoint_services=0, empty_requests=0)

    def read(self, card, destinations, deps, name, **meta):
        return self._service(card, destinations, deps, name, 'read', meta)

    def write(self, card, sources, deps, name, **meta):
        return self._service(card, sources, deps, name, 'write', meta)

    def _service(self, card, endpoints, deps, name, direction, meta):
        s = self.s
        h = s.hw
        cores = h['dies_per_card'] * h['cores_per_die']
        if not isinstance(card, int) or isinstance(card, bool) or not 0 <= card < h['cards']:
            raise ValueError('direct HBM card outside configured system')
        sizes = defaultdict(int)
        for core, nbytes in endpoints:
            if not isinstance(core, int) or isinstance(core, bool) or not 0 <= core < cores:
                raise ValueError('direct HBM core outside configured card')
            if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes < 0:
                raise ValueError('direct HBM byte counts must be nonnegative integers')
            if nbytes:
                sizes[core] += nbytes
        dependencies = tuple(d for d in deps if d is not None)
        if not sizes:
            self.stats['empty_requests'] += 1
            return s.join(name+'.empty_ready', dependencies)
        sizes = sorted(sizes.items())
        total = sum(n for _, n in sizes)
        service = max(_ceil_service(total, h['hbm_Bps_per_card']),
                      max(_ceil_service(n, h['sram_Bps_per_core']) for _, n in sizes))
        guard = h['hbm_first_ticks'] + h['sram_first_ticks']
        if not isinstance(guard, int) or guard < 0:
            raise ValueError('direct HBM latency guard must be nonnegative integer ticks')
        duration = max(1, guard + service)
        base = f'System/Cards/Card {card}'
        resources = [(base+'/HBM/Aggregate port', total, None)]
        resources += [(f'{base}/Die {core//h["cores_per_die"]}/Core {core}/SRAM', n, core)
                      for core, n in sizes]
        # Reuse physical resources, including all ordinary HBM and SRAM work.
        if any(key not in s.resources for key, _, _ in resources):
            raise ValueError('register normal topology resources before direct HBM service')
        ready = max((d.end for d in dependencies), default=0)
        if s.reservations:
            launch, span = s.common_window(ready, [(key, 0, 0) for key, _, _ in resources], lambda _: duration)
            assert span == duration
        else:
            launch = max(ready, max(s.free[key] for key, _, _ in resources))
        self.count += 1
        identity = self.count
        self.stats[direction+'_requests'] += 1
        self.stats[direction+'_bytes'] += total
        self.stats['endpoint_services'] += len(sizes)
        finish = launch + duration
        capture = s.capture and s.context.get('iteration_id') == 1
        if not capture:
            for key, nbytes, core in resources:
                if s.reservations:
                    s.reservations.reserve(key, launch, finish)
                else:
                    s.free[key] = finish
                row = s.stats[key]
                row['bytes'] += nbytes
                row['busy_ticks'] += duration
                row['queue_ticks'] += launch-ready
                row['events'] += 1
            # One event per resource plus the completion/visibility join.
            s.count += len(resources) + 1
            return Done(s.count-1, finish)
        common = dict(meta)
        common.update(direct_hbm_id=identity, direction=direction, card_id=card,
                      endpoint_count=len(sizes), memory_bytes=total,
                      service_ticks=service, first_access_guard_ticks=guard,
                      route='direct_hbm_sram', noc_wire_bytes=0,
                      visibility='completion_only', buffering='paced_buffer_free',
                      estimate_source='shared HBM and endpoint SRAM joint service lease')
        ends = []
        for key, nbytes, core in resources:
            event_meta = dict(common, endpoint_core=core,
                              access=(direction if core is None else ('write' if direction == 'read' else 'read')))
            ends.append(s.event(name + ('.hbm' if core is None else '.sram'), key,
                dependencies, not_before=launch, ticks=duration, nbytes=nbytes,
                **event_meta))
        result = s.join(name+'.visible', ends)
        assert result.end == finish
        return result


def install_direct_hbm(scheduler):
    """Install once on an existing shared Scheduler; no new system instance."""
    if hasattr(scheduler, 'direct_hbm'):
        return scheduler.direct_hbm
    helper = DirectHBM(scheduler)
    scheduler.direct_hbm = helper
    scheduler.direct_read = helper.read
    scheduler.direct_write = helper.write
    return helper
