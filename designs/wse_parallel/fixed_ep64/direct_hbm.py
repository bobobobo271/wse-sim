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

The optional first-access pipeline holds one descriptor per direct SRAM
endpoint from issue to data completion. Only the joint data lease occupies
the aggregate HBM port. Descriptors contain no payload.

Optional concurrent shares partition that same port budget into SRAM-width
reservations. They account for throughput, not additional HBM controllers.
Disjoint SRAM endpoints can stream concurrently while the sum of all live
shares remains bounded by the configured per-card bandwidth.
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
        self.card_shares = {}
        if scheduler.hw.get('hbm_concurrent_shares'):
            h = scheduler.hw
            self.share_rate = h['sram_Bps_per_core']
            count, extra = divmod(h['hbm_Bps_per_card'],self.share_rate)
            if extra or count<1 or not h.get('hbm_pipeline_first_access'):
                raise ValueError('HBM shares require the first-access pipeline and an integral SRAM-rate partition')
            self.share_count = count
        else:
            self.share_count = 0

    def read(self, card, destinations, deps, name, **meta):
        return self._service(card, destinations, deps, name, 'read', meta)

    def write(self, card, sources, deps, name, **meta):
        return self._service(card, sources, deps, name, 'write', meta)

    def service_window(self, card, endpoints, ready):
        """Inspect the current lease for positive byte counts on distinct SRAM endpoints."""
        sizes = sorted(endpoints)
        assert sizes and all(size > 0 for _,size in sizes)
        assert len({core for core,_ in sizes}) == len(sizes)
        _, launch, finish, _, _ = self._lease(card, sizes, ready)
        return launch, finish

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
        ready = max((d.end for d in dependencies), default=0)
        resources, launch, finish, service, guard = self._lease(card, sizes, ready)
        total = sum(nbytes for _,nbytes in sizes)
        self.count += 1
        identity = self.count
        self.stats[direction+'_requests'] += 1
        self.stats[direction+'_bytes'] += total
        self.stats['endpoint_services'] += len(sizes)
        capture = s.capture and s.context.get('iteration_id') == 1
        if not capture:
            for key, nbytes, core, offset, access in resources:
                start = launch + offset
                if s.reservations:
                    s.reservations.reserve(key, start, finish)
                else:
                    s.free[key] = finish
                row = s.stats[key]
                row['bytes'] += nbytes
                row['busy_ticks'] += finish-start
                row['queue_ticks'] += start-ready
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
        if h.get('hbm_pipeline_first_access'):
            common.update(command_issue_tick=launch, shared_data_start_tick=launch+resources[0][3],
                          buffering='one_descriptor_per_endpoint_no_payload',
                          estimate_source='pipelined HBM command with shared joint data lease')
        if self.share_count:
            common.update(hbm_share_rate_Bps=self.share_rate,
                          hbm_total_share_count=self.share_count,
                          estimate_source='pipelined HBM command with concurrent shares of the same port')
        ends = []
        for key, nbytes, core, offset, access in resources:
            start = launch + offset
            if access == 'command':
                event_access = access
            else:
                event_access = direction if core is None else ('write' if direction == 'read' else 'read')
            event_meta = dict(common, endpoint_core=core,
                              access=event_access)
            ends.append(s.event(name+'.'+access, key,
                dependencies, not_before=start, ticks=finish-start, nbytes=nbytes,
                **event_meta))
        result = s.join(name+'.visible', ends)
        assert result.end == finish
        return result

    def _lease(self, card, sizes, ready):
        s, h = self.s, self.s.hw
        total = sum(n for _,n in sizes)
        largest = max(n for _,n in sizes)
        unit_payload = largest
        if self.share_count:
            count = min(self.share_count,(total+largest-1)//largest)
            quotient, extra = divmod(total,count)
            unit_payload = max(largest,quotient+bool(extra))
        service = max(_ceil_service(total,h['hbm_Bps_per_card']),
                      _ceil_service(unit_payload,h['sram_Bps_per_core']))
        guard = h['hbm_first_ticks']+h['sram_first_ticks']
        if not isinstance(guard,int) or guard < 0:
            raise ValueError('direct HBM latency guard must be nonnegative integer ticks')
        pipelined = h.get('hbm_pipeline_first_access')
        preaccess = h['hbm_first_ticks'] if pipelined else 0
        duration = max(1,guard-preaccess+service)
        base = f'System/Cards/Card {card}'
        aggregate = base+'/HBM/Aggregate port'
        resources = [] if self.share_count else [(aggregate,total,None,preaccess,'hbm')]
        for core,nbytes in sizes:
            parent = f'{base}/Die {core//h["cores_per_die"]}/Core {core}'
            resources.append((parent+'/SRAM',nbytes,core,preaccess,'sram'))
            if pipelined:
                command = s.resource(parent+'/HBM descriptor',parent,'hbm_descriptor',
                                     card_id=card,core_id=core)
                resources.append((command,0,core,0,'command'))
        if any(key not in s.resources for key,_,_,_,_ in resources):
            raise ValueError('register normal topology resources before direct HBM service')
        if self.share_count:
            lanes = self.card_shares.get(card)
            if lanes is None:
                if aggregate not in s.resources:
                    raise ValueError('register normal topology resources before direct HBM service')
                lanes = tuple(s.resource(f'{aggregate}/Bandwidth share {i}',aggregate,'hbm_share',
                                         card_id=card,raw_Bps=self.share_rate) for i in range(self.share_count))
                self.card_shares[card] = lanes
            launch, chosen = self._concurrent_window(resources,lanes,count,ready,preaccess,duration)
            resources[:0] = [(key,quotient+(i<extra),None,preaccess,'hbm') for i,key in enumerate(chosen)]
        elif s.reservations:
            lease = [(key,offset,preaccess-offset) for key,_,_,offset,_ in resources]
            launch,span = s.common_window(ready,lease,lambda _:duration)
            assert span == duration
        else:
            launch = max(ready,max(s.free[key]-offset for key,_,_,offset,_ in resources))
        return resources,launch,launch+preaccess+duration,service,guard

    def _concurrent_window(self, endpoints, lanes, count, ready, preaccess, duration):
        s = self.s
        launch = ready
        while True:
            if s.reservations:
                endpoint_ready = max(
                    s.reservations.first_fit(key,launch+offset,duration+preaccess-offset)-offset
                    for key,_,_,offset,_ in endpoints)
                fits = [(s.reservations.first_fit(key,launch+preaccess,duration)-preaccess,key)
                        for key in lanes]
            else:
                endpoint_ready = max(s.free[key]-offset for key,_,_,offset,_ in endpoints)
                fits = [(s.free[key]-preaccess,key) for key in lanes]
            chosen = sorted(fits)[:count]
            next_launch = max(launch,endpoint_ready,chosen[-1][0])
            if next_launch==launch or s.reservations is None:
                return next_launch,tuple(key for _,key in chosen)
            launch = next_launch


def install_direct_hbm(scheduler):
    """Install once on an existing shared Scheduler; no new system instance."""
    if hasattr(scheduler, 'direct_hbm'):
        return scheduler.direct_hbm
    helper = DirectHBM(scheduler)
    scheduler.direct_hbm = helper
    scheduler.direct_read = helper.read
    scheduler.direct_write = helper.write
    return helper
