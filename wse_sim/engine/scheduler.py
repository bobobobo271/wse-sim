"""Deterministic aggregate reservation scheduler, using WSE Calendar arithmetic.

Tick = 1/66 ns. Each event owns a physical serial resource or an explicit
logical dependency join. Costs do not contain queue time. No cycle/flit loop.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import os
from functools import lru_cache

from wse_sim.engine.calendar import at_clock, service_clock


if os.environ.get('WSE_NATIVE_SCHEDULER') == '1':
    from ._native import Done
else:
    @dataclass(frozen=True, slots=True)
    class Done:
        id: int
        end: int


class TreeMessages(tuple):
    """Frozen integer triples with a reusable hash for large, repeated trees."""
    def __new__(cls, messages):
        value = super().__new__(cls, map(tuple, messages))
        value._hash = tuple.__hash__(value)
        return value

    def __hash__(self):
        return self._hash


class Scheduler:
    def __init__(self, hw, capture=False, scheduling_policy="append"):
        self.hw = hw
        self.capture = capture
        self.events = []
        self.resources = {}
        self.free = defaultdict(int)
        if scheduling_policy not in ('append', 'gap_backfill'):
            raise ValueError(scheduling_policy)
        self.scheduling_policy = scheduling_policy
        from .reservations import Reservations
        self.reservations = Reservations(self.free) if scheduling_policy == 'gap_backfill' else None
        self.native = None
        if (self.reservations and hw.get('no_hbm') and
                os.environ.get('WSE_NATIVE_SCHEDULER') == '1'):
            from ._native import NativeReservations
            self.reservations = self.native = NativeReservations(self.free)
        self.pe_mode = hw.get('pe_model')
        if self.pe_mode:
            if self.native is None:
                raise ValueError('PE4 requires native gap backfill')
            self.native.enable_pe()
        self.capture_cards = None  # None keeps generic capture callbacks unrestricted.
        self.count = 0
        self.stats = defaultdict(lambda: {"bytes": 0, "flops": 0, "busy_ticks": 0, "queue_ticks": 0, "events": 0})
        self.context = {}
        self.flow = 0
        self.sink = None
        self.compact_sink = None
        self.capture_filter = None
        self.plans = {}
        self.server_port_legs = {}
        self.tx_routes = {}
        self.rx_routes = {}
        self.bound_ports = {}
        self.return_switch_credits = {}
        self.adaptive_return_paths = dict(cross_server_transfers=0, rerouted_transfers=0,
                                          earlier_launch_ticks=0)
        self.adaptive_dispatch_paths = dict(cross_server_transfers=0, rerouted_transfers=0,
                                            earlier_launch_ticks=0, base_wait_ticks=0,
                                            selected_wait_ticks=0, wire_bytes=0)
        if hw.get('network_topology') == 'server8_mesh_router':
            from wse_sim.model.network import path, direct_path, link
            self.route = direct_path if hw.get('interdie_topology')=='direct_full_mesh' else path
            self.link = lru_cache(maxsize=65536)(lambda a,b: link(self,a,b))
        else:
            from .topology import path
            self.route = path
            self.link = lru_cache(maxsize=65536)(self.legacy_link)
        self.tree_plan_cache = None
        if hw.get('tree_plan_cache_entries'):
            builder = self._make_tree_plan
            if self.native is not None:
                # Reuse small immutable trees across the 64 cards. Keep the
                # configured LRU and its reported hit/miss counters intact.
                plan = self._make_tree_plan
                if hw.get('network_topology')=='server8_mesh_router':
                    from ._native import mesh_plan
                    from functools import partial
                    plan = partial(mesh_plan,self)
                cached = lru_cache(maxsize=16384)(plan)
                # Bound fanouts separately so a wave of small packets cannot
                # evict repeated multicast and projection plans.
                medium = lru_cache(maxsize=2048)(plan)
                wide = lru_cache(maxsize=96)(plan)
                def builder(messages, broadcast, distinct_sources):
                    build = (cached if len(messages) <= 32 else
                             medium if len(messages) <= 256 else
                             wide if len(messages) >= 1024 else plan)
                    return build(messages, broadcast, distinct_sources)
            self.tree_plan_cache = lru_cache(maxsize=hw['tree_plan_cache_entries'])(builder)

    def tracing_card(self, card):
        return (self.capture and self.context.get('iteration_id') == 1
                and (self.capture_cards is None or card in self.capture_cards))

    def allocate(self, resource, ready, duration):
        """Reserve a constant-duration service; also used by the no-trace path."""
        if self.hw.get('no_hbm') and resource.endswith('/MEM'):
            resource = resource[:-3] + 'SRAM'
        if self.reservations is None:
            start = max(ready, self.free[resource])
            self.free[resource] = start + duration
        else:
            start = self.reservations.first_fit(resource, ready, duration)
            self.reservations.reserve(resource, start, start+duration)
        return start, start+duration

    def common_window(self, ready, links, span_at):
        """Find a simultaneous lease by jumping between interval boundaries.

        links are (resource, launch offset, propagation guard). Re-evaluate the
        Calendar envelope whenever launch moves; commit only after every edge fits.
        """
        launch = ready
        while True:
            span = span_at(launch)
            next_launch = launch
            for key, offset, guard in links:
                duration = span + guard
                # Calendar envelopes may change at the candidate launch.
                end_at = lambda t, o=offset, g=guard: t+span_at(t-o)+g
                fit = self.reservations.first_fit(key, launch+offset, duration, end_at)
                next_launch = max(next_launch, fit-offset)
            if next_launch == launch:
                return launch, span
            launch = next_launch

    def advance_frontier(self, frontier):
        if self.reservations:
            self.reservations.prune(frontier)
            self.context["reservation_frontier_tick"] = frontier

    def resource(self, key, parent, kind, **meta):
        row = {"name": key.split('/')[-1], "parent": parent, "kind": kind, **meta}
        if key in self.resources:
            assert self.resources[key] == row
        else:
            self.resources[key] = row
        return key

    def event(self, name, resource, dependencies=(), *, ticks=0, nbytes=0, flops=0, calendar=None, not_before=0, **meta):
        if self.hw.get('no_hbm') and resource:
            if '/HBM/' in resource:
                raise ValueError(f'HBM access in no-HBM mode: {name}')
            if resource.endswith('/MEM'):
                resource = resource[:-3] + 'SRAM'
        duration = max(1, math.ceil(ticks)) if resource else 0
        capture = self.capture and self.context.get('iteration_id') == 1
        if capture and self.capture_filter is not None and self.capture_cards is not None:
            capture = self.capture_filter(resource,self.context,meta)
        if self.pe_mode and resource and resource.endswith(('/Cube','/Vec')):
            if calendar or nbytes:
                raise ValueError((resource,name,calendar,nbytes))
            return self.native.pe_event(self,resource,name,dependencies,duration,flops,not_before,meta,capture)
        if self.native is not None and resource and not calendar and not capture:
            return self.native.event(self,resource,dependencies,duration,nbytes,flops,not_before)
        ready = 0
        if capture:
            dependencies = tuple(d for d in dependencies if d is not None)
        for dep in dependencies:
            if dep is not None and dep.end > ready:
                ready = dep.end
        active = duration
        if resource and self.reservations:
            earliest = max(ready, not_before)
            if calendar:
                def finish(t):
                    aligned = max(t, at_clock(service_clock(t, calendar)+1, calendar)-1)
                    return at_clock(service_clock(aligned, calendar)+duration, calendar)
                start = self.reservations.first_fit(resource, earliest, duration, finish)
                start = max(start, at_clock(service_clock(start, calendar)+1, calendar)-1)
                end = finish(start)
                self.reservations.reserve(resource, start, end)
            else:
                start, end = self.allocate(resource, earliest, duration)
        else:
            start = max(ready, self.free[resource], not_before) if resource else ready
            if calendar:
                phase = service_clock(start, calendar)
                start = max(start, at_clock(phase + 1, calendar) - 1)
                end = at_clock(service_clock(start, calendar) + duration, calendar)
            else:
                end = start + duration
            if resource:
                self.free[resource] = end
        if resource:
            s = self.stats[resource]
            s['bytes'] += nbytes
            s['flops'] += flops
            s['busy_ticks'] += active
            s['queue_ticks'] += start-ready
            s['events'] += 1
        i = self.count
        self.count += 1
        if capture and (self.capture_cards is not None or self.capture_filter is None
                        or self.capture_filter(resource,self.context,meta)):
            ids = [d.id for d in dependencies if d.id >= 0]
            if self.compact_sink is not None:
                self.compact_sink(resource,name,start,end,ready,i,nbytes,flops,ids,
                    meta.get('vec_worker_ticks',self.context.get('vec_worker_ticks',())),
                    meta.get('selected_kv_engram_alias',self.context.get('selected_kv_engram_alias')))
                return Done(i,end)
            event = {"event_id": i, "resource": resource, "op_name": name,
                                "start_tick": start, "end_tick": end, "ready_tick": ready,
                                "active_ticks": active, "bytes": nbytes, "FLOPs": flops,
                                "dependency_ids": ids, **self.context, **meta,
                                **({"calendar": calendar} if calendar else {})}
            if self.sink:
                self.sink(event, self)
            else:
                self.events.append(event)
        return Done(i, end)

    def join(self, name, deps):
        if not self.capture or self.capture_cards is not None:
            # Card-filtered timelines omit logical joins but still reference their IDs.
            ready = 0
            for dep in deps:
                if dep is not None and dep.end > ready:
                    ready = dep.end
            self.count += 1
            return Done(self.count-1,ready)
        return self.event(name, None, deps)

    def memory(self, card, nbytes, deps, name, *, hbm=True, core=0, **meta):
        if not nbytes:
            return self.join(name, deps)
        if (self.native is not None and not hbm and not self.tracing_card(card)
                and not ('calendar' in meta or 'not_before' in meta or 'flops' in meta)):
            return self.native.sram(self,card,core,nbytes,deps)
        base = f'System/Cards/Card {card}'
        if hbm:
            if self.hw.get('no_hbm'):
                raise ValueError(f'HBM access in no-HBM mode: {name}')
            if self.hw.get('hbm_concurrent_shares'):
                raise ValueError('shared HBM service requires explicit destination or source SRAM endpoints')
            key = base + '/HBM/Aggregate port'
            bw, first = self.hw['hbm_Bps_per_card'], self.hw['hbm_first_ticks']
        else:
            key = f'{base}/Die {core//34}/Core {core}/SRAM'
            bw, first = self.hw['sram_Bps_per_core'], self.hw['sram_first_ticks']
        duration = first + math.ceil(nbytes*66e9/bw)
        return self.event(name, key, deps, ticks=duration,
                          nbytes=nbytes, estimate_source='configured finite aggregate memory port', **meta)

    def legacy_link(self,a,b):
        card,die=a//160,(a%160)//40
        if a//160!=b//160:
            parent='System/Interconnect';key=f'{parent}/SU {a}>{b}'
            bw=self.hw['su_wire_Bps_per_card']/self.hw['su_ports_per_card']
            flight=self.hw['link_su_ticks'];credit=self.hw['su_credit_flits']
        else:
            cross=a//40!=b//40
            parent=f'System/Cards/Card {card}/'+('Interdie' if cross else f'Die {die}/NoC')
            key=f'{parent}/Link {a}>{b}';bw=self.hw['noc_wire_Bps']
            flight=self.hw['link_die_ticks'] if cross else self.hw['link_local_ticks'];credit=self.hw['noc_credit_flits']
        self.resource(key,parent,'link',source_router=a,target_router=b)
        return key,min(bw,credit*64*66e9/(2*flight)),flight

    def transfer_plan(self, source, target, port=None):
        key = (source,target,port)
        plan = self.plans.get(key)
        if plan is None:
            links=[]; offset=0; bottleneck=float('inf')
            edges = self.route(source,target) if port is None else self.route(source,target,port)
            flight_overlap = self.hw.get('unicast_flight_overlap', False)
            for a,b in edges:
                resource,bw,flight = self.link(a,b)
                links.append((resource,a,b,offset,flight));offset+=flight
                bottleneck=min(bottleneck,bw)
                if flight_overlap:
                    # Bound in-flight flits over a full credit RTT even across
                    # consecutive packets, with one flit for boundary rounding.
                    inflight = math.ceil(bw*2*flight/(64*66e9))+1
                    flight_overlap = self.resources[resource].get('credit_flits',0) >= inflight
            plan=(links,bottleneck,flight_overlap)
            self.plans[key]=plan
        return plan

    def transfer_window(self, links, ready, active, calendar, flight_overlap):
        # A circuit holds every directed link for the stream, paced by the
        # slowest credit window. Intermediate routers need no whole-message
        # store. Queue remains at source; arbitration is submission-order FIFO.
        # A common worst Calendar window bounds all shifted hop windows.
        if not calendar and self.native is not None:
            return self.native.window(links,ready,active,flight_overlap)
        if calendar:
            period = calendar[0]
            offsets = {offset % period for _,_,_,offset,_ in links}
            spans = {}

            def span_at(t):
                # Shifting launch by one period shifts every tail by one period.
                # Reuse the envelope across edges and candidate gaps with that phase.
                phase = t % period
                span = spans.get(phase)
                if span is None:
                    span = max(at_clock(service_clock(phase+offset,calendar)+active,calendar)
                               - (phase+offset) for offset in offsets)
                    spans[phase] = span
                return span
        else:
            def span_at(_):
                return active
        if self.reservations:
            return self.common_window(ready,[(r,o,0 if flight_overlap else f) for r,_,_,o,f in links],span_at)
        launch = max(ready,max(self.free[r]-o for r,_,_,o,_ in links))
        return launch,span_at(launch)

    def _server_legs(self, source, target):
        """Share the card-local parts of all eight equal-rate server routes."""
        from wse_sim.model.network import EXTERNAL_PORTS, SPINE, GATE, SERVER_PORT, CARDS_PER_SERVER
        links = self.transfer_plan(source,target)[0]
        src, dst = source//160, target//160
        i = next(i for i,hop in enumerate(links) if hop[1] == GATE+src)
        assert links[i+3][2] == GATE+dst
        # Sending depends on the source alone. Receiving offsets also
        # depend on the source-to-spine flight, even for the same receiver.
        tx_routes,rx_key = self.tx_routes.get(source),(target,links[i+2][3])
        rx_routes = self.rx_routes.get(rx_key)
        if tx_routes is None:
            tx_routes = self.tx_routes[source] = {}
            for port in range(EXTERNAL_PORTS):
                spine = SPINE+port//4
                tx = SERVER_PORT+src//CARDS_PER_SERVER*EXTERNAL_PORTS+port
                hops = links[:i]
                for j,(a,b) in enumerate(((GATE+src,tx),(tx,spine)),i):
                    key,_,flight = self.link(a,b)
                    assert flight == links[j][4]
                    hops.append((key,a,b,links[j][3],flight))
                tx_routes.setdefault(spine,[]).append((port,hops))
        if rx_routes is None:
            rx_routes = self.rx_routes[rx_key] = {}
            for port in range(EXTERNAL_PORTS):
                spine = SPINE+port//4
                rx = SERVER_PORT+dst//CARDS_PER_SERVER*EXTERNAL_PORTS+port
                hops = []
                for j,(a,b) in enumerate(((spine,rx),(rx,GATE+dst)),i+2):
                    key,_,flight = self.link(a,b)
                    assert flight == links[j][4]
                    hops.append((key,a,b,links[j][3],flight))
                rx_routes.setdefault(spine,[]).append((port,hops+links[i+4:]))
        return {spine:(tx_routes[spine],rx_routes[spine]) for spine in tx_routes}

    def server_port_pair(self, source, target, ready, active, latest, rate, flight_overlap):
        """Find the earliest fixed-duration circuit using independent TX and RX indices."""
        key = source,target
        groups = self.server_port_legs.get(key)
        if groups is None and self.native is not None and self.hw.get('network_topology') == 'server8_mesh_router':
            groups = self._server_legs(source,target)
            self.server_port_legs[key] = groups
        if groups is None:
            from wse_sim.model.network import EXTERNAL_PORTS, SPINE
            groups = {}
            for port in range(EXTERNAL_PORTS):
                links, bw, overlap = self.transfer_plan(source,target,port)
                assert bw==rate and overlap==flight_overlap
                spine = SPINE+port//4
                split = next(i+1 for i,hop in enumerate(links) if hop[2]==spine)
                sending, receiving = groups.setdefault(spine,([],[]))
                sending.append((port,links[:split]))
                receiving.append((port,links[split:]))
            self.server_port_legs[key] = groups
        balance = self.hw.get('moe_balance_server_ports', False)

        if self.native is not None and not balance:
            plans = self.bound_ports.get(key)
            if plans is None:
                plans = self.bound_ports[key] = self.native.bind_ports(groups)
            return self.native.port_pair(plans,ready,active,latest,flight_overlap)

        def earliest(legs, when, outgoing):
            candidates = []
            for port, leg in legs:
                start, _ = self.transfer_window(leg, when, active, None, flight_overlap)
                shared = leg[-1 if outgoing else 0][0]
                stats = self.stats.get(shared) if balance else None
                candidates.append((start, stats['bytes'] if stats else 0, port))
            return min(candidates)

        pair = None
        best_load = None
        for sending,receiving in groups.values():
            when = ready
            while when < latest or balance and when == latest:
                tx, tx_load, tx_port = earliest(sending, when, True)
                rx, rx_load, rx_port = earliest(receiving, when, False)
                if tx==rx==when:
                    load = (max(tx_load, rx_load), tx_load + rx_load, tx_port, rx_port)
                    if when < latest or best_load is None or load < best_load:
                        latest, pair, best_load = when, (tx_port,rx_port), load
                    break
                # No pair on this fabric router can launch before both
                # sides independently have at least one usable interval.
                when = max(tx,rx)
            if latest==ready and not balance:
                break
        return latest,pair

    def buffered_peer_return(self, links, deps, ready, active, flight_overlap, transfer,
                             source, target, nbytes, wire, source_retirement, destination_deps, meta,
                             *, circuit_launch=None, rate=None):
        """Forward through a finite ingress credit slot, optionally before the tail arrives."""
        from wse_sim.model.network import GATE, SPINE

        ingress = next(i for i,hop in enumerate(links) if SPINE<=hop[2]<GATE)
        prefix = links[:ingress+1]
        ingress_key,_,_,ingress_offset,propagation = prefix[-1]
        before_egress = ingress_offset+propagation
        suffix = [(key,a,b,offset-before_egress,flight) for key,a,b,offset,flight in links[ingress+1:]]
        flits = math.ceil(self.hw['moe_return_burst_payload_bytes']/self.hw['payload_flit_bytes'])
        cut_through = circuit_launch is not None
        credit_pool = self.hw['router_credit_flits']
        if cut_through:
            # Strict circuits can share this ingress. Reserve their complete
            # link credit round trip in addition to whole elastic burst slots.
            credit_pool -= math.ceil(self.resources[ingress_key]['raw_Bps']*2*propagation
                                     /(self.hw['wire_flit_bytes']*66e9))+1
            if credit_pool<flits or wire>flits*self.hw['wire_flit_bytes']:
                return None
        capacity = credit_pool//flits
        assert capacity>0 and wire<=flits*self.hw['wire_flit_bytes']
        credits = self.return_switch_credits.get(ingress_key)
        slot = min(range(capacity),key=lambda i:(credits[i].end,i)) if credits is not None else 0
        previous = credits[slot] if credits is not None else Done(-1,0)
        launch,_ = self.transfer_window(prefix,max(ready,previous.end-ingress_offset),
                                        active,None,flight_overlap)
        if cut_through:
            if launch>=circuit_launch:
                return None
            # Both legs use the same pacing. One complete wire flit at the
            # switch suffices for the rest to stream without an underrun.
            first = launch+before_egress+math.ceil(self.hw['wire_flit_bytes']*66e9/rate)
            suffix_flight = suffix[-1][3]+suffix[-1][4]
            receive_ready = max((d.end for d in destination_deps),default=0)
            egress,_ = self.transfer_window(suffix,max(first,receive_ready-suffix_flight),
                                            active,None,flight_overlap)
            if egress>circuit_launch+before_egress:
                return None
        if credits is None:
            credits = [Done(-1,0)]*capacity
            self.return_switch_credits[ingress_key] = credits
        common = dict(meta,transfer_id=transfer,source_router=source,target_router=target,
                      payload_bytes=nbytes,route_id=f'{source}>{target}',switch_credit_slot=slot,
                      estimate_source='burst ingress credit partition and independent cut-through legs')
        name = 'moe.peer_return_transfer'

        untraced = self.native is not None and (
            not self.capture or self.context.get('iteration_id') != 1 or
            (self.hw.get('network_topology') == 'server8_mesh_router' and
             not self.tracing_card(source//160) and not self.tracing_card(target//160)
             and not meta.get('target_routers')))

        def issue(hops, started, parents, leg, ingress_credit=None):
            ends = []
            for i,(key,a,b,offset,flight) in enumerate(hops):
                edge_deps = (*parents,ingress_credit) if i==len(hops)-1 and ingress_credit else parents
                head = started+offset
                if untraced:
                    duration = active if flight_overlap else active+flight
                    ends.append(self.native.event(self,key,edge_deps,duration,wire,0,head))
                    continue
                ends.append(self.event(name,key,edge_deps,not_before=head,
                                       ticks=active+(0 if flight_overlap else flight),nbytes=wire,
                                       switch_leg=leg,modeled_link=[a,b],stream_launch_tick=started,
                                       head_arrival_tick=head,tail_arrival_tick=head+active+flight,**common))
            return ends

        upstream = issue(prefix,launch,deps,'ingress',previous)
        if cut_through:
            buffered = self.join(name+'.switch_head_visible',[*deps,previous,Done(-1,first)])
            egress_deps = (buffered,)
        else:
            tail = launch+before_egress+active
            buffered = self.join(name+'.switch_burst_visible',[*upstream,Done(-1,tail)])
            egress_deps = (buffered,*destination_deps)
            egress_ready = max(done.end for done in egress_deps)
            egress,_ = self.transfer_window(suffix,egress_ready,active,None,flight_overlap)
        downstream = issue(suffix,egress,egress_deps,'egress')
        drained = egress+active
        occupied = ingress_key+f'/Buffer slot {slot}'
        self.resource(occupied,ingress_key,'buffer')
        lease = self.event(name+'.switch_ingress_lease',occupied,
                           not_before=launch+before_egress,ticks=drained-launch-before_egress,
                           nbytes=wire,**common)
        credits[slot] = self.join(name+'.switch_credit_returned',[lease,Done(-1,drained+propagation)])
        arrived = self.join(name+'.destination_ready',
                            [*downstream,*destination_deps,
                             Done(-1,egress+suffix[-1][3]+active+suffix[-1][4])])
        counters = self.adaptive_return_paths
        kind = 'elastic' if cut_through else 'buffered'
        count_key, hold_key = kind+'_switch_bursts',kind+'_switch_hold_ticks'
        counters[count_key] = counters.get(count_key,0)+1
        counters[hold_key] = counters.get(hold_key,0)+egress-buffered.end
        return (arrived,upstream[0]) if source_retirement else arrived

    def transfer(self, source, target, nbytes, deps, name, *, collective=False,
                 source_retirement=False, destination_deps=(), **meta):
        """Optionally return the source link completion alongside destination visibility."""
        self.flow += 1
        transfer = self.flow
        deps=tuple(deps)
        if not nbytes or source==target:
            local = self.join(name+'.local_ready',deps)
            return (local,local) if source_retirement else local
        links,bottleneck,flight_overlap = self.transfer_plan(source,target)
        if not links:
            local = self.join(name+'.local_ready',deps)
            return (local,local) if source_retirement else local
        wire = math.ceil(nbytes / 52) * 64
        calendar = (self.hw['calendar_period_ticks'], 0, self.hw['calendar_open_ticks']) if collective else None
        flight_overlap = flight_overlap and not collective
        buffered_return = (self.hw.get('moe_buffered_return_switch') and name=='moe.peer_return_transfer'
                           and not collective and source//1280!=target//1280)
        head_gate = (self.hw.get('moe_return_head_gate') and name=='moe.peer_return_transfer'
                     and not collective and source//1280!=target//1280)
        assert not destination_deps or buffered_return or head_gate
        source_ready=max((d.end for d in deps),default=0)
        receive_ready = max((d.end for d in destination_deps),default=0)
        route_flight = links[-1][3]+links[-1][4] if head_gate else 0
        ready = max(source_ready,receive_ready-route_flight)
        active=math.ceil(wire*66e9/bottleneck)
        launch,span=self.transfer_window(links,ready,active,calendar,flight_overlap)
        adaptive_return = name=='moe.peer_return_transfer' and self.hw.get('moe_adaptive_return_path')
        adaptive_dispatch = self.hw.get('moe_adaptive_dispatch_path') and (
            name=='moe.dispatch' or name=='moe.relay_uplink' and self.hw.get('moe_relay_duplicate_rows'))
        if (adaptive_return or adaptive_dispatch) and not collective and source//1280!=target//1280:
            from wse_sim.model.network import EXTERNAL_PORTS
            home = (source//160 + target//160) % EXTERNAL_PORTS
            initial_launch = launch
            selected = home
            counters = self.adaptive_dispatch_paths if adaptive_dispatch else self.adaptive_return_paths
            counters['cross_server_transfers'] += 1
            # All eight ports have the same route length and link rates.
            # The default keeps the original port when tied. The balancing
            # policy compares traffic already assigned to equally early ports.
            if self.hw.get('moe_independent_server_ports'):
                if launch>ready or self.hw.get('moe_balance_server_ports'):
                    start,pair = self.server_port_pair(source,target,ready,active,launch,bottleneck,flight_overlap)
                    if pair is not None:
                        selected = pair if pair[0]!=pair[1] else pair[0]
                        if self.native is None:
                            links = self.transfer_plan(source,target,selected)[0]
                        else:
                            from wse_sim.model.network import SPINE
                            tx,rx = self.server_port_legs[source,target][SPINE+pair[0]//4]
                            links = tx[pair[0]%4][1] + rx[pair[1]%4][1]
                        launch, span = start, active
            else:
                for port in range(EXTERNAL_PORTS):
                    if launch==ready:
                        break
                    if port==home:
                        continue
                    other, rate, overlap = self.transfer_plan(source,target,port)
                    assert rate==bottleneck and overlap==flight_overlap
                    start, duration = self.transfer_window(other,ready,active,None,overlap)
                    if start < launch:
                        links,launch,span,selected = other,start,duration,port
            if (adaptive_return and self.hw.get('moe_return_pair_ports')
                    and not self.hw.get('moe_independent_server_ports') and launch>ready):
                # Both ports are already attached to the same modeled fabric
                # router. Check its other RX/TX choices around the best
                # same-index route without adding a link or bandwidth.
                base_port = selected
                router_ports = range(base_port//4*4,base_port//4*4+4)
                for port in router_ports:
                    if port==base_port:
                        continue
                    for pair in ((base_port,port),(port,base_port)):
                        other,rate,overlap = self.transfer_plan(source,target,pair)
                        assert rate==bottleneck and overlap==flight_overlap
                        start,duration = self.transfer_window(other,ready,active,None,overlap)
                        if start<launch:
                            links,launch,span,selected = other,start,duration,pair
                    if launch==ready:
                        break
            if selected!=home:
                counters['rerouted_transfers'] += 1
                counters['earlier_launch_ticks'] += initial_launch-launch
            if adaptive_dispatch:
                counters['base_wait_ticks'] += initial_launch-ready
                counters['selected_wait_ticks'] += launch-ready
                counters['wire_bytes'] += wire
            if isinstance(selected,tuple):
                meta['server_port'],meta['server_rx_port'] = selected
                counters['distinct_port_transfers'] = counters.get('distinct_port_transfers',0)+1
            else:
                meta['server_port'] = selected
        if buffered_return:
            return self.buffered_peer_return(links,deps,source_ready,active,flight_overlap,transfer,
                                             source,target,nbytes,wire,source_retirement,destination_deps,meta)
        if (adaptive_return and self.hw.get('moe_elastic_return_switch') and flight_overlap
                and not collective and source//1280!=target//1280 and launch>ready):
            result = self.buffered_peer_return(links,deps,source_ready,active,flight_overlap,transfer,
                                               source,target,nbytes,wire,source_retirement,destination_deps,meta,
                                               circuit_launch=launch,rate=bottleneck)
            if result is not None:
                return result
        if (adaptive_return and self.hw.get('moe_return_fill_link_gaps') and self.reservations
                and flight_overlap and not collective and source//1280!=target//1280
                and launch>ready and wire>=128):
            # Keep the chosen physical path. A flit-aligned prefix can use an
            # earlier gap only if it leaves the original lease intact at
            # every hop. The suffix then uses the original launch time.
            prefix_flits = wire//128
            prefix_wire = prefix_flits*64
            prefix_bytes = prefix_flits*52
            prefix_active = math.ceil(prefix_wire*66e9/bottleneck)
            if ready+prefix_active<=launch:
                early, _ = self.transfer_window(links,ready,prefix_active,None,True)
                if early+prefix_active<=launch:
                    suffix_bytes, suffix_wire = nbytes-prefix_bytes, wire-prefix_wire
                    suffix_active = math.ceil(suffix_wire*66e9/bottleneck)
                    assert suffix_bytes>0 and math.ceil(suffix_bytes/52)*64==suffix_wire
                    common = dict(meta, return_gap_parent_id=transfer)
                    prefix = self._commit_transfer(
                        links,ready,early,prefix_active,True,transfer,source,target,prefix_bytes,
                        prefix_wire,deps,name,None,bottleneck,dict(common,return_gap_piece_offset=0),
                        source_retirement=source_retirement)
                    self.flow += 1
                    suffix = self._commit_transfer(
                        links,ready,launch,suffix_active,True,self.flow,source,target,suffix_bytes,
                        suffix_wire,deps,name,None,bottleneck,dict(common,return_gap_piece_offset=prefix_bytes),
                        source_retirement=source_retirement)
                    counters = self.adaptive_return_paths
                    counters['gap_split_bursts'] = counters.get('gap_split_bursts',0)+1
                    counters['gap_split_prefix_wire_bytes'] = counters.get('gap_split_prefix_wire_bytes',0)+prefix_wire
                    if source_retirement:
                        prefix, prefix_retired = prefix
                        suffix, suffix_retired = suffix
                        retired = self.join(name+'.gap_split_source_retired',[prefix_retired,suffix_retired])
                        return self.join(name+'.gap_split_visible',[prefix,suffix]),retired
                    return self.join(name+'.gap_split_visible',[prefix,suffix])
        committed = self._commit_transfer(links,ready,launch,span,flight_overlap,transfer,source,target,
                                         nbytes,wire,deps,name,calendar,bottleneck,meta,
                                         source_retirement=source_retirement)
        if head_gate and destination_deps:
            visible,retired = committed if source_retirement else (committed,None)
            head = launch+route_flight
            assert head>=receive_ready
            counters = self.adaptive_return_paths
            counters['head_gated_bursts'] = counters.get('head_gated_bursts',0)+1
            counters['head_gate_launch_before_receiver_ticks'] = (
                counters.get('head_gate_launch_before_receiver_ticks',0)+max(0,receive_ready-launch))
            done = self.join(name+'.receiver_slot_visible',[visible,*destination_deps])
            return (done,retired) if source_retirement else done
        return committed

    def _commit_transfer(self, links, ready, launch, span, flight_overlap, transfer,
                         source, target, nbytes, wire, deps, name, calendar, bottleneck, meta,
                         *, source_retirement=False):
        capture = self.capture and self.context.get('iteration_id') == 1
        # In this topology unicast visits only the endpoint cards and the fabric.
        if self.native is not None and (not capture or (
                self.hw.get('network_topology') == 'server8_mesh_router'
                and not self.tracing_card(source//160) and not self.tracing_card(target//160)
                and not meta.get('target_routers'))):
            # Captured links measure queue time from the producer, even if
            # the receiver imposes a later launch via the head gate.
            if capture:
                ready = max((d.end for d in deps),default=0)
            return self.native.transfer(self,links,ready,launch,span,flight_overlap,wire,
                                        source_retirement,capture)
        if not capture:
            end=0
            first_event = self.count
            for resource,a,b,o,flight in links:
                start=launch+o
                duration=span if flight_overlap else span+flight
                finish=start+duration
                if self.reservations:self.reservations.reserve(resource,start,finish)
                else:self.free[resource]=finish
                end=max(end,start+span+flight)
                stat=self.stats[resource]
                stat['bytes']+=wire;stat['busy_ticks']+=duration
                stat['queue_ticks']+=start-ready;stat['events']+=1
            self.count+=len(links)+1
            arrived = Done(self.count-1,end)
            if source_retirement:
                source_done = launch + span + (0 if flight_overlap else links[0][-1])
                return arrived,Done(first_event,source_done)
            return arrived
        ends=[]
        for resource,a,b,o,flight in links:
            duration=span if flight_overlap else span+flight
            ends.append(self.event(name,resource,deps,not_before=launch+o,ticks=duration,nbytes=wire,
                         transfer_id=transfer,source_router=source,target_router=target,
                         payload_bytes=nbytes,route_id=f'{source}>{target}',modeled_link=[a,b],
                         stream_launch_tick=launch,head_arrival_tick=launch+o,
                         calendar_window=calendar,credit_rate_Bps=bottleneck,
                         tail_arrival_tick=launch+o+span+flight,flight_overlap=flight_overlap,
                         estimate_source='aggregate circuit-reserved stream; finite-credit rate bound; conservative shifted Calendar envelope',**meta))
        if flight_overlap:
            arrival=max(done.end+edge[-1] for done,edge in zip(ends,links))
            ends.append(Done(-1,arrival))
        arrived = self.join(name+'.destination_ready',ends)
        return (arrived,ends[0]) if source_retirement else arrived

    def _make_tree_plan(self, messages, broadcast, distinct_sources):
        """Cache only immutable routes, byte counts and physical service costs."""
        if distinct_sources and not broadcast:
            raise ValueError('distinct source blocks require multicast')
        volumes={};flight_max=0;payload=0;source_nodes=set();target_nodes=set()
        source_blocks = {}
        edge_blocks = defaultdict(dict)
        for src,dst,n in messages:
            if n<=0:continue
            if distinct_sources:
                if source_blocks.setdefault(src,n) != n:
                    raise ValueError('a multicast source must send the same block to each target')
            else:
                payload=max(payload,n) if broadcast else payload+n
            source_nodes.add(src);target_nodes.add(dst);flight=0
            for a,b in self.route(src,dst):
                if distinct_sources:
                    edge_blocks[a,b][src] = n
                else:
                    volumes[a,b]=max(volumes.get((a,b),0),n) if broadcast else volumes.get((a,b),0)+n
                flight+=self.link(a,b)[2]
            flight_max=max(flight_max,flight)
        if distinct_sources:
            payload = sum(source_blocks.values())
            volumes = {edge:sum(blocks.values()) for edge,blocks in edge_blocks.items()}
        if not volumes:
            return (),0,0,0,0
        # Resolve one-edge cached plans using the same link naming as transfer.
        links=[];active=0
        for (a,b),n in volumes.items():
            key,bw,flight=self.link(a,b)
            wire=(sum(math.ceil(size/52)*64 for size in edge_blocks[a,b].values())
                  if distinct_sources else math.ceil(n/52)*64)
            service=math.ceil(wire*66e9/bw);active=max(active,service)
            links.append((key,a,b,n,wire,service))
        return tuple(links),active+flight_max,payload,min(source_nodes),max(target_nodes)

    def shifted_collective_broadcast(self, source, targets, nbytes, deps, name, **meta):
        """Reserve one source block over a directed tree of shifted hop windows."""
        deps = tuple(deps)
        targets = tuple(sorted(set(targets)-{source}))
        if not targets or not nbytes:
            return self.join(name+'.local',deps)
        key = source,targets,None
        plan = self.plans.get(key)
        if plan is None:
            edges, parents = {}, {}
            rate = float('inf')
            for target in targets:
                hops,limit,_ = self.transfer_plan(source,target)
                rate = min(rate,limit)
                for hop in hops:
                    _,parent,child,offset,_ = hop
                    if parents.setdefault(child,(parent,offset))!=(parent,offset):
                        raise ValueError('a shifted broadcast must have one ingress per non-root router')
                    edges[parent,child] = hop
            plan = self.plans[key] = tuple(edges.values()),rate
        links,rate = plan
        wire = math.ceil(nbytes/52)*64
        active = math.ceil(wire*66e9/rate)
        ready = max((d.end for d in deps),default=0)
        calendar = self.hw['calendar_period_ticks'],0,self.hw['calendar_open_ticks']
        launch,span = self.transfer_window(links,ready,active,calendar,False)
        self.flow += 1
        ends = [self.event(name,resource,deps,not_before=launch+offset,ticks=span+flight,nbytes=wire,
                           transfer_id=self.flow,source_router=source,target_router=targets[-1],
                           target_routers=targets,payload_bytes=nbytes,modeled_link=[a,b],
                           stream_launch_tick=launch,head_arrival_tick=launch+offset,
                           tail_arrival_tick=launch+offset+span+flight,calendar_window=calendar,
                           transfer_group='source-shifted collective broadcast',
                           estimate_source='credit-limited source stream with shifted per-hop guard',**meta)
                for resource,a,b,offset,flight in links]
        return self.join(name+'.source_visible',ends)

    def server_multicast(self, source, targets, nbytes, deps, name, **meta):
        """Share one uplink and downlink, then replicate at the destination server port."""
        from wse_sim.model.network import EXTERNAL_PORTS, CARDS_PER_SERVER

        targets = tuple(sorted(set(targets)))
        assert len(targets)>1 and nbytes>0
        server = targets[0]//160//CARDS_PER_SERVER
        assert source//160//CARDS_PER_SERVER!=server
        assert all(t//160//CARDS_PER_SERVER==server for t in targets)
        deps = tuple(deps)
        ready = max((d.end for d in deps),default=0)
        payload_flit,wire_flit = self.hw['payload_flit_bytes'],self.hw['wire_flit_bytes']
        wire = math.ceil(nbytes/payload_flit)*wire_flit
        home = (source//160+targets[0]//160)%EXTERNAL_PORTS
        candidates = (home,*[p for p in range(EXTERNAL_PORTS) if p!=home])
        best = None
        for port in candidates:
            key = source,targets,port
            plan = self.plans.get(key)
            if plan is None:
                edges,parents = {},{}
                limits = []
                for target in targets:
                    hops,rate,overlap = self.transfer_plan(source,target,port)
                    limits.append((rate,overlap))
                    for hop in hops:
                        _,a,b,offset,_ = hop
                        if parents.setdefault(b,(a,offset))!=(a,offset):
                            raise ValueError('multicast path reconverges at a physical router')
                        edges[a,b] = hop
                plan = self.plans[key] = (tuple(edges.values()),min(r for r,_ in limits),
                                          all(overlap for _,overlap in limits))
            links,rate,overlap = plan
            active = math.ceil(wire*66e9/rate)
            launch,span = self.transfer_window(links,ready,active,None,overlap)
            if best is None or launch<best[0]:
                best = launch,span,links,rate,overlap,port
            if launch==ready:
                break
        launch,span,links,rate,overlap,port = best
        self.flow += 1
        return self._commit_transfer(links,ready,launch,span,overlap,self.flow,source,targets[-1],
                                     nbytes,wire,deps,name,None,rate,
                                     dict(meta,target_routers=targets,server_port=port,
                                          transfer_group='destination-server multicast'),
                                     source_retirement=True)

    def tree(self, messages, deps, name, *, broadcast=False, collective=False, distinct_sources=False):
        """Reserve a common Calendar window across the physical edges of a tree.

        Scatter and gather sum disjoint messages on a shared edge. Multicast
        coalesces copies of the same source block only.
        """
        if self.tree_plan_cache is None:
            links,service_span,payload,first_node,last_node = self._make_tree_plan(messages,broadcast,distinct_sources)
        else:
            key = messages if isinstance(messages,TreeMessages) else tuple(map(tuple,messages))
            links,service_span,payload,first_node,last_node = self.tree_plan_cache(key,broadcast,distinct_sources)
        if not links:
            return self.join(name+'.local',deps)
        ready = 0
        for dep in deps:
            if dep.end > ready:
                ready = dep.end
        calendar=(self.hw['calendar_period_ticks'],0,self.hw['calendar_open_ticks']) if collective else None
        capture=self.capture and self.context.get('iteration_id')==1
        native_tree = self.native is not None and (not capture or (
            self.hw.get('network_topology')=='server8_mesh_router'
            and not self.tracing_card(first_node//160)
            and self.native.on_card(links,first_node//160)))
        if native_tree and not calendar:
            self.flow+=1
            return self.native.reserve_tree(self,links,ready,service_span,capture)
        if not self.reservations:
            start=max(ready,max(self.free[link[0]] for link in links))
            span=at_clock(service_clock(start,calendar)+service_span,calendar)-start if calendar else service_span
        elif self.native is not None:
            if calendar:
                start,span=self.native.calendar_tree(links,ready,service_span,calendar[0],calendar[2])
            else:
                start,span=self.native.window(links,ready,service_span,True,True)
        else:
            def span_at(t):
                return at_clock(service_clock(t,calendar)+service_span,calendar)-t if calendar else service_span
            start,span=self.common_window(ready,[(key,0,0) for key,*_ in links],span_at)
        self.flow+=1;transfer=self.flow;ends=[]
        if native_tree:
            return self.native.tree(self,links,ready,start,span,capture)
        for key,a,b,n,wire,service in links:
            if capture:
                ends.append(self.event(name,key,deps,not_before=start,ticks=span,nbytes=wire,
                    transfer_id=transfer,tensor_id=name,payload_bytes=n,logical_group_payload=payload,
                    source_router=first_node,target_router=last_node,modeled_link=[a,b],
                    route_id=f'tree:{transfer}',calendar_window=calendar,
                    estimate_source='tree circuit reservation, shared edges coalesced; finite credit rate; propagation guard',
                    transfer_group='distinct-source multicast' if distinct_sources else
                    'broadcast' if broadcast else 'disjoint gather/scatter'))
            else:
                if self.reservations:self.reservations.reserve(key,start,start+span)
                else:self.free[key]=start+span
                st=self.stats[key]
                st['bytes']+=wire;st['busy_ticks']+=span;st['queue_ticks']+=start-ready;st['events']+=1
        if capture:return self.join(name+'.tree_ready',ends)
        self.count+=len(links)+1;return Done(self.count-1,start+span)


def split(total, count, lane):
    return total//count + (lane < total%count)
