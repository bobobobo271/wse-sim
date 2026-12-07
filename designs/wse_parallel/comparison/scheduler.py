"""Deterministic aggregate reservation scheduler, using WSE Calendar arithmetic.

Tick = 1/66 ns. Each event owns a physical serial resource or an explicit
logical dependency join. Costs do not contain queue time. No cycle/flit loop.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from functools import lru_cache

from fast_runtime.fabric import at_clock, service_clock


@dataclass(frozen=True, slots=True)
class Done:
    id: int
    end: int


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
        self.count = 0
        self.stats = defaultdict(lambda: {"bytes": 0, "flops": 0, "busy_ticks": 0, "queue_ticks": 0, "events": 0})
        self.context = {}
        self.flow = 0
        self.sink = None
        self.plans = {}
        if hw.get('network_topology') == 'server8_mesh_router':
            from fixed_ep64.network import path, link
            self.route = path
            self.link = lru_cache(maxsize=65536)(lambda a,b: link(self,a,b))
        else:
            from .topology import path
            self.route = path
            self.link = lru_cache(maxsize=65536)(self.legacy_link)

    def allocate(self, resource, ready, duration):
        """Reserve a constant-duration service; also used by the no-trace path."""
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
        dependencies = tuple(d for d in dependencies if d is not None)
        ready = max((d.end for d in dependencies), default=0)
        duration = max(1, math.ceil(ticks)) if resource else 0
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
            for k, v in (("bytes", nbytes), ("flops", flops), ("busy_ticks", active), ("queue_ticks", start-ready), ("events", 1)):
                s[k] += v
        i = self.count
        self.count += 1
        if self.capture and self.context.get('iteration_id') == 1:
            event = {"event_id": i, "resource": resource, "op_name": name,
                                "start_tick": start, "end_tick": end, "ready_tick": ready,
                                "active_ticks": active, "bytes": nbytes, "FLOPs": flops,
                                "dependency_ids": [d.id for d in dependencies if d.id >= 0], **self.context, **meta,
                                **({"calendar": calendar} if calendar else {})}
            if self.sink:
                self.sink(event, self)
            else:
                self.events.append(event)
        return Done(i, end)

    def join(self, name, deps):
        return self.event(name, None, deps)

    def memory(self, card, nbytes, deps, name, *, hbm=True, core=0, **meta):
        if not nbytes:
            return self.join(name, deps)
        base = f'System/Cards/Card {card}'
        if hbm:
            key = base + '/HBM/Aggregate port'
            bw, first = self.hw['hbm_Bps_per_card'], self.hw['hbm_first_ticks']
        else:
            key = f'{base}/Die {core//34}/Core {core}/SRAM'
            bw, first = self.hw['sram_Bps_per_core'], self.hw['sram_first_ticks']
        return self.event(name, key, deps, ticks=first + math.ceil(nbytes*66e9/bw),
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

    def transfer(self, source, target, nbytes, deps, name, *, collective=False, **meta):
        self.flow += 1
        transfer = self.flow
        edges = self.route(source, target)
        deps=tuple(deps)
        if not edges or not nbytes:return self.join(name+'.local_ready',deps)
        wire = math.ceil(nbytes / 52) * 64
        calendar = (self.hw['calendar_period_ticks'], 0, self.hw['calendar_open_ticks']) if collective else None
        plan=self.plans.get((source,target))
        if plan is None:
            links=[]; offset=0; bottleneck=float('inf')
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
            plan=(links,bottleneck,flight_overlap);self.plans[source,target]=plan
        links,bottleneck,flight_overlap=plan
        flight_overlap = flight_overlap and not collective
        ready=max((d.end for d in deps),default=0)
        launch=max(ready,max(self.free[r]-o for r,_,_,o,_ in links))
        active=math.ceil(wire*66e9/bottleneck)
        # A circuit holds every directed link for the stream, paced by the
        # slowest credit window. Intermediate routers need no whole-message
        # store. Queue remains at source; arbitration is submission-order FIFO.
        # A common worst Calendar window bounds all shifted hop windows.
        span=active
        if calendar:
            span=max(at_clock(service_clock(launch+o,calendar)+active,calendar)-(launch+o)
                     for _,_,_,o,_ in links)
        if self.reservations:
            def span_at(t):
                return max(at_clock(service_clock(t+o,calendar)+active,calendar)-(t+o)
                           for _,_,_,o,_ in links) if calendar else active
            launch,span=self.common_window(ready,[(r,o,0 if flight_overlap else f) for r,_,_,o,f in links],span_at)
        if not self.capture or self.context.get('iteration_id') != 1:
            end=0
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
            return Done(self.count-1,end)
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
        return self.join(name+'.destination_ready',ends)

    def tree(self, messages, deps, name, *, broadcast=False, collective=False):
        """Conservative finite-credit tree circuit, one lease per physical edge.

        Scatter/gather messages have disjoint bytes: sum on common edges.
        Broadcast messages share identical bytes: one copy on common edges.
        Every tree edge is reserved simultaneously, including propagation guard.
        The destination is released only after all leases end. This deliberately
        over-reserves branch slack rather than assuming free multicast service.
        """
        volumes={};flight_max=0;payload=0;source_nodes=set();target_nodes=set()
        for src,dst,n in messages:
            if n<=0:continue
            payload=max(payload,n) if broadcast else payload+n
            source_nodes.add(src);target_nodes.add(dst);flight=0
            for a,b in self.route(src,dst):
                volumes[a,b]=max(volumes.get((a,b),0),n) if broadcast else volumes.get((a,b),0)+n
                flight+=self.link(a,b)[2]
            flight_max=max(flight_max,flight)
        if not volumes:return self.join(name+'.local',deps)
        # Resolve one-edge cached plans using the same link naming as transfer.
        links=[];active=0;ready=max((d.end for d in deps),default=0);start=ready
        for (a,b),n in volumes.items():
            key,bw,flight=self.link(a,b)
            wire=math.ceil(n/52)*64
            service=math.ceil(wire*66e9/bw);active=max(active,service);start=max(start,self.free[key])
            links.append((key,a,b,n,wire,service))
        calendar=(self.hw['calendar_period_ticks'],0,self.hw['calendar_open_ticks']) if collective else None
        span=active+flight_max
        if calendar:span=at_clock(service_clock(start,calendar)+span,calendar)-start
        if self.reservations:
            def span_at(t):
                duration=active+flight_max
                return at_clock(service_clock(t,calendar)+duration,calendar)-t if calendar else duration
            start,span=self.common_window(ready,[(key,0,0) for key,*_ in links],span_at)
        self.flow+=1;transfer=self.flow;ends=[]
        capture=self.capture and self.context.get('iteration_id')==1
        for key,a,b,n,wire,service in links:
            if capture:
                ends.append(self.event(name,key,deps,not_before=start,ticks=span,nbytes=wire,
                    transfer_id=transfer,tensor_id=name,payload_bytes=n,logical_group_payload=payload,
                    source_router=min(source_nodes),target_router=max(target_nodes),modeled_link=[a,b],
                    route_id=f'tree:{transfer}',calendar_window=calendar,
                    estimate_source='tree circuit reservation, shared edges coalesced; finite credit rate; propagation guard',
                    transfer_group='broadcast' if broadcast else 'disjoint gather/scatter'))
            else:
                if self.reservations:self.reservations.reserve(key,start,start+span)
                else:self.free[key]=start+span
                st=self.stats[key]
                st['bytes']+=wire;st['busy_ticks']+=span;st['queue_ticks']+=start-ready;st['events']+=1
        if capture:return self.join(name+'.tree_ready',ends)
        self.count+=len(links)+1;return Done(self.count-1,start+span)


def split(total, count, lane):
    return total//count + (lane < total%count)
