"""Cut-through shared path fluid server with per-hop Calendar and SU credit costs.
Periodic Calendar service and its inverse are computed without slot events.
Completion is rounded up once per uninterrupted service segment.
"""

from collections import defaultdict
from functools import lru_cache
from math import ceil


HBM_RETURN_MODEL = "wse-hbm-return-streams-v1"
ENGRAM_EJECTION_MODEL = "engram-gather-ejection-v1"
EP_SOURCE_MODEL = "wse-ep-source-fifo-v1"
COLLECTIVE_SOURCE_MODEL = "wse-collective-source-fifo-v1"
EP_TRANSFERS = frozenset(("ep.dispatch", "ep.combine_return"))


@lru_cache(maxsize=4096)
def route(source, target):
    if not 0 <= source < 1280 or not 0 <= target < 1280:
        raise ValueError("router outside eight 40-router x four-die cards")
    path = []
    at = source

    def walk(dst, stride):
        nonlocal at
        while at != dst:
            nxt = at + (stride if at < dst else -stride)
            path.append((at, nxt))
            at = nxt

    def local(dst):
        if at // 8 != dst // 8:
            walk(at // 8 * 8 + 6, 1)
            walk(dst // 8 * 8 + 6, 8)
        walk(dst, 1)

    def die(dst_die):
        if at // 40 != dst_die:
            local(at // 40 * 40 + 38)
            walk(dst_die * 40 + 38, 40)

    if at // 160 != target // 160:
        die(at // 160 * 4)
        local(at // 160 * 160 + 39)
        walk(target // 160 * 160 + 39, 160)
    die(target // 40)
    local(target)
    return tuple(path)


@lru_cache(maxsize=8192)
def network_paths(source, destinations, su_cycles, die_cycles, local_cycles):
    """Static edge union and per-destination hop geometry."""
    edges = {}
    paths = []
    for dst in destinations:
        path = []
        for a, b in route(source, dst):
            su = a // 160 != b // 160
            flight = (
                su_cycles if su else die_cycles if a // 40 != b // 40 else local_cycles
            )
            edges[a, b] = su
            path.append((flight, su))
        paths.append((dst, tuple(path)))
    return tuple(edges.items()), tuple(paths)


def service_clock(t, calendar):
    if calendar is None:
        return t
    period, offset, span = calendar
    cycles, phase = divmod(t, period)
    return cycles * span + min(span, max(0, phase - offset))


def at_clock(target, calendar):
    if calendar is None:
        return target
    period, offset, span = calendar
    cycles, phase = divmod(target - 1, span)
    return cycles * period + offset + phase + 1


def ejection_drain_cycle(offers, gate):
    """Drain the offered flits at one flit per eligible receiver cycle."""
    free = 0
    for head, flits in sorted(offers):
        free = max(free, service_clock(head, gate)) + flits
    return at_clock(free, gate)


@lru_cache(maxsize=8192)
def path_tail(hops, flits, phase, gate, depth, su_rate):
    """Isolated head/tail propagation, in NoC cycles relative to start phase.

    A Scale-Up link sends an initial credit window. Later full windows reuse
    the same credits after propagation and the next hop's first eligible slot.
    Only the last window's remainder needs separate serialization. This is a
    head/tail approximation for a batch, including where bursts merge at a hop.
    """

    def next_slot(cycle):
        if gate is None:
            return cycle
        period, offset, span = gate
        column = cycle % period
        if column < offset:
            return cycle + offset - column
        if column < offset + span:
            return cycle
        return cycle + period - column + offset

    def last_slot(first, count, rate):
        slots = (count - 1) // rate
        return at_clock(service_clock(first, gate) + slots + 1, gate) - 1

    head = tail = phase
    for pos, (flight, su) in enumerate(hops):
        head, tail = next_slot(head), next_slot(tail)
        # One new flit per source cycle, even at a wide SU source link.
        rate = su_rate if su and pos else 1
        tail = max(tail, last_slot(head, flits, rate))
        if su:
            flight_to_forward = (
                next_slot(head + flight) - head if pos + 1 < len(hops) else flight
            )
            rounds, remainder = divmod(flits - 1, depth)
            last_window = next_slot(head + rounds * flight_to_forward)
            # The native ejection/local forwarding port consumes one flit per
            # eligible cycle; use that cadence for the terminal credit window.
            tail = max(tail, last_slot(last_window, remainder + 1, 1))
        head += flight
        tail += flight
    return max(tail, head + flits - 1) - phase


def credit_rate(depth, flight_ticks, calendar):
    """Per-link turnover budget in bytes per eligible tick.

    Convert the credit reuse period to gated service units before using the
    fluid server's clock, so Calendar duty is charged exactly once.
    """
    if calendar is None:
        window = flight_ticks
    else:
        period, _, span = calendar
        window = ((flight_ticks + period - 1) // period) * span
    return depth * 64 / window


@lru_cache(maxsize=4096)
def hbm_merge(source, destination, depth):
    """Identify a sustained on-die controller stream entering a bank merge."""
    if (
        source % 40 not in (36, 37)
        or depth < 3
        or source == destination
        or source // 40 != destination // 40
    ):
        return None
    path = route(source, destination)
    if path[0][1] % 40 in (36, 37):
        # A buffered upstream stream typically gets the receive-credit window
        # minus one grant when it meets a locally injected controller stream.
        return (path[1], depth - 1) if len(path) > 1 else None
    return path[0], 1


class _Contenders:
    """Shared read-only arbitration inputs for ports with the same active flows."""

    __slots__ = ("members", "gates", "peers", "merges", "returns")

    def __init__(self, members, flows):
        self.members = members
        self.gates = gates = {}
        self.merges = merges = {}
        self.returns = returns = {}
        for idx in members:
            f = flows[idx]
            calendar, priority = f["calendar"], f["priority"]
            top, count = gates.get(calendar, (priority, 0))
            if priority > top:
                gates[calendar] = priority, 1
            elif priority == top:
                gates[calendar] = top, count + 1
            if (merge := f.get("merge")) is not None:
                tag, weight = merge
                count, total = merges.get(tag, (0, 0))
                merges[tag] = count + 1, total + weight
            if (stream := f.get("return_stream")) is not None:
                tag, which = stream
                counts = returns.setdefault(tag, [0, 0])
                counts[which] += 1
        self.peers = sum(count for _, count in gates.values())


_NO_CONTENDERS = _Contenders(frozenset(), {})


class _Port:
    __slots__ = ("name", "group", "depth", "wire_cap", "busy", "peak", "waiters")

    def __init__(self, name, depth, wire_cap):
        self.name = name
        self.group = _NO_CONTENDERS
        self.depth = depth
        self.wire_cap = wire_cap
        self.busy = 0.0
        self.peak = 0
        self.waiters = []


class Fabric:
    def __init__(self, enqueue, topology):
        self.enqueue = enqueue
        self.t = topology
        batcher_depth = topology.get("batcher_flow_depth", 4)
        if not isinstance(batcher_depth, int) or batcher_depth < 1:
            raise ValueError("positive Batcher queue depth required")
        self.special_depth = {
            f"Batcher.{die*40+34+b}": batcher_depth
            for die in range(32)
            for b in range(2)
        }
        self.su_wire_capacity = {}
        self.ports = {}
        self.flows = {}
        self._busy_ports = {}
        self._peak_ports = {}

    def set_su_capacity(self, name, capacity):
        self.su_wire_capacity[name] = capacity
        if name in self.ports:
            self.ports[name].wire_cap = capacity

    def bind_ports(self, resources):
        """Bind static routes and core spans once to their live port state."""
        bound = []
        for name, cap in resources:
            port = self.ports.get(name)
            if port is None:
                port = self.ports[name] = _Port(
                    name, self.special_depth.get(name), self.su_wire_capacity.get(name)
                )
            bound.append((port, cap))
        return tuple(bound)

    @property
    def busy(self):
        return {name: port.busy for name, port in self._busy_ports.items()}

    @property
    def peak(self):
        return {name: port.peak for name, port in self._peak_ports.items()}

    def account_isolated(self, transfers):
        """Account for a proved isolated set of already scheduled transfers."""
        participants = defaultdict(int)
        for ports, wire in transfers:
            for port, capacity in ports:
                if port.group.members:
                    raise ValueError("isolated transfer overlaps an active resource")
                participants[port] += 1
                self._busy_ports[port.name] = port
                port.busy += wire / (port.wire_cap or capacity)
        for port, count in participants.items():
            self._peak_ports[port.name] = port
            port.peak = max(port.peak, count)

    def admit(
        self,
        now,
        idx,
        resources,
        amount,
        priority,
        depth,
        quantum=0,
        calendar=None,
        merge=None,
        return_stream=None,
    ):
        # Each resource is (key, capacity in service bytes/tick).
        if resources and not isinstance(resources[0][0], _Port):
            resources = self.bind_ports(resources)
        for port, _ in resources:
            if len(port.group.members) >= (port.depth or depth):
                port.waiters.append(idx)
                return False
        flow = self.flows[idx] = {
            "resources": resources,
            "amount": amount,
            "left": amount,
            "rate": None,
            "last": now,
            "priority": priority,
            "generation": 0,
            "quantum": quantum,
            "calendar": calendar,
        }
        if merge is not None:
            tag, weight = merge
            flow["merge"] = ((tag, calendar, priority), weight)
        if return_stream is not None:
            flow["return_stream"] = (
                (calendar, priority),
                return_stream,
            )
        affected = {idx}
        self.update_contenders(now, idx, flow, affected, adding=True)
        self.reschedule(now, affected)
        return True

    def update_contenders(self, now, idx, flow, affected, adding):
        # Copy each touched cohort once. Ports that this operation does not
        # use keep their previous membership and counters.
        transitions = {}
        su_refresh = {}
        gate, priority = flow["calendar"], flow["priority"]
        changed = {idx}
        served = flow["amount"] - flow["left"]
        for port, cap in flow["resources"]:
            old = port.group
            new = transitions.get(old)
            if new is None:
                members = old.members | changed if adding else old.members - changed
                if not members:
                    new = _NO_CONTENDERS
                elif len(members) == 1:
                    remaining = self.flows[next(iter(members))]
                    new = remaining.get("uncontended")
                    if new is None:
                        new = remaining["uncontended"] = _Contenders(
                            members, self.flows
                        )
                else:
                    new = _Contenders(members, self.flows)
                transitions[old] = new
                if (
                    old.members
                    and members
                    and priority >= old.gates.get(gate, (priority, 0))[0]
                ):
                    if gate in new.gates:
                        if len(new.gates) == 1:
                            affected.update(members)
                        else:
                            affected.update(
                                i for i in members if self.flows[i]["calendar"] == gate
                            )
                            su_refresh[old] = members
                    else:
                        # The SU credit pool spans different Calendar classes.
                        su_refresh[old] = members
            if su_refresh and port.wire_cap is not None:
                affected.update(su_refresh.pop(old, ()))
            port.group = new
            if adding:
                active = len(new.members)
                if not port.peak:
                    self._peak_ports[port.name] = port
                if active > port.peak:
                    port.peak = active
            else:
                self._busy_ports.setdefault(port.name, port)
                port.busy += served / (cap if port.wire_cap is None else port.wire_cap)
                if port.waiters:
                    for other in port.waiters:
                        self.enqueue(now, 2, "start", other, 0)
                    port.waiters.clear()

    def settle(self, idx, now):
        f = self.flows[idx]
        elapsed = service_clock(now, f["calendar"]) - service_clock(
            f["last"], f["calendar"]
        )
        f["left"] -= min(f["left"], max(0, elapsed * (f["rate"] or 0)))
        f["last"] = now

    def reschedule(self, now, affected, force=False):
        for idx in sorted(affected):
            f = self.flows[idx]
            merge = f.get("merge")
            stream = f.get("return_stream")
            calendar, priority = f["calendar"], f["priority"]
            rate = float("inf")
            previous = None
            previous_cap = previous_wire = None
            for port, cap in f["resources"]:
                group = port.group
                raw = port.wire_cap
                if group is previous and cap == previous_cap and raw == previous_wire:
                    continue
                previous, previous_cap, previous_wire = group, cap, raw
                top, peers = group.gates[calendar]
                if top > priority:
                    rate = 0
                    break
                if raw is not None:
                    rate = min(rate, raw / peers, cap / group.peers)
                else:
                    share = cap / peers
                    if stream is not None:
                        tag, which = stream
                        a, b = counts = group.returns[tag]
                        if a and b:
                            # Divide the combined budget between the two
                            # converging traffic streams before splitting it
                            # among flows from each stream.
                            share *= (a + b) / (2 * counts[which])
                    if merge is not None:
                        tag, weight = merge
                        count, total = group.merges[tag]
                        # Keep the group's total share and the other traffic's
                        # budget. Only redistribute service within the merge.
                        if count > 1:
                            share *= count * weight / total
                    if share < rate:
                        rate = share
            if not force and rate == f["rate"]:
                continue
            self.settle(idx, now)
            f["generation"] += 1
            f["rate"] = rate
            if f["left"] < 1e-6:
                self.enqueue(now, 0, "service_done", idx, f["generation"])
            elif rate:
                amount = min(f["left"], f["quantum"]) if f["quantum"] else f["left"]
                self.enqueue(
                    at_clock(
                        service_clock(now, calendar) + ceil(amount / rate),
                        calendar,
                    ),
                    0,
                    "service_done",
                    idx,
                    f["generation"],
                )

    def finish(self, now, idx, gen):
        f = self.flows.get(idx)
        if not f or f["generation"] != gen:
            return None
        self.settle(idx, now)
        if f["left"] > 1e-6:
            self.reschedule(now, [idx], force=True)
            return False
        # Raw resource capacity is fixed for each use; integral utilization
        # only needs the amount ultimately served, not each share change.
        affected = set()
        self.update_contenders(now, idx, f, affected, adding=False)
        del self.flows[idx]
        self.reschedule(now, affected)
        return True
