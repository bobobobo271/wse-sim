"""Global deterministic stage scheduler. One tick is 1/66 ns."""

from bisect import bisect_right
from collections import defaultdict, deque
from functools import lru_cache
from heapq import heappush, heappop, heapify
from .costs import DEFAULT, div, predict
from .return_wave import ROUTER_RETURN_MODEL, isolated_return_wave
from .reservations import ReservationPools
from .persistent_state import PersistentState
from .trace_capture import SummaryCapture
from .wse_parameters import SRAM_FIRST_TICKS, TOPOLOGY_DEFAULTS
from math import ceil
from .fabric import (
    COLLECTIVE_SOURCE_MODEL,
    ENGRAM_EJECTION_MODEL,
    EP_SOURCE_MODEL,
    EP_TRANSFERS,
    HBM_RETURN_MODEL,
    Fabric,
    at_clock,
    credit_rate,
    ejection_drain_cycle,
    hbm_merge,
    network_paths,
    path_tail,
    service_clock,
)


def issue_lanes(lanes, first_core, width, tick, issue, duration):
    """Update identical execution lanes together, preserving issue and depth."""
    stop = first_core + width
    selected = lanes[first_core:stop]
    first = selected[0]
    uniform = selected.count(first) == width
    distinct = (first,) if uniform else set(selected)

    ready = tick
    for issue_at, ends in distinct:
        live = bisect_right(ends, tick)
        if len(ends) - live >= 4:
            ready = max(ready, ends[live])
        ready = max(ready, issue_at)
    if ready > tick:
        return ready

    retire = tick + duration
    available = tick + issue
    future = {}
    for state in distinct:
        _, ends = state
        begin = bisect_right(ends, tick)
        before = bisect_right(ends, retire, begin)
        future[state] = available, ends[begin:before] + (retire,) + ends[before:]
    lanes[first_core:stop] = (
        [future[first]] * width if uniform else [future[state] for state in selected]
    )
    return tick


def simulate(plan, fidelity="fast", trace_level="summary", *, stream_summary=False):
    if fidelity not in ("fast", "balanced", "reference") or trace_level not in (
        "off",
        "none",
        "summary",
        "detail",
        "full",
        "detailed",
    ):
        raise ValueError("unsupported fidelity or trace level")
    ops = plan["operations"]
    hw = plan.get("hardware", {})
    topo = {**TOPOLOGY_DEFAULTS, **hw.get("topology", {})}

    def number(key, default):
        v = hw.get(key, default)
        return v["value"] if isinstance(v, dict) else v

    period = hw.get("core_period_ticks", 40)
    profile = tuple(
        sorted(
            {
                **DEFAULT,
                **plan.get("cost_parameters", {}),
                "core_period": period,
            }.items()
        )
    )
    ids = {op["id"]: i for i, op in enumerate(ops)}
    if not ops or len(ids) != len(ops):
        raise ValueError("empty plan or duplicate operation ID")
    n = len(ops)
    dependents = [[] for _ in ops]
    counts = []
    queue = []
    serial = 0

    def enqueue(t, phase, action, i, arg=0):
        nonlocal serial
        serial += 1
        heappush(queue, (t, phase, i, serial, action, arg))

    # All cores between consecutive group boundaries receive exactly the same
    # launches and resource occupation. One representative preserves every
    # conflict, including overlaps with singleton kernels.
    spans = {(op.get("card", 0), op.get("core", 0), op.get("cores", 1)) for op in ops}
    atomic_allocations = any("allocation_claims" in op for op in ops)
    if atomic_allocations:
        spans.update(
            (op.get("card", 0), claim["core"], claim["cores"])
            for op in ops
            for claim in op.get("allocation_claims", ())
        )
    cuts = defaultdict(set)
    for c, lo, width in spans:
        cuts[c].update((lo, lo + width))
    partitions = {
        (c, lo, width): tuple(x for x in sorted(cuts[c]) if lo <= x < lo + width)
        for c, lo, width in spans
    }
    fabric = Fabric(enqueue, topo)
    su_flight = topo["su_propagation_ticks"]
    su_cycles = div(su_flight, 33)
    die_cycles = topo["interdie_hop_cycles"]
    local_cycles = topo["noc_hop_cycles"]
    credit_depth = topo["credits_per_directed_link"]
    if credit_depth < 1 or su_flight < 1:
        raise ValueError("positive network credit depth and SU propagation required")
    noc_cap = number("noc_wire_Bps_per_direction", 128e9) / 66e9
    sucap = number("su_tx_wire_Bps_per_card", 1792e9) / 2 / 66e9
    su_rate = max(1, int(sucap * 33 / 64))
    slots = topo["calendar_slots"]
    collective_slots = topo["collective_slots"]
    network_gates = {}
    for collective, offset, span in (
        (True, 0, collective_slots),
        (False, collective_slots, slots - collective_slots),
    ):
        gate = calendar = None
        if not topo.get("open_calendar") and 0 < span <= slots and offset >= 0:
            gate = (slots, offset, span)
            calendar = tuple(x * 33 for x in gate)
        network_gates[collective] = (
            gate,
            calendar,
            credit_rate(credit_depth, su_cycles * 33, calendar),
        )
    batcher_rate = topo["batcher_wire_Bps_per_port"] / 66e9
    batcher_policy = topo["batcher_port_model"]
    if batcher_policy not in {"external_only", "collective_proxy"}:
        raise ValueError("unsupported Batcher service model")
    batcher_indices = topo.get("batcher_routers", [34, 35])

    @lru_cache(maxsize=8192)
    def network_geometry(src, dsts, collective):
        hops, paths = network_paths(src, dsts, su_cycles, die_cycles, local_cycles)
        resources = []
        su_service = network_gates[collective][2]
        su_edges = 0
        for (a, b), is_su in hops:
            if is_su:
                key = f"SU.{a}>{b}"
                fabric.set_su_capacity(key, sucap)
                resources.append((key, su_service))
                su_edges += 1
            else:
                resources.append((f"NoC.{a}>{b}", noc_cap))
        resources.extend((f"Eject.{d}", noc_cap) for d in dsts if d != src)
        if hops or collective:
            resources.append((f"Inject.{src}", noc_cap))
        batchers = ()
        if batcher_policy == "external_only":
            batchers = tuple(
                sorted({node for node in (src, *dsts) if node % 40 in batcher_indices})
            )
        elif collective:
            # Historical sealed workload policy.
            batchers = tuple(
                sorted({node // 40 * 40 + 34 + node % 2 for node in (src, *dsts)})
            )
        if batchers:
            if batcher_rate <= 0:
                raise ValueError("positive Batcher port bandwidth required")
            resources.extend((f"Batcher.{router}", batcher_rate) for router in batchers)
        fastest = min(
            (
                min(rate, fabric.su_wire_capacity.get(key, rate))
                for key, rate in resources
            ),
            default=0,
        )
        return (
            paths,
            len(hops),
            su_edges,
            fabric.bind_ports(resources),
            batchers,
            fastest,
        )

    @lru_cache(maxsize=8192)
    def sram_resources(card, core, width):
        cap = number("sram_Bps_per_core", 1e12) / 66e9
        return fabric.bind_ports(
            (f"SRAM.{card}.{c}", cap) for c in partitions[card, core, width]
        )

    @lru_cache(maxsize=128)
    def sram_batch_service(beats):
        cap = number("sram_Bps_per_core", 1e12) / 66e9
        first = hw.get("sram_first_ticks", SRAM_FIRST_TICKS)
        clock = hw.get("noc_period_ticks", 33)
        read_bytes = write_bytes = ticks = requests = 0
        for size, reads, writes in beats:
            if (
                not all(type(v) is int for v in (size, reads, writes))
                or size <= 0
                or min(reads, writes) < 0
                or reads + writes == 0
            ):
                raise ValueError("invalid serial SRAM beat histogram")
            width = clock * div(first + ceil(size / cap), clock)
            ticks += (reads + writes) * width
            requests += reads + writes
            read_bytes += size * reads
            write_bytes += size * writes
        return ticks, requests, read_bytes, write_bytes

    quantum = {"fast": 0, "balanced": 1024 * 1024, "reference": 65536}[fidelity]
    for i, op in enumerate(ops):
        deps = op.get("deps", [])
        counts.append(len(deps))
        if len(deps) != len(set(deps)) or op.get("release_tick", 0) < 0:
            raise ValueError("duplicate dependency or negative release")
        for d in deps:
            dependents[ids[d]].append(i)
        if not deps:
            enqueue(op.get("release_tick", 0), 2, "start", i)
    ready = [None] * n
    started = [None] * n
    completed = [None] * n
    info = [None] * n
    compute = defaultdict(lambda: [(0, ())] * 136)
    exclusive_core_until = defaultdict(lambda: [0] * 136)
    lane_busy = defaultdict(lambda: defaultdict(int))
    lane_issued = defaultdict(int)
    network_info = {}
    serial_controller_replies = plan.get("engram_endpoint_transport", False)
    ep_source_model = plan.get("ep_source_queue_model")
    collective_source_model = plan.get("collective_source_queue_model")
    bank_merge_model = plan.get("hbm_return_merge_model")
    engram_ejection = plan.get("engram_gather_ejection_model")
    if ep_source_model not in (None, EP_SOURCE_MODEL):
        raise ValueError("unsupported expert source queue model")
    if collective_source_model not in (None, COLLECTIVE_SOURCE_MODEL):
        raise ValueError("unsupported collective source queue model")
    if bank_merge_model not in (None, HBM_RETURN_MODEL):
        raise ValueError("unsupported HBM return merge model")
    if engram_ejection not in (None, ENGRAM_EJECTION_MODEL):
        raise ValueError("unsupported Engram receiver service model")
    gather_offers = {}
    hbm_offers = defaultdict(list)
    gather_floor = {}
    ejection_wait = defaultdict(int)
    router_return_model = plan.get("router_return_model")
    if router_return_model not in (None, ROUTER_RETURN_MODEL):
        raise ValueError("unsupported router return wave model")
    router_cohorts = defaultdict(list)
    router_wave_stats = defaultdict(int)
    if router_return_model:
        for index, op in enumerate(ops):
            if op.get("name") == "router.logits_return":
                router_cohorts[op["request"], op["step"], op["layer"]].append(index)
    scored_cohorts = set()
    atomically_started = set()
    source_head = {}
    source_fifo = defaultdict(deque)
    serialized_sources = {}
    source_grants = {}
    ep_queue = defaultdict(int)
    collective_queue = defaultdict(int)
    staging_live = {}
    staging_bytes = defaultdict(int)
    staging_peak = defaultdict(int)
    staging_wait = defaultdict(list)
    staging_limit = hw.get("memory_plan", {}).get("per_core_staging_bytes", 8_000_000)
    allocation_pools = None
    workspace_limit = hw.get("memory_plan", {}).get(
        "per_core_workspace_bytes", 4_000_000
    )
    persistent = (
        PersistentState(workspace_limit, plan.get("persistent_workspace_bases", {}))
        if any("persistent_layout" in op or "persistent_accesses" in op for op in ops)
        else None
    )
    if atomic_allocations:
        code_limit = hw.get("memory_plan", {}).get("per_core_code_image_bytes")
        if type(code_limit) is not int or code_limit <= 0:
            raise ValueError("atomic code allocation requires an explicit image budget")
        allocation_pools = ReservationPools(
            {
                "staging": staging_limit,
                "code": code_limit,
                "code_transfer": 1,
                "workspace": workspace_limit,
            },
            partitions,
        )
    mem_hold = {}
    mem_wait = defaultdict(list)
    mem_live = defaultdict(int)
    event_count = stale = done_count = 0
    max_queue = len(queue)
    cache0 = predict.cache_info()
    physical = defaultdict(int)
    core_costs = defaultdict(int)
    events = []
    capture = (
        SummaryCapture(plan) if stream_summary and trace_level == "summary" else None
    )
    output_tokens = []
    last = 0

    def wake(i, now):
        for nxt in dependents[i]:
            counts[nxt] -= 1
            if counts[nxt] == 0:
                enqueue(max(now, ops[nxt].get("release_tick", 0)), 2, "start", nxt)

    def start_return_wave(index, now):
        current = ops[index]
        key = current["request"], current["step"], current["layer"]
        if key in scored_cohorts:
            return False
        scored_cohorts.add(key)
        group = router_cohorts[key]
        if any(
            counts[peer]
            or started[peer] is not None
            or ops[peer].get("priority", "pgas") != "pgas"
            or not ops[peer].get("bytes")
            or max(
                ops[peer].get("release_tick", 0),
                max((completed[ids[d]] for d in ops[peer].get("deps", [])), default=0),
            )
            != now
            for peer in group
        ):
            router_wave_stats["unequal_readiness"] += 1
            return False
        gate = network_gates[False][0]
        if noc_cap != 64 / 33 or (gate is None and not topo.get("open_calendar")):
            router_wave_stats["unproved_credit_or_geometry"] += 1
            return False
        dst = current["dst"]
        if any(ops[peer]["dst"] != dst for peer in group):
            raise ValueError("router cohort has several receivers")
        peers = set(group)
        if network_info or any(
            action == "drain" or (when == now and source not in peers)
            for when, _, source, _, action, _ in queue
        ):
            router_wave_stats["other_events_eligible"] += 1
            return False
        packets = [
            (ops[peer]["src"], div(ops[peer]["bytes"], 52), div(now, 33))
            for peer in group
        ]
        wave = isolated_return_wave(
            packets, dst, gate, credit_depth, local_cycles, die_cycles
        )
        if wave is None:
            router_wave_stats["unproved_credit_or_geometry"] += 1
            return False
        end = wave.last_visible_cycle * 33
        # The serial event frontier is deliberately conservative. If another
        # completion or release can occur inside the interval, keep the wave
        # in the shared fabric. It can then contend with reactive traffic.
        if any(
            when <= end and source not in peers
            for when, _, source, _, action, _ in queue
        ):
            router_wave_stats["other_events_eligible"] += 1
            return False
        traffic = []
        for peer, (src, flits, _) in zip(group, packets, strict=True):
            size = ops[peer]["bytes"]
            _, edges, _, ports, batchers, _ = network_geometry(src, (dst,), False)
            wire = 64 * flits
            traffic.append((ports, wire))
            started[peer] = ready[peer] = now
            info[peer] = {
                "resource": f"Network.{src}",
                "bytes": size,
                "wire_bytes": wire,
                "edge_wire_bytes": wire * edges,
                "su_wire_bytes": 0,
                "edges": edges,
                "batcher_routers": list(batchers),
                "src_retire_tick": end,
                "destination_ticks": {str(dst): end},
                "drain_tick": end,
                "network_visibility": "atomic_receive_wave",
                "network_model": ROUTER_RETURN_MODEL,
                "network_wave_credit_upper_flits": wave.credit_upper_bound,
            }
            physical["network_payload_bytes"] += size
            physical["received_payload_bytes"] += size
            physical["network_edge_wire_bytes"] += wire * edges
            enqueue(end, 0, "done", peer)
        fabric.account_isolated(traffic)
        atomically_started.update(peers - {index})
        router_wave_stats["isolated_waves"] += 1
        router_wave_stats["isolated_flows"] += len(peers)
        router_wave_stats["service_intervals"] += wave.intervals
        return True

    while queue:
        t, phase, i, _, action, arg = heappop(queue)
        op = ops[i]
        kind = op["kind"]
        if action == "start" and i in atomically_started:
            atomically_started.remove(i)
            continue
        if action == "service_done":
            result = fabric.finish(t, i, arg)
            if result is False:
                event_count += 1
                continue
            if result is None:
                stale += 1
                continue
            if i in network_info:
                alone, src, paths, flits, gate = network_info.pop(i)
                # Move the isolated path to the phase reached after aggregated
                # contention. Every hop then reapplies that class's Calendar.
                first_cycle = div(started[i] + max(0, t - alone), 33)
                phase = first_cycle % gate[0] if gate else 0
                available = {}
                for dst, path in paths:
                    if dst == src:
                        available[str(dst)] = started[i]
                    else:
                        tail = path_tail(
                            path, flits, phase, gate, credit_depth, su_rate
                        )
                        available[str(dst)] = max(div(t, 33), first_cycle + tail) * 33
                end = max(t, max(available.values()))
                info[i].update(
                    injection_end_tick=t,
                    src_retire_tick=end,
                    destination_ticks=available,
                    drain_tick=end,
                )
                enqueue(end, 0, "drain", i)
            else:
                end = t
                if i in mem_hold:
                    k = mem_hold.pop(i)
                    mem_live[k] -= 1
                    for j in mem_wait.pop(k, ()):
                        enqueue(t, 2, "start", j)
            enqueue(end, 0, "done", i)
        elif action == "drain":
            source = serialized_sources.pop(i, None)
            if source is not None:
                if source_head.pop(source) != i:
                    raise ValueError("network source drained out of order")
                waiters = source_fifo.get(source)
                if waiters:
                    nxt = waiters.popleft()
                    source_head[source] = nxt
                    serialized_sources[nxt] = source
                    enqueue(t, 2, "start", nxt)
                    if not waiters:
                        del source_fifo[source]
        elif action == "done":
            if completed[i] is not None:
                raise RuntimeError("duplicate completion")
            completed[i] = t
            if persistent is not None and "persistent_accesses" in op:
                persistent.complete(op)
            if op.get("name") == "token.select":
                output_tokens.append(
                    {
                        "request": op["request"],
                        "step": op["step"],
                        "op_id": op["id"],
                        "token": op["token"],
                        "visible_tick": t,
                    }
                )

            done_count += 1
            if capture is not None:
                # Retained trace windows are a subset. Check every discarded
                # interval and its parents here before losing their detail.
                if not 0 <= ready[i] <= started[i] <= t or any(
                    completed[ids[parent]] is None
                    or completed[ids[parent]] > started[i]
                    for parent in op.get("deps", [])
                ):
                    raise ValueError(
                        "invalid interval or future input before trace filtering"
                    )
                capture.add(op, ready[i], t, info[i])
            if trace_level not in ("off", "none") and (
                capture is None or capture.keep(op)
            ):
                base = {
                    k: op[k]
                    for k in (
                        "id",
                        "deps",
                        "kind",
                        "name",
                        "card",
                        "die",
                        "core",
                        "cores",
                        "request",
                        "step",
                        "layer",
                        "tp_columns_per_core",
                        "tp_tensor",
                        "attention_phase",
                        "attention_offset",
                        "attention_witness",
                        "packed_projection",
                        "packed_phase",
                        "packed_role",
                        "packed_dtype",
                        "packed_witness",
                        "resident_reads",
                        "panel_index",
                        "panel_output_offset_bytes",
                        "state_slot",
                        "state_offset_bytes",
                        "state_access",
                        "initial_state",
                        "version",
                        "output_rows",
                        "head_index",
                        "valid_positions",
                        "candidate_state_offset_bytes",
                        "output_row_offset",
                        "code_image_sha256",
                        "code_valid_bytes",
                        "code_backing_offset",
                        "code_slot_offset",
                        "code_version",
                        "persistent_layout",
                        "persistent_accesses",
                    )
                    if k in op
                }
                event = {
                    **base,
                    "ready_tick": ready[i],
                    "start_tick": started[i],
                    "end_tick": t,
                    **info[i],
                }
                if capture is not None and len(op.get("deps", [])) > 1:
                    first = min(completed[ids[parent]] for parent in op["deps"])
                    if first < ready[i]:
                        event["first_dependency_tick"] = first
                events.append(event)
            # Network service_done fills this before final done; drain only
            # releases source ownership and never reads completed info entries.
            info[i] = None
            wake(i, t)
        else:
            if ready[i] is None:
                ready[i] = t
            card = op.get("card", 0)
            core = op.get("core", 0)
            width = op.get("cores", 1)
            if not (0 <= card < 8 and 0 <= core < 136 and 1 <= width <= 136 - core):
                raise ValueError(
                    f"invalid TP group for {op['id']}: {card}/{core}+{width}"
                )
            amount = op.get("bytes", 0)
            if amount < 0:
                raise ValueError("negative transfer size")
            priority = op.get("priority", "pgas")
            rank = (
                priority if isinstance(priority, int) else int(priority == "collective")
            )
            if engram_ejection and op.get("name") == "engram.wkv.gather_read":
                if i not in gather_floor:
                    offers = [
                        gather_offers[ids[p]]
                        for d in op["deps"]
                        if ops[ids[d]].get("name") == "engram.wkv.gather_write"
                        for p in ops[ids[d]]["deps"]
                        if ids[p] in gather_offers
                    ]
                    deadline = t
                    if len(offers) >= credit_depth:
                        dst = offers[0][1]
                        if any(row[1] != dst for row in offers):
                            raise ValueError(
                                "Engram gather group uses distinct receivers"
                            )
                        last_offer = max(row[0] for row in offers)
                        earlier = [
                            (head, flits)
                            for release, head, flits in hbm_offers[dst]
                            if release <= last_offer
                        ]
                        deadline = 33 * ejection_drain_cycle(
                            [(head, flits) for _, _, head, flits in offers] + earlier,
                            network_gates[False][0],
                        )
                    gather_floor[i] = deadline
                    if deadline > t:
                        ejection_wait["groups_delayed"] += 1
                        ejection_wait["wait_ticks"] += deadline - t
                        enqueue(deadline, 2, "start", i)
                        continue
            if kind in ("reserve", "release"):
                token = (card, op["buffer_id"])
                if allocation_pools is not None:
                    if kind == "reserve":
                        if not allocation_pools.acquire(op, i, t):
                            continue
                        if persistent is not None and "persistent_layout" in op:
                            persistent.acquire(op)
                    else:
                        if persistent is not None:
                            persistent.release(op)
                        begin, awakened = allocation_pools.release(op)
                        for other in awakened:
                            enqueue(t, 2, "start", other)
                    started[i] = t
                    info[i] = {
                        "resource": f"allocation.{card}",
                        "bytes": amount,
                        "staging_buffer": op["buffer_id"],
                    }
                    if kind == "reserve":
                        info[i]["allocation_claims"] = op.get("allocation_claims")
                    else:
                        info[i]["reserved_since_tick"] = begin
                    enqueue(t, 0, "done", i)
                    last = t
                    event_count += 1
                    max_queue = max(max_queue, len(queue))
                    continue
                if kind == "reserve":
                    if token in staging_live or amount <= 0:
                        raise ValueError("invalid or duplicate staging reservation")
                    per_core = op.get("reservation_bytes_per_core", div(amount, width))
                    if not isinstance(per_core, int) or per_core < div(amount, width):
                        raise ValueError("invalid per-core staging reservation")
                    if per_core > staging_limit:
                        raise ValueError(
                            "single expert shard exceeds per-core staging reservation"
                        )
                    banks = [(card, c) for c in partitions[card, core, width]]
                    blocked = next(
                        (
                            k
                            for k in banks
                            if staging_bytes[k] + per_core > staging_limit
                        ),
                        None,
                    )
                    if blocked is not None:
                        staging_wait[blocked].append(i)
                        continue
                    staging_live[token] = (banks, per_core, t)
                    for k in banks:
                        staging_bytes[k] += per_core
                        staging_peak[k] = max(staging_peak[k], staging_bytes[k])
                else:
                    if token not in staging_live:
                        raise ValueError("staging release without reservation")
                    banks, per_core, begin = staging_live.pop(token)
                    for k in banks:
                        staging_bytes[k] -= per_core
                        for other in staging_wait.pop(k, ()):
                            enqueue(t, 2, "start", other)
                started[i] = t
                info[i] = {
                    "resource": f"expert-staging.{card}",
                    "bytes": amount,
                    "staging_buffer": op["buffer_id"],
                    "bytes_per_core": per_core,
                }
                if kind == "release":
                    info[i]["reserved_since_tick"] = begin
                enqueue(t, 0, "done", i)
            elif kind in ("noc", "network", "su"):
                if router_return_model and op.get("name") == "router.logits_return":
                    if start_return_wave(i, t):
                        last = t
                        event_count += 1
                        max_queue = max(max_queue, len(queue))
                        continue
                src = op.get(
                    "src", op.get("src_card", card) * 160 + core // 34 * 40 + core % 34
                )
                ep_source = (
                    ep_source_model is not None and op.get("name") in EP_TRANSFERS
                )
                collective_source = (
                    collective_source_model is not None and priority == "collective"
                )
                stats = ep_queue if ep_source else collective_queue
                track_source = ep_source or collective_source
                if track_source or (serial_controller_replies and src % 40 in (36, 37)):
                    if src not in source_head:
                        source_head[src] = i
                        serialized_sources[i] = src
                    elif source_head[src] != i:
                        waiters = source_fifo[src]
                        waiters.append(i)
                        if track_source:
                            stats["queued_flows"] += 1
                            stats["peak_waiting_per_source"] = max(
                                stats["peak_waiting_per_source"], len(waiters)
                            )
                        continue
                    if track_source:
                        source_grants.setdefault(i, t)
                dsts = sorted(
                    set(
                        op.get(
                            "destinations",
                            [op.get("dst", op.get("dst_card", card) * 160)],
                        )
                    )
                )
                if not dsts:
                    raise ValueError("empty destination group")
                flits = div(amount, 52)
                wire = flits * 64
                collective = priority == "collective"
                gate, calendar, _ = network_gates[collective]
                if gate is None and not topo.get("open_calendar"):
                    raise ValueError("traffic class has no usable Calendar slots")
                paths, edges, su_edges, resources, batchers, fastest = network_geometry(
                    src, tuple(dsts), collective
                )
                # Credit turnover is shared among concurrent flows. The
                # cached path calculation supplies startup and tail phases.
                immediate = not resources or not wire
                merge = (
                    hbm_merge(src, dsts[0], credit_depth)
                    if bank_merge_model
                    and op.get("name") == "hbm.read_data"
                    and priority == "pgas"
                    and gate is not None
                    and len(dsts) == 1
                    and flits >= 2 * credit_depth
                    else None
                )
                return_stream = None
                if bank_merge_model:
                    if merge is not None:
                        return_stream = 0
                    elif (
                        op.get("name") == "engram.wkv.gather_rows"
                        and priority == "pgas"
                        and gate is not None
                        and 0 < flits <= credit_depth
                        and len(dsts) == 1
                        and src // 160 == dsts[0] // 160
                        and src // 40 != dsts[0] // 40
                    ):
                        return_stream = 1
                if not immediate and not fabric.admit(
                    t,
                    i,
                    resources,
                    wire,
                    rank,
                    credit_depth,
                    quantum,
                    calendar,
                    merge,
                    return_stream,
                ):
                    continue
                started[i] = t
                info[i] = {
                    "resource": f"Network.{src}",
                    "bytes": amount,
                    "wire_bytes": wire,
                    "edge_wire_bytes": wire * edges,
                    "su_wire_bytes": wire * su_edges,
                    "edges": edges,
                    "batcher_routers": list(batchers),
                }
                if "row_ids" in op:
                    info[i]["row_ids"] = op["row_ids"]
                if track_source:
                    grant = source_grants.pop(i)
                    info[i]["source_admit_tick"] = grant
                    info[i]["source_queue_wait_ticks"] = grant - ready[i]
                    stats["wait_ticks"] += grant - ready[i]
                if merge is not None:
                    info[i]["hbm_merge_edge"], info[i]["hbm_merge_weight"] = merge
                if (
                    engram_ejection
                    and priority == "pgas"
                    and len(dsts) == 1
                    and not immediate
                ):
                    name = op.get("name")
                    dst = dsts[0]
                    hbm_return = (
                        name == "hbm.read_data"
                        and src // 40 == dst // 40
                        and src % 40 in (36, 37)
                    )
                    if name == "engram.wkv.gather_rows" or hbm_return:
                        first = div(t, 33)
                        phase = first % gate[0] if gate else 0
                        head = first + path_tail(
                            paths[0][1], 1, phase, gate, credit_depth, su_rate
                        )
                        if hbm_return:
                            hbm_offers[dst].append((t, head, flits))
                        else:
                            gather_offers[i] = t, dst, head, flits
                physical["network_payload_bytes"] += amount
                if "code_image_sha256" in op:
                    physical["code_network_payload_bytes"] += amount
                physical["received_payload_bytes"] += amount * len(dsts)
                physical["network_edge_wire_bytes"] += wire * edges
                if immediate:
                    info[i].update(
                        injection_end_tick=t,
                        src_retire_tick=t,
                        destination_ticks={str(d): t for d in dsts},
                        drain_tick=t,
                    )
                    if i in serialized_sources:
                        enqueue(t, 0, "drain", i)
                    enqueue(t, 0, "done", i)
                else:
                    alone = at_clock(
                        service_clock(t, calendar) + ceil(wire / fastest), calendar
                    )
                    network_info[i] = alone, src, paths, flits, gate
            elif kind in ("hbm", "sram"):
                live_allocations = (
                    allocation_pools.live
                    if allocation_pools is not None
                    else staging_live
                )
                if (
                    "buffer_id" in op
                    and (card, op["buffer_id"]) not in live_allocations
                ):
                    raise ValueError(
                        "memory service requires a live staging reservation"
                    )
                hbm = kind == "hbm"
                beats = op.get("sram_beats")
                if beats is not None and (hbm or not beats):
                    raise ValueError("SRAM batches require a nonempty local histogram")
                key = f"HBM.{card}" if hbm else f"SRAM.{card}.{core}"
                limit = topo["endpoint_transactions"]
                if i not in mem_hold:
                    if mem_live[key] >= limit:
                        mem_wait[key].append(i)
                        continue
                    if persistent is not None and "persistent_accesses" in op:
                        persistent.begin(op)
                    mem_live[key] += 1
                    mem_hold[i] = key
                    started[i] = t
                    startup = (
                        topo["hbm_first_response_ticks"]
                        if hbm
                        else (
                            hw.get("sram_first_ticks", SRAM_FIRST_TICKS)
                            if beats is None
                            else (-t) % hw.get("noc_period_ticks", 33)
                        )
                    )
                    enqueue(t + startup, 2, "issue_memory", i)
                    continue
                burst = op.get("burst_bytes", 64)
                segments = op.get(
                    "segments", max(1, len(op.get("row_ids", op.get("positions", []))))
                )
                if segments < 1 or burst < 1:
                    raise ValueError("invalid memory geometry")
                physical_bytes = segments * div(div(amount, segments), burst) * burst
                service_amount = physical_bytes
                if hbm:
                    cap = number("hbm_Bps_per_card", 10e12) / 66e9
                    # Wide TP tensors are striped by burst across the card's eight
                    # controllers. An explicit port restricts a localized access.
                    ports = (
                        [op["port"]]
                        if "port" in op
                        else [
                            (core + j) % 8
                            for j in range(
                                min(width, 8, max(1, physical_bytes // burst))
                            )
                        ]
                    )
                    resources = [(key, cap)] + [
                        (f"HBMport.{card}.{j}", len(ports) * cap / 8) for j in ports
                    ]
                else:
                    # Every representative describes a physical per-core port.
                    # Normalize demand, so an all-core transfer and a narrow
                    # shard contend with the same capacity on their overlap.
                    service_amount = physical_bytes / width
                    resources = sram_resources(card, core, width)
                    if beats is not None:
                        ticks, requests, rb, wb = sram_batch_service(
                            tuple(tuple(row) for row in beats)
                        )
                        physical_bytes = (rb + wb) * width
                        if physical_bytes != amount:
                            raise ValueError(
                                "SRAM batch bytes differ from its histogram"
                            )
                        # Reserve the same port as bulk SRAM transfers. Service
                        # work includes per-request startup without counting
                        # startup time as data traffic.
                        service_amount = ticks * resources[0][1]
                if not fabric.admit(t, i, resources, service_amount, rank, limit):
                    # A port shared by distinct groups can backpressure after startup.
                    # Retry this service with its existing outstanding reservation.
                    continue
                physical[kind + "_service_bytes"] += physical_bytes
                if "code_image_sha256" in op:
                    physical["code_" + kind + "_service_bytes"] += physical_bytes
                info[i] = {
                    "resource": key,
                    "bytes": amount,
                    "service_bytes": physical_bytes,
                    "service_start_tick": t,
                }
                if beats is not None:
                    prefix = op.get("sram_traffic_class", "fp4")
                    physical[prefix + "_sram_read_bytes"] += rb * width
                    physical[prefix + "_sram_write_bytes"] += wb * width
                    physical[prefix + "_sram_requests"] += requests * width
                    info[i].update(
                        sram_reads_bytes=rb * width,
                        sram_writes_bytes=wb * width,
                        sram_requests=requests * width,
                        isolated_port_service_ticks=ticks,
                    )
                if "row_offsets" in op:
                    info[i].update(
                        controller_port=op["port"],
                        row_ids=op["row_ids"],
                        row_offsets=op["row_offsets"],
                        tensor=op["tensor"],
                    )
                if i in gather_floor:
                    info[i]["receiver_ejection_floor_tick"] = gather_floor[i]
            else:
                shape = tuple(op.get("shape", [op.get("elements", 1)]))
                if not all(isinstance(d, int) and d > 0 for d in shape):
                    raise ValueError(f"invalid shape {shape}")
                per_core_work = (
                    op.get("per_core_work")
                    or "tp_columns_per_core" in op
                    or op.get("attention_per_core")
                    or "packed_phase" in op
                )
                cost = predict(
                    kind,
                    shape,
                    op.get("dtype", "bf16"),
                    1 if per_core_work else width,
                    op.get("groups", 1),
                    op.get("k", 1),
                    op.get("layout", "contiguous"),
                    op.get("repeats", 1),
                    profile,
                    op.get("native_opcode"),
                )
                # Multiple stages may occupy different pipeline slots until completion.
                # A group acquires all its lanes in the same instant; future reservations
                # would prevent earlier arrivals from competing, so retry at earliest edge.
                unit = card, cost.unit
                available = max(
                    exclusive_core_until[card][core : core + width], default=t
                )
                if cost.unit == "CORE":
                    # A fused scalar/vector/CUBE program occupies the core. Wait
                    # for older unit work to retire before admitting it atomically.
                    available = max(
                        available,
                        max(
                            (
                                max(ends, default=0)
                                for (c, u), lanes in compute.items()
                                if c == card and u != "SYNC"
                                for _, ends in lanes[core : core + width]
                            ),
                            default=t,
                        ),
                    )
                if available > t:
                    enqueue(available, 2, "start", i)
                    continue
                first = issue_lanes(
                    compute[unit], core, width, t, cost.issue, cost.duration
                )
                if first > t:
                    enqueue(first, 2, "start", i)
                    continue
                if cost.unit == "CORE":
                    exclusive_core_until[card][core : core + width] = [
                        t + cost.duration
                    ] * width
                busy = lane_busy[unit]
                busy[core] += cost.issue
                busy[core + width] -= cost.issue
                lane_issued[unit] |= ((1 << width) - 1) << core
                started[i] = t
                if cost.unit != "SYNC":
                    core_costs[cost.basis] += 1
                info[i] = {
                    "core_cost_basis": cost.basis,
                    "resource": f"{cost.unit}.{card}.{core}",
                    "bytes": amount,
                    "logical_work": cost.logical * (width if per_core_work else 1),
                    "padded_work": cost.padded * (width if per_core_work else 1),
                    "issue_ticks": cost.issue,
                }
                enqueue(t + cost.duration, 0, "done", i)
        last = t
        event_count += 1
        max_queue = max(max_queue, len(queue))
        if len(queue) > max(1024, 4 * (len(fabric.flows) + n - done_count)):
            queue[:] = [
                e
                for e in queue
                if e[4] != "service_done"
                or (e[2] in fabric.flows and fabric.flows[e[2]]["generation"] == e[5])
            ]
            heapify(queue)
    if (
        any(t is None for t in completed)
        or fabric.flows
        or mem_hold
        or staging_live
        or (
            allocation_pools is not None
            and (allocation_pools.live or allocation_pools.waiters)
        )
        or source_head
        or source_fifo
        or source_grants
        or (persistent is not None and not persistent.drained())
    ):
        raise ValueError("cycle, deadlock, or unfinished work at final drain")
    stats = predict.cache_info()
    resources = {k: round(v, 3) for k, v in fabric.busy.items()}
    for (c, u), changes in lane_busy.items():
        total = 0
        for core in sorted(cuts[c]):
            total += changes.get(core, 0)
            if lane_issued[c, u] & (1 << core):
                resources[f"{u}.{c}.{core}"] = total
    return (
        {
            "model_ticks": last,
            "model_time_ns": last / 66,
            "clock_tick_ns": 1 / 66,
            **(
                {
                    "_trace_summary": {
                        "windows": capture.windows(),
                        "traffic": capture.traffic,
                    }
                }
                if capture is not None
                else {}
            ),
            "op_count": n,
            "event_count": event_count,
            "stale_events": stale,
            "peak_event_queue": max_queue,
            "cache_hits": stats.hits - cache0.hits,
            "cache_misses": stats.misses - cache0.misses,
            "resources": resources,
            "core_stages_by_cost_basis": dict(core_costs),
            "resource_peak_active": dict(fabric.peak),
            "staging_peak_per_core_bytes": (
                allocation_pools.peaks("staging")
                if allocation_pools is not None
                else {f"{c}.{k}": v for (c, k), v in staging_peak.items()}
            ),
            **(
                {"code_peak_per_core_bytes": allocation_pools.peaks("code")}
                if allocation_pools is not None
                else {}
            ),
            **(
                {
                    "code_transfer_peak_slots_per_card": {
                        key.split(".")[0]: value
                        for key, value in allocation_pools.peaks(
                            "code_transfer"
                        ).items()
                    }
                }
                if allocation_pools is not None
                and allocation_pools.peaks("code_transfer")
                else {}
            ),
            "resource_core_groups": {
                f"{c}.{lo}+{w}": list(parts) for (c, lo, w), parts in partitions.items()
            },
            **(
                {
                    "workspace_peak_per_core_bytes": allocation_pools.peaks(
                        "workspace"
                    ),
                    "persistent_state": {
                        "committed_words": persistent.committed_words,
                        "read_words": persistent.read_words,
                        "word_bytes": 4,
                        "drained": persistent.drained(),
                    },
                }
                if persistent is not None and allocation_pools is not None
                else {}
            ),
            "traffic": dict(physical),
            **({"ep_source_queue": dict(ep_queue)} if ep_source_model else {}),
            **(
                {"collective_source_queue": dict(collective_queue)}
                if collective_source_model
                else {}
            ),
            **(
                {"router_return_waves": dict(router_wave_stats)}
                if router_return_model
                else {}
            ),
            **(
                {"engram_receiver_wait": dict(ejection_wait)} if engram_ejection else {}
            ),
            "drained": True,
            "output_tokens": sorted(
                output_tokens, key=lambda o: (o["step"], o["request"])
            ),
        },
        events,
    )
