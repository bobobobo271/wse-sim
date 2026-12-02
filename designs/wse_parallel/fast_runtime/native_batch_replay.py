"""Replay the native launch ABI using untimed request batches and shared memory."""

import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
from heapq import heappop, heappush
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from .costs import div
from .fabric import (
    Fabric,
    at_clock,
    credit_rate,
    network_paths,
    path_tail,
    service_clock,
)
from .ssm_calibration import WAIT_DOORBELL, keymap, read


def capture(bundle, events, profile, early_gates=False):
    """Keep overlap groups and request geometry. Discard all reference times."""
    schedule = {
        index: (core, deps)
        for index, core, *deps in (
            list(map(int, line.split()))
            for line in (bundle / "schedule.tsv").read_text().splitlines()
        )
    }
    keys = keymap(bundle)
    if keys.keys() != schedule.keys():
        raise ValueError("workload IR and launch schedule disagree")
    cores = sorted({core for core, _ in schedule.values()})
    mapping = bundle / "core_routes.tsv"
    routes = (
        dict(tuple(map(int, line.split())) for line in mapping.read_text().splitlines())
        if mapping.exists()
        else {core: 160 * core for core in range(8)}
    )
    if not set(cores) <= routes.keys():
        raise ValueError("missing native core routes")
    pending = defaultdict(dict)
    overlap = defaultdict(Counter)
    width = defaultdict(Counter)
    demand = defaultdict(Counter)
    batches = defaultdict(list)
    gate_batches = {}
    finished = {}
    released = set()
    traffic = Counter()
    for raw in events.open():
        row = json.loads(raw)
        kind, core = row["kind"], row["src_id"]
        if kind in ("op_release", "op_complete"):
            index = row["op_index"]
            owner, deps = schedule[index]
            if core != owner:
                raise ValueError("native operation owner mismatch")
            if kind == "op_release":
                if index in released or any(dep not in finished for dep in deps):
                    raise ValueError("native launch violated a dependency")
                released.add(index)
            else:
                if index not in released or index in finished:
                    raise ValueError("duplicate or unreleased native completion")
                finished[index] = batches.pop(core, [])
            continue
        if kind not in ("request", "response"):
            continue
        txn = row["txn_id"]
        if kind == "request":
            if txn in pending[core]:
                raise ValueError("duplicate native request")
            if (
                early_gates
                and row["storage_tier"] == "doorbell"
                and row["address"] == WAIT_DOORBELL
            ):
                gate_batches[row["op_index"]] = len(batches[core]) + 1
            tier = "hbm" if row["storage_tier"] == "hbm" else "sram"
            port = row["resource_router"]
            size, is_read = row["bytes"], row["is_read"]
            pending[core][txn] = (tier, port)
            overlap[core][tier, port] += 1
            width[core][tier, port] = max(
                width[core][tier, port], overlap[core][tier, port]
            )
            demand[core][tier, port, size, is_read] += 1
            req, rsp = (16, size) if is_read else (size, 16)
            traffic[tier + "_bytes"] += size
            traffic["transactions"] += 1
            traffic["network_payload_bytes"] += req + rsp
            src = routes[core]
            forward, _ = network_paths(src, (port,), 200, 8, 1)
            reverse, _ = network_paths(port, (src,), 200, 8, 1)
            traffic["network_wire_bytes"] += 64 * (
                div(req, 52) * len(forward) + div(rsp, 52) * len(reverse)
            )
        else:
            overlap[core][pending[core].pop(txn)] -= 1
            if not pending[core]:
                groups = defaultdict(list)
                for (tier, port, size, is_read), count in sorted(
                    demand.pop(core).items()
                ):
                    groups[tier, port].append([size, is_read, count])
                widths = width.pop(core)
                batches[core].append(
                    [
                        [tier, port, widths[tier, port], requests]
                        for (tier, port), requests in groups.items()
                    ]
                )
    if finished.keys() != schedule.keys() or any(pending.values()):
        raise ValueError("native workload did not drain")

    nodes = []
    previous = {}
    fallbacks = 0
    gates = 0
    deferred_gates = 0
    first_synthetic = max(schedule) + 1 + max(routes)
    for index, (core, deps) in schedule.items():
        sig = keys[index]
        if sig not in profile:
            fallbacks += 1
            sig = json.loads(sig)[0]
        row = profile[sig]
        predecessors = set(deps)
        if core in previous:
            predecessors.add(previous[core])
        phases = finished[index]
        core_ticks = div(row["nonpending_core_ticks"], row["samples"])
        if early_gates and any(schedule[dep][0] != core for dep in deps):
            split = gate_batches[index]
            local_prefix = 0 < split < len(phases) and all(
                tier == "sram" and port == routes[core]
                for phase in phases[:split]
                for tier, port, _, _ in phase
            )
            if local_prefix:
                gate_ticks = div(row["before_gate_ticks"], row["samples"])
                gate_id = first_synthetic + index
                nodes.append(
                    [
                        gate_id,
                        routes[core],
                        [previous[core]] if core in previous else [],
                        gate_ticks,
                        phases[:split],
                    ]
                )
                predecessors.add(gate_id)
                phases = phases[split:]
                core_ticks -= gate_ticks
                gates += 1
            else:
                # An outstanding batch may span the gate boundary. Keep the
                # whole batch behind its producer dependencies in that case.
                deferred_gates += 1
        nodes.append(
            [
                index,
                routes[core],
                sorted(predecessors),
                core_ticks,
                phases,
            ]
        )
        previous[core] = index
    for core, tail in sorted(batches.items()):
        nodes.append(
            [
                max(schedule) + 1 + core,
                routes[core],
                [previous[core]] if core in previous else [],
                0,
                tail,
            ]
        )
    return {
        "schema_version": 1,
        "nodes": nodes,
        "op_count": len(schedule),
        "opcode_fallback_ops": fallbacks,
        **(
            {"early_gate_nodes": gates, "early_gate_deferred_nodes": deferred_gates}
            if early_gates
            else {}
        ),
        "traffic": dict(traffic),
    }


@lru_cache(maxsize=8192)
def route_delay(source, target, flits, phase):
    if source == target:
        return flits - 1
    _, paths = network_paths(source, (target,), 200, 8, 1)
    return path_tail(paths[0][1], flits, phase, (16, 12, 4), 16, 7)


def request_windows(requests, width):
    """Split a histogram into consecutive groups within the outstanding limit."""
    wave = []
    free = width
    for size, is_read, count in requests:
        while count:
            take = min(free, count)
            wave.append((size, is_read, take))
            free -= take
            count -= take
            if not free:
                yield wave
                wave = []
                free = width
    if wave:
        yield wave


@lru_cache(maxsize=8192)
def packet_train_delay(source, target, packets, first_phase):
    """Serialize independent packets until destination drain, skipping phase periods."""
    tick = first_phase
    for flits, count in packets:
        seen = {}
        while count:
            phase = tick % 16
            if phase in seen:
                old_count, old_tick = seen[phase]
                repeats, count = divmod(count, old_count - count)
                tick += repeats * (tick - old_tick)
                if not count:
                    break
                seen.clear()
            else:
                seen[phase] = count, tick
            tick += max(1, route_delay(source, target, flits, tick % 16))
            count -= 1
    return tick - first_phase


def compile_batches(
    workload, sram_latency, hbm_rolling=False, cross_card_sram_rolling=False
):
    """Precompute size-dependent service for the requested hardware setting."""
    if workload["schema_version"] != 1:
        raise ValueError("unsupported native batch schema")

    @lru_cache(maxsize=8192)
    def compile_port(hbm, local, cross_card, width, requests):
        # A projection repeats the same burst geometry on many cores and
        # layers. The service descriptor is immutable and has no router IDs
        # or absolute times. Each launch below still binds its own port.
        count = sum(n for _, _, n in requests)
        if not 0 < width <= count:
            raise ValueError("invalid native outstanding width")
        rolling_hbm = hbm_rolling and hbm and not local
        rolling_sram = cross_card_sram_rolling and not hbm and cross_card
        if rolling_hbm or rolling_sram:
            # A released response frees one transaction slot. It need not
            # wait for the other responses in the original window.
            lanes = [[] for _ in range(width)]
            pos = 0
            for size, rd, repetitions in requests:
                req = div(16 if rd else size, 52)
                rsp = div(size if rd else 16, 52)
                service = (
                    13200 if hbm else 33 * div(sram_latency + div(size * 66, 1000), 33)
                )
                burst = (req, rsp, service, size, (((req, 1),), ((rsp, 1),)))
                for _ in range(repetitions):
                    lanes[pos % width].append(burst)
                    pos += 1
            return tuple(tuple(lane) for lane in lanes)
        serial = cross_card and count > width
        waves = []
        for window in request_windows(requests, width) if serial else (requests,):
            reqs = tuple((div(16 if rd else size, 52), n) for size, rd, n in window)
            rsps = tuple((div(size if rd else 16, 52), n) for size, rd, n in window)
            if local:
                # Interior local flits overlap SRAM service.
                req = max(flits for flits, _ in reqs)
                rsp = max(flits for flits, _ in rsps)
            else:
                req = sum(flits * n for flits, n in reqs)
                rsp = sum(flits * n for flits, n in rsps)
            amount = sum(size * n for size, _, n in window)
            beats = (
                [
                    (33 * div(sram_latency + div(size * 66, 1000), 33), n)
                    for size, _, n in window
                ]
                if not hbm
                else []
            )
            mem = (
                (1 if serial else div(count, width)) * 13200
                if hbm
                else sum(ticks * n for ticks, n in beats)
            )
            packets = ((), ()) if local else (reqs, rsps)
            if (
                beats
                and not local
                and not cross_card
                and width > 1
                and len({ticks for ticks, _ in beats}) == 1
            ):
                packets += (beats[0][0],)
            waves.append((req, rsp, mem, amount, packets))
        return (tuple(waves),)

    operations = []
    for index, source, deps, core_ticks, batches in workload["nodes"]:
        phases = []
        for batch in batches:
            groups = []
            for tier, port, width, requests in batch:
                hbm = tier == "hbm"
                patterns = compile_port(
                    hbm,
                    port == source,
                    port // 160 != source // 160,
                    width,
                    tuple(map(tuple, requests)),
                )
                groups.extend((port, hbm, waves) for waves in patterns)
            phases.append(tuple(groups))
        operations.append((index, source, tuple(deps), core_ticks, tuple(phases)))
    return operations


def simulate_batches(
    operations,
    keep_completions=False,
    shared_links=False,
    source_fifo=None,
    shared_sram_fifo=False,
    overlap_same_card_sram=False,
):
    """Advance between batch boundaries, memory service and core responses."""
    if not operations:
        raise ValueError("empty native batch schedule")
    shared_sram_fifo |= source_fifo == "shared-sram"
    if (source_fifo or shared_sram_fifo) and not shared_links:
        raise ValueError("source FIFO requires shared link admission")
    successors = defaultdict(list)
    unresolved = []
    queue = []
    for i, (_, _, deps, core_ticks, _) in enumerate(operations):
        unresolved.append(len(deps))
        for dep in deps:
            successors[dep].append(i)
        if not deps:
            heappush(queue, (core_ticks, 1, i, 0, 0, ()))
    occupied = {}
    sram_free = defaultdict(int)
    hbm_free = defaultdict(int)
    completions = {}
    ready = [0] * len(operations)
    last = finished = events = 0
    totals = Counter()
    calendar = (16 * 33, 12 * 33, 4 * 33)
    noc = 64 / 33
    su = credit_rate(16, 200 * 33, calendar)
    transfers = {}
    source_queues = defaultdict(deque)
    shared_sram = set()
    if shared_sram_fifo:
        # An owner with several remote clients uses one native source queue
        # for both its own requests and its responses to those clients.
        remote_sources = defaultdict(set)
        for _, origin, _, _, batches in operations:
            for batch in batches:
                for port, hbm, _ in batch:
                    if not hbm and port != origin:
                        remote_sources[port].add(origin)
        shared_sram = {
            port for port, sources in remote_sources.items() if len(sources) > 1
        }

    def network_event(tick, _, action, key, generation):
        i, group, wave, response = key
        phase = 3 if action == "service_done" else 4
        heappush(queue, (tick, phase, i, group, wave, (response, generation)))

    fabric = Fabric(network_event, {}) if shared_links else None

    def uses_fifo(source, response, hbm):
        return (
            source_fifo == "all"
            or (source_fifo == "hbm-replies" and response and source % 40 in (36, 37))
            or (source_fifo == "hbm-rolling" and hbm)
            or (shared_sram_fifo and not hbm and source in shared_sram)
        )

    def deliver(tick, i, group, wave, response, head=None):
        if response:
            heappush(queue, ((tick // 40 + 1) * 40, 2, i, group, wave, ()))
        else:
            heappush(queue, (tick, 0, i, group, wave, () if head is None else (head,)))

    def request_head(source, target, cycle, i, group, wave, response):
        if overlap_same_card_sram and not response:
            packets = operations[i][4][ready[i]][group][2][wave][4]
            if len(packets) == 3:
                # The first packet can reach the memory while the other
                # packets in this outstanding window still use the link.
                flits = packets[0][0][0]
                return (cycle + route_delay(source, target, flits, cycle % 16)) * 33
        return None

    def transmit(
        tick, source, target, flits, i, group, wave, response=False, packets=()
    ):
        start = tick // 33 + 1
        _, _, _, _, stages = operations[i]
        fifo = uses_fifo(source, response, stages[ready[i]][group][1])
        if fabric is None or (source == target and not (fifo and shared_sram_fifo)):
            delay = route_delay(source, target, flits, start % 16)
            deliver(
                (start + delay) * 33,
                i,
                group,
                wave,
                response,
                request_head(source, target, start, i, group, wave, response),
            )
            return
        key = i, group, wave, response
        transfers[key] = source, target, flits, start * 33, packets
        if fifo:
            queued = source_queues[source]
            queued.append(key)
            if len(queued) > 1:
                return
        network_event(start * 33, 0, "start", key, 0)

    while queue:
        tick, phase, i, group, wave, detail = heappop(queue)
        index, source, _, _, stages = operations[i]
        step = ready[i]
        events += 1
        last = tick
        if phase == 1:
            if step == len(stages):
                finished += 1
                if keep_completions:
                    completions[index] = tick
                for nxt in successors[index]:
                    unresolved[nxt] -= 1
                    if not unresolved[nxt]:
                        heappush(queue, (tick + operations[nxt][3], 1, nxt, 0, 0, ()))
                continue
            peers = stages[step]
            occupied[i] = len(peers)
            for j, (port, _, waves) in enumerate(peers):
                transmit(
                    tick, source, port, waves[0][0], i, j, 0, packets=waves[0][4][0]
                )
        elif phase == 0:
            port, hbm, waves = stages[step][group]
            _, rsp, service, amount, packets = waves[wave]
            if hbm:
                card = port // 160
                arrival = tick * 10000
                begin = max(arrival, hbm_free[card])
                hbm_free[card] = begin + amount * 66
                totals["hbm_queue_ticks"] += div(begin - arrival, 10000)
                done = div(hbm_free[card] + service * 10000, 330000)
            else:
                arrival = min(tick, detail[0]) if detail else tick
                begin = max(arrival, sram_free[port])
                totals["sram_queue_ticks"] += begin - arrival
                end = begin + service
                if detail:
                    end = max(end, tick + packets[2])
                    totals["sram_request_pipeline_saved_ticks"] += max(
                        0, max(tick, begin) + service - end
                    )
                sram_free[port] = end
                done = sram_free[port] // 33
            transmit(
                done * 33,
                port,
                source,
                rsp,
                i,
                group,
                wave,
                response=True,
                packets=packets[1],
            )
        elif phase == 2:
            port, hbm, waves = stages[step][group]
            if wave + 1 < len(waves):
                key = (
                    "refilled_hbm_slots"
                    if source_fifo == "hbm-rolling" and hbm
                    else "refilled_remote_windows"
                )
                totals[key] += 1
                nxt = waves[wave + 1]
                transmit(
                    tick, source, port, nxt[0], i, group, wave + 1, packets=nxt[4][0]
                )
                continue
            occupied[i] -= 1
            if not occupied[i]:
                del occupied[i]
                ready[i] += 1
                heappush(queue, (tick, 1, i, 0, 0, ()))
        elif phase == 3:
            response, generation = detail
            key = i, group, wave, response
            if fabric.finish(tick, key, generation):
                src, dst, flits, start, packets, isolated = transfers.pop(key)
                extra = max(0, tick - isolated)
                totals["link_wait_ticks"] += extra
                first = div(start + extra, 33)
                fifo = uses_fifo(src, response, stages[step][group][1])
                tail = (
                    packet_train_delay(src, dst, packets, first % 16)
                    if fifo
                    else route_delay(src, dst, flits, first % 16)
                )
                done = max(tick, (first + tail) * 33)
                deliver(
                    done,
                    i,
                    group,
                    wave,
                    response,
                    request_head(src, dst, first, i, group, wave, response),
                )
                if fifo:
                    heappush(queue, (done, 5, i, group, wave, (src,)))
        elif phase == 4:
            response, _ = detail
            key = i, group, wave, response
            src, dst, flits, queued, packets = transfers[key]
            if src == dst:
                del transfers[key]
                # Native local destinations retire on admission without a
                # directed link. They wait for the source queue only.
                deliver(tick, i, group, wave, response)
                heappush(queue, (tick, 5, i, group, wave, (src,)))
                continue
            hops, _ = network_paths(src, (dst,), 200, 8, 1)
            resources = [(("inject", src), noc), (("eject", dst), noc)]
            for edge, cross_card in hops:
                if cross_card:
                    fabric.set_su_capacity(edge, 7 * noc)
                resources.append((edge, su if cross_card else noc))
            wire = 64 * flits
            if fabric.admit(tick, key, resources, wire, 0, 16, calendar=calendar):
                rate = min(rate for _, rate in resources)
                isolated = at_clock(
                    service_clock(tick, calendar) + ceil(wire / rate), calendar
                )
                transfers[key] = src, dst, flits, tick, packets, isolated
                totals["link_wait_ticks"] += tick - queued
                totals["shared_link_batches"] += 1
        else:
            (sender,) = detail
            fifo = source_queues[sender]
            fifo.popleft()
            if fifo:
                key = fifo[0]
                network_event(max(tick, transfers[key][3]), 0, "start", key, 0)
            else:
                del source_queues[sender]
    if finished != len(operations) or occupied or transfers or source_queues:
        raise ValueError("batch replay deadlock or incomplete drain")
    return {
        "model_ticks": last,
        "completed_nodes": finished,
        "event_count": events,
        "drained": True,
        **({"shared_sram_sources": sorted(shared_sram)} if shared_sram_fifo else {}),
        **totals,
        **({"completion_ticks": completions} if keep_completions else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sram-latency", type=int, nargs="+", default=[660])
    parser.add_argument("--shared-links", action="store_true")
    parser.add_argument(
        "--shared-sram-fifo",
        action="store_true",
        help="queue transfers on SRAM source routers shared by multiple clients",
    )
    parser.add_argument(
        "--overlap-same-card-sram",
        action="store_true",
        help="overlap request transfer and equal-width SRAM service within a remote window",
    )
    parser.add_argument(
        "--source-fifo",
        choices=("all", "hbm-replies", "hbm-rolling", "shared-sram"),
        nargs="?",
        const="all",
    )
    args = parser.parse_args()
    if args.workload is None and not all((args.bundle, args.events, args.profile)):
        parser.error(
            "provide an exported workload or bundle, capture events and profile"
        )
    if min(args.sram_latency) < 0:
        parser.error("SRAM first-response latency must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    workload = (
        read(args.workload)
        if args.workload
        else capture(args.bundle, args.events, read(args.profile))
    )
    preparation = perf_counter() - start
    if args.workload is None:
        (args.output / "batch_workload.json").write_text(
            json.dumps(workload, separators=(",", ":")) + "\n"
        )
    outputs = []
    for latency in args.sram_latency:
        start = perf_counter()
        operations = compile_batches(
            workload, latency, hbm_rolling=args.source_fifo == "hbm-rolling"
        )
        compile_time = perf_counter() - start
        samples = []
        for _ in range(4):
            start = perf_counter()
            summary = simulate_batches(
                operations,
                shared_links=args.shared_links,
                source_fifo=args.source_fifo,
                shared_sram_fifo=args.shared_sram_fifo,
                overlap_same_card_sram=args.overlap_same_card_sram,
            )
            samples.append(perf_counter() - start)
        outputs.append(
            {
                "sram_latency_ticks": latency,
                "compile_seconds": compile_time,
                "simulation_seconds": samples[1:],
                "simulation_median_seconds": median(samples[1:]),
                "warmup_seconds": samples[0],
                **summary,
            }
        )
        print(outputs[-1], flush=True)
        details = simulate_batches(
            operations,
            keep_completions=True,
            shared_links=args.shared_links,
            source_fifo=args.source_fifo,
            shared_sram_fifo=args.shared_sram_fifo,
            overlap_same_card_sram=args.overlap_same_card_sram,
        )
        (args.output / f"completion-{latency}.json").write_text(
            json.dumps(details["completion_ticks"], separators=(",", ":")) + "\n"
        )
    (args.output / "replay.json").write_text(
        json.dumps(
            {
                "capture_or_load_seconds": preparation,
                "op_count": workload["op_count"],
                "opcode_fallback_ops": workload["opcode_fallback_ops"],
                "shared_links": args.shared_links,
                "source_fifo": args.source_fifo,
                "shared_sram_fifo": args.shared_sram_fifo
                or args.source_fifo == "shared-sram",
                "overlap_same_card_sram": args.overlap_same_card_sram,
                "traffic": workload["traffic"],
                "measurements": outputs,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
