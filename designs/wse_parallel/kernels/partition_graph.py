"""Partition a validated real PyPTO/BlockISA layer graph onto EP8 core programs.

No instruction is replaced by a host computation. Explicit device SYS/WDAT/WRSP
launch gates enforce graph dependencies in a persistent system. This is the
reduced FP32 layer diagnostic, not the checkpoint precision/full-shape runner.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
from tile_codegen import Program
from validate_graph import validate
from physical_placement import mapped_tensors
from artifact_io import digest, read_array


def copy_artifact(source, target):
    """Bundle artifacts are immutable after hashing; hard links avoid host copies."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def request_owner(name):
    request = re.search(r"(?:^|_)request(\d+)_", name)
    return int(request[1]) % 8 if request else 0


def owner(name):
    expert = re.search(r"(?:^|_)expert(\d+)_", name)
    return (
        int(expert[1]) % 8
        if expert and not name.endswith("_combined")
        else request_owner(name)
    )


def export(source, target, ssm):
    validate(source)
    decision = json.loads((source / "decision.json").read_text())
    tp = decision.get("intra_card_tp", 1)
    cards = decision.get("native_active_cards", 8)
    sram_placement = decision.get("sram_placement", "assigned-core")
    hbm_ports = dict(decision.get("hbm_tensor_ports", {}))
    if sram_placement not in ("assigned-core", "card-pool"):
        raise ValueError("unknown SRAM placement policy")
    if (
        type(tp) is not int
        or type(cards) is not int
        or not (1 <= tp <= 136 and 1 <= cards <= 8)
    ):
        raise ValueError("explicit partition exceeds native WSE topology")
    physical_lanes = decision.get("physical_core_lanes", list(range(tp)))
    if (
        len(physical_lanes) != tp
        or any(type(lane) is not int or not 0 <= lane < 136 for lane in physical_lanes)
        or len(set(physical_lanes)) != tp
    ):
        raise ValueError("invalid physical lanes for the native kernel partition")
    count = cards * tp

    def device_for(name):
        tile = re.search(r"_tp(\d+)_", name)
        local = int(tile[1]) if tile else 0
        card = owner(name)
        if local >= tp or card >= cards:
            raise ValueError("IR owner exceeds declared cards/TP group")
        return card * tp + local

    def router_for(device):
        card, local = divmod(device, tp)
        local = physical_lanes[local]
        return card * 160 + (local // 34) * 40 + local % 34

    target.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, target / "origin", copy_function=copy_artifact)
    graph = json.loads((source / "core0/graph.json").read_text())
    origin_graph_hash = digest(source / "core0/graph.json")
    instructions = iter(read_array(source / "core0/instructions.json"))
    index = {op["op_id"]: n + 1 for n, op in enumerate(graph["operations"])}
    producer_ids = {op["output"]: op["op_id"] for op in graph["operations"]}
    checked_producers = {
        c["producer"] for c in decision.get("device_decision_checks", [])
    }
    if "router_ranks" in {t["tensor_id"] for t in graph["tensors"]}:
        checked_producers.add("routing_weights")
    backing = graph.get("backing_bytes", 64 << 20)
    programs = [
        Program(ssm, entry=graph["code_start"] + core * 0x100000)
        for core in range(count)
    ]
    schedule, placement, mapped = [], [], [[] for _ in range(count)]
    for tensor in graph["tensors"]:
        if tensor["bytes"]:
            weight = re.search(
                r"(?:^|_)expert(\d+)_w[123](?:(?:_n\d+_k\d+)?_(?:packed|scales))?$",
                tensor["tensor_id"],
            )
            router = router_for(device_for(tensor["tensor_id"]))
            tier = "sram"
            if weight:
                port = (int(weight[1]) // 8) % 8
                router = (int(weight[1]) % 8) * 160 + (port // 2) * 40 + 36 + port % 2
                tier = "hbm"
            elif tensor["tensor_id"] in hbm_ports:
                port = hbm_ports.pop(tensor["tensor_id"])
                if type(port) is not int or not 0 <= port < 8:
                    raise ValueError("explicit tensor HBM port must be in 0..7")
                router = router // 160 * 160 + port // 2 * 40 + 36 + port % 2
                tier = "hbm"
            elif tensor["tensor_id"].endswith(
                ("compressed_cache", "compressed_scales")
            ):
                router = request_owner(tensor["tensor_id"]) * 160 + 36
                tier = "hbm"
            if (
                tensor["tensor_id"].endswith("_table")
                and tensor["dtype"] == "FP8E4M3FN"
            ):
                # Whole 256-byte allocation groups keep native beat routing
                # within one physical owner. The final group includes padding.
                groups = (tensor["bytes"] + 255) // 256
                offset = 0
                for card in range(8):
                    length = (groups // 8 + (card < groups % 8)) * 256
                    if length:
                        placement.append(
                            (tensor["address"] + offset, length, card * 160 + 36, "hbm")
                        )
                        offset += length
                continue
            if tensor["tensor_id"].endswith("_table_scales"):
                router, tier = request_owner(tensor["tensor_id"]) * 160 + 36, "hbm"
            placement.append(
                (
                    tensor["address"],
                    (tensor["bytes"] + 255) // 256 * 256,
                    router,
                    tier,
                )
            )
    if hbm_ports:
        raise ValueError("explicit HBM placement names an unmapped tensor")
    for op in graph["operations"]:
        device = device_for(op["output"])
        code = programs[device]
        number = index[op["op_id"]]
        control = []
        if tp > 1:
            expert = re.search(r"(?:^|_)expert\d+_", op["output"])
            if expert:
                prefix = op["output"][: expert.start()].rstrip("_")
                producer = (prefix + "_" if prefix else "") + "routing_weights"
                if producer not in checked_producers or producer not in producer_ids:
                    raise ValueError(
                        "selected expert operation lacks a checked routing producer"
                    )
                control = [producer_ids[producer]]
        schedule.append(
            " ".join(
                map(
                    str,
                    [number, device]
                    + [index[d] for d in dict.fromkeys(op["dependencies"] + control)],
                )
            )
        )
        code.op_id = op["op_id"]
        begin = code.entry + len(code.code)
        code.gate(number)
        for pc in range(op["pc_begin"], op["pc_end"], 4):
            i = next(instructions)
            if i["pc"] != pc or i["op_id"] != op["op_id"]:
                raise ValueError("origin instruction order differs from IR")
            code.word(int(i["word"], 16), i["description"])
        code.gate(number, complete=True)
        mapped[device].append(
            dict(
                op,
                op_index=number,
                owner_card=device // tp,
                **(
                    {"core_instance": device, "control_dependencies": control}
                    if tp > 1
                    else {}
                ),
                pc_begin=begin,
                pc_end=code.entry + len(code.code),
            )
        )
    code_cursor = graph["code_start"]
    minimum_reservation = (
        0x100000 if max(len(p.code) + 256 for p in programs) < 0x100000 else 0x10000
    )
    for core, code in enumerate(programs):
        folder = target / f"core{core}"
        folder.mkdir()
        if core == 0:
            for path in (source / "core0").iterdir():
                if path.is_file() and path.name not in {
                    "kernel.elf",
                    "instructions.json",
                    "isa_catalog.json",
                    "code_size.txt",
                    "graph.json",
                }:
                    copy_artifact(path, folder / path.name)
        else:
            (folder / "initial_memory.tsv").write_text("")
            # All observations happen after global completion. Only core0 owns
            # the final layer output; this is not a claim of eight replicas.
            for name in ["expected.bin", "output_address.txt", "source.py", "ir.py"]:
                copy_artifact(source / "core0" / name, folder / name)
        code.op_id = "finisher"
        code.finish()
        reservation = max(
            minimum_reservation, (len(code.code) + 256 + 65535) // 65536 * 65536
        )
        if code_cursor + reservation > backing:
            raise ValueError("combined executable code exceeds diagnostic backing")
        delta = code_cursor - code.entry
        code.entry = code_cursor
        code.listing.pc_delta += delta
        for operation in mapped[core]:
            operation["pc_begin"] += delta
            operation["pc_end"] += delta
        code_cursor += reservation
        code.save(folder)
        placement.append((code.entry, reservation, router_for(core), "sram"))
        (folder / "graph.json").write_text(
            json.dumps(
                {
                    "schema_version": "wse-core-ir-map-1",
                    "origin": "../origin/core0/graph.json",
                    "origin_sha256": origin_graph_hash,
                    "operations": mapped[core],
                    "code_start": code.entry,
                },
                indent=2,
            )
            + "\n"
        )
    for name in ["oracle.npz", "runtime.txt", "decision.json", "backing_bytes.txt"]:
        if (source / name).exists():
            shutil.copyfile(source / name, target / name)
    if (source / "core0/generated_memory.tsv").exists():
        shutil.copyfile(
            source / "core0/generated_memory.tsv", target / "generated_memory.tsv"
        )
    runtime = (
        (target / "runtime.txt")
        .read_text()
        .replace("layer0_fp32_decision_replay_diagnostic", "layer0_ep8_fp32_diagnostic")
    )
    (target / "runtime.txt").write_text(runtime)
    (target / "topology.txt").write_text("wse8-line-comb-v1\n")
    if tp > 1 or cards != 8 or physical_lanes != [0]:
        (target / "core_routes.tsv").write_text(
            "".join(f"{i} {router_for(i)}\n" for i in range(count))
        )
    (target / "schedule.tsv").write_text("\n".join(schedule) + "\n")
    # Reserve 10 MB/core for native state. An explicit card-pool scenario may
    # use the SRAM of other physical cores; all such accesses still traverse
    # the persistent NoC and the destination's shared finite SRAM port.
    spills = []
    pool_used = {
        card * 160 + die * 40 + core: 0
        for card in range(8)
        for die in range(4)
        for core in range(34)
    }
    for _, size, router, tier in placement:
        if tier == "sram":
            pool_used[router] += size
    if backing > 64 << 20:
        for device in range(count):
            card = device // tp
            core_router = router_for(device)
            used = sum(
                b for _, b, r, tier in placement if r == core_router and tier == "sram"
            )
            candidates = sorted(
                (
                    i
                    for i, (a, _, r, tier) in enumerate(placement)
                    if r == core_router and tier == "sram" and a < graph["code_start"]
                ),
                key=lambda i: (-placement[i][1], placement[i][0]),
            )
            for i in candidates:
                if used <= 90000000:
                    break
                a, b, r, tier = placement[i]
                destination, tier = card * 160 + 36, "hbm"
                if sram_placement == "card-pool":
                    candidates_in_card = sorted(
                        (
                            node
                            for node, occupied in pool_used.items()
                            if node // 160 == card
                            and node != core_router
                            and occupied + b <= 90000000
                        ),
                        key=lambda node: (abs(node // 40 - core_router // 40), node),
                    )
                    if candidates_in_card:
                        destination, tier = candidates_in_card[0], "sram"
                        pool_used[destination] += b
                placement[i] = (a, b, destination, tier)
                pool_used[core_router] -= b
                used -= b
                spills.append(
                    {
                        "address": a,
                        "bytes": b,
                        "card": card,
                        "source_router": core_router,
                        "destination_router": destination,
                        "destination_tier": tier,
                    }
                )
            if used > 90000000:
                raise ValueError(
                    "executable and resident allocations exceed SRAM budget"
                )
    (target / "regions.tsv").write_text(
        "".join(f"{a} {b} {r} {tier}\n" for a, b, r, tier in sorted(placement))
    )
    decision = json.loads((target / "decision.json").read_text())
    checks = []
    tensors_by_name = {t["tensor_id"]: t for t in graph["tensors"]}
    producers_by_name = {op["output"]: op for op in graph["operations"]}
    if copies := decision.get("sram_copies"):
        from validate_partition import copy_records

        (target / "copies.tsv").write_text(
            copy_records(
                copies,
                tensors_by_name,
                {name: index[op["op_id"]] for name, op in producers_by_name.items()},
            )
        )
    if "router_ranks" in tensors_by_name:
        ranks = tensors_by_name["router_ranks"]
        producer = producers_by_name["routing_weights"]
        with np.load(source / "oracle.npz") as oracle:
            (target / "expected_ranks.bin").write_bytes(
                oracle["router_ranks"].astype("<f4").tobytes()
            )
        checks.append(
            f"{index[producer['op_id']]} {ranks['address']} expected_ranks.bin\n"
        )
    if decision.get("device_decision_checks"):
        with np.load(source / "oracle.npz") as oracle:
            for n, check in enumerate(decision.get("device_decision_checks", [])):
                tensor = tensors_by_name[check["tensor"]]
                producer = producers_by_name[check["producer"]]
                filename = f"decision_{n}.bin"
                (target / filename).write_bytes(
                    oracle[check["tensor"]].astype(check.get("dtype", "<f4")).tobytes()
                )
                tolerance = check.get("fp32_absolute_tolerance")
                suffix = f" {tolerance:g}" if tolerance is not None else ""
                checks.append(
                    f"{index[producer['op_id']]} {tensor['address']} {filename}{suffix}\n"
                )
    (target / "decision_checks.tsv").write_text("".join(checks))
    decision.update(
        execution_cards=cards,
        logical_cores=1088,
        instantiated_cores=count,
        owner_card=0 if decision.get("batch_size", 1) == 1 else None,
        intra_card_tp=tp,
        core_routers=[router_for(i) for i in range(count)],
        operator_counts=[len(m) for m in mapped],
        placement_mode="routed weights and compressed KV in HBM; FP8 Engram table in contiguous 256-byte row groups across eight HBM owners; Engram scales in owner0 HBM; remaining allocations in assigned core SRAM",
        finite_address_space_bytes=backing,
        capacity_spills=spills,
        sram_placement=sram_placement,
        memory_only_core_routers=sorted(
            {r for _, _, r, tier in placement if tier == "sram"}
            - {router_for(i) for i in range(count)}
        ),
        native_state_reserve_bytes_per_core=10000000 if backing > 64 << 20 else None,
        reserve_status="assumed; full native internal storage audit pending",
    )
    if "EP8 execution" in decision.get("not_yet_covered", []):
        decision["not_yet_covered"].remove("EP8 execution")
    (target / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    (target / "workload.json").write_text(
        json.dumps(
            dict(
                graph,
                schema_version=(
                    "wse-layer-ep8-tp-diagnostic-2"
                    if tp > 1
                    else "wse-layer-ep8-diagnostic-2"
                ),
                tensors=mapped_tensors(graph["tensors"], placement),
                operations=[op for group in mapped for op in group],
                launch_abi="sys-wdat-wrsp-gate-1",
            ),
            indent=2,
        )
        + "\n"
    )
    hashes = {
        str(p.relative_to(target)): digest(p)
        for p in sorted(target.rglob("*"))
        if p.is_file()
    }
    (target / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    from validate_partition import validate as validate_partition

    validate_partition(target)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ssm", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, args.ssm), indent=2))
