"""Validate a self-contained EP8 derivative of a real compiled PyPTO graph."""

from collections import defaultdict
import json
from pathlib import Path
import struct
import re
from validate_graph import validate as validate_origin
from artifact_io import digest as file_digest, read_array


def require(ok, why):
    if not ok:
        raise ValueError(why)


def copy_records(copies, tensors, producers):
    """Encode SRAM buffers and the operations allowed to consume the copies."""
    rows, destinations = [], set()
    for copy in copies:
        name = copy["source"]
        src = tensors[name]
        target_names = copy["destinations"]
        targets = [tensors[v] for v in target_names]
        waits = [producers[v] for v in copy["before"]]
        producer = producers.get(name, 0)
        require(
            name not in target_names
            and targets
            and len(targets) == len(set(target_names))
            and not destinations.intersection(target_names)
            and not any(name in producers for name in target_names)
            and waits
            and min(waits) > producer
            and copy["traffic_class"] in (0, 1),
            "invalid SRAM copy dependencies or destinations",
        )
        destinations.update(target_names)
        require(
            all(
                (t["shape"], t["dtype"], t["bytes"])
                == (src["shape"], src["dtype"], src["bytes"])
                for t in targets
            ),
            "copy source and target tensor layout differ",
        )
        fields = [
            producer,
            src["address"],
            src["bytes"],
            copy["traffic_class"],
            len(targets),
            *(t["address"] for t in targets),
            len(waits),
            *waits,
        ]
        rows.append(" ".join(map(str, fields)))
    return "\n".join(rows) + "\n"


def validate(bundle):
    root = Path(bundle).resolve()
    hashes = json.loads((root / "hashes.json").read_text())
    decision = json.loads((root / "decision.json").read_text())
    tp = decision.get("intra_card_tp", 1)
    cards = decision.get("native_active_cards", 8)
    require(
        type(tp) is int and type(cards) is int and 1 <= tp <= 136 and 1 <= cards <= 8,
        "partition exceeds native WSE topology",
    )
    count = cards * tp
    physical_lanes = decision.get("physical_core_lanes", list(range(tp)))
    require(
        len(physical_lanes) == tp
        and len(set(physical_lanes)) == tp
        and all(type(lane) is int and 0 <= lane < 136 for lane in physical_lanes),
        "invalid declared native core lanes",
    )
    routers = decision.get("core_routers", [i * 160 for i in range(8)])
    expected_routers = [
        card * 160 + (local // 34) * 40 + local % 34
        for card in range(cards)
        for local in physical_lanes
    ]
    require(
        routers == expected_routers, "core route map differs from physical TP group"
    )
    required = {
        "runtime.txt",
        "topology.txt",
        "schedule.tsv",
        "regions.tsv",
        "decision_checks.tsv",
        "workload.json",
        "decision.json",
        "origin/hashes.json",
    }
    if tp > 1 or cards != 8 or physical_lanes != [0]:
        required.add("core_routes.tsv")
        require(
            (root / "core_routes.tsv").read_text().splitlines()
            == [f"{i} {r}" for i, r in enumerate(routers)],
            "native core routes differ",
        )
    if decision.get("sram_copies"):
        required.add("copies.tsv")
    else:
        require(not (root / "copies.tsv").exists(), "undeclared native SRAM copies")
    for c in range(count):
        required.update(
            f"core{c}/{name}"
            for name in [
                "kernel.elf",
                "instructions.json",
                "code_size.txt",
                "isa_catalog.json",
                "graph.json",
                "source.py",
                "ir.py",
                "expected.bin",
                "output_address.txt",
                "initial_memory.tsv",
            ]
        )
    require(required.issubset(hashes), "missing required artifact")
    for name, digest in hashes.items():
        path = (root / name).resolve()
        require(
            path.is_relative_to(root)
            and path.is_file()
            and file_digest(path) == digest,
            "missing/tampered artifact: " + name,
        )
    parent = validate_origin(root / "origin")
    original = json.loads((root / "origin/core0/graph.json").read_text())
    generated = root / "generated_memory.tsv"
    origin_generated = root / "origin/core0/generated_memory.tsv"
    if generated.exists() or origin_generated.exists():
        require(
            "generated_memory.tsv" in hashes
            and origin_generated.exists()
            and generated.read_bytes() == origin_generated.read_bytes(),
            "partition synthetic descriptors differ from validated IR",
        )
    backing = original.get("backing_bytes", 64 << 20)
    declared = root / "backing_bytes.txt"
    require(
        not declared.exists() or "backing_bytes.txt" in hashes,
        "partition backing declaration is not hashed",
    )
    require(
        (int(declared.read_text()) if declared.exists() else 64 << 20) == backing,
        "partition backing disagrees with validated origin",
    )
    old = {o["op_id"]: o for o in original["operations"]}
    workload = json.loads((root / "workload.json").read_text())
    require(
        workload["schema_version"]
        in {
            f"wse-layer-ep8{'-tp' if tp > 1 else ''}-diagnostic-{version}"
            for version in (1, 2)
        }
        and workload["launch_abi"] == "sys-wdat-wrsp-gate-1",
        "unsupported schema/ABI",
    )
    require(
        workload["precision_mode"] == original["precision_mode"],
        "undeclared precision change",
    )
    ops = sorted(workload["operations"], key=lambda o: o["op_index"])
    require(
        [o["op_index"] for o in ops] == list(range(1, len(old) + 1)),
        "invalid operation identities",
    )
    seen = set()
    expected_schedule = []
    indices = {op["op_id"]: op["op_index"] for op in ops}
    producers = {op["output"]: op["op_id"] for op in ops}
    if copies := decision.get("sram_copies"):
        require(
            (root / "copies.tsv").read_text()
            == copy_records(
                copies,
                {t["tensor_id"]: t for t in workload["tensors"]},
                {op["output"]: op["op_index"] for op in ops},
            ),
            "native SRAM copy descriptors differ from the tensor/operation map",
        )
    checked = {c["producer"] for c in decision.get("device_decision_checks", [])}
    if "router_ranks" in {t["tensor_id"] for t in original["tensors"]}:
        checked.add("routing_weights")
    for op in ops:
        identity = op["op_id"]
        require(
            identity in old and identity not in seen and 0 <= op["owner_card"] < 8,
            "unknown/duplicate operation",
        )
        require(
            set(op)
            == set(old[identity])
            | {"op_index", "owner_card"}
            | ({"core_instance", "control_dependencies"} if tp > 1 else set()),
            "undeclared dynamic control",
        )
        require(
            all(
                v == old[identity][k]
                for k, v in op.items()
                if k
                not in {
                    "pc_begin",
                    "pc_end",
                    "op_index",
                    "owner_card",
                    "core_instance",
                    "control_dependencies",
                }
            ),
            "IR semantic change during partition",
        )
        require(set(op["dependencies"]).issubset(seen), "dangling dependency/cycle")
        controls = op.get("control_dependencies", [])
        if tp > 1:
            match = re.search(r"(?:^|_)expert\d+_", op["output"])
            expected_controls = []
            if match:
                prefix = op["output"][: match.start()].rstrip("_")
                name = (prefix + "_" if prefix else "") + "routing_weights"
                require(
                    name in checked and name in producers,
                    "missing checked expert selection",
                )
                expected_controls = [producers[name]]
            require(
                controls == expected_controls and set(controls).issubset(seen),
                "expert control must follow its actual routing producer",
            )
        expected_schedule.append(
            " ".join(
                map(
                    str,
                    [op["op_index"], op.get("core_instance", op["owner_card"])]
                    + [
                        indices[d] for d in dict.fromkeys(op["dependencies"] + controls)
                    ],
                )
            )
        )
        seen.add(identity)
        require(
            0 <= op.get("core_instance", op["owner_card"]) < count
            and op.get("core_instance", op["owner_card"]) // tp == op["owner_card"],
            "operation core/card ownership mismatch",
        )
    require(
        (root / "schedule.tsv").read_text().splitlines() == expected_schedule,
        "schedule differs from IR dependency/mapping",
    )
    core_ops = defaultdict(list)
    for op in ops:
        core_ops[op.get("core_instance", op["owner_card"])].append(op)
    instructions = 0
    for c in range(count):
        folder = root / f"core{c}"
        graph = json.loads((folder / "graph.json").read_text())
        if graph.get("schema_version") == "wse-core-ir-map-1":
            require(
                graph.get("origin") == "../origin/core0/graph.json"
                and graph.get("origin_sha256") == hashes["origin/core0/graph.json"],
                "per-core origin reference differs",
            )
        else:
            require(
                graph.get("schema_version") == original["schema_version"],
                "unknown per-core graph schema",
            )
        image = (folder / "kernel.elf").read_bytes()
        owned = core_ops[c]
        require(graph["operations"] == owned, "per-core IR mapping differs")
        require(image[:6] == b"\x7fELF\x02\x01", "missing native ELF64")
        entry, phoff = struct.unpack_from("<QQ", image, 24)
        phsize, phnum = struct.unpack_from("<HH", image, 54)
        require(
            phsize == 56 and phnum == 1 and entry == graph["code_start"],
            "ELF loading ABI",
        )
        kind, _, offset, vaddr, _, filesz, memsz, _ = struct.unpack_from(
            "<IIQQQQQQ", image, phoff
        )
        require(
            kind == 1
            and vaddr == entry
            and filesz <= memsz
            and offset + filesz <= len(image)
            and vaddr + memsz <= backing,
            "ELF address bounds",
        )
        require(
            not (vaddr < 0x10010000 and vaddr + memsz > 0x10000000),
            "executable overlaps reserved native MMIO page",
        )
        listing = read_array(folder / "instructions.json")
        catalog = json.loads((folder / "isa_catalog.json").read_text())
        masks = {}
        for form in catalog:
            masks.setdefault(int(form["mask"], 0), set()).add(int(form["match"], 0))
        instruction_ids = {o["op_id"] for o in owned} | {"finisher"}
        core_instruction_count = 0
        for n, inst in enumerate(listing):
            instructions += 1
            core_instruction_count += 1
            word = int(inst["word"], 16)
            require(
                inst["pc"] == entry + 4 * n and inst["op_id"] in instruction_ids,
                "unmapped native instruction",
            )
            require(
                struct.unpack_from("<I", image, offset + 4 * n)[0] == word,
                "ELF/listing mismatch",
            )
            require(
                any(word & mask in matches for mask, matches in masks.items()),
                "unknown opcode",
            )
        require(
            core_instruction_count * 4 == int((folder / "code_size.txt").read_text()),
            "truncated per-core instruction map",
        )
    intervals = []
    sram = {
        card * 160 + die * 40 + core: 0
        for card in range(8)
        for die in range(4)
        for core in range(34)
    }
    hbm = [0] * 8
    for line in (root / "regions.tsv").read_text().splitlines():
        a, b, r, t = line.split()
        a, b, r = int(a), int(b), int(r)
        require(
            0 <= a < a + b <= backing and 0 <= r < 1280 and t in {"sram", "hbm"},
            "memory bounds/tier",
        )
        require(
            not (a < 0x10010000 and a + b > 0x10000000),
            "placement overlaps reserved native MMIO page",
        )
        intervals.append((a, a + b))
        if t == "sram":
            require(r in sram, "SRAM allocation lacks physical core owner")
            require(
                r in routers or decision.get("sram_placement") == "card-pool",
                "remote SRAM placement was not declared",
            )
            sram[r] += b
        else:
            hbm[r // 160] += b
    intervals.sort()
    require(
        all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:], strict=False)),
        "overlapping placements",
    )
    if workload["schema_version"].endswith("-2"):
        region_rows = [
            (int(a), int(a) + int(n), int(r), t)
            for a, n, r, t in (
                line.split() for line in (root / "regions.tsv").read_text().splitlines()
            )
        ]
        from bisect import bisect_right

        region_rows.sort()
        region_starts = [r[0] for r in region_rows]
        require(
            len(workload["tensors"]) == len(original["tensors"]), "tensor count changed"
        )
        for tensor, origin in zip(
            workload["tensors"], original["tensors"], strict=True
        ):
            require(
                all(tensor[k] == v for k, v in origin.items() if k != "storage")
                and tensor["origin_storage"] == origin["storage"],
                "tensor identity/precision changed during placement",
            )
            cursor = tensor["address"]
            if cursor is None:
                require(
                    tensor["bytes"] == 0
                    and tensor["storage"] == "alias_or_fused_predicate"
                    and not tensor["placement_segments"],
                    "fused predicate incorrectly claims physical storage",
                )
                continue
            tiers = set()
            for segment in tensor["placement_segments"]:
                ri = bisect_right(region_starts, cursor) - 1
                require(ri >= 0, "tensor segment not allocated")
                begin, end, router, tier = region_rows[ri]
                require(
                    segment["address"] == cursor
                    and 0 < segment["bytes"] <= end - cursor
                    and segment["router"] == router
                    and segment["tier"] == tier
                    and segment["owner_card"] == router // 160
                    and segment["die"] == router % 160 // 40
                    and segment["core"] == (router % 40 if tier == "sram" else None),
                    "tensor placement differs from native region map",
                )
                cursor += segment["bytes"]
                tiers.add(tier)
            require(
                cursor == tensor["address"] + tensor["bytes"], "tensor segment coverage"
            )
            require(
                tensor["storage"]
                == "external_"
                + (next(iter(tiers)) if len(tiers) == 1 else "partitioned"),
                "tensor storage tier differs from native placement",
            )
    require(
        max(sram.values()) <= 100000000 and max(hbm) <= 128000000000,
        "device capacity exceeded",
    )
    original_decision = json.loads((root / "origin/decision.json").read_text())
    require(
        decision["precision"] == original_decision["precision"]
        and cards == original_decision.get("native_active_cards", 8)
        and tp == original_decision.get("intra_card_tp", 1)
        and decision["model_acceptance"] is False
        and decision["execution_cards"] == cards,
        "diagnostic scope/precision",
    )
    return {
        "passed": True,
        "schema_version": "wse-ep8-bundle-validation-1",
        "operations": len(ops),
        "instructions": instructions,
        "origin": parent,
        "per_active_core_sram_bytes": [sram[r] for r in routers],
        "per_physical_core_sram_bytes": sram,
        "per_card_hbm_bytes": hbm,
        "full_decode_passed": False,
    }
