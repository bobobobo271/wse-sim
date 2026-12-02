"""Fail-closed validation of the versioned reduced FP32 graph run bundle."""

import json
import math
from pathlib import Path
import struct
from bisect import bisect_right
from generated_input import validate_descriptors
from artifact_io import digest as file_digest, read_array


def validate(root):
    root = Path(root).resolve()
    hashes = json.loads((root / "hashes.json").read_text())
    required = {
        "runtime.txt",
        "decision.json",
        "core0/kernel.elf",
        "core0/ir.py",
        "core0/source.py",
        "core0/graph.json",
        "core0/instructions.json",
        "core0/isa_catalog.json",
        "core0/initial_memory.tsv",
        "core0/output_address.txt",
        "core0/expected.bin",
    }
    if not required.issubset(hashes):
        raise ValueError("missing required graph artifact hash")
    for name, digest in hashes.items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or not p.is_file() or file_digest(p) != digest:
            raise ValueError(f"missing or tampered artifact: {name}")
    graph = json.loads((root / "core0/graph.json").read_text())
    backing = graph.get("backing_bytes", 64 << 20)
    if not (64 << 20 <= backing <= 2 << 40 and backing % (64 << 20) == 0):
        raise ValueError("unsupported finite backing")
    declared = root / "backing_bytes.txt"
    if declared.exists() and "backing_bytes.txt" not in hashes:
        raise ValueError("functional backing declaration is not hashed")
    if (int(declared.read_text()) if declared.exists() else 64 << 20) != backing:
        raise ValueError("functional backing and graph disagree")
    if graph["schema_version"] != "wse-ir-graph-diagnostic-1" or graph[
        "precision_mode"
    ] not in {"declared_fp32_diagnostic", "declared_mixed_diagnostic"}:
        raise ValueError("unknown graph schema or undeclared precision")
    tensors = {}
    ranges = []
    for t in graph["tensors"]:
        if t["tensor_id"] in tensors:
            raise ValueError("duplicate tensor/version identity")
        tensors[t["tensor_id"]] = t
        if t["address"] is None:
            if t["dtype"] != "predicate" or t["bytes"]:
                raise ValueError("invalid fused predicate")
            continue
        size = t.get("logical_bytes", t["bytes"])
        if t["address"] < 0 or size <= 0 or t["address"] + size > graph["code_start"]:
            raise ValueError("tensor outside finite backing or overlaps code")
        if t["address"] < 0x10010000 and t["address"] + size > 0x10000000:
            raise ValueError("tensor overlaps reserved native MMIO page")
        allowed_types = (
            {"FP32": 32}
            if graph["precision_mode"] == "declared_fp32_diagnostic"
            else {
                "FP32": 32,
                "BF16": 16,
                "FP8E4M3FN": 8,
                "FP4": 4,
                "UINT8": 8,
                "INT32": 32,
                "INT64": 64,
            }
        )
        if t["dtype"] not in allowed_types:
            raise ValueError("undeclared tensor dtype")
        if (
            t["bytes"]
            and "storage_elements" in t
            and t["bytes"]
            != (t["storage_elements"] * allowed_types[t["dtype"]] + 7) // 8
        ):
            raise ValueError("packed allocation byte count mismatch")
        if t["bytes"]:
            ranges.append((t["address"], t["address"] + size))
    ranges.sort()
    if "return_contract" in graph:
        output_tensor = tensors.get(graph["output"])
        if output_tensor is None or graph["return_contract"] != {
            "shape": output_tensor["shape"],
            "dtype": output_tensor["dtype"],
        }:
            raise ValueError("declared result shape/dtype differs from tensor")
    if "observations" in graph:
        for extra in graph.get("additional_returns", []):
            tensor = tensors[extra["name"]]
            if extra != {
                "name": tensor["tensor_id"],
                "address": tensor["address"],
                "shape": tensor["shape"],
                "dtype": tensor["dtype"],
            }:
                raise ValueError(
                    "additional result ABI differs from its tensor storage"
                )
        observation = graph["observations"]
        if (
            observation["mode"] not in {"all-tensors", "selected-tensors"}
            or observation["per_tensor_limit_bytes"] != 64000000
        ):
            raise ValueError("unknown functional observation policy")
        names = observation["names"]
        if len(names) != len(set(names)) or any(name not in tensors for name in names):
            raise ValueError("invalid observed tensor identity")
        expected_dumps = []
        for name in names:
            tensor = tensors[name]
            size = tensor.get(
                "logical_bytes",
                (math.prod(tensor["shape"]) * allowed_types[tensor["dtype"]] + 7) // 8,
            )
            if tensor["address"] is None or not 0 < size <= 64000000:
                raise ValueError("unbounded or invalid observed tensor")
            expected_dumps.append(f"{tensor['address']} {size} tensor_{name}")
        if (
            "core0/dump_ranges.tsv" not in hashes
            or (root / "core0/dump_ranges.tsv").read_text().splitlines()
            != expected_dumps
        ):
            raise ValueError("functional dump selection differs from graph")
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:], strict=False)):
        raise ValueError("overlapping allocations")
    seen = set()
    previous_pc = graph["code_start"]
    allowed = {
        "tensor.matmul",
        "tensor.cast",
        "tensor.add",
        "tensor.sub",
        "tensor.mul",
        "tensor.div",
        "tensor.row_sum",
        "tensor.row_max",
        "tensor.exp",
        "tensor.reshape",
        "tensor.transpose",
        "tensor.view",
        "tensor.read",
        "tensor.assemble",
        "tensor.create",
        "tile.load",
        "tile.store",
        "tile.create",
        "tile.create_tile",
        "tile.sqrt",
        "tile.rsqrt",
        "tile.recip",
        "tile.log",
        "tile.exp",
        "tile.add",
        "tile.sub",
        "tile.mul",
        "tile.div",
        "tile.cmp",
        "tile.sel",
        "tile.xor",
        "tile.rems",
        "tile.maxs",
        "tile.mins",
    }
    for op in graph["operations"]:
        if set(op) != {
            "op_id",
            "pypto_op",
            "output",
            "inputs",
            "dependencies",
            "shape",
            "address",
            "pc_begin",
            "pc_end",
        }:
            raise ValueError("unsupported dynamic control or unversioned op fields")
        if op["op_id"] in seen or op["pypto_op"] not in allowed:
            raise ValueError("unknown or duplicate op")
        if not set(op["dependencies"]).issubset(seen):
            raise ValueError("dangling dependency or illegal cycle")
        # issubset(dict) materializes the entire tensor dictionary as a set for
        # every operation. Direct membership preserves the same validation at
        # linear graph cost, including the B8 40-layer program.
        if any(name not in tensors for name in (*op["inputs"], op["output"])):
            raise ValueError("dangling tensor")
        if op["pc_begin"] < previous_pc or op["pc_end"] < op["pc_begin"]:
            raise ValueError("invalid kernel PC mapping")
        previous_pc = op["pc_end"]
        seen.add(op["op_id"])
    image = (root / "core0/kernel.elf").read_bytes()
    if image[:6] != b"\x7fELF\x02\x01":
        raise ValueError("missing little-endian ELF64")
    entry, phoff = struct.unpack_from("<QQ", image, 24)
    phentsize, phnum = struct.unpack_from("<HH", image, 54)
    if phentsize != 56 or phnum != 1 or entry != graph["code_start"]:
        raise ValueError("unexpected ELF ABI")
    kind, flags, offset, vaddr, paddr, filesz, memsz, alignment = struct.unpack_from(
        "<IIQQQQQQ", image, phoff
    )
    if (
        kind != 1
        or offset + filesz > len(image)
        or filesz > memsz
        or vaddr + memsz > backing
        or (vaddr < 0x10010000 and vaddr + memsz > 0x10000000)
    ):
        raise ValueError("ELF segment out of backing")
    listing = read_array(root / "core0/instructions.json")
    catalog = json.loads((root / "core0/isa_catalog.json").read_text())
    masks = {}
    for form in catalog:
        masks.setdefault(int(form["mask"], 0), set()).add(int(form["match"], 0))
    instruction_owners = seen | {"finisher"}
    instruction_count = 0
    for i, inst in enumerate(listing):
        instruction_count += 1
        word = int(inst["word"], 16)
        if inst["pc"] != entry + i * 4 or inst["op_id"] not in instruction_owners:
            raise ValueError("unmapped instruction")
        if struct.unpack_from("<I", image, offset + i * 4)[0] != word:
            raise ValueError("ELF differs from instruction map")
        if not any(word & mask in matches for mask, matches in masks.items()):
            raise ValueError("unknown opcode")
    if instruction_count * 4 != int((root / "core0/code_size.txt").read_text()):
        raise ValueError("instruction extent mismatch")
    decision = json.loads((root / "decision.json").read_text())
    if (
        decision["precision"]
        != (
            "mixed diagnostic"
            if graph["precision_mode"] == "declared_mixed_diagnostic"
            else "FP32 diagnostic"
        )
        or decision["model_acceptance"] is not False
    ):
        raise ValueError(
            "diagnostic must explicitly declare its precision and acceptance scope"
        )
    generated = validate_descriptors(root, graph, hashes)
    generated_starts = [r[0] for r in generated]
    for line in (root / "core0/initial_memory.tsv").read_text().splitlines():
        address, name = line.split()
        p = (root / "core0" / name).resolve()
        if not p.is_relative_to(root / "core0") or f"core0/{name}" not in hashes:
            raise ValueError("unhashed initialization")
        if int(address) < 0 or int(address) + p.stat().st_size > graph["code_start"]:
            raise ValueError("initializer out of bounds")
        index = bisect_right(generated_starts, int(address) + p.stat().st_size - 1) - 1
        if index >= 0 and generated[index][1] > int(address):
            raise ValueError("binary initializer overlaps synthetic tensor")
    return {
        "schema_version": "wse-graph-validation-1",
        "passed": True,
        "operations": len(seen),
        "instructions": instruction_count,
        "tensors": len(tensors),
        "full_decode_passed": False,
    }
