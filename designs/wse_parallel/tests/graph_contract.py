#!/usr/bin/env python3
"""Negative contract checks on one real exported layer bundle; no simulation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from validate_graph import validate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    records = []
    cases = [
        "missing_elf",
        "unknown_op",
        "dangling_dependency",
        "cycle",
        "address_overflow",
        "mmio_overlap",
        "precision",
        "unknown_loop",
        "duplicate_version",
    ]
    if (args.bundle / "core0/generated_memory.tsv").exists():
        cases.append("generator_seed_mismatch")
    original = json.loads((args.bundle / "core0/graph.json").read_text())
    if "return_contract" in original:
        cases.append("return_dtype_mismatch")
    if "observations" in original:
        cases.append("unknown_observation")
    for name in cases:
        with tempfile.TemporaryDirectory(prefix="wse-graph-negative-") as temporary:
            root = Path(temporary) / "bundle"
            shutil.copytree(args.bundle, root)
            graph_path = root / "core0/graph.json"
            g = json.loads(graph_path.read_text())
            if name == "missing_elf":
                (root / "core0/kernel.elf").rename(root / "core0/not-an-elf")
            if name == "unknown_op":
                g["operations"][0]["pypto_op"] = "tensor.unimplemented"
            if name == "dangling_dependency":
                g["operations"][0]["dependencies"] = ["missing"]
            if name == "cycle":
                g["operations"][0]["dependencies"] = [g["operations"][-1]["op_id"]]
            if name == "address_overflow":
                g["tensors"][0]["address"] = g.get("backing_bytes", 64 << 20) + 1
            if name == "mmio_overlap":
                g["tensors"][0]["address"] = 0x1000A000
            if name == "precision":
                g["precision_mode"] = "unannounced_FP16"
            if name == "unknown_loop":
                g["operations"][0]["loop"] = {"condition": True}
            if name == "duplicate_version":
                g["tensors"][1]["tensor_id"] = g["tensors"][0]["tensor_id"]
            if name == "return_dtype_mismatch":
                g["return_contract"]["dtype"] = "unannounced_FP16"
            if name == "unknown_observation":
                g["observations"]["names"].append("missing_tensor")
            if name == "generator_seed_mismatch":
                next(
                    t["initialization"] for t in g["tensors"] if "initialization" in t
                )["seed"] += 1
            graph_path.write_text(json.dumps(g))
            hashes = json.loads((root / "hashes.json").read_text())
            hashes["core0/graph.json"] = hashlib.sha256(
                graph_path.read_bytes()
            ).hexdigest()
            (root / "hashes.json").write_text(json.dumps(hashes))
            try:
                validate(root)
            except (ValueError, FileNotFoundError) as error:
                records.append({"case": name, "rejected": True, "reason": str(error)})
            else:
                raise AssertionError(f"accepted {name}")
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print(f"PASS {len(records)} negative contract cases")


if __name__ == "__main__":
    main()
