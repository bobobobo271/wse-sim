"""Validate full mHC code/state mapping and meaningful visibility mutations."""

import argparse
import json
from pathlib import Path

from fast_runtime.driver import load, sha, write
from fast_runtime.mhc_code_validation import inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.bundle)
    memory = json.loads((args.bundle / "memory_report.json").read_text())
    placements = {
        r["tensor_id"]: r
        for r in json.loads((args.bundle / "tensor_placement.json").read_text())
    }
    passed = inspect(plan, memory, placements)
    row = plan["mhc_code_residency"]["contexts"][0]
    ops = plan["operations"]
    mutations = []

    def reject(target, key, replacement):
        original = target[key]
        target[key] = replacement
        try:
            inspect(plan, memory, placements)
        except ValueError as error:
            mutations.append({"field": key, "error": str(error)})
        else:
            raise AssertionError("invalid code/state mapping accepted")
        finally:
            target[key] = original

    reject(ops[row["source"]], "deps", row["source_original_deps"])
    reject(ops[row["acquire"]], "card", (ops[row["acquire"]]["card"] + 1) % 8)
    access = ops[row["writer"]]["persistent_accesses"][0]
    reject(access, "version", access["version"] + 1)
    key = next(iter(plan["persistent_workspace_bases"]))
    reject(
        plan["persistent_workspace_bases"],
        key,
        plan["persistent_workspace_bases"][key] + 256,
    )
    assert inspect(plan, memory, placements) == passed
    write(
        args.output,
        {
            "passed": True,
            "bundle_sha256": sha(args.bundle / "index.sha256.json"),
            "conditions": "same complete exported decode graph; each mutation independently applied and restored; no native timing measurement",
            "mapping": passed,
            "rejected_mutations": mutations,
        },
    )
    print(
        f"PASS {passed['covered_contexts']} mHC programs and {len(mutations)} visibility/ownership boundaries"
    )


if __name__ == "__main__":
    main()
