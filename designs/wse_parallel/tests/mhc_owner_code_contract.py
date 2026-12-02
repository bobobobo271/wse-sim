"""Check full pre/post code lifetimes and preserve the gamma producer branch."""

import argparse
import json
from pathlib import Path

from fast_runtime.driver import load, sha, write
from fast_runtime.owner_code import contexts, inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.bundle)
    memory = json.loads((args.bundle / "memory_report.json").read_text())
    valid = inspect(plan, memory, "mhc_owner")
    expected = 160 * plan["batch_size"] * plan["decode_steps"]
    assert valid["covered_contexts"] == expected
    kernel, reserve, release, inputs = next(contexts(plan, "mhc_owner"))
    assert kernel["native_opcode"] == "mhc-pre"
    ops = plan["operations"]
    move = ops[inputs["deps"][1]]
    gamma = ops[move["deps"][0]]
    mutations = [
        ("early_code_use", inputs, "deps", [reserve["id"], move["id"]]),
        ("missing_gamma", inputs, "deps", inputs["deps"][:1]),
        ("gamma_before_admission", gamma, "deps", reserve["deps"]),
        ("early_code_release", release, "deps", [kernel["id"]]),
    ]
    rejected = {}
    for label, node, field, value in mutations:
        original = node[field]
        node[field] = value
        try:
            inspect(plan, memory, "mhc_owner")
        except ValueError as error:
            rejected[label] = str(error)
        else:
            raise AssertionError(f"accepted invalid lifetime: {label}")
        finally:
            node[field] = original
    assert inspect(plan, memory, "mhc_owner") == valid
    write(
        args.output,
        {
            "passed": True,
            "conditions": "sealed full-shape plan; change one dependency at a time and restore; code and gamma must both complete before input_store; hold code through the complete SRAM writer",
            "bundle_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "complete_contexts": valid,
            "mutations_rejected": rejected,
        },
    )
    print(
        f"PASS {expected} complete mHC pre/post contexts; four causality mutations rejected"
    )


if __name__ == "__main__":
    main()
