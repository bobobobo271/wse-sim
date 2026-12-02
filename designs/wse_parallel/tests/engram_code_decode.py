"""Controlled whole-decode comparison before/after explicit code admission."""

import argparse
from copy import copy
import gc
import hashlib
from itertools import islice
import json
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime.driver import load, sha, write


def read(path):
    return json.loads(path.read_text())


def operation_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old_bundle, new_bundle = (path / "bundle" for path in (args.baseline, args.actual))
    for name in ("decisions.json", "model_spec.json", "ir_catalog.json"):
        if sha(old_bundle / name) != sha(new_bundle / name):
            raise ValueError(f"control variable changed: {name}")
    baseline = load(old_bundle)
    original_count = len(baseline["operations"])
    original_digest = operation_digest(baseline["operations"])
    original_fields = {
        k: baseline[k]
        for k in ("cost_parameters", "cost_profile_version", "output_ids")
    }
    # Avoid retaining two multi-GB plans together merely for comparison.
    del baseline
    actual = load(new_bundle)
    policies = {
        family: actual[f"{family}_code_residency"]
        for family in ("engram", "dense", "owner", "mhc", "mhc_owner")
        if actual.get(f"{family}_code_residency")
    }
    redirects = {
        row["ready" if family == "engram" else "transfer_release"]: row["acquire"]
        for family, policy in policies.items()
        if family != "mhc"
        for row in policy["contexts"]
    }
    mhc_gates = {r["ready"] for r in policies.get("mhc", {}).get("contexts", [])}
    assert original_count == min(
        p["original_operation_count"] for p in policies.values()
    )

    def normalized_rows(rows):
        for current in islice(rows, original_count):
            current = copy(current)
            current.pop("allocation_claims", None)
            current.pop("code_ready_op", None)
            current.pop("persistent_accesses", None)
            current["deps"] = [
                redirects.get(parent, parent)
                for parent in current["deps"]
                if parent not in mhc_gates
            ]
            yield current

    if operation_digest(normalized_rows(actual["operations"])) != original_digest:
        raise ValueError(
            "original operation projection differs beyond declared code/state changes"
        )
    assert all(actual[k] == value for k, value in original_fields.items())
    del actual

    inventory = read(args.inventory)
    if inventory["source_manifest_sha256"] != sha(old_bundle / "index.sha256.json"):
        raise ValueError("paired inventory belongs to another baseline")
    plan, stages, composites = all_cases(new_bundle)
    prior_stages = {r["case_id"]: r for r in inventory["stage_configurations"]}
    prior_composites = {r["case_id"]: r for r in inventory["composite_configurations"]}
    assert stages.keys() == prior_stages.keys()
    assert composites.keys() == prior_composites.keys()
    for key, stage in stages.items():
        assert stage["config"] == prior_stages[key]["config"]
        assert stage["occurrences"] == prior_stages[key]["occurrences"]
        assert prior_stages[key]["status"] == "passed"
    for key, composite in composites.items():
        assert (
            composite["ordered_stage_configs"]
            == prior_composites[key]["ordered_stage_configs"]
        )
        assert composite["occurrences"] == prior_composites[key]["occurrences"]
        assert prior_composites[key]["status"] == "passed"
    del plan, stages, composites

    before, after = (
        read(path / "summary.json") for path in (args.baseline, args.actual)
    )

    def tokens(rows):
        return [
            {key: value for key, value in row.items() if key != "visible_tick"}
            for row in rows
        ]

    assert tokens(before["output_tokens"]) == tokens(after["output_tokens"])
    assert after["drained"]
    byte_count = sum(p["expected_code_payload_bytes"] for p in policies.values())
    if any(f in policies for f in ("dense", "owner", "mhc", "mhc_owner")):
        assert all(v == 1 for v in after["code_transfer_peak_slots_per_card"].values())
    for resource in (
        "hbm_service_bytes",
        "sram_service_bytes",
        "network_payload_bytes",
    ):
        assert after["traffic"][resource] - before["traffic"][resource] == byte_count
        assert after["traffic"]["code_" + resource] == byte_count
    assert max(after["code_peak_per_core_bytes"].values()) == 3_200_000
    old_memory, new_memory = (
        read(path / "memory_report.json") for path in (old_bundle, new_bundle)
    )
    assert old_memory["per_core"] == new_memory["per_core"]
    assert new_memory["all_static_budgets_fit"]
    verification = read(args.actual / "plan_validation.json")
    assert (
        verification["layer_instances"]
        == 40 * new_memory["batch_size"] * new_memory["decode_steps"]
    )
    verified_bytes = sum(
        verification["code_residency" if f == "engram" else f"{f}_code_residency"][
            "code_payload_bytes"
        ]
        for f in policies
    )
    assert verified_bytes == byte_count
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(
        args.output,
        {
            "passed": True,
            "scope": "whole decode with explicit code admission; remaining program families still pending",
            "code_families": list(policies),
            "baseline_manifest_sha256": sha(old_bundle / "index.sha256.json"),
            "actual_manifest_sha256": sha(new_bundle / "index.sha256.json"),
            "reused_precision_inventory_sha256": sha(args.inventory),
            "stage_configurations_unchanged": len(prior_stages),
            "composite_configurations_unchanged": len(prior_composites),
            "all_original_operations_unchanged_except_code_gate": original_count,
            "canonical_original_operation_sha256": original_digest,
            "original_operation_comparison_exclusions": [
                "declared code gate dependencies",
                "allocation_claims",
                "code_ready_op",
                "persistent_accesses (checked separately by plan validator and runtime)",
            ],
            "original_model_ticks": before["model_ticks"],
            "new_model_ticks": after["model_ticks"],
            "latency_relative_change": after["model_ticks"] / before["model_ticks"] - 1,
            "added_code_bytes_each_of_hbm_noc_sram": byte_count,
            "sealed_decisions_and_token_values_unchanged": True,
            "per_core_capacity_table_unchanged": True,
            "all_code_residency_validated": False,
        },
    )
    print(
        f"PASS complete decode; {len(prior_stages)} stage and {len(prior_composites)} composite configurations unchanged"
    )


if __name__ == "__main__":
    enabled = gc.isenabled()
    gc.disable()
    try:
        main()
    finally:
        if enabled:
            gc.enable()
