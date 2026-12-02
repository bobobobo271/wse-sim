"""Check publication, traffic and capacity after enabling native mHC phases."""

import argparse
from collections import Counter
from math import ceil
from pathlib import Path

from fast_runtime.driver import sha, write
from fast_runtime.fabric import route
from local_fused_probe import read


def check(before, after, inventory_dir, pair_dir):
    old = read(before / "summary.json")
    result = read(after / "summary.json")
    bundle = after / "bundle"
    plan = read(bundle / "plan.json")
    expected_tokens = plan["batch_size"] * plan["decode_steps"]
    for name in ("decisions.json", "model_spec.json"):
        assert sha(bundle / name) == sha(before / "bundle" / name)

    def tokens(summary):
        return {(r["request"], r["step"]): r["token"] for r in summary["output_tokens"]}

    assert result["drained"] and tokens(result) == tokens(old)
    assert len(tokens(result)) == len(result["output_tokens"]) == expected_tokens
    assert result["traffic"]["hbm_service_bytes"] == old["traffic"]["hbm_service_bytes"]

    byte_delta = Counter()
    new_flows = Counter()
    flit = plan["hardware"]["flit"]
    for op in plan["operations"]:
        if op["kind"] != "noc" or not op["name"].endswith(
            (
                ".gamma_delivery",
                ".coefficients.activation_multicast",
                ".coefficients.delivery",
            )
        ):
            continue
        new_flows[op["name"].rsplit(".", 1)[-1]] += 1
        destinations = op["destinations"] if "destinations" in op else [op["dst"]]
        tree = {edge for dst in destinations for edge in route(op["src"], dst)}
        byte_delta["network_payload_bytes"] += op["bytes"]
        byte_delta["received_payload_bytes"] += len(destinations) * op["bytes"]
        byte_delta["network_edge_wire_bytes"] += (
            len(tree) * ceil(op["bytes"] / flit["payload_bytes"]) * flit["wire_bytes"]
        )
    assert (
        new_flows["gamma_delivery"]
        == new_flows["activation_multicast"]
        == 80 * expected_tokens
    )
    assert all(
        result["traffic"][k] - old["traffic"][k] == v for k, v in byte_delta.items()
    )

    events = {e["id"]: e for e in read(after / "timed_trace.json")["events"]}
    checked = Counter()
    for event in events.values():
        name = event["name"]
        expected = (
            "coefficients.shard.sram_write"
            if name.endswith(".coefficients.delivery")
            else (
                "post.sram_write"
                if name in {"mhc.attention.post.ready", "mhc.ffn.post.ready"}
                else None
            )
        )
        if expected is None:
            continue
        (producer_id,) = event["deps"]
        producer = events.get(producer_id)
        if producer is None:
            continue  # The summary only retains selected layers.
        assert producer["name"].endswith(expected)
        assert producer["end_tick"] <= event["start_tick"]
        checked[expected] += 1
    assert checked.keys() == {"coefficients.shard.sram_write", "post.sram_write"}

    cap = read(bundle / "memory_report.json")
    sram = max(row["total_proposed_bytes"] for row in cap["per_core"])
    temporary = max(result["staging_peak_per_core_bytes"].values())
    hbm = max(row["hbm_proposed_bytes"] for row in cap["per_card"])
    assert cap["all_static_budgets_fit"] and sram <= 100_000_000
    assert temporary <= 8_000_000 and hbm <= 128_000_000_000

    inventory = read(inventory_dir / "operator_inventory.json")
    paired = read(pair_dir / "owner_core_accuracy.json")
    manifest = sha(bundle / "index.sha256.json")
    assert (
        manifest
        == inventory["source_manifest_sha256"]
        == paired["source_manifest_sha256"]
    )
    rows = [
        row
        for row in inventory["stage_configurations"]
        if row["config"]["operation"]["kind"] == "mhc_stream"
    ]
    assert all(row["status"] == "passed" for row in rows)
    assert paired["mhc_physical_lane_occurrences"] == {
        "mhc-pre": 80 * expected_tokens,
        "mhc-post": 80 * expected_tokens,
        "mhc-coeff-rms": 80 * expected_tokens,
        "mhc-coeff-shard": 1920 * expected_tokens,
    }
    return {
        "model_ms": result["model_time_ns"] / 1e6,
        "previous_model_ms": old["model_time_ns"] / 1e6,
        "output_tokens": expected_tokens,
        "tokens_per_model_second": result["tokens_per_model_second"],
        "host_seconds": read(after / "all_timing.json"),
        "new_noc_flows": dict(new_flows),
        "new_noc_bytes": dict(byte_delta),
        "checked_trace_dependencies": dict(checked),
        "peak_static_sram_per_core_bytes": sram,
        "peak_temporary_sram_per_core_bytes": temporary,
        "peak_hbm_per_card_bytes": hbm,
        "plan_sha256_manifest": manifest,
        "new_paired_mhc_stage_configurations": len(rows),
        "mhc_worst_absolute_relative_error": max(
            abs(row["relative_error"]) for row in rows
        ),
        "stage_status": inventory["stage_status_counts"],
        "composite_status": inventory["composite_status_counts"],
        "all_core_accuracy_pass": inventory["passed"],
        "all_core_host_speedup": inventory["overall_paired_core_host_speedup"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    args = parser.parse_args()
    baseline, current = args.baseline, args.current
    result = {
        case: check(
            baseline / f"{case}-final",
            current / f"{case}-sealed",
            current / f"inventory-{case}",
            current / f"owner-{case}",
        )
        for case in ("b1", "b8")
    }
    for name in ("summary.json", "timed_trace.json"):
        assert sha(current / "b1-sealed" / name) == sha(current / "b1-replay" / name)
    functional = read(
        current / "b8-functional/bundle/functional/functional_validation.json"
    )
    assert functional["passed"] and functional["layer_observations"] == 960
    result["reduced_functional"] = functional
    write(current / "regression_summary.json", result)
    print(
        "PASS mHC placement, result visibility, traffic, SRAM/HBM capacity and separate replay"
    )


if __name__ == "__main__":
    main()
