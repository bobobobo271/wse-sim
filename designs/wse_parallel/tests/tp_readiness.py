"""Check resident TP dependencies and compare a bounded native SRAM protocol."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_runtime.costs import SSM_MODEL, div, round_power2  # noqa: E402
from fast_runtime.engine import simulate  # noqa: E402
from fast_runtime.tp import cyclic_runs  # noqa: E402

NOC = 33
CORE = 40


def run(ops, hardware=None):
    return simulate(
        {
            "operations": ops,
            "cost_parameters": {"core_model": SSM_MODEL},
            "hardware": hardware or {},
        },
        trace_level="detail",
    )


def contract():
    assert list(cyclic_runs(3, 135)) == [(0, 2, 1), (135, 1, 1)]
    assert list(cyclic_runs(1359, 80)) == [(0, 79, 10), (79, 1, 9), (80, 56, 10)]
    # The only difference between the plans is the storage port behind read B.
    # Two equivalent working lanes use 2048 bytes each. A third uses 512 bytes.
    # Bandwidth set to one byte/tick per port makes the service boundaries exact.
    for shared in (False, True):
        ops = [
            {
                "id": 0,
                "kind": "sram",
                "core": 1,
                "cores": 2,
                "bytes": 4096,
                "segments": 2,
            },
            {"id": 1, "kind": "sram", "core": 1 if shared else 3, "bytes": 512},
            {
                "id": 2,
                "kind": "gemm",
                "core": 1,
                "cores": 2,
                "shape": [16, 32, 32],
                "dtype": "bf16",
                "deps": [0],
                "tp_columns_per_core": 32,
            },
            {
                "id": 3,
                "kind": "gemm",
                "core": 3,
                "shape": [16, 32, 6],
                "dtype": "bf16",
                "deps": [1],
                "tp_columns_per_core": 6,
            },
            {"id": 4, "kind": "barrier", "deps": [2, 3]},
        ]
        summary, events = run(ops, {"sram_Bps_per_core": 66e9, "sram_first_ticks": 12})
        e = {row["id"]: row for row in events}
        assert summary["drained"] and summary["traffic"]["sram_service_bytes"] == 4608
        assert (e[0]["end_tick"], e[1]["end_tick"]) == (
            (2572, 1036) if shared else (2060, 524)
        )
        assert e[2]["start_tick"] == e[0]["end_tick"]
        assert e[3]["start_tick"] == e[1]["end_tick"]
        assert e[3]["end_tick"] < e[2]["end_tick"] == e[4]["start_tick"]
        assert e[2]["logical_work"] == 2 * 16 * 32 * 32
        assert e[3]["logical_work"] == 16 * 32 * 6


def reference_response_time(columns, ports, first_service_tick):
    """Batch terminal responses for the native BF16 K32/M16 diagnostic.

    Port holding includes the whole 128-byte request delay in the native SoC.
    Private ports have the bounded launch gaps seen on the K32 load. Shared
    ports with equal arrival/size use round-robin slots by router id. Only
    terminal response frames use the event fabric here.
    """
    beat = 128
    service = NOC * div(660 + div(beat * 66, 1000), NOC)
    queues = defaultdict(list)
    padded = [round_power2(n) for n in columns]
    requests = [div(32 * n * 2, beat) for n in padded]
    flow = []
    for i, port in enumerate(ports):
        queues[port].append(i)
    for port, core_ids in queues.items():
        if len(core_ids) > 1 and len({requests[i] for i in core_ids}) != 1:
            raise ValueError(
                "this native shared-port characterization uses equal bursts"
            )
        for order, core in enumerate(core_ids, 1):
            count = requests[core]
            if len(core_ids) == 1:
                # Legacy native launch gap, limited by three outstanding refills.
                slots = count + min(3, max(0, count - 14))
            else:
                slots = (count - 1) * len(core_ids) + order
            finish = first_service_tick + slots * service
            flow.append(
                {
                    "id": core,
                    "kind": "network",
                    "src": port,
                    "dst": core,
                    "bytes": beat,
                    "release_tick": finish + NOC,
                }
            )
    _, responses = run(flow)
    # Calibrated execution-unit preparation after the final B response for
    # the M16/K32 block, derived from the isolated single-core widths.
    starts = {
        row["id"]: CORE
        * (
            div(row["end_tick"], CORE)
            + (14 + padded[row["id"]] // 2 if padded[row["id"]] <= 32 else 74)
        )
        for row in responses
    }
    return starts


def native_comparison(input_dir, holdout=None):
    reference = json.loads((input_dir / "tp_accuracy.json").read_text())
    # Anchor the clock phase at the first B service in a fixed one-core control.
    # The B response or CUBE start/completion of comparisons is withheld.
    with (input_dir / "tp-n64-c1/execution.events.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["kind"] == "sram_queued" and 0x28000 <= row["address"] < 0x30000:
                anchor = row["start_tick"]
                break
        else:
            raise ValueError("native calibration anchor missing")
    rows = []
    supplemental = json.loads(holdout.read_text()) if holdout else []
    for label, fixture in [("previous", f) for f in reference] + [
        ("holdout", f) for f in supplemental
    ]:
        m, k, n = fixture["shape"]
        count = fixture["cores"]
        shared = fixture["shared_weight_port"]
        widths = [shard["columns"] for shard in fixture["shards"]]
        assert (m, k) == (16, 32) and sum(widths) == n
        starts = reference_response_time(
            widths, [0 if shared else i for i in range(count)], anchor
        )
        earliest = min(starts.values())
        ops = [
            {
                "id": i,
                "kind": "gemm",
                "core": i,
                "shape": [m, k, dims],
                "tp_columns_per_core": dims,
                "dtype": "bf16",
                "release_tick": starts[i] - earliest,
            }
            for i, dims in enumerate(widths)
        ]
        summary, events = run(ops)
        assert summary["drained"] and all(
            e["start_tick"] == e["ready_tick"] for e in events
        )
        native = fixture["synchronous_group_cost_vs_native_span"]["native_cycles"]
        predicted = summary["model_ticks"] / CORE
        rows.append(
            {
                "suite": label,
                "shape": fixture["shape"],
                "cores": count,
                "shared": shared,
                "columns": widths,
                "native_window_core_cycles": native,
                "model_window_core_cycles": predicted,
                "old_simultaneous_error": fixture[
                    "synchronous_group_cost_vs_native_span"
                ]["relative_error"],
                "modeled_readiness_error": (predicted - native) / native,
                "predicted_start_ticks": starts,
            }
        )
    return {
        "scope": "isolated native BF16 M16/K32 private ports or equal-size shared-port diagnostic; not used as the full-shape WSE SRAM model",
        "phase_anchor_ticks": anchor,
        "max_abs_relative_error": max(
            abs(row["modeled_readiness_error"]) for row in rows
        ),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    contract()
    result = native_comparison(args.native, args.holdout)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["rows"]:
        print(
            row["shape"],
            row["cores"],
            row["shared"],
            row["native_window_core_cycles"],
            row["model_window_core_cycles"],
            row["modeled_readiness_error"],
        )
    if result["max_abs_relative_error"] > 0.10:
        raise SystemExit("native SRAM/CUBE comparative window exceeds 10%")


if __name__ == "__main__":
    main()
