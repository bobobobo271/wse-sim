"""Code residency for complete, SSM-paired single-core programs.

Inputs are explicit artifacts, not hard-coded local logs. No native process is
launched: the saved reference establishes the kernel body; this test checks the
additional loader, admission and release causality around that unchanged body.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from fast_runtime.code_residency import append_program
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--program", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    portfolio = json.loads(args.portfolio.read_text())
    catalog = json.loads(args.catalog.read_text())
    if catalog["portfolio_sha256"] != sha(args.portfolio) or len(args.program) != 2:
        raise ValueError("two complete programs from the catalog portfolio required")
    entries = {e["id"]: e for e in portfolio["entries"]}
    programs = {p["program_id"]: p for p in catalog["programs"]}
    selected = [entries[name] for name in args.program]
    base = deepcopy(selected[0]["windows"][0])
    base["operations"] = []
    base["hardware"]["memory_plan"]["per_core_code_image_bytes"] = 3_200_000
    launches, expected = [], []
    baseline = deepcopy(base)
    preceding = {}
    offset = 0
    for entry, core in zip([*selected, selected[0]], (0, 0, 34), strict=True):
        program = programs[entry["id"]]
        if len(entry["windows"]) != 1 or len(program["images"]) != 1:
            raise ValueError("this test requires single-core complete programs")
        image = catalog["images"][program["images"][0]["image"]]
        if sha(Path(image["reference_elf"])) != image["elf_sha256"]:
            raise ValueError("native code differs from catalog")
        window = entry["windows"][0]
        reference, _ = simulate(window, trace_level="full")
        if reference["model_ticks"] != entry["prediction_ticks"]:
            raise ValueError("intrinsic prediction differs from sealed accuracy")
        mapped = {
            op["id"]: len(baseline["operations"]) + i
            for i, op in enumerate(window["operations"])
        }
        for original in window["operations"]:
            op = deepcopy(original)
            op.update(
                id=mapped[op["id"]],
                deps=[mapped[p] for p in op.get("deps", ())] or preceding.get(core, []),
                card=0,
                core=core,
            )
            baseline["operations"].append(op)
        parents = {p for op in window["operations"] for p in op.get("deps", ())}
        preceding[core] = [mapped[p] for p in mapped.keys() - parents]
        launch = append_program(
            base,
            window["operations"],
            image=image,
            backing_offset=offset,
            card=0,
            core=core,
            staging_bytes=base["hardware"]["memory_plan"]["per_core_staging_bytes"],
        )
        launch["program_id"] = entry["id"]
        launches.append(launch)
        expected.append(reference["model_ticks"])
        offset += launch["transfer_bytes"]
    summary, events = simulate(base, trace_level="full")
    by_id = {row["id"]: row for row in events}
    for launch, ticks in zip(launches, expected, strict=True):
        first = by_id[launch["body"][0]]
        last = by_id[launch["body"][-1]]
        assert first["start_tick"] >= by_id[launch["visible"]]["end_tick"]
        assert by_id[launch["release"]]["start_tick"] == last["end_tick"]
        # The loader can change the phase of sampling onto a NoC edge by <1 cycle.
        assert abs(last["end_tick"] - first["start_tick"] - ticks) < 33
        for op_id in launch["body"]:
            assert by_id[op_id]["start_tick"] >= by_id[launch["visible"]]["end_tick"]
            assert by_id[op_id]["end_tick"] <= by_id[launch["release"]]["start_tick"]
            assert by_id[op_id]["code_image_sha256"] == launch["image"]
            assert by_id[op_id]["code_version"] == launch["acquire"]
    assert (
        by_id[launches[1]["acquire"]]["start_tick"]
        == by_id[launches[0]["release"]]["end_tick"]
    )
    assert (
        by_id[launches[2]["body"][0]]["start_tick"]
        < by_id[launches[0]["release"]]["end_tick"]
    )
    total_code = sum(row["transfer_bytes"] for row in launches)
    assert summary["traffic"]["hbm_service_bytes"] == total_code
    assert summary["traffic"]["network_payload_bytes"] == total_code
    assert all(
        value == 3_200_000 for value in summary["code_peak_per_core_bytes"].values()
    )
    baseline_summary, _ = simulate(baseline, trace_level="off")
    assert summary["model_ticks"] >= baseline_summary["model_ticks"]
    # A different image cannot reuse an already occupied HBM backing address.
    image = catalog["images"][programs[selected[1]["id"]]["images"][0]["image"]]
    if image["elf_sha256"] == launches[0]["image"]:
        raise ValueError("overlap control requires distinct code images")
    original_size = len(base["operations"])
    try:
        append_program(
            base,
            selected[1]["windows"][0]["operations"],
            image=image,
            backing_offset=0,
            card=0,
            core=1,
            staging_bytes=8_000_000,
        )
    except ValueError as error:
        assert "overlapping code images" in str(error)
    else:
        raise AssertionError("conflicting code placement accepted")
    assert len(base["operations"]) == original_size
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "plan.json", base)
    write(args.output / "events.json", events)
    write(args.output / "summary.json", summary)
    write(
        args.output / "validation.json",
        {
            "passed": True,
            "full_decode_residency_validated": False,
            "condition": "two complete programs on core 0 and one concurrent program on core 34; cold code loads; each holds full 3.2 MB code slot and 8 MB staging pool",
            "scope": "unchanged SSM-paired local timing bodies plus event-driven code lifecycle; no new native timing claim",
            "portfolio_sha256": sha(args.portfolio),
            "catalog_sha256": sha(args.catalog),
            "launches": launches,
            "local_prediction_ticks": expected,
            "code_transfer_bytes": total_code,
            "baseline_model_ticks": baseline_summary["model_ticks"],
            "code_resident_model_ticks": summary["model_ticks"],
            "model_latency_delta_ticks": summary["model_ticks"]
            - baseline_summary["model_ticks"],
        },
    )
    print(f"PASS {len(launches)} complete program lifetimes; code bytes {total_code}")


if __name__ == "__main__":
    main()
