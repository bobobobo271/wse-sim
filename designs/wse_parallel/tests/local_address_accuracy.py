"""Pair each relocated native core with its unchanged complete fast program."""

import argparse
import json
from pathlib import Path

from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate


def check(case, portfolio):
    validation = json.loads((case / "validation.json").read_text())
    assert validation["passed"]
    bundle = case / "bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert sha(bundle / "manifest.json") == validation["bundle_sha256"]
    for name, expected in manifest["file_sha256"].items():
        assert sha(bundle / name) == expected
    matches = [
        e
        for e in portfolio["entries"]
        if sha(Path(e["native_command"][1]) / "core0/kernel.elf")
        == manifest["elf_sha256"]
    ]
    assert len(matches) == 1, "requires one complete program, not a phase witness"
    reference = matches[0]
    assert len(reference["windows"]) == 1
    original = json.loads(
        Path(reference["native_command"][2] + ".core_config.json").read_text()
    )
    actual = json.loads((case / "execution.core_config.json").read_text())
    for key in ("frequency_hz", "boot", "overrides"):
        assert actual[key] == original[key], f"different core configuration: {key}"
    assert validation["native_command"][3] == reference["native_command"][3] == "660"
    # Each core has a separate SRAM service domain in this test. No network flow
    # is modeled independently: the native run contains all simultaneous cores.
    prediction, _ = simulate(reference["windows"][0], trace_level="off")
    predicted = prediction["model_ticks"]
    assert predicted == reference["prediction_ticks"]
    releases, commits, boundaries = {}, {}, {}
    with (case / "execution.events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            if e["kind"] == "op_release":
                assert e["src_id"] not in releases
                releases[e["src_id"]] = e
            elif e["kind"] == "op_complete":
                assert e["src_id"] not in commits
                commits[e["src_id"]] = e
    with (case / "execution.events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            if e["kind"] == "sram_complete":
                c = commits[e["src_id"]]
                if (
                    e["txn_id"] == c["txn_id"]
                    and releases[e["src_id"]]["tick"] < e["tick"] <= c["tick"]
                ):
                    assert e["address"] == 0x1000A004 and not e["is_read"]
                    assert e["bytes"] == 4
                    assert e["src_id"] not in boundaries
                    boundaries[e["src_id"]] = e["tick"] - e["start_tick"]
    rows = []
    for core in manifest["cores"]:
        i = core["logical_core"]
        assert sha(case / f"execution.core{i}.output.bin") == core["expected_sha256"]
        native = commits[i]["tick"] - releases[i]["tick"] - boundaries[i]
        error = abs(predicted - native) / native
        rows.append(
            {
                **core,
                "native_ticks": native,
                "predicted_ticks": predicted,
                "absolute_error_ticks": abs(predicted - native),
                "absolute_relative_error": error,
                "passed": error < 0.10,
            }
        )
    return {
        "case": str(case.resolve()),
        "validation_sha256": sha(case / "validation.json"),
        "portfolio_entry": reference["id"],
        "elf_sha256": manifest["elf_sha256"],
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, action="append", required=True)
    p.add_argument("--portfolio", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    portfolio = json.loads(a.portfolio.read_text())
    cases = [check(c, portfolio) for c in a.case]
    rows = [r for c in cases for r in c["rows"]]
    result = {
        "schema_version": "wse-native-private-address-accuracy-1",
        "boundary": "completed entry doorbell to completion doorbell, excluding the latter service; boot/finisher excluded; tick=1/66 ns",
        "control": "unchanged ELF, per-core configuration, first SRAM response 660 ticks; distinct nonzero inputs; no refit",
        "portfolio_sha256": sha(a.portfolio),
        "cases": cases,
        "max_absolute_relative_error": max(r["absolute_relative_error"] for r in rows),
        "passed": all(r["passed"] for r in rows),
    }
    write(a.output, result)
    assert result["passed"], "a complete core program exceeds 10 percent"
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
