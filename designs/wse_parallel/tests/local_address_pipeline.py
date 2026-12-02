"""Execute identical native images with distinct data in declared private SRAMs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import struct
import time


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def build(references, physical_cores, output):
    assert len(references) == len(physical_cores) and len(references) >= 2
    assert len(set(physical_cores)) == len(physical_cores)
    images = {sha(p / "core0/kernel.elf") for p in references}
    image = (references[0] / "core0/kernel.elf").read_bytes()
    assert image[:6] == b"\x7fELF\x02\x01", "requires little-endian ELF64"
    entry = struct.unpack_from("<Q", image, 24)[0]
    assert len(images) == 1, "multicore test requires the exact same ELF bytes"
    assert len({sha(p / "core0/expected.bin") for p in references}) > 1
    bundle = output / "bundle"
    bundle.mkdir()
    regions, routes, schedule, checks, records = [], [], [], [], []
    max_end = 0
    for core, (reference, physical) in enumerate(
        zip(references, physical_cores, strict=True)
    ):
        assert 0 <= physical < 1088
        manifest = json.loads((reference / "manifest.json").read_text())
        for name, digest in manifest["file_sha256"].items():
            assert sha(reference / name) == digest
        assert (reference / "schedule.tsv").read_text().split() == ["1", "0"]
        target = bundle / f"core{core}"
        # Hard links are immutable inputs; address_map.tsv is a new file only.
        shutil.copytree(reference / "core0", target, copy_function=os.link)
        card, within = divmod(physical, 136)
        die, local_core = divmod(within, 34)
        router = card * 160 + die * 40 + local_core
        physical_base = (1 << 32) + physical * 100_000_000
        aliases = []
        for line in (reference / "regions.tsv").read_text().splitlines():
            begin, size, node, tier = line.split()
            begin, size = int(begin), int(size)
            assert (node, tier) == ("0", "sram")
            assert begin + size <= 100_000_000
            aliases.append(f"{begin} {size} {physical_base + begin} private\n")
            regions.append(f"{physical_base + begin} {size} {router} sram\n")
            max_end = max(max_end, physical_base + begin + size)
        aliases += ["268472320 4 268472320 shared\n", "268476416 8 268476416 control\n"]
        offset = core * 1000
        (target / "address_map.tsv").write_text(
            f"operation_offset {offset}\n" + "".join(aliases)
        )
        routes.append(f"{core} {router}\n")
        schedule.append(f"{offset + 1} {core}\n")
        address = int((target / "output_address.txt").read_text())
        expected = f"expected-core{core}.bin"
        shutil.copy2(target / "expected.bin", bundle / expected)
        checks.append(f"{offset + 1} {physical_base + address} {expected}\n")
        records.append(
            {
                "logical_core": core,
                "code_entry": entry,
                "code_bytes": int((target / "code_size.txt").read_text()),
                "physical_core": physical,
                "card": card,
                "die": die,
                "router": router,
                "private_physical_base": physical_base,
                "reference": str(reference.resolve()),
                "reference_manifest_sha256": sha(reference / "manifest.json"),
                "expected_sha256": sha(target / "expected.bin"),
            }
        )
    (bundle / "regions.tsv").write_text("".join(regions))
    (bundle / "core_routes.tsv").write_text("".join(routes))
    (bundle / "schedule.tsv").write_text("".join(schedule))
    (bundle / "decision_checks.tsv").write_text("".join(checks))
    (bundle / "topology.txt").write_text("wse8-line-comb-v1\n")
    (bundle / "runtime.txt").write_text(
        "scope identical_image_private_sram\nmax_cycles 40000000\ntick_limit 1600000001\n"
    )
    alignment = 64 << 20
    (bundle / "backing_bytes.txt").write_text(
        f"{(max_end + alignment - 1) // alignment * alignment}\n"
    )
    write(
        bundle / "manifest.json",
        {
            "schema_version": "wse-private-address-native-1",
            "cores": records,
            "elf_sha256": next(iter(images)),
            "address_decode": "explicit fixed private ranges; no additional MMU timing; control operation IDs mapped separately; shared addresses declared identity",
            "file_sha256": {
                str(p.relative_to(bundle)): sha(p)
                for p in sorted(bundle.rglob("*"))
                if p.is_file()
            },
        },
    )
    return bundle, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--physical-core", type=int, action="append", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    bundle, records = build(args.reference, args.physical_core, args.output)
    command = [
        str(args.binary.resolve()),
        str(bundle.resolve()),
        str((args.output / "execution").resolve()),
        "660",
        str(args.workers),
        str(len(records)),
        "event",
    ]
    begin = time.perf_counter()
    with (args.output / "run.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - begin
    summary = json.loads((args.output / "execution.summary.json").read_text())
    assert summary["numeric_equal"] and summary["drained"] and summary["stop_code"] == 0
    assert summary["sent"] == summary["received"] and summary["runtime_pv_writes"] == 0
    assert len(summary["cores"]) == len(records)
    outputs = []
    for r, stats in zip(records, summary["cores"], strict=True):
        index = r["logical_core"]
        assert (
            stats["id"] == index and stats["retired_insts"] and stats["retired_blocks"]
        )
        actual = args.output / f"execution.core{index}.output.bin"
        assert sha(actual) == r["expected_sha256"]
        outputs.append(sha(actual))
    assert len(set(outputs)) > 1, "test data must expose accidental SRAM aliasing"
    # Trace addresses must be physical and local to the declared requester.
    seen, code_reads = set(), set()
    with (args.output / "execution.events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] != "sram_complete" or event["storage_tier"] != "sram":
                continue
            r = records[event["src_id"]]
            assert event["resource_router"] == r["router"]
            if event["address"] == 0x10009000:
                assert event["bytes"] == 4 and not event["is_read"]
                continue  # Explicit shared finisher register, outside private SRAM.
            assert (
                r["private_physical_base"]
                <= event["address"]
                < r["private_physical_base"] + 100_000_000
            )
            logical = event["address"] - r["private_physical_base"]
            if r["code_entry"] <= logical < r["code_entry"] + r["code_bytes"]:
                assert event["is_read"] and logical + event["bytes"] <= (
                    r["code_entry"] + (r["code_bytes"] + 63) // 64 * 64
                )
                code_reads.add(event["src_id"])
            seen.add(event["src_id"])
    assert seen == code_reads == set(range(len(records)))
    write(
        args.output / "validation.json",
        {
            "passed": True,
            "scope": "same exact ELF with different nonzero data and independent private SRAM on physical WSE cores; fixed address decode adds no model latency",
            "native_command": command,
            "host_process_seconds": elapsed,
            "probe_sha256": sha(args.binary),
            "bundle_sha256": sha(bundle / "manifest.json"),
            "summary": summary,
            "cores": records,
            "output_sha256": outputs,
            "test_sha256": sha(Path(__file__)),
        },
    )
    print(
        f"PASS same ELF on physical cores {args.physical_core}; distinct outputs and local physical addresses"
    )


if __name__ == "__main__":
    main()
