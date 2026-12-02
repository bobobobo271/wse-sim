"""Place the same two-shard ELF pair on equal-distance shared/split SRAM ports."""

import argparse
import json
import os
from pathlib import Path
import shutil

from artifact_io import digest
from physical_placement import mapped_tensors


def prepare(source, output):
    names = ("regions.tsv", "core_routes.tsv", "workload.json")
    manifest = json.loads((source / "hashes.json").read_text())
    if any(digest(source / name) != manifest[name] for name in manifest):
        raise ValueError("native bundle hash mismatch")
    if (source / "core_routes.tsv").read_text().split() != ["0", "0", "1", "1"]:
        raise ValueError("expected the original adjacent two-core bundle")
    workload = json.loads((source / "workload.json").read_text())
    code = workload["code_start"]
    regions = []
    for line in (source / "regions.tsv").read_text().splitlines():
        a, n, r, tier = line.split()
        regions.append((int(a), int(n), int(r), tier))
    for label, second_port in (("shared", 1), ("split", 3)):
        dest = output / label / "bundle"
        shutil.copytree(
            source,
            dest,
            copy_function=os.link,
            ignore=shutil.ignore_patterns(*names, "hashes.json"),
        )
        # Cores run at 0 and 2, with each hot tensor range one hop away.
        placement = []
        for address, size, router, tier in regions:
            if tier == "sram":
                if router not in (0, 1):
                    raise ValueError("unexpected SRAM spill in the native input")
                if address >= code:
                    router *= 2
                else:
                    router = 1 if router == 0 else second_port
            placement.append((address, size, router, tier))
        (dest / "core_routes.tsv").write_text("0 0\n1 2\n")
        (dest / "regions.tsv").write_text(
            "".join(f"{a} {n} {r} {t}\n" for a, n, r, t in placement)
        )
        (dest / "workload.json").write_text(
            json.dumps(
                {
                    **workload,
                    "tensors": mapped_tensors(workload["tensors"], placement),
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        hashes = {**manifest, **{name: digest(dest / name) for name in names}}
        (dest / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
