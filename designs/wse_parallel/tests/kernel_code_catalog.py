"""Extract real native text footprints for a finite production code policy.

This records complete executable programs, including continuous compositions.
An individual image fitting the code slot is not proof of runtime residency.
"""

import argparse
import json
from pathlib import Path

from fast_runtime.driver import sha, write


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--derived-catalog", type=Path, action="append", default=[])
    args = parser.parse_args()
    portfolio = read(args.portfolio)
    cases, groups = {}, {}
    for path in args.inventory:
        if portfolio["inventory_sha256"].get(str(path.resolve())) != sha(path):
            raise ValueError("code catalog inventory differs from paired portfolio")
        data = read(path)
        cases.update((r["case_id"], r) for r in data["stage_configurations"])
        groups.update((r["case_id"], r) for r in data["composite_configurations"])
    images, programs = {}, []
    for entry in portfolio["entries"]:
        bundle = Path(entry["native_command"][1])
        manifest = bundle / "manifest.json"
        if sha(manifest) != entry["native_input_manifest_sha256"]:
            raise ValueError("reference manifest changed")
        metadata = read(manifest)
        files = metadata["file_sha256"]
        cores = entry["reference_summary"]["cores"]
        program_images = []
        for core in cores:
            directory = bundle / f"core{core['id']}"
            elf, source = directory / "kernel.elf", directory / "source.py"
            code_size = directory / "code_size.txt"
            # The multicore mHC image is partitioned from one sealed source.
            if metadata.get("schema_version") == "wse-mhc-continuous-composite-1":
                source = bundle.parent / "origin/source.py"
                expected_source = metadata["source_sha256"]
            else:
                expected_source = files.get(str(source.relative_to(bundle)))
            if sha(source) != expected_source:
                raise ValueError("native PyPTO source differs from its sealed hash")
            for path in (elf, code_size):
                key = str(path.relative_to(bundle))
                if files.get(key) != sha(path):
                    raise ValueError(f"unsealed native code input: {path}")
            digest = sha(elf)
            image = {
                "elf_sha256": digest,
                "source_sha256": sha(source),
                "text_bytes": int(code_size.read_text()),
                "reference_elf": str(elf),
            }
            if image["text_bytes"] <= 0:
                raise ValueError("empty code image")
            if digest in images and any(
                images[digest][key] != image[key]
                for key in ("source_sha256", "text_bytes")
            ):
                raise ValueError("same executable has inconsistent code metadata")
            images.setdefault(digest, image)
            program_images.append({"native_core": core["id"], "image": digest})
        programs.append(
            {
                "program_id": entry["id"],
                "native_manifest_sha256": sha(manifest),
                "images": program_images,
                "stage_ids": entry["stage_ids"],
                "composite_ids": entry["composite_ids"],
                "excluded_adapter_operations": entry["excluded_native_ops"],
            }
        )
    stage_ids = {cid for p in programs for cid in p["stage_ids"]}
    composite_ids = {cid for p in programs for cid in p["composite_ids"]}
    if stage_ids != cases.keys() or composite_ids != groups.keys():
        raise ValueError("code catalog missed a validated configuration")
    derived = {}
    program_by_id = {p["program_id"]: p for p in programs}
    for path in args.derived_catalog:
        catalog = read(path)
        if catalog["catalog_portfolio_sha256"] != sha(args.portfolio):
            raise ValueError("derived image catalog belongs to another portfolio")
        for key, row in catalog["images"].items():
            image = images[row["elf_sha256"]]
            program = program_by_id[row["program_id"]]
            if (
                any(image[k] != row[k] for k in ("source_sha256", "text_bytes"))
                or program["native_manifest_sha256"] != row["native_manifest_sha256"]
                or row["elf_sha256"] not in {i["image"] for i in program["images"]}
                or not any(
                    all(
                        cases[s]["config"]["operation"].get(k) == v
                        for k, v in row["operation_signature"].items()
                    )
                    for s in program["stage_ids"]
                )
            ):
                raise ValueError(f"derived image differs from native program: {key}")
        derived[str(path)] = {"sha256": sha(path), "images": len(catalog["images"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(
        args.output,
        {
            "schema_version": "wse-native-code-catalog-1",
            "portfolio_sha256": sha(args.portfolio),
            "scope": "offline text footprint and whole-program membership; production relocation and residency policy require separate validation",
            "images": images,
            "programs": programs,
            "stage_configurations": {
                cid: cases[cid]["config"] for cid in sorted(cases)
            },
            "composite_configurations": {
                cid: {k: groups[cid][k] for k in ("composite", "ordered_stage_configs")}
                for cid in sorted(groups)
            },
            "maximum_single_image_text_bytes": max(
                x["text_bytes"] for x in images.values()
            ),
            "sum_distinct_image_text_bytes": sum(
                x["text_bytes"] for x in images.values()
            ),
            "runtime_residency_validated": False,
            "validated_derived_catalogs": derived,
        },
    )
    print(
        f"sealed {len(programs)} programs, {len(images)} distinct ELF images, {len(cases)} stage configurations"
    )


if __name__ == "__main__":
    main()
