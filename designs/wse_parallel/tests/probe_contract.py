"""Representative required bundle rejection cases, with no simulator execution."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_decode import validate_bundle


def run(source, output):
    results = []
    for case in (
        "missing_elf",
        "unknown_opcode",
        "dangling_dependency",
        "precision",
        "address",
    ):
        with tempfile.TemporaryDirectory(prefix="wse-probe-contract-") as temp:
            root = Path(temp) / "bundle"
            shutil.copytree(source, root)
            if case == "missing_elf":
                (root / "core0/kernel.elf").rename(root / "core0/kernel.absent")
            elif case == "unknown_opcode":
                path = root / "core0/instructions.json"
                data = json.loads(path.read_text())
                data[0]["opcode"] = "OP_UNDECLARED"
                path.write_text(json.dumps(data))
            else:
                path = root / "workload.json"
                data = json.loads(path.read_text())
                if case == "dangling_dependency":
                    data["operations"][0]["dependencies"] = ["future:op"]
                elif case == "precision":
                    data["operations"][0]["storage_dtype"] = "FP16"
                else:
                    data["operations"][0]["output"]["address"] = 1 << 20
                path.write_text(json.dumps(data))
            if case != "missing_elf":
                manifest = root / "run.json"
                value = json.loads(manifest.read_text())
                value["files"][str(path.relative_to(root))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                manifest.write_text(json.dumps(value))
            try:
                validate_bundle(SimpleNamespace(bundle=root, output=root.parent))
            except (ValueError, FileNotFoundError) as error:
                results.append({"case": case, "rejected": True, "reason": str(error)})
            else:
                raise AssertionError(f"accepted invalid {case} bundle")
    output.write_text(
        json.dumps(
            {
                "passed": True,
                "scope": "restricted probe bundle validator",
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.bundle, args.output)
