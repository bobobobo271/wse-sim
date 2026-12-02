#!/usr/bin/env python3
"""Metadata-only contract: array chunk boundaries, relocation and malformed JSON.

No device time is generated. Identical 2,000 records exercise legacy pretty
format and compact spooling, with records crossing 64 KiB reader boundaries.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from artifact_io import InstructionSpool, read_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    with tempfile.TemporaryDirectory(prefix="wse-artifact-io-") as directory:
        path = Path(directory) / "instructions.json"
        rows = [
            {"pc": 4 * i, "op_id": "x" * 100, "word": "deadbeef"} for i in range(2000)
        ]
        for indent in (None, 2):
            path.write_text(json.dumps(rows, indent=indent))
            assert list(read_array(path)) == rows
            cases.append(f"legacy_indent_{indent}")
        spool = InstructionSpool()
        for row in rows:
            spool.append(row)
        spool.pc_delta = 4096
        spool.save(path)
        assert list(read_array(path)) == [dict(r, pc=r["pc"] + 4096) for r in rows]
        cases.append("relocation_4096")
        for malformed in ("[{},]", "[{}", "[{} {}]", "[]x", "{}"):
            path.write_text(malformed)
            try:
                list(read_array(path))
            except ValueError:
                cases.append("reject:" + malformed)
            else:
                raise AssertionError(malformed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"passed": True, "cases": cases}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
