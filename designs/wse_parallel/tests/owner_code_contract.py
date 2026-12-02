"""Check complete owner code lifetimes and reject one early-input mutation."""

import argparse
import json
from pathlib import Path

from fast_runtime.driver import load, sha, write
from fast_runtime.owner_code import contexts, inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.bundle)
    memory = json.loads((args.bundle / "memory_report.json").read_text())
    valid = inspect(plan, memory)
    _, reserve, _, inputs = next(contexts(plan))
    original = inputs["deps"]
    inputs["deps"] = [reserve["id"]]
    try:
        inspect(plan, memory)
    except ValueError as error:
        rejected = str(error)
    else:
        raise AssertionError("input consumed code before visibility")
    finally:
        inputs["deps"] = original
    assert inspect(plan, memory) == valid
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(
        args.output,
        {
            "passed": True,
            "conditions": "sealed full decode plan; mutate only first owner program input dependency to its pre-load acquire, then restore",
            "bundle_sha256": sha(args.bundle / "index.sha256.json"),
            "complete_contexts": valid,
            "early_input_rejected": rejected,
        },
    )
    print(
        f"PASS {valid['covered_contexts']} complete owner contexts; early input rejected"
    )


if __name__ == "__main__":
    main()
