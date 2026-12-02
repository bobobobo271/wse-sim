"""Compare normal and period-folded WSE with identical milestone reporting."""

import argparse
from pathlib import Path
import subprocess

from fast_accuracy import save, sha


def reference(binary, case, output):
    sample = {}
    canonical = None
    for mode in ("milestones", "fold"):
        text = subprocess.check_output(
            [str(binary), f"--{mode}"], input=case.read_text(), text=True
        )
        (output / f"{case.stem}.{mode}.stdout").write_text(text)
        rows = text.splitlines()
        marker, steps, skipped, folds, build, run = rows[-1].split()
        if marker != "work":
            raise ValueError("observer did not report host work")
        physical = rows[:-1]
        if canonical is None:
            canonical = physical
        elif physical != canonical:
            raise ValueError(f"network milestones or counters changed: {case}")
        sample[mode] = {
            "execution_steps": int(steps),
            "skipped_noc_cycles": int(skipped),
            "fold_count": int(folds),
            "build_seconds": float(build),
            "simulation_seconds": float(run),
        }
    archived = case.with_suffix(".stdout")
    if archived.exists():
        kept = ("edge ", "destination ", "retire ", "summary ")
        original = [s for s in archived.read_text().splitlines() if s.startswith(kept)]
        current = [s for s in canonical if s.startswith(kept)]
        if original != current:
            raise ValueError(f"native archive changed: {case}")
    model_cycles = int(canonical[-1].split()[1])
    return {
        "input_sha256": sha(case),
        "flow_milestones_sequences_and_counters_equal": True,
        "archived_reference_compared": archived.exists(),
        "model_cycles": model_cycles,
        "modes": sample,
        "folded_share_of_model_time": sample["fold"]["skipped_noc_cycles"]
        / model_cycles,
        "host_simulation_speedup": sample["milestones"]["simulation_seconds"]
        / sample["fold"]["simulation_seconds"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--case", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evidence = {
        "binary_sha256": sha(args.native),
        "cases": {
            case.stem: reference(args.native, case, args.output) for case in args.case
        },
    }
    save(args.output / "summary.json", evidence)


if __name__ == "__main__":
    main()
