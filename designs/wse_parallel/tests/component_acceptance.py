"""Summarize verified offline core samples separately from WSE prediction."""

import argparse
import json
from pathlib import Path

from fast_runtime.driver import sha, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("core", "attention", "packed-recheck", "packed-host", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    sources = {
        key: {"path": str(getattr(args, key)), "sha256": sha(getattr(args, key))}
        for key in ("core", "attention", "packed_recheck", "packed_host")
    }
    core, attn, recheck, packed = (
        json.loads(getattr(args, key).read_text()) for key in sources
    )

    packed_rows = {row["case"]: row for row in recheck["rows"]}
    pairs = {}
    for row in packed:
        case = packed_rows.pop(row["case"])
        for key in ("matched_reference_model_ticks", "candidate_model_ticks"):
            if case[key] != row[key]:
                raise ValueError(
                    "current packed-model timing changed from the paired run"
                )
        if not row["paired_gate_pass"]:
            raise ValueError("invalid packed expert host reference")
        pairs[row["case"]] = {
            "scope": "one active core, identical frozen request demands, no release or completion times in the fast input",
            "absolute_timing_error": abs(row["signed_error"]),
            "native_host_seconds": row["median_native_seconds"],
            "fast_host_seconds": row["median_candidate_seconds"],
            "host_speed_ratio": row["speedup"],
            "native_host_samples": len(row["native_seconds_all_including_warmup"]) - 1,
        }
    if packed_rows or len(pairs) != 2:
        raise ValueError("missing packed expert pair")
    for label, key in (
        ("attention_D512_S129_10ns", "same_head_host_timing"),
        ("attention_D512_S129_20ns", "same_head_host_timing_20ns"),
    ):
        pairs[label] = attn[key]

    error_limit = 0.1
    min_speedup = 100
    tiled = core["tiled_cube"]
    held_out = attn["holdouts"]
    if (
        not core["pass"]
        or len(core["rows"]) != 32
        or not tiled
        or len(tiled["blocks"]) != 24
        or len(held_out) != 4
        or not recheck["pass"]
        or max(row["max_phase_error"] for row in held_out) >= error_limit
        or any(
            row["absolute_timing_error"] >= error_limit
            or row["host_speed_ratio"] < min_speedup
            for row in pairs.values()
        )
    ):
        raise ValueError("sampled core gate failed or incomplete")
    write(
        args.output,
        {
            "schema_version": "wse-core-sampled-acceptance-1",
            "scope": "offline SuperScalarModel comparisons only",
            "timing_error_limit_exclusive": error_limit,
            "host_speedup_minimum": min_speedup,
            "same_workload_pairs": pairs,
            "latency_only": {
                "isolated_gemm_vector_cases": len(core["rows"]),
                "isolated_max_error": core["max_calibrated_error"],
                "isolated_max_issue_span_error": core[
                    "max_calibrated_issue_span_error"
                ],
                "composed_cube_blocks": len(tiled["blocks"]),
                "composed_cube_error": abs(tiled["calibrated_error"]),
                "attention_holdouts": len(held_out),
                "attention_holdout_max_phase_error": max(
                    row["max_phase_error"] for row in held_out
                ),
            },
            "excluded_from_claim": [
                "analytical fallback and shapes outside calibrated profiles",
                "native SSM numerical execution on the fast timing path",
                "end-to-end eight-card speedup or timing comparison",
            ],
            "source_reports": sources,
        },
    )


if __name__ == "__main__":
    main()
