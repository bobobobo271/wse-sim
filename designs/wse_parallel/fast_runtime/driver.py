"""Bundle-only simulation entry point; export and calibration are separate."""

import gc
import hashlib
import json
import platform
import resource
import statistics
import sys
import time
import tempfile
from copy import copy
from pathlib import Path

from .engine import simulate
from .render import render
from .record import record, coverage


def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(bundle):
    write(
        bundle / "index.sha256.json",
        {
            str(p.relative_to(bundle)): sha(p)
            for p in sorted(bundle.rglob("*"))
            if p.is_file() and p.name != "index.sha256.json"
        },
    )


def load(bundle):
    manifest = json.loads((bundle / "index.sha256.json").read_text())
    if "plan.json" not in manifest:
        raise ValueError("missing plan hash")
    for name, expected in manifest.items():
        p = (bundle / name).resolve()
        if not p.is_relative_to(bundle.resolve()) or sha(p) != expected:
            raise ValueError("bundle hash mismatch: " + name)
    return json.loads((bundle / "plan.json").read_text())


def verify(plan, summary, events):
    ops = plan["operations"]
    if (
        not summary["drained"]
        or summary["op_count"] != len(ops)
        or summary["model_ticks"] <= 0
    ):
        raise ValueError("incomplete execution")
    ids = {o["id"] for o in ops}
    if len(ids) != len(ops):
        raise ValueError("duplicate operation ID")
    expected = {
        (op["request"], op["step"], op["id"], op["token"])
        for op in ops
        if op["name"] == "token.select"
    }
    observed = summary["output_tokens"]
    if (
        len(observed) != len(expected)
        or {(v["request"], v["step"], v["op_id"], v["token"]) for v in observed}
        != expected
        or any(not 0 <= v["visible_tick"] <= summary["model_ticks"] for v in observed)
    ):
        raise ValueError("missing, duplicate or wrong visible token")
    budget = plan["hardware"]["memory_plan"]["per_core_staging_bytes"]
    if max(summary.get("staging_peak_per_core_bytes", {}).values(), default=0) > budget:
        raise ValueError("expert staging exceeds reserved per-core bytes")
    code_budget = plan["hardware"]["memory_plan"].get("per_core_code_image_bytes", 0)
    workspace_budget = plan["hardware"]["memory_plan"].get(
        "per_core_workspace_bytes", 0
    )
    if (
        max(summary.get("workspace_peak_per_core_bytes", {}).values(), default=0)
        > workspace_budget
    ):
        raise ValueError("persistent workspace exceeds reserved per-core bytes")
    if "persistent_state" in summary and not summary["persistent_state"]["drained"]:
        raise ValueError("persistent workspace still has live leases or accesses")
    if (
        max(summary.get("code_peak_per_core_bytes", {}).values(), default=0)
        > code_budget
    ):
        raise ValueError("code residency exceeds reserved per-core image bytes")
    if (
        max(summary.get("code_transfer_peak_slots_per_card", {}).values(), default=0)
        > 1
    ):
        raise ValueError("more than one code transfer owns a card loader")
    by = {e["id"]: e for e in events}
    if len(by) != len(events):
        raise ValueError("duplicate trace event ID")
    for e in events:
        if (
            e["id"] not in ids
            or not 0
            <= e["ready_tick"]
            <= e["start_tick"]
            <= e["end_tick"]
            <= summary["model_ticks"]
        ):
            raise ValueError("invalid operation or interval")
        for d in e["deps"]:
            if d not in ids or (d in by and by[d]["end_tick"] > e["start_tick"]):
                raise ValueError("consumed future or unknown output")
    return {
        "completed_operations": summary["op_count"],
        "checked_output_tokens": len(expected),
        "retained_intervals": len(events),
        "model_ticks": summary["model_ticks"],
    }


def benchmark(out, plan, fidelity, level):
    from .suite import cases

    report = {}
    for name, case in cases(plan):
        measurements = []
        for _i in range(4):
            start = time.perf_counter()
            s, events = simulate(case, fidelity=fidelity, trace_level=level)
            record(case, s, events, level)
            measurements.append(time.perf_counter() - start)
        report[name] = {
            "warmup_seconds": measurements[0],
            "samples_seconds": measurements[1:],
            "median_seconds": statistics.median(measurements[1:]),
            "model_ticks": s["model_ticks"],
            "event_count": s["event_count"],
            "cost_cache_hits": s["cache_hits"],
            "cost_cache_misses": s["cache_misses"],
            "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        }
    write(
        out / "speedup_report.json",
        {
            "cases": report,
            "full_reference_seconds": None,
            "full_speedup": None,
            "suite_reference_seconds": None,
            "repeat_policy": "1 warmup + 3 timed runs, same process serially; RSS high water for process",
            "trace_level": level,
        },
    )


def performance_report(bundle, plan, summary, timing):
    values = json.loads((bundle / "memory_report.json").read_text())
    tokens = summary["output_tokens"]
    duration = summary["model_ticks"]
    request_ticks = {}
    for row in tokens:
        request_ticks.setdefault(row["request"], []).append(row["visible_tick"])
    gaps = [
        b - a
        for ticks in request_ticks.values()
        for a, b in zip(ticks[:-1], ticks[1:], strict=True)
    ]
    return {
        "schema_version": "wse-performance-prediction-1",
        "model_revision": plan["model_revision"],
        "shape_scope": plan["scope"],
        "decision_mode": plan["value_mode"],
        "batch_size": plan["batch_size"],
        "initial_context_len": plan["context_len"],
        "decode_steps": plan["decode_steps"],
        "prediction": {
            "measurement_boundary": "steady-state decode; initial state already loaded; no prefill or external host IO",
            "model_ticks": duration,
            "elapsed_ms": duration / 66e6,
            "output_tokens": len(tokens),
            "system_tokens_per_second": len(tokens) * 66e9 / duration,
            "request_token_visible_ms": {
                str(request): [t / 66e6 for t in times]
                for request, times in sorted(request_ticks.items())
            },
            "mean_request_inter_token_ms": (
                statistics.mean(gaps) / 66e6 if gaps else None
            ),
            "physical_traffic_bytes": summary["traffic"],
        },
        "measured_host_seconds_this_invocation": timing,
        "capacity": {
            "scope": "static checkpoint placement, including reserved buffers",
            "all_static_budgets_fit": values["all_static_budgets_fit"],
            "max_card_hbm_bytes": max(
                v["hbm_proposed_bytes"] for v in values["per_card"]
            ),
            "max_core_sram_bytes": max(
                v["total_proposed_bytes"] for v in values["per_core"]
            ),
        },
        "artifacts": {
            "workload_manifest_sha256": sha(bundle / "index.sha256.json"),
            "wse_parameters_sha256": (
                sha(bundle / "wse_parameters.json")
                if (bundle / "wse_parameters.json").is_file()
                else None
            ),
            "bundle_files": [
                "memory_report.json",
                "hardware.json",
                "wse_parameters.json",
            ],
            "resources": "summary.json",
            "timed_trace": "timed_trace.json",
            "coverage": "costmodel_coverage.json",
        },
        "validation_scope": {
            "system": "behavioral event-cost model with explicit WSE contention, queueing, synchronization and capacity; times are predictions under the sealed parameter set",
            "core": "separate offline same-workload SSM kernel calibration and sampled comparison; this invocation has no SSM timing ratio",
        },
        "mhc_code_residency": (
            {
                "model": plan["mhc_code_residency"]["model"],
                "coverage": plan["mhc_code_residency"]["coverage"],
                "all_core_programs_covered": False,
                "workspace_peak_per_core_bytes": summary[
                    "workspace_peak_per_core_bytes"
                ],
                "persistent_state": summary["persistent_state"],
            }
            if plan.get("mhc_code_residency")
            else None
        ),
        "code_residency": (
            {
                "model": plan["engram_code_residency"]["model"],
                "coverage": plan["engram_code_residency"]["coverage"],
                "all_core_programs_covered": False,
            }
            if plan.get("engram_code_residency")
            else None
        ),
        "dense_code_residency": (
            {
                "model": plan["dense_code_residency"]["model"],
                "coverage": plan["dense_code_residency"]["coverage"],
                "all_core_programs_covered": False,
            }
            if plan.get("dense_code_residency")
            else None
        ),
        "mhc_owner_code_residency": (
            {
                "model": plan["mhc_owner_code_residency"]["model"],
                "coverage": plan["mhc_owner_code_residency"]["coverage"],
                "all_core_programs_covered": False,
            }
            if plan.get("mhc_owner_code_residency")
            else None
        ),
        "owner_code_residency": (
            {
                "model": plan["owner_code_residency"]["model"],
                "coverage": plan["owner_code_residency"]["coverage"],
                "all_core_programs_covered": False,
            }
            if plan.get("owner_code_residency")
            else None
        ),
    }


def execute(args):
    # Expanded plans and scheduler records are acyclic JSON-like containers.
    # Reference counting still frees them; repeatedly tracing this live graph
    # for cycles dominates large runs. Restore the caller's GC policy on exit.
    enabled = gc.isenabled()
    gc.disable()
    try:
        return _execute(args)
    finally:
        if enabled:
            gc.enable()


def _execute(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bundle = (args.bundle or out / "bundle").resolve()
    clock = time.perf_counter
    begin = clock()
    timing = {}
    if args.stage in {"build", "all"}:
        from . import engine

        write(
            out / "fast_build.json",
            {
                "python": sys.version,
                "host": platform.platform(),
                "sources": {
                    f.name: sha(f) for f in Path(engine.__file__).parent.glob("*.py")
                },
            },
        )
    if args.stage in {"export", "all", "capacity"}:
        from .plan import export

        if bundle.exists() and any(bundle.iterdir()):
            raise ValueError(f"export requires a fresh bundle directory: {bundle}")
        if args.batch_size < 1 or args.context_len < 0 or args.decode_steps < 1:
            raise ValueError("invalid workload size")
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=bundle.parent, prefix=".fast-export-"
        ) as tmp:
            staging = Path(tmp) / "bundle"
            staging.mkdir()
            settings = copy(args)
            if args.value_mode == "functional" and args.stage != "capacity":
                sys.path.insert(0, str(args.deps_root / "pypto/python"))
                from .functional import generate

                provider_dir = staging / "functional"
                t = clock()
                generate(
                    provider_dir,
                    args.batch_size,
                    args.decode_steps,
                    args.context_len,
                    args.seed,
                )
                timing["functional_seconds_within_prepare"] = clock() - t
                settings.decision_bundle = provider_dir
            export(staging, settings)
            seal(staging)
            staging.replace(bundle)
        timing["prepare_seconds"] = clock() - begin
    if args.stage in {"simulate", "verify", "all", "benchmark"}:
        t = clock()
        plan = load(bundle)
        timing["load_seconds"] = clock() - t
    if args.stage in {"simulate", "all"}:
        t = clock()
        summary, events = simulate(
            plan,
            fidelity=args.fidelity,
            trace_level=args.trace_level,
            stream_summary=args.trace_level == "summary",
        )
        trace = record(plan, summary, events, args.trace_level)
        timing["sim_seconds"] = clock() - t
        write(out / "summary.json", summary)
        write(out / "timed_trace.json", trace)
        write(out / "costmodel_coverage.json", coverage(plan))
        write(out / "validation.json", verify(plan, summary, events))
        write(
            out / "simulation_identity.json",
            {
                "bundle_manifest_sha256": sha(bundle / "index.sha256.json"),
                "fidelity": args.fidelity,
                "trace_level": args.trace_level,
            },
        )
        del events, trace
    if args.stage in {"verify", "all"}:
        from .plan_validation import inspect

        write(out / "plan_validation.json", inspect(bundle, plan=plan))
    if args.stage == "verify":
        ident = json.loads((out / "simulation_identity.json").read_text())
        if ident["bundle_manifest_sha256"] != sha(bundle / "index.sha256.json"):
            raise ValueError("execution and bundle identities differ")
        write(
            out / "validation.json",
            verify(
                plan,
                json.loads((out / "summary.json").read_text()),
                json.loads((out / "timed_trace.json").read_text())["events"],
            ),
        )
    if args.stage == "render" or (args.stage == "all" and args.trace_level != "none"):
        t = clock()
        render(out)
        timing["render_seconds"] = clock() - t
    if args.stage == "benchmark":
        benchmark(out, plan, args.fidelity, args.trace_level)
    if args.stage not in {
        "build",
        "export",
        "simulate",
        "render",
        "verify",
        "all",
        "benchmark",
        "capacity",
    }:
        raise ValueError("unsupported fast stage")
    timing["total_seconds"] = clock() - begin
    write(out / (args.stage + "_timing.json"), timing)
    if args.stage in {"simulate", "all"}:
        write(
            out / "performance_report.json",
            performance_report(bundle, plan, summary, timing),
        )
