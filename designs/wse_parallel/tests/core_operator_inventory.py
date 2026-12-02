"""Inventory every actual kernel stage in a sealed full-shape workload."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shlex

from fast_runtime.costs import DEFAULT, predict
from fast_runtime.driver import load, sha, write

SYSTEM = frozenset(
    ("noc", "network", "su", "hbm", "sram", "barrier", "reserve", "release")
)
ROUTER_PHASE_MEMBERS = {
    "activation_fp32": (
        "input_read",
        "activation_transport",
        "activation_fp32",
        "activation_fp32_write",
    ),
    "expand_fp32": ("weight_bf16", "weight_transport", "expand_fp32", "fp32_write"),
    "panel": (
        "fp32_read",
        "panel_control",
        "panel",
        "panel_scratch",
        "panel_reduce",
        "panel_write",
    ),
    "logits": ("logits_sram", "logits"),
    "sqrt_softplus_bias": ("sqrt_softplus_bias_sram", "sqrt_softplus_bias"),
    "top6_normalize": ("top6_normalize_sram", "top6_normalize"),
}
IDENTITY = frozenset(
    (
        "id",
        "deps",
        "request",
        "step",
        "layer",
        "card",
        "core",
        "expert_id",
        "packed_projection",
        "buffer_id",
        "panel_index",
        "panel_output_offset_bytes",
        "output_buffer_id",
        "candidate_state_offset_bytes",
        "decision_ref",
        "token",
        # Runtime ownership/version checks do not change the native instruction
        # or SRAM service configuration. They remain in the sealed plan/trace
        # and are checked by the code/state validator and engine ledger.
        "persistent_accesses",
    )
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def identifier(config):
    return hashlib.sha256(canonical(config).encode()).hexdigest()[:20]


def all_cases(bundle):
    plan = load(bundle)
    if plan["scope"] != "full-shape":
        raise ValueError("inventory requires a full-shape decode bundle")
    path = bundle / "composites/bindings.json"
    composites = json.loads(path.read_text())["bindings"]
    catalog = json.loads((bundle / "ir_catalog.json").read_text())
    ops = plan["operations"]
    if any(op["id"] != i for i, op in enumerate(ops)):
        raise ValueError("inventory requires the bundle's contiguous operation IDs")
    by_id = ops
    successors = defaultdict(list)
    for op in ops:
        for parent in op["deps"]:
            # Only compute producers need successor lookup below. Indexing every
            # SRAM/network node adds millions of lists without adding coverage.
            if by_id[parent]["kind"] not in SYSTEM:
                successors[parent].append(op)
    cost_profile = {**DEFAULT, **plan["cost_parameters"]}
    cost_profile["core_period"] = plan["hardware"]["core_period_ticks"]
    profile = tuple(sorted(cost_profile.items()))
    phase_groups = {}
    for op in ops:
        if op.get("native_opcode") == "sinkhorn-after-rms" or op["kind"] in (
            "moe_combine",
            "engram_unpack",
            "engram_gate",
            "engram_project_panel",
            "compressor_core",
            "index_core",
            "index_project",
            "token_argmax",
            "lm_head_project",
            "output_norm",
            "query_norm",
            "activation_pack",
            "rope",
            "window",
            "kv_unpack",
            "index_pack",
            "dense_projection",
            "mhc_stream",
        ):
            (reader,) = (by_id[i] for i in op["deps"])
            (writer,) = successors[op["id"]]
            phase_groups[op["id"]] = [reader, op, writer]
            continue
        attention = op.get("attention_witness", "").startswith("streamed_attention_")
        packed = op.get("packed_local_profile") and "packed_phase" in op
        if not (attention or packed):
            continue
        (control,) = (by_id[i] for i in op["deps"])
        (write,) = (node for node in successors[op["id"]] if node["kind"] == "sram")
        upstream = [by_id[i] for i in control["deps"]]
        read = [node for node in upstream if node["name"] == op["name"] + ".sram_read"]
        if (
            not (
                control.get("attention_streamed_control")
                if attention
                else control["kind"] == "packed_control"
            )
            or write["name"] != op["name"] + ".sram_write"
            or len(read) > 1
        ):
            raise ValueError("production phase lost its native boundary")
        phase_groups[op["id"]] = [*read, control, op, write]
    if plan.get("router_local_model"):
        placements = defaultdict(dict)
        for op in ops:
            if op["name"].startswith("router."):
                placements[op["request"], op["step"], op["layer"]][
                    op["name"].split(".", 1)[1]
                ] = op
        for group in placements.values():
            for name, members in ROUTER_PHASE_MEMBERS.items():
                phase_groups[group[name]["id"]] = [group[member] for member in members]
    internal = {
        node["id"]
        for representative, group in phase_groups.items()
        for node in group
        if node["id"] != representative and node["kind"] not in SYSTEM
    }
    cases, mapped = {}, {}
    for op in ops:
        if op["kind"] in SYSTEM or op["id"] in internal:
            continue
        name, kind = op["name"], op["kind"]
        configs = {k: v for k, v in op.items() if k not in IDENTITY}
        paths = []
        if "ir_key" in op:
            key = op["ir_key"]
            paths.append({"path": catalog[key]["program"], "scope": "plan IR binding"})
        elif "tp_columns_per_core" in op:
            join = next(
                (
                    p
                    for p in successors[op["id"]]
                    if p.get("tp_tensor") and p.get("ir_key")
                ),
                None,
            )
            if join:
                paths.append(
                    {
                        "path": catalog[join["ir_key"]]["program"],
                        "scope": "logical parent of TP shard",
                    }
                )
        if name in composites:
            paths.extend(
                {"path": f"composites/ir/{key}.ir", "scope": composites[name]["scope"]}
                for key in composites[name]["templates"]
                if key
                == op.get(
                    "attention_witness",
                    op.get("local_witness", op.get("packed_witness", key)),
                )
            )
        per_core = (
            any(k in op for k in ("tp_columns_per_core", "packed_phase"))
            or op.get("per_core_work")
            or op.get("attention_per_core")
        )
        shape = op.get("shape", [op.get("elements", 1)])
        width = 1 if per_core else op["cores"]
        dtype, layout = op.get("dtype", "bf16"), op.get("layout", "contiguous")
        cost = predict(
            kind,
            tuple(shape),
            dtype,
            width,
            op.get("groups", 1),
            op.get("k", 1),
            layout,
            op.get("repeats", 1),
            profile,
            op.get("native_opcode"),
        )
        config = {
            "operation": configs,
            "timing_model": plan["cost_profile_version"],
            "effective_cost_arguments": {
                "dtype": dtype,
                "layout": layout,
                "shape": shape,
                "cost_width": width,
            },
            "dtype_origin": (
                "plan"
                if "dtype" in op
                else "timing fallback; native tensor type unresolved"
            ),
            "layout_origin": (
                "plan"
                if "layout" in op
                else "timing fallback; native layout requires evidence"
            ),
            "ir": paths,
        }
        if op["id"] in phase_groups:
            components = phase_groups[op["id"]]
            local_router = plan.get("router_local_model") and name.startswith("router.")
            excluded = (
                IDENTITY | {"tensor", "gamma_offset"}
                if local_router
                or kind in ("mhc_stream", "query_norm", "window", "index_pack")
                else IDENTITY
            )
            if kind in (
                "engram_gate",
                "engram_project_panel",
                "compressor_core",
                "index_project",
                "dense_projection",
            ):
                excluded |= {"resident_reads"}
            config["phase_members"] = [node["id"] - op["id"] for node in components]
            config["phase_components"] = [
                {k: v for k, v in node.items() if k not in excluded}
                for node in components
            ]
        case = identifier(config)
        if case not in cases:
            cases[case] = {
                "case_id": case,
                "config": config,
                "cost_basis": cost.basis,
                "prediction_scope": (
                    "complete phase including local SRAM and scalar control"
                    if op["id"] in phase_groups
                    else "isolated stage latency; excludes sibling stages and separately issued SRAM service"
                ),
                "prediction_ticks": (
                    cost.duration if op["id"] not in phase_groups else None
                ),
                "prediction_core_cycles": (
                    cost.duration / cost_profile["core_period"]
                    if op["id"] not in phase_groups
                    else None
                ),
                "reference": None,
                "absolute_error_ticks": None,
                "relative_error": None,
                "status": "not_run" if paths else "mapping_missing",
                "pending": (
                    "Same-configuration executable and paired offline measurement required."
                    if paths
                    else "Exact PyPTO/lowering mapping and native reference required."
                ),
                "occurrences": [],
            }
        cases[case]["occurrences"].append(
            {
                k: op[k]
                for k in ("id", "request", "step", "layer", "card", "core", "cores")
            }
        )
        mapped[op["id"]] = case

    members = defaultdict(list)
    for op in ops:
        if op["id"] not in mapped:
            continue
        if op["kind"] == "index_core" and op["native_opcode"] in ("dot", "reduce"):
            members[
                "index_score_reduce", op["step"], op["request"], op["layer"]
            ].append(op["id"])
        if op["kind"] == "engram_project_panel":
            members[
                "engram_projection_band",
                op["step"],
                op["request"],
                op["layer"],
                op["core"],
            ].append(op["id"])
        if "packed_projection" in op:
            group = ("packed_projection", op["packed_projection"])
        elif op["name"].startswith("attention.online."):
            group = ("online_attention", op["step"], op["request"], op["layer"])
        elif op["name"].startswith("router."):
            group = ("router", op["step"], op["request"], op["layer"])
        elif op["name"].startswith("mhc.") and not op["name"].endswith(".post"):
            group = (
                ".".join(op["name"].split(".")[:2]),
                op["step"],
                op["request"],
                op["layer"],
            )
        elif op["name"] in composites:
            # Single-plan-node fused bodies still require all IR operations.
            group = (op["name"], op["id"])
        else:
            continue
        members[group].append(op["id"])
    fused = {}
    for group, ordered in members.items():
        key = (group[0], tuple(mapped[i] for i in ordered))
        config_id = identifier(key)
        record = fused.setdefault(
            config_id,
            {
                "case_id": config_id,
                "composite": group[0],
                "ordered_stage_configs": list(key[1]),
                "status": "not_run",
                "reference": None,
                "pending": "Paired total path required, including launch and local storage; child stage passes alone are insufficient.",
                "occurrences": [],
            },
        )
        first = ops[ordered[0]]
        record["occurrences"].append(
            {
                "first_layer": first["layer"],
                "request": first["request"],
                "op_ids": ordered,
            }
        )
    assert len(mapped) + len(internal) + sum(op["kind"] in SYSTEM for op in ops) == len(
        ops
    )
    return plan, cases, fused


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--evidence", type=Path, action="append", default=[])
    args = p.parse_args()
    plan, cases, fused = all_cases(args.bundle)
    manifest = sha(args.bundle / "index.sha256.json")
    errors = []
    host_samples = []
    for path in args.evidence:
        evidence = json.loads(path.read_text())
        if evidence["source_manifest_sha256"] != manifest:
            raise ValueError("paired evidence belongs to a different sealed workload")
        for uid, result in evidence["results"].items():
            row = cases[uid]
            if row["reference"] is not None or not result["samples"]:
                raise ValueError("duplicate or empty paired evidence")
            worst = max(result["samples"], key=lambda v: abs(v["relative_error"]))
            status = (
                "passed" if abs(worst["relative_error"]) < 0.1 else "out_of_tolerance"
            )
            if result["status"] != status:
                raise ValueError(
                    "declared evidence status differs from the worst sample"
                )
            row.update(
                reference=result,
                status=status,
                absolute_error_ticks=worst["absolute_error_ticks"],
                relative_error=worst["relative_error"],
                pending=(
                    None
                    if status == "passed"
                    else "Lower the worst paired error below 10 percent."
                ),
            )
            if "phase_members" in row["config"]:
                reference = result["samples"][0]
                row["prediction_ticks"] = reference["predicted_ticks"]
                row["prediction_core_cycles"] = reference[
                    "predicted_core_cycles_equivalent"
                ]
            errors.append(abs(worst["relative_error"]))
            host_samples.extend(
                sample["host_timing"]
                for sample in result["samples"]
                if "host_timing" in sample
            )
            for group in fused.values():
                if (
                    group["ordered_stage_configs"] == [uid]
                    and result.get("measurement_scope") == "full_operation"
                ):
                    group.update(
                        reference=result, status=status, pending=row["pending"]
                    )
        for uid, result in evidence.get("composites", {}).items():
            group = fused[uid]
            if (
                group["reference"] is not None
                or not result["samples"]
                or result["measurement_scope"]
                != {
                    "online_attention": "full_per_head_attention",
                    "packed_projection": "full_per_shard_projection",
                    "router": "full_resident_router",
                    "index_score_reduce": "full_local_score_and_reduce_with_resident_inputs",
                    "engram_projection_band": "full_continuous_resident_projection_band",
                    "mhc.attention": "full_resident_mhc_core_path",
                    "mhc.ffn": "full_resident_mhc_core_path",
                }.get(group["composite"])
            ):
                raise ValueError("invalid, duplicate or empty composite reference")
            member_scopes = {
                "packed_projection": "packed_phase",
                "online_attention": "attention_phase",
                "router": "router_phase",
                "index_score_reduce": "full_operation",
                "engram_projection_band": "full_operation",
                "mhc.attention": "full_operation",
                "mhc.ffn": "full_operation",
            }
            if any(
                (cases[case]["reference"] or {}).get("measurement_scope")
                != member_scopes[group["composite"]]
                for case in group["ordered_stage_configs"]
            ):
                raise ValueError("composite reference has unmatched production phases")
            worst = max(
                abs(v["relative_error"])
                for sample in result["samples"]
                for v in [sample, *sample.get("component_checks", [])]
            )
            status = "passed" if worst < 0.1 else "out_of_tolerance"
            if result["status"] != status:
                raise ValueError("composite status differs from its paired timing")
            group.update(
                reference=result,
                status=status,
                pending=(
                    None
                    if status == "passed"
                    else "Lower the worst paired error below 10 percent."
                ),
            )
    groups = defaultdict(list)
    for row in cases.values():
        groups[row["config"]["operation"]["name"]].append(row["case_id"])
    args.output.mkdir(parents=True, exist_ok=True)
    command = shlex.join(
        (
            "python",
            __file__,
            "--bundle",
            str(args.bundle),
            "--output",
            str(args.output),
            *(word for path in args.evidence for word in ("--evidence", str(path))),
        )
    )
    passed = sum(row["status"] == "passed" for row in cases.values())
    composite_errors = [
        abs(component["relative_error"])
        for row in fused.values()
        for sample in (row["reference"] or {}).get("samples", [])
        for component in [sample, *sample.get("component_checks", [])]
    ]
    sampled_host = (
        sum(v["native_median_seconds"] for v in host_samples)
        / sum(v["fast_median_seconds"] for v in host_samples)
        if host_samples
        else None
    )
    write(
        args.output / "operator_inventory.json",
        {
            "schema_version": "wse-core-operator-inventory-1",
            "source_manifest_sha256": manifest,
            "model_revision": plan["model_revision"],
            "configuration": {
                k: plan[k]
                for k in (
                    "scope",
                    "batch_size",
                    "decode_steps",
                    "context_len",
                    "value_mode",
                )
            },
            "offline_report_reproduction": command,
            "unique_stage_configurations": len(cases),
            "stage_instances": sum(len(row["occurrences"]) for row in cases.values()),
            "operator_names": len(groups),
            "fully_passed_operator_names": sum(
                all(cases[item]["status"] == "passed" for item in ids)
                for ids in groups.values()
            ),
            "paired_configuration_coverage": len(errors) / len(cases),
            "configuration_pass_rate": passed / len(cases),
            "max_absolute_relative_error_over_paired_configs": max(
                errors, default=None
            ),
            "stage_status_counts": dict(
                Counter(row["status"] for row in cases.values())
            ),
            "unique_composite_configurations": len(fused),
            "max_composite_or_component_absolute_relative_error": max(
                composite_errors, default=None
            ),
            "max_all_paired_absolute_relative_error": max(
                [*errors, *composite_errors], default=None
            ),
            "composite_status_counts": dict(
                Counter(row["status"] for row in fused.values())
            ),
            "passed": False,
            "all_latency_configs_passed": passed == len(cases)
            and all(row["status"] == "passed" for row in fused.values()),
            "paired_sample_host_speedup": sampled_host,
            "overall_paired_core_host_speedup": None,
            "operator_case_ids": dict(groups),
            "stage_configurations": list(cases.values()),
            "composite_configurations": list(fused.values()),
        },
    )


if __name__ == "__main__":
    main()
