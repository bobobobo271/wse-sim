"""Record request progress and a bounded resource trace from global events."""

from collections import Counter, defaultdict
from .bf16_cast import SINGLE_WRITE
from .trace_capture import SummaryCapture
from .router_rank import OWNER_SCRATCH_BYTES


def record(plan, summary, events, level):
    """Finalize one capture; streamed aggregates are consumed from summary once."""
    capture = SummaryCapture(plan)
    accumulated = summary.pop("_trace_summary", None)
    selected, tokens = [], []
    if accumulated is None:
        ids = {op["id"]: op for op in plan["operations"]}
        finishes = {}
        for e in events:
            op = ids[e["id"]]
            capture.add(op, e["ready_tick"], e["end_tick"], e)
            if op["name"] == "token.select":
                tokens.append(
                    {
                        "request": op.get("request", -1),
                        "step": op.get("step", -1),
                        "token": op["token"],
                        "visible_tick": e["end_tick"],
                    }
                )
            finishes[e["id"]] = e["end_tick"]
            if level == "detail" or capture.keep(op):
                if len(e.get("deps", [])) > 1:
                    first = min(finishes[parent] for parent in e["deps"])
                    if first < e["ready_tick"]:
                        e = {**e, "first_dependency_tick": first}
                selected.append(e)
        windows, traffic = capture.windows(), capture.traffic
    else:
        if level != "summary":
            raise ValueError("streamed trace aggregates require summary recording")
        selected = events
        windows, traffic = accumulated["windows"], accumulated["traffic"]
    if events and "output_ids" in plan:
        token_ids = {e["id"] for e in events if e["name"] == "token.select"}
        if set(plan["output_ids"]) != token_ids:
            raise ValueError("missing output producer")
    tokens = summary.get("output_tokens", tokens)
    summary["output_tokens"] = tokens
    if events or accumulated is not None:
        summary["per_card_service_bytes"] = traffic
    if tokens:
        step_ends = {}
        for e in tokens:
            step_ends[e["step"]] = max(step_ends.get(e["step"], 0), e["visible_tick"])
        summary["step_batch_completion_ticks"] = dict(sorted(step_ends.items()))
        summary["tokens_per_model_second"] = len(tokens) * 66e9 / summary["model_ticks"]
    return {
        "model_ticks": summary["model_ticks"],
        "events": selected,
        "windows": windows,
        "capture": capture.description(level),
    }


def coverage(plan):
    counts = Counter(op["kind"] for op in plan["operations"])
    ir = Counter(
        "explicit_ir_key" if op.get("ir_key") else "target_lowering"
        for op in plan["operations"]
    )
    from .costs import coverage as describe

    models = describe(plan.get("cost_parameters", {}).get("core_model"))
    return {
        "component_models": models,
        "component_version": plan.get("cost_profile_version"),
        "cost_parameters": plan.get("cost_parameters"),
        "operations_by_kind": counts,
        "provenance": ir,
        "expert_source_queue": {
            "model": plan.get("ep_source_queue_model"),
            "scope": "expert dispatch and combine at each source router, including local contributions",
            "release": "next offer starts no earlier than the previous modeled network drain",
            "reference": "native WSE frozen expert releases; active modeled source queues share each physical router",
        },
        "collective_source_queue": {
            "model": plan.get("collective_source_queue_model"),
            "scope": "one active modeled collective per source router through network drain; shares the source with enabled expert and controller queue models",
            "reference": "same-source production KV multicast offers; different-source contention remains in the shared fabric",
        },
        "hbm_return_arbitration": {
            "model": plan.get("hbm_return_merge_model"),
            "scope": "sustained on-die controller returns and competing short inter-die Engram gathers on the same card",
            "transit_weight": "receive-credit depth minus one, versus one for injection at the merging controller",
            "mixed_stream_share": "two eligible ingress classes divide their joint link budget equally",
            "reference": "native WSE frozen-release bandwidth and wave-tail tests; per-flow Engram timing remains approximate",
            "wide_wave_multi_die_saturation": "outside the calibrated range; native replay found a greater than ten percent wave-tail error",
        },
        "engram_receiver_service": {
            "model": plan.get("engram_gather_ejection_model"),
            "scope": "receiver drain estimate for full gather joins and earlier on-die HBM returns of the same Calendar class; individual arrival ordering remains approximate",
            "eligibility": "at least one credit window of source flows; returns start no later than the last gather send",
        },
        "resident_tp": {
            "joins": sum("tp_tensor" in op for op in plan["operations"]),
            "shard_runs": sum("tp_columns_per_core" in op for op in plan["operations"]),
            "scope": "same-dtype resident matrices with audited cyclic output rows, causal local weight reads and a common activation predecessor",
        },
        "resident_router": {
            "model": plan.get("resident_router_model"),
            "memory_policy": plan.get("router_memory_policy", SINGLE_WRITE),
            "resident_core_model": plan.get("router_local_model"),
            "projection_panels": sum(
                op["cores"] for op in plan["operations"] if op["name"] == "router.panel"
            ),
            "scope": "Checkpoint BF16 residency, explicit FP32 staging, eight output shards, activation multicast, and owner gather and rank",
            "precision": "FP32",
            "timing": "SSM CUBE tile costs with optional measured owner-service model; native push fixture follows the sealed multicast and return topology",
            "cast_service": {
                "model": plan.get("router_cast_service_model"),
                "scope": "local BF16 activation and resident weight widening with separate TMA/VEC and 128 B SRAM service; ssm-reference charges diagnostic SL2 re-evictions and orders the weight read after activation commit",
            },
            "panel_service": {
                "model": plan.get("router_panel_service_model"),
                "scope": "K128 direct strided FP32 N32/N16 contractions, VEC K reductions, and shared 128 B SRAM; local intervals aggregate a full panel, scratch traffic assumes no cache hits",
            },
            "owner_service": {
                "model": plan.get("router_owner_service_model"),
                "scope": "N384 PyPTO join, biased sqrt-softplus and top-six normalization; separated sampled SRAM batches and aggregate control residence; probe SYS gates included only in ssm-reference",
                "owner_sram_workspace_bytes": (
                    OWNER_SCRATCH_BYTES if plan.get("router_owner_service_model") else 0
                ),
            },
            "receiver_wave": {
                "model": plan.get("router_return_model"),
                "scope": "atomic visibility of isolated co-ready short return waves; live external contenders and unproved credits use the shared fabric",
            },
        },
        "local_mhc_engram": {
            "model": plan.get("local_mhc_engram_model"),
            "operations": sum(op["kind"] == "local_core" for op in plan["operations"]),
            "scope": "mHC gates consume an RMS-corrected projection; Engram hashes four compressed token IDs into 24 row IDs. The calibrated batched SRAM service precedes and follows their one-core execution.",
        },
        "online_attention": {
            "model": plan.get("online_attention_model"),
            "streamed_sram_model": plan.get("streamed_attention_model"),
            "streamed_phases": sum(
                op.get("attention_witness", "").startswith("streamed_attention_")
                for op in plan["operations"]
            ),
            "phases": sum("attention_phase" in op for op in plan["operations"]),
            "sram_model": plan.get("online_attention_sram_model"),
            "profiled_phases": sum(
                op["kind"] == "attention_control" for op in plan["operations"]
            ),
            "scope": "SSM-calibrated VEC block residency and tiled FP32 arithmetic; head sharding, owner staging and multicast are WSE placement assumptions",
            "local_service_scope": "K512 head; selected lengths 64–258 with full 64-position blocks and optional 1- or 2-position tail. Per-phase request histograms and control terms omit probe doorbells. Other shapes use the existing compute model.",
        },
        "swiglu": {
            "model": plan.get("swiglu_lane_model"),
            "stages": counts["swiglu"],
            "scope": "full N32 BF16-lane activation; FP32 widen, gate/up clamp, sigmoid, products, optional routed weight, BF16 store and local SRAM ledger",
        },
        "moe_combine": {
            "model": plan.get("moe_combine_model"),
            "stages": counts["moe_combine"],
            "scope": "one owner core, six weighted BF16 expert results plus shared, FP32 accumulation with one BF16 output; local staging and publication precede mHC post",
        },
        "activation_pack": {
            "model": plan.get("activation_pack_model"),
            "stages": counts["activation_pack"],
            "scope": "full BF16 input to two stored arrays, FP8 codes and E8M0 scales, multicast to projection lanes",
        },
        "query_norm": {
            "model": plan.get("query_norm_model"),
            "stages": counts["query_norm"],
        },
        "rope": {
            "model": plan.get("rope_model"),
            "stages": counts["rope"],
            "scope": "per-head adjacent-pair query RoPE and fused inverse RoPE plus FP8 roundtrip",
        },
        "window": {
            "model": plan.get("window_model"),
            "stages": counts["window"],
            "scope": "full KV RMSNorm/RoPE/FP8 pack, native row append and packed 128x512 SWA decode",
        },
        "kv_unpack": {
            "model": plan.get("kv_unpack_model"),
            "stages": counts["kv_unpack"],
            "scope": "complete selected long-KV FP4 decode with E4M3 scales, owner delivery and bounded workspace",
        },
        "index": {
            "projection_model": plan.get("index_projection_model"),
            "projection_groups": counts["index_project"],
            "model": plan.get("index_native_model"),
            "native_stages": counts["index_core"],
        },
        "compressor": {
            "model": plan.get("compressor_native_model"),
            "native_groups": counts["compressor_core"],
            "initial_slot": plan.get("compressor_initial_slot"),
        },
        "token_selection": {
            "model": plan.get("token_selection_model"),
            "stages": counts["token_argmax"],
            "scope": "each resident LM head shard yields one 8 B score/ID pair; the owner gathers 136 pairs, resolves ties by lowest global ID, and publishes the INT32 token after SRAM writeback",
        },
        "lm_head": {
            "model": plan.get("lm_head_model"),
            "shards": counts["lm_head_project"],
            "input_norm_model": plan.get("output_norm_model"),
            "input_normalizations": counts["output_norm"],
            "scope": "resident K-major BF16 vocabulary shards, one FP32 activation multicast; native K128/N32 widening, GEMM, FP32 K accumulation and logits writeback. Residual cycles are aggregate core time on the CUBE lane",
        },
        "packed_expert": {
            "model": plan.get("packed_expert_model"),
            "local_shard_model": plan.get("packed_local_model"),
            "phases": sum("packed_phase" in op for op in plan["operations"]),
            "sram_service": plan.get("packed_expert_sram_model"),
            "sram_batches": sum("sram_beats" in op for op in plan["operations"]),
            "scope": "calibrated tile compute and finite staging; aligned FP4 phases use native SRAM request histograms including instruction fetch, excluding probe doorbells and boot; full-expert contention timing uncalibrated",
        },
        "engram": {
            "endpoint_transport": plan.get("engram_endpoint_transport", False),
            "unpack_model": plan.get("engram_unpack_model"),
            "unpack_stages": counts["engram_unpack"],
            "gate_model": plan.get("engram_gate_model"),
            "gate_stages": counts["engram_gate"],
            "panel_model": plan.get("engram_panel_model"),
            "panel_context_model": plan.get("engram_band_context_model"),
            "panel_launch_groups": counts["engram_project_panel"],
            "packed_wkv": plan.get("engram_packed_wkv"),
            "controller_requests": sum(
                op["name"] == "engram.request" for op in plan["operations"]
            ),
            "scope": "audited table and scale offsets, packed resident WKV panels, explicit BF16 fanout/gather and finite staging; continuous panels retain one executable and scratch, using first/second/steady context profiles. Fused scalar/vector/CUBE service is aggregate CORE occupancy, not measured CUBE busy time.",
            "wkv_network_validation": (
                {
                    "reference": "native WSE, 135 destinations and frozen full-shape decode gather releases",
                    "broadcast_destinations": "under ten percent in isolated target-width test",
                    "gather_last_arrival": "under ten percent over both waves combined in the isolated, pre-arbitration B8 step 0 sample; does not cover overlapping traffic",
                    "gather_per_flow": "exceeds ten percent under multi-source contention; trace arrival order is approximate",
                    "assembly": "native arrival substitution tested with unchanged analytic owner SRAM service",
                }
                if plan.get("engram_packed_wkv")
                else None
            ),
        },
        "status": models["accuracy"],
        "assumptions": plan.get("assumptions", []),
        "value_mode": plan.get("value_mode"),
    }
