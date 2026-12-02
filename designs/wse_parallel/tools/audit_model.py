"""Extract locked model facts and a proposed tensor-level storage layout.

This is a static audit, not device execution or a performance estimate.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def audit(model, headers, config, output, batch=1, context=127, steps=3):
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(config.read_text())
    text = json.loads((model / "config.json").read_text())["text_config"]
    inference = json.loads((model / "inference/config.json").read_text())
    metadata = json.loads((headers / "tensor_metadata.json").read_text())
    if metadata["revision"] != cfg["model_revision"]:
        raise ValueError("model/header revisions differ")
    expected = {
        "num_hidden_layers": 40,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "vocab_size": 129280,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "n_shared_experts": 1,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "candidate_source_layer_id": 20,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "hc_mult": 4,
        "engram_layer_ids": [1, 14],
    }
    for key, value in expected.items():
        if text.get(key) != value:
            raise ValueError(f"checkpoint mismatch {key}: {text.get(key)} != {value}")
    if text["compress_ratios"][:40] != [0, 0] + [2] * 18 + [1] * 20:
        raise ValueError("backbone compression topology differs")
    aliases = {
        "num_hidden_layers": "n_layers",
        "hidden_size": "dim",
        "moe_intermediate_size": "moe_inter_dim",
        "num_experts_per_tok": "n_activated_experts",
        "num_attention_heads": "n_heads",
        "qk_rope_head_dim": "rope_head_dim",
        "sliding_window": "window_size",
        "kv_source_layer_ids": "kv_source_layers",
        "index_source_layer_ids": "index_source_layers",
        "candidate_source_layer_id": "candidate_source_layer",
    }
    for key, value in expected.items():
        other = aliases.get(key, key)
        if other in inference and inference[other] != value:
            raise ValueError(f"HF config and inference config disagree on {key}")
    defaults = {}
    tree = ast.parse((model / "inference/model.py").read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelArgs"
    )
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            try:
                defaults[stmt.target.id] = ast.literal_eval(stmt.value)
            except (ValueError, TypeError):
                pass
    effective = {**defaults, **inference}
    source_for_layer = [
        (
            None
            if layer < 2
            else 2 if layer < 8 else 8 if layer < 14 else 14 if layer < 20 else 20
        )
        for layer in range(40)
    ]
    spec = {
        "schema_version": "wse-model-spec-1",
        "revision": metadata["revision"],
        "checkpoint_config": text,
        "effective_reference_args": effective,
        "checked_fields": expected,
        "kv_source_by_layer": source_for_layer,
        "decode": {
            "layers": list(range(40)),
            "mtp": False,
            "dspark": False,
            "position_at_step": [context + s for s in range(steps)],
            "logits_predict_position": [context + s + 1 for s in range(steps)],
        },
        "semantics": {
            "router": "sqrt(softplus(logits)); bias affects top-k only; normalize raw selected scores then multiply 1.5",
            "expert_weight_application": "routing weight multiplies SwiGLU activation before BF16 cast and w2 in official Expert.forward",
            "mHC": "attention consumes preceding FFN pre_mix; FFN consumes current attention pre_mix; Sinkhorn=20",
            "kv_reference_storage": "quantized then dequantized tensors may remain BF16; packed 356B backing is a separate pending implementation",
            "indexer": "official full-scan scores followed by candidate masking; gather implementation absent in this task",
        },
    }
    dump(output / "model_spec.json", spec)
    sources = {
        str(p.relative_to(model)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in model.rglob("*")
        if p.is_file()
    }
    sources["tensor_metadata.json"] = hashlib.sha256(
        (headers / "tensor_metadata.json").read_bytes()
    ).hexdigest()
    whitepaper = model.parent / "wse-system-architecture-whitepaper.md"
    dump(
        output / "model_sources.json",
        {
            "revision": metadata["revision"],
            "sha256": sources,
            "headers": metadata["header_sha256"],
            "model_repository": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "architecture_revision": "1361e38550a7a208a1a5928a1af082c48c88bf6c",
            "architecture_sha256": hashlib.sha256(whitepaper.read_bytes()).hexdigest(),
            "hardware_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        },
    )
    categories = Counter()
    placements = []
    dense = [0] * 136
    hbm = [0] * 8
    cursors = [0] * 8
    expansion = Counter()
    first_core = 0
    dense_layouts = {}
    from fast_runtime import dense_projection

    packed_wkv = cfg.get("engram_packed_wkv", True) and cfg.get(
        "engram_endpoint_transport", True
    )

    def align(n):
        return (n + 63) // 64 * 64

    for name, t in sorted(metadata["tensors"].items()):
        size = t["data_offsets"][1] - t["data_offsets"][0]
        expert = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.", name)
        engram = bool(re.search(r"\.engram\.embed\.(weight|scale)$", name))
        category = (
            "vision"
            if name.startswith(("vision.", "aligner.", "image_"))
            else (
                "mtp"
                if name.startswith("mtp.")
                else (
                    "routed_experts"
                    if expert
                    else "engram_tables" if engram else "text_dense"
                )
            )
        )
        categories[category] += size
        p = {
            "tensor_id": name,
            "shape": t["shape"],
            "storage_dtype": t["dtype"],
            "checkpoint_bytes": size,
            "shard": t["shard"],
            "category": category,
        }
        if category in {"vision", "mtp"}:
            p.update(allocated=False, reason="disabled; capacity not reserved")
        elif expert:
            owner = int(expert.group(2)) % 8
            p.update(
                tier="HBM",
                owner_card=owner,
                offset=align(cursors[owner]),
                allocated=True,
            )
            cursors[owner] = p["offset"] + size
            hbm[owner] = cursors[owner]
        elif engram:
            rows = t["shape"][0]
            rowbytes = size // rows
            p.update(
                tier="HBM",
                mapping="row modulo 8",
                row_bytes=rowbytes,
                allocated=True,
                card_offsets=[],
            )
            for card in range(8):
                start = align(cursors[card])
                count = (rows + 7 - card) // 8
                p["card_offsets"].append(start)
                cursors[card] = start + count * rowbytes
                hbm[card] = cursors[card]
        elif cfg.get("dense_projection_native_service", False) and any(
            name.endswith(geometry[0] + "." + part)
            for geometry in dense_projection.ROLES.values()
            for part in ("weight", "scale")
        ):
            dense_projection.placement(
                name, t, size, p, dense, dense_layouts, expansion, cursors, hbm
            )
            first_core = (first_core + t["shape"][0]) % 136
        elif packed_wkv and re.search(r"\.engram\.wkv\.(weight|scale)$", name):
            weight = metadata["tensors"][name.rsplit(".", 1)[0] + ".weight"]
            out, rank = weight["shape"]
            panels = out // 32
            scale = name.endswith(".scale")
            shape = [panels, rank // 32] if scale else [out, rank]
            stride = rank // 32 if scale else 32 * rank
            if out % 32 or rank % 32 or t["shape"] != shape or size != panels * stride:
                raise ValueError(
                    f"invalid FP8 Engram projection panel geometry: {name}"
                )
            q, r = divmod(panels, 136)
            counts = [q + int(core < r) for core in range(136)]
            p.update(
                tier="SRAM",
                mapping="replicated per card, contiguous 32-output Engram panels",
                allocated=True,
                planned_bytes=size,
                panel_bytes=stride,
                core_panel_counts=counts,
                core_offsets=[],
            )
            if cfg.get("engram_panel_native_service", False):
                from fast_runtime.engram_panel import WEIGHT_LAYOUT

                p["local_panel_layout"] = WEIGHT_LAYOUT
            for core, count in enumerate(counts):
                base = align(dense[core])
                p["core_offsets"].append(base)
                dense[core] = base + count * stride
            first_core = (first_core + shape[0]) % 136
        elif cfg.get("resident_router_tp", False) and re.fullmatch(
            r"layers\.\d+\.ffn\.gate\.(weight|bias)", name
        ):
            from fast_runtime.tp import (
                ROUTER_BIAS_MAPPING,
                ROUTER_CORES,
                ROUTER_MAPPING,
                router_first_core,
            )

            weight = name.endswith(".weight")
            rows = t["shape"][0]
            width = ROUTER_CORES if weight else 1
            leader = router_first_core(int(name.split(".")[1])) if weight else 0
            row_bytes = size // rows
            if (
                rows % width
                or size % rows
                or t["dtype"] != ("BF16" if weight else "F32")
                or (not weight and row_bytes != 4)
            ):
                raise ValueError(f"unexpected checkpoint router tensor: {name}")
            p.update(
                tier="SRAM",
                mapping=ROUTER_MAPPING if weight else ROUTER_BIAS_MAPPING,
                allocated=True,
                planned_bytes=size,
                row_bytes=row_bytes,
                first_core=leader,
                core_row_counts=[
                    rows // width if leader <= i < leader + width else 0
                    for i in range(136)
                ],
                core_offsets=[],
            )
            if weight:
                p["panel_layout"] = "input-major (K,N) within each panel"
            for core, count in enumerate(p["core_row_counts"]):
                start = align(dense[core])
                p["core_offsets"].append(start)
                dense[core] = start + count * row_bytes
            first_core = (first_core + rows) % 136
        elif cfg.get("mhc_stream_native_service", False) and name.endswith(
            (".attn_norm.weight", ".ffn_norm.weight")
        ):
            from fast_runtime.mhc_streams import GAMMA_BYTES, GAMMA_LAYOUT

            if size != GAMMA_BYTES or t["dtype"] != "BF16":
                raise ValueError(f"unexpected BF16 branch RMSNorm weight: {name}")
            core = (
                1 + 2 * int(name.split(".")[1]) + int(name.endswith(".ffn_norm.weight"))
            )
            offset = align(dense[core])
            p.update(
                tier="SRAM",
                mapping=GAMMA_LAYOUT,
                allocated=True,
                planned_bytes=size,
                owner_core=core,
                owner_offset=offset,
            )
            dense[core] = offset + size
            first_core = (first_core + t["shape"][0]) % 136
        elif cfg.get("engram_gate_native_service", False) and re.fullmatch(
            r"layers\.\d+\.engram\.[qk]_weight", name
        ):
            from fast_runtime.engram_gate import SHAPE, WEIGHT_BYTES, WEIGHT_LAYOUT

            if (
                size != WEIGHT_BYTES
                or t["dtype"] != "BF16"
                or t["shape"] != list(SHAPE)
            ):
                raise ValueError(f"unexpected Engram gate weight: {name}")
            offset = align(dense[0])
            p.update(
                tier="SRAM",
                mapping=WEIGHT_LAYOUT,
                allocated=True,
                planned_bytes=size,
                owner_core=0,
                owner_offset=offset,
            )
            dense[0] = offset + size
            first_core = (first_core + SHAPE[0]) % 136
        elif name.endswith(".attn.compressor.norm.weight") and cfg.get(
            "compressor_native_service", False
        ):
            from fast_runtime.compressor_native import GAMMA_BYTES, GAMMA_LAYOUT

            if size != GAMMA_BYTES or t["dtype"] != "BF16":
                raise ValueError(f"unexpected compressor normalization weight: {name}")
            offset = align(dense[0])
            p.update(
                tier="SRAM",
                mapping=GAMMA_LAYOUT,
                allocated=True,
                planned_bytes=size,
                owner_core=0,
                owner_offset=offset,
            )
            dense[0] = offset + size
            first_core = (first_core + t["shape"][0]) % 136
        elif name.endswith(".attn.indexer.k_norm.weight") and cfg.get(
            "index_pack_native_service", False
        ):
            from fast_runtime.index_pack import GAMMA_BYTES, GAMMA_LAYOUT

            if t["shape"] != [128] or size != GAMMA_BYTES or t["dtype"] != "BF16":
                raise ValueError(f"unexpected index key normalization weight: {name}")
            offset = align(dense[0])
            p.update(
                tier="SRAM",
                mapping=GAMMA_LAYOUT,
                allocated=True,
                planned_bytes=size,
                owner_core=0,
                owner_offset=offset,
            )
            dense[0] = offset + size
            first_core = (first_core + 128) % 136
        elif name.endswith(".attn.kv_norm.weight") and cfg.get(
            "window_native_service", False
        ):
            from fast_runtime.window import GAMMA_BYTES, GAMMA_LAYOUT

            if t["shape"] != [512] or size != GAMMA_BYTES or t["dtype"] != "BF16":
                raise ValueError(f"unexpected window normalization weight: {name}")
            offset = align(dense[0])
            p.update(
                tier="SRAM",
                mapping=GAMMA_LAYOUT,
                allocated=True,
                planned_bytes=size,
                owner_core=0,
                owner_offset=offset,
            )
            dense[0] = offset + size
            first_core = (first_core + 512) % 136
        elif (
            name == "norm.weight" and cfg.get("output_norm_native_service", False)
        ) or (
            name.endswith(".attn.q_norm.weight")
            and cfg.get("query_norm_native_service", False)
        ):
            from fast_runtime import lm_head, query_norm

            width = lm_head.HIDDEN if name == "norm.weight" else query_norm.WIDTH
            if t["shape"] != [width] or size != 2 * width or t["dtype"] != "BF16":
                raise ValueError(f"unexpected BF16 RMSNorm weight: {name}")
            offset = align(dense[0])
            p.update(
                tier="SRAM",
                mapping=lm_head.GAMMA_LAYOUT,
                allocated=True,
                planned_bytes=size,
                owner_core=0,
                owner_offset=offset,
            )
            dense[0] = offset + size
            first_core = (first_core + t["shape"][0]) % 136
        else:
            runtime_size = size
            if name.endswith("attn.wo_a.weight"):
                runtime_size = size * 2
                expansion["wo_a_fp8_to_bf16_extra"] += size
                p["planned_storage_dtype"] = "BF16"
            elif name.endswith("attn.wo_a.scale"):
                runtime_size = 0
                expansion["wo_a_scale_consumed"] += size
            p.update(
                tier="SRAM",
                mapping="replicated per card, output rows cyclic over 136 cores",
                first_core=first_core,
                allocated=True,
                planned_bytes=runtime_size,
                core_offsets=[],
            )
            rows = t["shape"][0] if t["shape"] else 1
            if runtime_size % rows:
                raise ValueError(f"non-integral row storage: {name}")
            rowbytes = runtime_size // rows
            p["row_bytes"] = rowbytes
            if cfg.get("compressor_native_service", False) and name.endswith(
                (".attn.compressor.wkv.weight", ".attn.compressor.wgate.weight")
            ):
                from fast_runtime.compressor_native import PANEL_LAYOUT

                p["local_weight_layout"] = PANEL_LAYOUT
                p["initialization"] = "transpose each cyclic BF16 compressor shard once"
            if cfg.get("index_projection_native_service", False) and name.endswith(
                (".attn.indexer.wk.weight", ".attn.indexer.weights_proj.weight")
            ):
                from fast_runtime.index_projection import PANEL_LAYOUT

                p["local_weight_layout"] = PANEL_LAYOUT
                p["initialization"] = "one contiguous BF16 column per active core"
            if name == "head.weight" and cfg.get("lm_head_native_service", False):
                from fast_runtime.lm_head import WEIGHT_LAYOUT

                p["local_weight_layout"] = WEIGHT_LAYOUT
                p["initialization"] = "transpose each cyclic BF16 vocabulary shard once"
            for core in range(136):
                count = (rows + 135 - (core - first_core) % 136) // 136
                p["core_offsets"].append(align(dense[core]))
                dense[core] = align(dense[core]) + count * rowbytes
            first_core = (first_core + rows) % 136
        placements.append(p)
    if sum(categories.values()) != metadata["total_bytes"]:
        raise ValueError("category byte conservation failed")
    # The image slot is a subrange of code + read-only constants, not a second
    # SRAM allocation. Keep the total reservation counted exactly once.
    image_bytes = cfg["memory_plan"].get("per_core_code_image_bytes", 0)
    if not 0 <= image_bytes <= cfg["memory_plan"]["per_core_code_bytes"]:
        raise ValueError("code image slot exceeds the complete code reservation")
    reserve = {
        k: v
        for k, v in cfg["memory_plan"].items()
        if k.startswith("per_core_") and k != "per_core_code_image_bytes"
    }
    reserve_bytes = sum(reserve.values())
    per_core = []
    per_card = []
    swa_states = []
    final_context = context + steps
    for card in range(8):
        requests = (batch + 7 - card) // 8
        packed_kv = requests * (3 * (final_context // 2) + final_context) * 356
        swa = requests * 40 * 128 * 512 * 2
        packed_swa = [0] * 136
        if cfg.get("window_native_service", False):
            from fast_runtime.window import location, STATE_BYTES

            for local in range(requests):
                request = local * 8 + card
                for layer in range(40):
                    core, offset = location(request, layer)
                    packed_swa[core] += STATE_BYTES
                    swa_states.append(
                        {
                            "request": request,
                            "layer": layer,
                            "card": card,
                            "core": core,
                            "state_offset_bytes": offset,
                            "code_bytes": 65536,
                            "scale_bytes": 2048,
                            "scale_offset_bytes": offset + 65536,
                            "bytes": STATE_BYTES,
                        }
                    )
        sram_sum = 0
        from fast_runtime.compressor_native import RATIO_TWO_LAYERS, STATE_SLOT_BYTES
        from fast_runtime.index_native import CANDIDATE_SLOT_BYTES

        index_bytes = (
            requests * CANDIDATE_SLOT_BYTES
            if cfg.get("index_native_service", False)
            else 0
        )
        compressor_bytes = (
            requests * len(RATIO_TWO_LAYERS) * 2 * STATE_SLOT_BYTES
            if cfg.get("compressor_native_service", False)
            else 0
        )
        for core in range(136):
            swa_part = (
                packed_swa[core]
                if cfg.get("window_native_service", False)
                else align((swa + 135) // 136)
            )
            state = compressor_bytes if core == 0 else 0
            candidate = index_bytes if core == 0 else 0
            total = align(dense[core]) + reserve_bytes + swa_part + state + candidate
            sram_sum += total
            per_core.append(
                {
                    "card": card,
                    "die": core // 34,
                    "core": core % 34,
                    "logical_core": card * 136 + core,
                    "weight_bytes": align(dense[core]),
                    "reserved_bytes": reserve_bytes,
                    "swa_bf16_bytes": (
                        0 if cfg.get("window_native_service", False) else swa_part
                    ),
                    "swa_packed_bytes": packed_swa[core],
                    "swa_base_offset_bytes": align(dense[core]) + reserve_bytes,
                    "compressor_state_bytes": state,
                    "index_candidate_state_bytes": candidate,
                    "total_proposed_bytes": total,
                    "capacity_bytes": 100000000,
                    "within_static_budget": total <= 100000000,
                }
            )
        per_card.append(
            {
                "card": card,
                "requests": requests,
                "hbm_weight_bytes": hbm[card],
                "packed_kv_proposed_bytes": packed_kv,
                "hbm_proposed_bytes": hbm[card] + packed_kv,
                "hbm_capacity_bytes": 128000000000,
                "sram_proposed_bytes": sram_sum,
                "within_static_hbm_budget": hbm[card] + packed_kv <= 128000000000,
            }
        )
    report = {
        "schema_version": "wse-memory-audit-1",
        "status": "STATIC_PROPOSAL_NOT_RUNTIME_VALIDATED",
        "batch_size": batch,
        "initial_context_len": context,
        "decode_steps": steps,
        "checkpoint_bytes": metadata["total_bytes"],
        "categories_bytes": dict(categories),
        "reference_expansions_bytes": dict(expansion),
        "reference_eager_lm_head_fp32_extra_bytes_per_card": 129280 * 5120 * 2,
        "expert_packed_bytes": 3 * 5120 * 2304 * 17 // 32,
        "reserved_per_core": reserve,
        "per_card": per_card,
        "per_core": per_core,
        "swa_packed_states": swa_states,
        "all_static_budgets_fit": all(x["within_static_budget"] for x in per_core)
        and all(x["within_static_hbm_budget"] for x in per_card),
        "unresolved": [
            "kernel tile/temporary liveness",
            "packed KV device read/dequant",
            "top-k/candidate/page tables and alignment",
            "communication and double-buffer lifetimes",
            "FP32 LM-head tile conversion",
            "SRAM port arbitration for full model",
        ],
    }
    dump(output / "tensor_placement.json", placements)
    dump(output / "memory_report.json", report)
    grid = []
    for b in (1, 8, 64):
        for s in (32768, 131072, 1048576):
            owner_max = (b + 7) // 8
            kv = owner_max * (3 * (s // 2) + s) * 356
            grid.append(
                {
                    "batch_size": b,
                    "context_len": s,
                    "max_owner_requests": owner_max,
                    "max_card_packed_kv_bytes": kv,
                    "max_card_hbm_lower_bound_bytes": max(hbm) + kv,
                    "fits_hbm_lower_bound": max(hbm) + kv <= 128000000000,
                    "status": "capacity lower bound only; not executable decode",
                }
            )
    dump(output / "capacity_grid.json", grid)
    return report


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "headers", "config", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--context-len", type=int, default=127)
    p.add_argument("--decode-steps", type=int, default=3)
    a = p.parse_args()
    audit(
        a.model,
        a.headers,
        a.config,
        a.output,
        a.batch_size,
        a.context_len,
        a.decode_steps,
    )
