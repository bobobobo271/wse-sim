"""Attach source/IR witnesses to compact composite work, without simulated time.

The source is generated from static template parameters. Instructions in a
witness establish the operation being aggregated; the cost model's issue and
service assumptions remain a separate, explicitly analytic, approximation.
"""

import json
from pathlib import Path

from .model_ir import Templates
from . import moe_combine, token_selection
from .packed import K_TILE, N_TILE


def capture(output, deps, plan):
    output.mkdir(parents=True, exist_ok=True)
    templates = Templates(output / "ir", deps)
    from compressor_graph import pool_norm_source, projection_source
    from index_graph import (
        all_positions_source,
        apply_candidate_source,
        candidate_source,
        decode_score_source,
        reduce_score_source,
        score_reduce_source,
    )
    from engram_graph import gate_source, hash_source, rows_unpack_source
    from lm_head_graph import lm_head_source, output_norm_source
    from mhc_graph import (
        coefficient_rms_source,
        coefficient_shard_source,
        post_source,
        pre_norm_source,
        sinkhorn_source,
    )
    from moe_graph import combine_source
    from quant_graph import append_mx_quant, append_kv_quant
    from quant_moe_graph import append_swiglu, swiglu_source
    from token_graph import append_argmax, token_merge_source, token_shard_source
    from sparse_attention_graph import (
        append_sparse_attention,
        streamed_attention_source,
    )

    bindings = {}
    names = {op["name"] for op in plan["operations"]}
    cfg = plan["parameter_shapes"]

    def save(name, key, source, out, dtype="FP32"):
        templates.store(key, source.render(out, output_dtype=dtype))
        bindings.setdefault(name, []).append(key)

    if plan.get("local_mhc_engram_model"):
        source, _ = sinkhorn_source()
        templates.store("mhc_sinkhorn", source)
        for name in ("mhc.attention.sinkhorn", "mhc.ffn.sinkhorn"):
            bindings[name] = ["mhc_sinkhorn"]
        for layer, primes in plan["engram_hash_primes"].items():
            source, _ = hash_source(primes)
            key = f"engram_hash_layer{layer}"
            templates.store(key, source)
            bindings.setdefault("engram.hash", []).append(key)
    if plan.get("mhc_stream_model"):
        sources = {
            "mhc_pre": pre_norm_source(cfg["dim"], cfg["norm_eps"]),
            "mhc_post": post_source(cfg["dim"]),
            "mhc_coeff_rms": coefficient_rms_source(cfg["dim"], cfg["norm_eps"]),
            "mhc_coeff_shard": coefficient_shard_source(cfg["dim"]),
        }
        for key, (source, _) in sources.items():
            templates.store(key, source)
        for op in plan["operations"]:
            if op["kind"] == "mhc_stream":
                bindings[op["name"]] = [op["local_witness"]]
    if plan.get("moe_combine_model"):
        source, _ = combine_source(moe_combine.HIDDEN)
        templates.store("moe_owner_combine", source)
        bindings["moe.combine"] = ["moe_owner_combine"]

    count = cfg["vocab_size"]
    if plan.get("rope_model"):
        from . import rope
        from rope_graph import rope_source

        for role, name in rope.NAMES.items():
            key = rope.witness(role)
            templates.store(key, rope_source(inverse=role == "inverse")[0])
            bindings[name] = [key]
    if plan.get("dense_projection_model"):
        from dense_projection_graph import source

        for op in plan["operations"]:
            if op["kind"] != "dense_projection":
                continue
            key = op["local_witness"]
            if key not in templates.records:
                templates.store(
                    key, source(op["shape"][1], op["shape"][2], op["dtype"])[1]
                )
            if key not in bindings.setdefault(op["name"], []):
                bindings[op["name"]].append(key)
    if plan.get("index_pack_model"):
        from . import index_pack
        from index_pack_graph import query_source, source_pack

        for role, program in (("query", query_source), ("source", source_pack)):
            key = index_pack.witness(role)
            templates.store(key, program()[1])
            bindings[index_pack.NAMES[role]] = [key]
    if plan.get("kv_unpack_model"):
        from kv_unpack_graph import source

        for op in plan["operations"]:
            if op["kind"] != "kv_unpack":
                continue
            key = op["local_witness"]
            if key not in templates.records:
                templates.store(key, source(op["shape"][0])[0])
            if key not in bindings.setdefault(op["name"], []):
                bindings[op["name"]].append(key)
    if plan.get("window_model"):
        from . import window
        from window_graph import pack_source, append_source, unpack_source

        for op in plan["operations"]:
            if op["kind"] != "window":
                continue
            role, key = op["native_opcode"], op["local_witness"]
            if key not in templates.records:
                source = (
                    pack_source()
                    if role == "pack"
                    else (
                        unpack_source()
                        if role == "unpack"
                        else append_source(int(role.removeprefix("append")))
                    )
                )
                templates.store(key, source[1])
            if key not in bindings.setdefault(op["name"], []):
                bindings[op["name"]].append(key)
    if plan.get("activation_pack_model"):
        from . import activation_pack
        from quant_graph import activation_pack_source

        for name, width in activation_pack.WIDTHS.items():
            key = activation_pack.witness(width)
            if key not in templates.records:
                templates.store(key, activation_pack_source(width)[1])
            bindings[name + ".activation_quant"] = [key]
    if plan.get("query_norm_model"):
        templates.store(
            "query_rms", pool_norm_source(cfg["q_lora_rank"], 1, cfg["norm_eps"])[0]
        )
        bindings["attention.q_norm"] = ["query_rms"]
    if plan.get("output_norm_model"):
        templates.store(
            "output_head_norm", output_norm_source(cfg["dim"], cfg["norm_eps"])[0]
        )
        bindings["output.hc_pre_norm"] = ["output_head_norm"]
    if plan.get("lm_head_model"):
        for cols in sorted(
            {
                op["shape"][2]
                for op in plan["operations"]
                if op["kind"] == "lm_head_project"
            }
        ):
            key = f"lm_head_{cols}"
            templates.store(key, lm_head_source(cfg["dim"], cols)[0])
            bindings.setdefault("lm_head.shard", []).append(key)
    if plan.get("token_selection_model"):
        for width in sorted(
            {
                op["shape"][1]
                for op in plan["operations"]
                if op["name"] == "token.select.shard"
            }
        ):
            key = f"token_shard_{width}"
            source, _, _ = token_shard_source(width, token_selection.LANES)
            templates.store(key, source)
            bindings.setdefault("token.select.shard", []).append(key)
        source, _, _ = token_merge_source(token_selection.LANES, count)
        templates.store("token_merge", source)
        bindings["token.select.merge"] = ["token_merge"]
    else:
        s = templates.Source()
        s.param("logits", (1, count))
        out = append_argmax(s, "token", "logits", count)
        save("token.select", "greedy", s, out, "INT32")
    if plan.get("engram_panel_model"):
        from . import engram_panel
        from quant_moe_graph import packed_shard_source

        _, source, _ = packed_shard_source(
            engram_panel.K,
            engram_panel.N,
            "FP8E4M3FN",
            K_TILE,
            N_TILE,
            bf16_output=True,
        )
        templates.store(engram_panel.WITNESS, source)
        bindings["engram.wkv.panel"] = [engram_panel.WITNESS]
    if plan.get("index_native_model"):
        build = {
            "dot": decode_score_source,
            "reduce": reduce_score_source,
            "candidate": candidate_source,
            "mask": apply_candidate_source,
            "select-all": all_positions_source,
        }
        for op in plan["operations"]:
            if op["kind"] == "index_core":
                key = op["local_witness"]
                if key not in templates.records:
                    _, source, _ = build[op["native_opcode"]](op["valid_positions"])
                    templates.store(key, source)
                keys = bindings.setdefault(op["name"], [])
                if key not in keys:
                    keys.append(key)
        for width in sorted(
            {
                op["valid_positions"]
                for op in plan["operations"]
                if op["kind"] == "index_core" and op["native_opcode"] == "dot"
            }
        ):
            key = f"index_score_reduce_{width}"
            templates.store(key, score_reduce_source(width)[1])
            bindings.setdefault("index.score_reduce", []).append(key)
    if plan.get("compressor_native_model"):
        for op in plan["operations"]:
            if op["kind"] not in ("compressor_core", "index_project"):
                continue
            key = op["local_witness"]
            if key not in templates.records:
                if op["kind"] == "index_project" or op["native_opcode"].startswith(
                    "proj-"
                ):
                    _, hidden, columns = op["shape"]
                    source, _ = projection_source(
                        hidden, columns, op["output_dtype"].upper()
                    )
                else:
                    ratio, width = op["shape"]
                    source, _ = pool_norm_source(width, ratio, cfg["norm_eps"])
                templates.store(key, source)
            keys = bindings.setdefault(op["name"], [])
            if key not in keys:
                keys.append(key)
    if plan.get("engram_gate_model"):
        key = "engram_normalized_gate"
        templates.store(key, gate_source(cfg["dim"], cfg["norm_eps"])[0])
        bindings["engram.normalized_gate"] = [key]
    if plan.get("engram_endpoint_transport"):
        rows = 3 * cfg["engram_n_heads"]
        columns = cfg["engram_head_dim"]
        source, _, _ = rows_unpack_source(rows, columns)
        templates.store("engram_fp8_rows", source)
        bindings["engram.rows_unpack"] = ["engram_fp8_rows"]

    # Exact numeric witnesses include BF16 casts, hysteresis-free E8M0
    # exponent rounding and E4M3 scales for the compressed latent.
    for key, width, quant, name in [
        ("window_pack", cfg["head_dim"], "FP8E4M3FN", "attention.kv_norm_rope_quant"),
        ("index_pack", cfg["index_head_dim"], "FP4", "index.q_rope_quant"),
        ("latent_pack", cfg["head_dim"], "E4M3scale", "kv.index_rotate_pack"),
        ("act_pack_32", 32, "FP8E4M3FN", "*.activation_quant"),
    ]:
        if plan.get("window_model") and name == "attention.kv_norm_rope_quant":
            continue
        if plan.get("index_pack_model") and name in (
            "index.q_rope_quant",
            "kv.index_rotate_pack",
        ):
            continue
        s = templates.Source()
        s.param("x", (1, width))
        out, _, _ = (
            append_kv_quant(s, "q", "x")
            if quant == "E4M3scale"
            else append_mx_quant(s, "q", "x", quant)
        )
        save(name, key, s, out)
    # Online attention operates on the actual SWA+selected length. Generate
    # each distinct width once, independent of layer count, batch and routing.
    widths = sorted(
        {
            op["attention_length"] if "attention_length" in op else op["shape"][-1]
            for op in plan["operations"]
            if op["name"] in {"attention.scores", "attention.online.q_cast"}
        }
    )
    for width in widths:
        heads, hd = cfg["n_heads"], cfg["head_dim"]
        s = templates.Source()
        s.param("q", (heads, hd))
        s.param("selected_kv", (width, hd))
        s.param("sinks", (heads, 1))
        out = append_sparse_attention(s, "attention", "q", "selected_kv", "sinks")
        key = f"sparse_attention_{width}"
        save("attention.softmax_sink", key, s, out)
        for name in names:
            if name.startswith("attention.online."):
                bindings.setdefault(name, []).append(key)
    if plan.get("streamed_attention_model"):
        streamed_operations = {
            (op["name"], op["attention_length"], op["attention_witness"])
            for op in plan["operations"]
            if op.get("attention_witness", "").startswith("streamed_attention_")
        }
        for name, width, key in sorted(streamed_operations):
            if key not in templates.records:
                _, source, _ = streamed_attention_source(width, cfg["head_dim"])
                templates.store(key, source)
            bindings.setdefault(name, []).append(key)
    # Gate inputs belong to the up/gate projections. One selected expert's
    # weight multiplies the activation before the BF16 rounding used by W2.
    for expert in ["shared", "expert"]:
        key = expert + "_swiglu"
        role = expert + ".clamp_swiglu_weight"
        if any(o["name"] == role and o["kind"] == "swiglu" for o in plan["operations"]):
            body, _ = swiglu_source(32, expert == "expert")
            templates.store(key, body)
            bindings[role] = [key]
            continue
        s = templates.Source()
        shape = (1, cfg["moe_inter_dim"])
        gate = s.param("gate", shape)
        up = s.param("up", shape)
        weight = s.param("routing_weight", (1, 1)) if expert == "expert" else None
        out = append_swiglu(s, "swiglu", gate, up, weight)
        save(role, key, s, out, "BF16")

    if plan.get("packed_expert_model") or plan.get("engram_packed_wkv"):
        from quant_moe_graph import packed_shard_source, tiled_linear

        for dtype, kind in (("fp4", "FP4"), ("fp8", "FP8E4M3FN")):
            key = f"packed_linear_{dtype}"
            source = templates.Source()
            source.param("x", (1, K_TILE + 32))
            result = tiled_linear(source, key, "x", kind, N_TILE, K_TILE, N_TILE)
            templates.store(key, source.render(result))
        for op in plan["operations"]:
            if "packed_witness" in op:
                key = op["packed_witness"]
                if key not in templates.records:
                    _, k, n = op["shape"]
                    precision = "FP4" if op["packed_dtype"] == "fp4" else "FP8E4M3FN"
                    _, body, _ = packed_shard_source(k, n, precision, K_TILE, N_TILE)
                    templates.store(key, body)
                keys = bindings.setdefault(op["name"], [])
                if op["packed_witness"] not in keys:
                    keys.append(op["packed_witness"])
    matches = {}
    for n in sorted(names):
        if n.endswith(".activation_quant") and n in bindings:
            matches[n] = {
                "templates": bindings[n],
                "scope": "complete BF16 input to FP8 codes and E8M0 scales",
            }
        elif n.endswith(".activation_quant"):
            matches[n] = {
                "templates": bindings["*.activation_quant"],
                "scope": "one 32-element activation block repeated over input",
            }
        elif n in bindings:
            matches[n] = {
                "templates": bindings[n],
                "scope": "numerical body; any fused RoPE/norm and surrounding memory movements are separately identified by plan",
            }
    data = {
        "schema_version": "wse-composite-ir-1",
        "catalog": templates.records,
        "bindings": matches,
        "coverage": "These named fragments have PyPTO bodies. Hardware service, synthetic decisions, schedules and remaining named vector estimates are target-side descriptors.",
        "numeric_data": "templates for performance lowering; constants and weights are not a full-checkpoint functional executor",
    }
    (output / "bindings.json").write_text(json.dumps(data, indent=2) + "\n")
    return data
