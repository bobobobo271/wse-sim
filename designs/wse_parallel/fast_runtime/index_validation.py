"""Validate owner-local index phases and visibility of masks and positions."""

from . import index_native as model
from .router_core import beat_bytes


def parents(rows, ops, role, width):
    name = model.NAMES[role]
    (stage,) = rows[name]
    (release,) = rows[name + ".ready"]
    (reader,) = rows[name + ".sram_read"]
    (writer,) = rows[name + ".sram_write"]
    (reserve,) = rows[name + ".reserve"]
    reads, writes, _, capacity = model.PROFILES[role, width]
    nodes = [reserve]
    size = model.input_bytes(role, width)
    if size:
        (store,) = rows[name + ".input_store"]
        if store["bytes"] != size:
            raise ValueError("index kernel input size differs from its geometry")
        nodes.append(store)
    nodes.extend((reader, stage, writer, release))
    if (
        stage["kind"] != "index_core"
        or stage["shape"] != list(model.shape(role, width))
        or stage["valid_positions"] != width
        or stage["native_opcode"] != role
        or stage["local_witness"] != model.witness(role, width)
        or stage["output_dtype"] != model.RESULTS[role][1]
        or any(
            (node["card"], node["core"], node["cores"], node["buffer_id"])
            != (stage["request"] % 8, 0, 1, stage["buffer_id"])
            for node in nodes
        )
        or reserve["reservation_bytes_per_core"] != capacity
        or reserve["bytes"] != capacity
        or reserve["kind"] != "reserve"
        or release["kind"] != "release"
        or any(
            node["deps"] != [parent["id"]]
            for parent, node in zip(nodes[:-1], nodes[1:], strict=True)
        )
    ):
        raise ValueError("index native phase bypasses an owner storage boundary")
    for node, beats in ((reader, reads), (writer, writes)):
        if (
            node["kind"] != "sram"
            or node["sram_traffic_class"] != "index_core"
            or node["segments"] != 1
            or node["bytes"] != beat_bytes(beats)
            or node["sram_beats"] != [list(beat) for beat in beats]
        ):
            raise ValueError("index SRAM service does not match its calibrated window")
    return [ops[i] for i in reserve["deps"]], release


def inputs(ops, rows, dot, weights, width, placements):
    (query, key) = dot
    root = key["card"] * 160
    name = (
        "index.q_rope_quant.sram_write"
        if rows["index.q_rope_quant"][0]["kind"] == "index_pack"
        else "index.q_rope_quant"
    )
    if query["id"] != rows[name][0]["id"]:
        raise ValueError("index dot product bypassed the quantized query")
    if key["name"] == "index.keys_to_owner":
        (arrival,) = (ops[i] for i in key["deps"])
        if key["src"] != arrival["dst"] or key["bytes"] != model.ROW_BYTES * width:
            raise ValueError("index key return left the wrong HBM destination")
    else:
        arrival = key
    if (
        key["dst"] != root
        or arrival["name"] != "hbm.read_data"
        or arrival["deps"] != [rows["index.full_scan"][0]["id"]]
        or arrival["bytes"] != model.ROW_BYTES * width
    ):
        raise ValueError("index owner did not receive the current packed keys")
    (join,) = rows["index.weights"]
    if "tp_tensor" not in join or join.get("native_index_projection"):
        if weights != [join]:
            raise ValueError("index reduction bypassed its weights")
        return
    if {row["head_index"] for row in weights} != set(range(model.HEADS)) or len(
        weights
    ) != model.HEADS:
        raise ValueError("index weight gather omits or duplicates a head")
    layout = placements[join["tp_tensor"]]
    for ready in weights:
        local = ready
        if ready["kind"] == "noc":
            (local,) = (ops[i] for i in ready["deps"])
            physical = local["core"]
            if (
                ready["dst"] != root
                or ready["src"] != root + physical // 34 * 40 + physical % 34
            ):
                raise ValueError("index weight returned to the wrong owner core")
        elif local["core"]:
            raise ValueError("remote index weight lacks a network return")
        if (
            local["name"] != "index.head_weight_read"
            or local["deps"] != [join["id"]]
            or local["head_index"] != ready["head_index"]
            or local["head_index"] != (local["core"] - layout["first_core"]) % 136
            or local["bytes"] != 2
        ):
            raise ValueError("index weight response used the wrong local head")


def inspect(plan, ops, streams, decisions, placements, capacities):
    cfg = plan["parameter_shapes"]
    context = plan["context_len"]
    for r in range(plan["batch_size"]):
        for step in range(plan["decode_steps"]):
            candidate = selected = None
            for layer in range(40):
                ratio = cfg["compress_ratios"][layer]
                width = (context + step + 1) // ratio if ratio else 0
                rows = streams[r, step, layer]
                if layer in cfg["index_source_layers"] and width in model.WIDTHS:
                    dot_inputs, dot_output = parents(rows, ops, "dot", width)
                    (dot, *weights), score = parents(rows, ops, "reduce", width)
                    if dot != dot_output:
                        raise ValueError(
                            "index reduction consumed an uncommitted dot product"
                        )
                    inputs(ops, rows, dot_inputs, weights, width, placements)
                    if layer == cfg["candidate_source_layer"]:
                        if ("candidate", width) in model.PROFILES:
                            (prediction,), candidate = parents(
                                rows, ops, "candidate", width
                            )
                            writer = ops[candidate["deps"][0]]
                            offset = r // 8 * model.CANDIDATE_SLOT_BYTES
                            if (
                                writer["candidate_state_offset_bytes"] != offset
                                or writer["logical_output_bytes"] != 4 * width
                                or offset + model.CANDIDATE_SLOT_BYTES
                                > capacities[r % 8]
                                or prediction != score
                                or (width + model.BLOCK - 1) // model.BLOCK
                                > model.CANDIDATE_BUDGET
                            ):
                                raise ValueError(
                                    "index candidate budget or source score differs"
                                )
                        else:
                            (candidate,) = rows["index.candidate_blocks"]
                    elif layer > cfg["candidate_source_layer"]:
                        if ("mask", width) in model.PROFILES:
                            mask_parents, masked = parents(rows, ops, "mask", width)
                            if mask_parents != [score, candidate]:
                                raise ValueError(
                                    "index mask did not use the published source mask"
                                )
                        else:
                            (masked,) = rows["index.candidate_mask"]
                        score = masked
                    ids = decisions[r, step, layer]["selected_kv"]
                    if ids == list(range(width)):
                        (scores,), selected = parents(rows, ops, "select-all", width)
                        if scores != score or width > model.TOPK:
                            raise ValueError(
                                "identity Top-K lacks matching width or complete scores"
                            )
                    else:
                        (selected,) = rows["index.select"]
                elif layer in cfg["index_source_layers"] and width:
                    (selected,) = rows["index.select"]
                    if layer == cfg["candidate_source_layer"]:
                        (candidate,) = rows["index.candidate_blocks"]
                for reader in rows.get("kv.selected", ()):
                    if selected is None or selected["id"] not in reader["deps"]:
                        raise ValueError("packed KV gather bypassed index selection")
