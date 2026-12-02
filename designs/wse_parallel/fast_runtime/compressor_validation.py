"""Validate the resident compressor shards and publish-on-complete state."""

from . import compressor_native as model
from . import index_projection
from .tp import cyclic_runs
from .router_core import beat_bytes


def phase(ops, release, written, opcode, weight, profile_model=model):
    kind = "index_project" if profile_model is index_projection else "compressor_core"
    (stage,) = (ops[i] for i in written["deps"])
    (reader,) = (ops[i] for i in stage["deps"])
    (store,) = (ops[i] for i in reader["deps"])
    (reserve,) = (ops[i] for i in store["deps"])
    count = stage["cores"]
    bound = profile_model.PROFILES[opcode][3] - weight["bytes_per_core"]
    if (
        stage["kind"] != kind
        or stage["native_opcode"] != opcode
        or stage["local_witness"] != profile_model.witness(opcode)
        or stage["dtype"] != "bf16"
        or stage["name"] + ".ready" != release["name"]
        or reserve["kind"] != "reserve"
        or release["kind"] != "release"
        or reserve["bytes"] != count * bound
        or reserve["reservation_bytes_per_core"] != bound
        or reader["resident_reads"] != [weight]
        or any(
            (node["card"], node["core"], node["cores"], node["buffer_id"])
            != (stage["card"], stage["core"], count, stage["buffer_id"])
            for node in (release, reader, written, store, reserve)
        )
    ):
        raise ValueError("compressor local window differs from the native layout")
    for node, beats in zip(
        (reader, written), profile_model.PROFILES[opcode][:2], strict=True
    ):
        if (
            node["kind"] != "sram"
            or node["segments"] != count
            or node["sram_traffic_class"] != kind
            or node["bytes"] != count * beat_bytes(beats)
            or node["sram_beats"] != [list(beat) for beat in beats]
        ):
            raise ValueError("compressor SRAM batch differs from native service")
    return stage, store, reserve


def projection(join, ops, layout, limits):
    role = index_projection.ROLES.get(join["name"])
    profile_model = index_projection if role else model
    k, n, ktile = (
        index_projection.GEOMETRY[role] if role else (model.HIDDEN, model.WIDTH, 128)
    )
    if layout["local_weight_layout"] != profile_model.PANEL_LAYOUT or join["shape"] != [
        1,
        k,
        n,
    ]:
        raise ValueError(f"{join['name']} weights must use the resident K-major layout")
    output = join["output_dtype"]
    lanes = list(cyclic_runs(n, layout["first_core"]))
    shards, fanouts = set(), set()
    root = join["card"] * 160
    for (first, count, cols), ready_id in zip(lanes, join["deps"], strict=True):
        release = ops[ready_id]
        writes = set()
        size = cols * (4 if output == "fp32" else 2)
        for core, gather_id in zip(
            range(first, first + count), release["deps"], strict=True
        ):
            gather = ops[gather_id]
            (producer,) = (ops[dep] for dep in gather["deps"])
            if core:
                if (
                    producer["kind"] != "noc"
                    or producer["src"] != root + core // 34 * 40 + core % 34
                    or producer["dst"] != root
                    or producer["bytes"] != size
                ):
                    raise ValueError(f"{join['name']} returns to the wrong destination")
                (producer,) = (ops[dep] for dep in producer["deps"])
            if (
                gather["source_core"] != core
                or gather["card"] != join["card"]
                or gather["core"] != 0
                or gather["bytes"] != size
                or gather["output_rows"]
                != list(range((core - layout["first_core"]) % 136, n, 136))
                or producer["core"] != core
                or producer["bytes"] != size
                or producer["name"] != join["name"] + ".result_read"
            ):
                raise ValueError(
                    f"{join['name']} loses or misplaces a cyclic output row"
                )
            (write_id,) = producer["deps"]
            writes.add(write_id)
        (written,) = (ops[i] for i in writes)
        weight = {
            "tensor": layout["tensor_id"],
            "offsets": layout["core_offsets"][first : first + count],
            "bytes_per_core": cols * layout["row_bytes"],
        }
        if any(
            addr + weight["bytes_per_core"] > limits[join["card"], core]
            for core, addr in enumerate(weight["offsets"], first)
        ):
            raise ValueError("compressor resident shard exceeds its weight budget")
        op, store, reserve = phase(
            ops,
            release,
            written,
            role or f"proj-{cols}-{output}",
            weight,
            profile_model,
        )
        if (
            op["card"] != join["card"]
            or op["core"] != first
            or op["cores"] != count
            or op["shape"] != [1, k, cols]
            or op["tile"] != [1, ktile, 1 if role else 4]
            or op["output_dtype"] != output
            or op["tp_columns_per_core"] != cols
            or store["bytes"] != 2 * k * count
        ):
            raise ValueError(
                "compressor native shard differs from the audited geometry"
            )
        fanouts.update(reserve["deps"])
        shards.add(op["id"])
    (fanout,) = (ops[i] for i in fanouts)
    if role:
        (read,) = (ops[i] for i in fanout["deps"])
        (source,) = (ops[i] for i in read["deps"])
        if (
            read["name"] != join["name"] + ".activation_read"
            or read["bytes"] != 2 * k
            or read["core"] != 0
            or any(source[f] != join[f] for f in ("request", "layer", "step", "card"))
        ):
            raise ValueError("index lane lacks its own request and layer activation")
        if (role == "key" and source["name"] != "compressor.pool_norm.ready") or (
            role == "weight"
            and source["name"]
            not in ("attention.hc_pre_rms", "attention.hc_pre_rms.ready")
        ):
            raise ValueError(
                "index activation arrived from the wrong producer: " + source["name"]
            )
    members = (
        [core for first, count, _ in lanes for core in range(first, first + count)]
        if role
        else range(136)
    )
    if (
        fanout["name"]
        != (join["name"] + ".multicast" if role else "compressor.hidden_multicast")
        or fanout["bytes"] != 2 * k
        or fanout["src"] != root
        or fanout["destinations"]
        != [root + core // 34 * 40 + core % 34 for core in members if core]
    ):
        raise ValueError(f"{join['name']} lanes must receive the current activation")
    return shards


def state(plan, ops, streams, placements, limits, capacities):
    context = plan["context_len"]
    initial = (
        {"slot": 0, "version": context, "source": "prefill"} if context % 2 else None
    )
    if plan["compressor_initial_slot"] != initial:
        raise ValueError("compressor prefill slot differs from the decode boundary")
    previous, published = {}, {}
    for step in range(plan["decode_steps"]):
        position = context + step
        for request in range(plan["batch_size"]):
            card = request % 8
            for layer in range(model.SOURCE_LAYERS[0], 40):
                rows = streams[request, step, layer]
                source = max(s for s in model.SOURCE_LAYERS if s <= layer)
                ratio = 1 if source == 20 else 2
                if layer == source:
                    activation = (
                        rows.get("attention.hc_pre_rms.ready")
                        or rows["attention.hc_pre_rms"]
                    )[0]
                    (proj,) = rows["compressor.projection"]
                    inputs = [proj["id"]]
                    if proj["output_dtype"] != ("fp32" if ratio == 2 else "bf16"):
                        raise ValueError(
                            "compressor output precision disagrees with compression ratio"
                        )
                    if ratio == 2:
                        (score,) = rows["compressor.gate"]
                        (stored,) = rows["compressor.partial"]
                        slot = position % 2
                        slot_offset = model.state_offset(request, layer, slot)
                        if (
                            not score.get("native_compressor_projection")
                            or score["output_dtype"] != "fp32"
                            or stored["deps"] != [proj["id"], score["id"]]
                            or (stored["state_slot"], stored["version"])
                            != (slot, position + 1)
                            or stored["state_offset_bytes"] != slot_offset
                            or slot_offset + model.STATE_SLOT_BYTES > capacities[card]
                            or stored["bytes"] != model.STATE_SLOT_BYTES
                        ):
                            raise ValueError(
                                "compressor partial write has the wrong slot, version or capacity"
                            )
                        prev = previous.get((request, layer))
                        previous[request, layer] = stored["id"]
                        if slot:
                            left, right = rows["compressor.partial_read"]
                            for offset, read, dep in (
                                (0, left, activation["id"] if prev is None else prev),
                                (1, right, stored["id"]),
                            ):
                                if (
                                    read["deps"] != [dep]
                                    or (read["state_slot"], read["version"])
                                    != (offset, position + offset)
                                    or read["initial_state"]
                                    != (offset == 0 and prev is None)
                                    or read["state_offset_bytes"]
                                    != model.state_offset(request, layer, offset)
                                    or read["bytes"] != model.STATE_SLOT_BYTES
                                ):
                                    raise ValueError(
                                        "compressor pool read is stale or uses the wrong partial slot"
                                    )
                            inputs = [left["id"], right["id"]]
                    (hidden,) = rows["compressor.hidden_read"]
                    if hidden["deps"] != [activation["id"]]:
                        raise ValueError(
                            "compressor hidden input bypassed normalization"
                        )
                    if (position + 1) % ratio == 0:
                        (release,) = rows["compressor.pool_norm.ready"]
                        (written,) = (ops[i] for i in release["deps"])
                        gamma = placements[
                            f"layers.{layer}.attn.compressor.norm.weight"
                        ]
                        if (
                            gamma["mapping"] != model.GAMMA_LAYOUT
                            or gamma["storage_dtype"] != "BF16"
                            or gamma["owner_core"] != 0
                            or gamma["owner_offset"] + model.GAMMA_BYTES
                            > limits[card, 0]
                        ):
                            raise ValueError(
                                "compressor normalization weight is outside owner SRAM"
                            )
                        ref = {
                            "tensor": gamma["tensor_id"],
                            "offsets": [gamma["owner_offset"]],
                            "bytes_per_core": model.GAMMA_BYTES,
                        }
                        op, store, reserve = phase(
                            ops, release, written, f"pool{ratio}", ref
                        )
                        (pack,) = rows["kv.index_rotate_pack"]
                        packing_input = (
                            rows["kv.index_rotate_pack.reserve"][0]
                            if pack["kind"] == "index_pack"
                            else pack
                        )
                        packing_output = rows.get(
                            "kv.index_rotate_pack.port_delivery",
                            rows.get("kv.index_rotate_pack.publish_read", [pack]),
                        )[0]
                        (append,) = rows["kv.append"]
                        (noc,) = (ops[dep] for dep in append["deps"])
                        if (
                            reserve["deps"] != inputs
                            or store["bytes"]
                            != (
                                2 * model.WIDTH
                                if ratio == 1
                                else 2 * model.STATE_SLOT_BYTES
                            )
                            or op["shape"] != [ratio, model.WIDTH]
                            or op["output_dtype"] != "bf16"
                            or release["id"] not in packing_input["deps"]
                            or noc["deps"] != [packing_output["id"]]
                            or append["offset"]
                            != (append["version"] - 1) * append["bytes"]
                        ):
                            raise ValueError(
                                "compressed KV publish bypassed local normalization or changed its address"
                            )
                        published[request, layer] = append["id"]
                    elif rows.get("compressor.pool_norm") or rows.get(
                        "compressor.partial_read"
                    ):
                        raise ValueError(
                            "partial write produced an early compressed KV version"
                        )
                prior = published.get((request, source))
                for name in ("index.full_scan", "kv.selected"):
                    for reader in rows.get(name, ()):
                        last = [
                            dep
                            for dep in reader["deps"]
                            if ops[dep]["name"] == "kv.append"
                        ]
                        if reader["source"] != source or last != (
                            [] if prior is None else [prior]
                        ):
                            raise ValueError(
                                "KV reader did not wait for the latest published source version"
                            )
