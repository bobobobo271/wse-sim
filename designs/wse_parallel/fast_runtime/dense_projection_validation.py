"""Validate physical dense shards, scale backing and complete result publication."""

from . import dense_projection as model
from .router_core import beat_bytes


def check(rows, ops, plan, request, layer, placements, limits):
    owner = request % 8

    def one(name):
        (node,) = rows[name]
        return node

    def router(core):
        return owner * 160 + core // 34 * 40 + core % 34

    for name, (_, k, n, precision, groups) in model.ROLES.items():
        expected = (
            name != "index.q_projection"
            or layer in plan["parameter_shapes"]["index_source_layers"]
        )
        if not expected:
            if rows.get(name):
                raise ValueError(
                    "dense index projection launched outside an index source"
                )
            continue
        join, output, end = (
            one(name + s) for s in ("", ".output_reserve", ".output_release")
        )
        weight = placements[model.tensor_id(name, layer)]
        mapping = list(model.shards(n, groups, weight["first_core"]))
        if (
            not join.get("dense_projection")
            or not join.get("output_on_owner")
            or (join["shape"], join["groups"], join["output_dtype"])
            != ([1, k, n], groups, "bf16")
            or weight["mapping"] != model.LAYOUT
            or weight["local_weight_layout"] != model.WEIGHT_LAYOUT
            or weight["planned_bytes"]
            != groups * n * k * (2 if precision == "bf16" else 1)
            or weight["tier"] != "SRAM"
            or (
                output["core"],
                output["cores"],
                output["bytes"],
                output["reservation_bytes_per_core"],
            )
            != (0, 1, 2 * n * groups, 2 * n * groups)
            or end["deps"] != [one("mhc.attention.post.ready")["id"]]
            or end["buffer_id"] != output["buffer_id"]
            or join["output_buffer_id"] != output["buffer_id"]
        ):
            raise ValueError("dense placement, output allocation or lifetime differs")
        parts = {}
        for suffix in (
            ".shard_output_reserve",
            ".reserve",
            ".activation_read",
            ".input_store",
            ".sram_read",
            ".shard",
            ".sram_write",
            ".scratch_release",
            ".result_read",
            ".shard_output_release",
        ):
            nodes = rows[name + suffix]
            parts[suffix] = {node["core"]: node for node in nodes}
            if len(nodes) != 136 or set(parts[suffix]) != set(range(136)):
                raise ValueError(
                    "dense projection omitted or duplicated a physical core"
                )
        stores = {node["column_begin"]: node for node in rows[name + ".result_store"]}
        deliveries = {node["core"]: node for node in rows[name + ".result_delivery"]}
        if len(stores) != 136 or set(deliveries) != set(range(1, 136)):
            raise ValueError("dense result gather omitted a shard")
        if precision == "fp8":
            scale = placements[model.tensor_id(name, layer, "scale")]
            fetches = {node["core"]: node for node in rows[name + ".scale_fetch"]}
            offsets, allocated = [0] * 136, 0
            for core, _, lo, hi in sorted(mapping):
                offsets[core] = allocated
                allocated += ((hi - lo) * (k // 32) + 63) // 64 * 64
            if (
                scale["tier"] != "HBM"
                or scale["planned_bytes"] != allocated
                or scale["valid_bytes"] != groups * n * k // 32
                or scale["core_offsets"] != offsets
                or any(base % 64 for base in scale["card_offsets"])
                or len(fetches) != 136
            ):
                raise ValueError("dense FP8 scales do not have complete HBM backing")
        expected_map, returned = [], []
        for core, group, lo, hi in mapping:
            columns = hi - lo
            key = model.configuration(precision, k, columns)
            rd, wr, _, capacity = model.PROFILES[key]
            (
                result,
                room,
                activation,
                stored,
                read,
                compute,
                write,
                freed,
                result_read,
                result_free,
            ) = (parts[s][core] for s in parts)
            weight_bytes = k * columns * (2 if precision == "bf16" else 1)
            if (
                weight["core_row_counts"][core] != columns
                or weight["core_offsets"][core] + weight_bytes > limits[owner, core]
                or result["deps"] != [output["id"]]
                or result["bytes"] != 512
                or room["deps"] != [result["id"]]
                or room["bytes"] != capacity - weight_bytes - 512
                or room["reservation_bytes_per_core"] != room["bytes"]
                or activation["deps"] != [room.get("code_ready_op", room["id"])]
                or stored["deps"][0] != activation["id"]
                or stored["buffer_id"] != room["buffer_id"]
                or freed["buffer_id"] != room["buffer_id"]
                or freed["deps"] != [write["id"]]
                or any(
                    node["deps"] != [parent["id"]]
                    for parent, node in (
                        (stored, read),
                        (read, compute),
                        (compute, write),
                        (write, result_read),
                    )
                )
                or read["resident_reads"]
                != {
                    "tensor": weight["tensor_id"],
                    "offset": weight["core_offsets"][core],
                    "bytes": weight_bytes,
                }
                or (
                    compute["kind"],
                    compute["shape"],
                    compute["dtype"],
                    compute["layout"],
                    compute["native_opcode"],
                    compute["local_witness"],
                )
                != (
                    "dense_projection",
                    [1, k, columns],
                    precision,
                    "K-major",
                    key,
                    model.witness(precision, k, columns),
                )
                or any(
                    (node["card"], node["core"], node["cores"]) != (owner, core, 1)
                    for node in (
                        result,
                        room,
                        activation,
                        stored,
                        read,
                        compute,
                        write,
                        freed,
                        result_read,
                        result_free,
                    )
                )
                or any(
                    node["bytes"] != beat_bytes(beats)
                    or node["sram_beats"] != [list(b) for b in beats]
                    or node["segments"] != 1
                    for node, beats in ((read, rd), (write, wr))
                )
            ):
                raise ValueError("dense physical shard, phase or storage differs")
            size = 2 * k if precision == "bf16" else k + k // 32
            if activation["bytes"] != size or stored["bytes"] != size + (
                k // 32 * columns if precision == "fp8" else 0
            ):
                raise ValueError("dense input copy byte count differs")
            if precision == "fp8":
                fetch = fetches[core]
                if (
                    fetch["deps"],
                    fetch["bytes"],
                    fetch["offset"],
                    fetch["tensor"],
                    fetch["port"],
                ) != (
                    [room.get("code_ready_op", room["id"])],
                    k // 32 * columns,
                    scale["card_offsets"][owner] + scale["core_offsets"][core],
                    scale["tensor_id"],
                    core // 34 * 2 + core % 2,
                ) or scale[
                    "core_offsets"
                ][
                    core
                ] + fetch[
                    "bytes"
                ] > scale[
                    "planned_bytes"
                ]:
                    raise ValueError("dense scale range or HBM port differs")
                arrival = ops[stored["deps"][1]]
                if arrival["name"] == name + ".scale_delivery":
                    response = ops[arrival["deps"][0]]
                    if (arrival["src"], arrival["dst"], arrival["bytes"]) != (
                        response["dst"],
                        router(core),
                        fetch["bytes"],
                    ):
                        raise ValueError("dense scale delivery went to the wrong core")
                else:
                    response = arrival
                    if response.get("dst") != router(core):
                        raise ValueError("dense scale response is not local")
                if (
                    response["name"] != "hbm.read_data"
                    or response["deps"] != [fetch["id"]]
                    or response["bytes"] != fetch["bytes"]
                ):
                    raise ValueError("dense kernel consumed an incomplete scale fetch")
            elif stored["deps"] != [activation["id"]]:
                raise ValueError("BF16 dense shard has undeclared inputs")
            begin, finish = group * n + lo, group * n + hi
            target = stores[begin]
            arrival = result_read
            if core:
                arrival = deliveries[core]
                if (
                    arrival["deps"],
                    arrival["src"],
                    arrival["dst"],
                    arrival["bytes"],
                ) != ([result_read["id"]], router(core), router(0), 2 * columns):
                    raise ValueError("dense output routed to the wrong owner")
            if (
                (
                    result_read["bytes"],
                    result_read["column_begin"],
                    result_read["column_end"],
                    result_read["buffer_id"],
                )
                != (2 * columns, begin, finish, result["buffer_id"])
                or (
                    target["deps"],
                    target["column_end"],
                    target["bytes"],
                    target["core"],
                    target["buffer_id"],
                )
                != ([arrival["id"]], finish, 2 * columns, 0, output["buffer_id"])
                or result_free["deps"] != [target["id"]]
                or result_free["buffer_id"] != result["buffer_id"]
            ):
                raise ValueError("dense output column coverage or visibility differs")
            expected_map.append(
                {
                    "core": core,
                    "group": group,
                    "begin": lo,
                    "end": hi,
                    "producer": compute["id"],
                }
            )
            returned.append(target["id"])
        if join["shards"] != expected_map or join["deps"] != returned:
            raise ValueError("dense projection published incomplete shards")
