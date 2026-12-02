"""Check complete owner packing, compressed-group frequencies and publication."""

from . import index_pack as model
from .router_core import beat_bytes


def check(rows, ops, plan, request, step, layer, placements, limits):
    position = plan["context_len"] + step
    ratio = plan["parameter_shapes"]["compress_ratios"][layer]
    owner = request % 8
    hardware = plan["hardware"]

    def one(name):
        (node,) = rows[name]
        return node

    for role, name in model.NAMES.items():
        expected = (
            layer in plan["parameter_shapes"]["index_source_layers"]
            if role == "query"
            else layer in (2, 8, 14, 20) and (position + 1) % ratio == 0
        )
        if not expected:
            if rows.get(name):
                raise ValueError(
                    "index/source pack launched outside its source boundary"
                )
            continue
        room, stored, frequency, read, core, written, done = (
            one(name + suffix)
            for suffix in (
                ".reserve",
                ".input_store",
                ".frequency_read",
                ".sram_read",
                "",
                ".sram_write",
                ".ready",
            )
        )
        rd, wr, _, capacity = model.PROFILES[role]
        resident = model.GAMMA_BYTES if role == "source" else 0
        start = (
            hardware["source_rope_constants"]["offset"] + step * 256
            if role == "source" and ratio == 2
            else hardware["rope_constants"]["offset"] + (2 * step + 1) * 256
        )
        if (
            (room["kind"], stored["kind"], frequency["kind"], done["kind"])
            != ("reserve", "sram", "sram", "release")
            or core["output_dtype"]
            != ("fp4+e8m0" if role == "query" else "fp4+e4m3+e8m0")
            or any(
                (n["card"], n["core"], n["cores"]) != (owner, 0, 1)
                for n in (room, stored, frequency, read, core, written, done)
            )
            or room["bytes"] != capacity - resident
            or room["reservation_bytes_per_core"] != capacity - resident
            or any(n["buffer_id"] != room["buffer_id"] for n in (stored, done))
            or frequency["deps"] != [room["id"]]
            or frequency["bytes"] != 256
            or frequency["constant_offset"] != start
            or frequency["frequency_position"]
            != (position if role == "query" else position + 1 - ratio)
            or stored["bytes"] != (8448 if role == "query" else 1536)
            or any(
                b["deps"] != [a["id"]]
                for a, b in ((stored, read), (read, core), (core, written))
            )
            or any(
                n["kind"] != "sram"
                or n["bytes"] != beat_bytes(beats)
                or n["sram_beats"] != [list(v) for v in beats]
                or n["segments"] != 1
                for n, beats in ((read, rd), (written, wr))
            )
            or (
                core["kind"],
                core["shape"],
                core["dtype"],
                core["layout"],
                core["native_opcode"],
                core["local_witness"],
            )
            != (
                "index_pack",
                model.shape(role),
                "bf16",
                "contiguous",
                role,
                model.witness(role),
            )
            or written["packed_outputs"] != model.output_layout(role)
        ):
            raise ValueError(
                "index/source pack phase, frequency or SRAM profile differs"
            )
        inputs = []
        if role == "query":
            projection = one("index.q_projection")
            if (
                room["deps"] != [projection["id"]]
                or projection.get("output_column_partition")
                != (
                    "owner-contiguous"
                    if projection.get("output_on_owner")
                    else "balanced-contiguous-136"
                )
                or projection.get("output_dtype") != "bf16"
            ):
                raise ValueError(
                    "index query partition differs from the gathered BF16 input"
                )
            readers = {n["core"]: n for n in rows[name + ".projection_read"]}
            deliveries = {n["core"]: n for n in rows[name + ".projection_delivery"]}
            if set(readers) != (
                {0} if projection.get("output_on_owner") else set(range(136))
            ) or set(deliveries) != (
                set() if projection.get("output_on_owner") else set(range(1, 136))
            ):
                raise ValueError("index query gather omitted a projection shard")
            for c, n in readers.items():
                lo, hi = (
                    (0, 4096)
                    if projection.get("output_on_owner")
                    else (4096 * c // 136, 4096 * (c + 1) // 136)
                )
                if (
                    n["deps"],
                    n["bytes"],
                    n["column_begin"],
                    n["column_end"],
                    n["card"],
                    n["cores"],
                ) != ([room["id"]], 2 * (hi - lo), lo, hi, owner, 1):
                    raise ValueError(
                        "index query gather changed its source or byte range"
                    )
                if c:
                    d = deliveries[c]
                    if (d["deps"], d["bytes"], d["src"], d["dst"]) != (
                        [n["id"]],
                        n["bytes"],
                        owner * 160 + c // 34 * 40 + c % 34,
                        owner * 160,
                    ):
                        raise ValueError("index query gather used the wrong router")
                    n = d
                inputs.append(n["id"])
            consumer = one(
                "index.score.ready" if rows.get("index.score.ready") else "index.score"
            )
            if done["deps"] != [consumer["id"]]:
                raise ValueError("index query storage released before dot consumption")
        else:
            gamma = placements[f"layers.{layer}.attn.indexer.k_norm.weight"]
            if (
                gamma["mapping"],
                gamma["storage_dtype"],
                gamma["owner_core"],
                gamma["planned_bytes"],
            ) != (model.GAMMA_LAYOUT, "BF16", 0, 256) or gamma[
                "owner_offset"
            ] + 256 > limits[
                owner, 0
            ]:
                raise ValueError("index key normalization weight is outside owner SRAM")
            if (
                read["tensor"] != gamma["tensor_id"]
                or read["gamma_offset"] != gamma["owner_offset"]
            ):
                raise ValueError("index key normalization read the wrong gamma")
            if room["deps"] != [
                one("index.key_projection")["id"],
                one("compressor.pool_norm.ready")["id"],
            ]:
                raise ValueError("source packing bypassed latent or key projection")
            n = one(name + ".input_read")
            if (n["deps"], n["bytes"], n["core"], n["cores"]) != (
                [room["id"]],
                1280,
                0,
                1,
            ):
                raise ValueError("source packing input is incomplete")
            inputs.append(n["id"])
            published = one(name + ".publish_read")
            if published["deps"] != [written["id"]] or published["bytes"] != 356:
                raise ValueError("compressed source published before packed output")
            port = (request + layer) % 8
            if port // 2:
                d = one(name + ".port_delivery")
                if (d["deps"], d["bytes"], d["src"], d["dst"]) != (
                    [published["id"]],
                    356,
                    owner * 160,
                    owner * 160 + port // 2 * 40,
                ):
                    raise ValueError("compressed source reached the wrong HBM die")
                published = d
            append = one("kv.append")
            (delivery,) = [ops[i] for i in append["deps"]]
            if (
                delivery["deps"] != [published["id"]]
                or append["bytes"] != 356
                or done["deps"] != [append["id"]]
            ):
                raise ValueError(
                    "compressed source storage released before HBM visibility"
                )
        if stored["deps"] != [*inputs, frequency["id"]]:
            raise ValueError("index/source input store bypassed a producer")
