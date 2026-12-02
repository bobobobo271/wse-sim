"""Continuous mHC program leases and completion-gated persistent coefficients.

The local execution profiles remain unchanged. Cold whole-image HBM/NoC loads
precede the existing residual fanout. Persistent slots are carved from the
already budgeted workspace; the ledger records versions, not numerical values.
"""

from collections import Counter, defaultdict
import json
from itertools import islice
from pathlib import Path

from .code_layout import place_images, validate_backings
from .code_loader import append_load
from .dense_code import headroom

MODEL = "wse-mhc-continuous-cold-code-v1"
SLOT = 256
REQUEST_BYTES = 82 * SLOT


def contexts(plan, placements):
    limit = plan.get("mhc_code_residency", {}).get(
        "original_operation_count", len(plan["operations"])
    )
    ops = plan["operations"]
    # Only mHC nodes and its three field-consumer stores require name lookup.
    # Indexing every unrelated expert/tile node makes B8 validation exceed RAM.
    consumer_names = {
        "attention.hc_pre_rms.input_store",
        "ffn.hc_pre_rms.input_store",
        "output.hc_pre_norm.input_store",
    }
    names = {
        (o["request"], o["step"], o["layer"], o["name"]): o
        for o in islice(ops, limit)
        if o["name"].startswith("mhc.") or o["name"] in consumer_names
    }
    ends = [o for o in names.values() if o["name"].endswith(".sinkhorn.sram_write")]
    wanted = {o["id"] for o in ends}
    successors = defaultdict(list)
    reserves = {
        o["buffer_id"]: o
        for o in islice(ops, limit)
        if o["kind"] == "reserve" and o["name"].startswith("mhc.")
    }
    for op in islice(ops, limit):
        for parent in op["deps"]:
            if parent in wanted:
                successors[parent].append(op)
    for end in ends:
        branch = end["name"].split(".")[1]
        prefix = f"mhc.{branch}"
        key = end["request"], end["step"], end["layer"]

        def get(suffix, key=key, prefix=prefix):
            return names[*key, prefix + suffix]

        projection = get(".coefficients")
        first = placements[projection["tp_tensor"]]["first_core"]
        lanes = [(first + i) % 136 for i in range(24)]
        physical = [0, *[c for c in lanes if c]]
        gathered, internal = [], [get(".coefficient_rms.reserve")]
        for ident in projection["deps"]:
            release = ops[ident]
            internal.append(reserves[release["buffer_id"]])
            for i in release["deps"]:
                writer = ops[i]
                if (
                    writer["name"] != prefix + ".coefficients.gather_store"
                    or writer["bytes"] != 4
                ):
                    raise ValueError("mHC coefficient publication differs")
                gathered.append((writer, writer["coefficient_index"] * 4))
        if sorted(off for _, off in gathered) != list(range(0, 96, 4)):
            raise ValueError("mHC gather lacks exactly 24 coefficient words")
        consumers = []
        for reserve in successors[end["id"]]:
            stem = reserve["name"].removesuffix(".reserve")
            if reserve["kind"] != "reserve":
                raise ValueError("unclassified mHC output consumer")
            post = stem in ("mhc.attention.post", "mhc.ffn.post")
            if not post and stem not in (
                "attention.hc_pre_rms",
                "ffn.hc_pre_rms",
                "output.hc_pre_norm",
            ):
                raise ValueError("unknown mHC coefficient field consumer")
            store = names[
                reserve["request"],
                reserve["step"],
                reserve["layer"],
                stem + ".input_store",
            ]
            consumers.append((store, 16 if post else 0, 80 if post else 16))
        if (
            len(consumers) != 2
            or projection["shape"] != [1, 20480, 24]
            or projection["dtype"] != "fp32"
        ):
            raise ValueError("mHC shape or full output consumer coverage differs")
        yield {
            "key": key,
            "branch": branch,
            "end": end,
            "source": get(".coefficients.activation_read"),
            "rms_read": get(".coefficient_rms.sram_read"),
            "rms_write": get(".coefficient_rms.sram_write"),
            "sink_read": get(".sinkhorn.sram_read"),
            "gathered": gathered,
            "consumers": consumers,
            "internal": internal,
            "first": first,
            "physical": physical,
            "role": str(lanes.index(0)) if 0 in lanes else "none",
        }


def workspace_bases(memory, hardware):
    budget = hardware["memory_plan"]
    result = {}
    for row in memory["per_core"]:
        base = row["weight_bytes"] + sum(
            budget[k]
            for k in (
                "per_core_code_bytes",
                "per_core_stack_bytes",
                "per_core_staging_bytes",
            )
        )
        if (
            base
            + budget["per_core_workspace_bytes"]
            + budget["per_core_communication_bytes"]
            != row["swa_base_offset_bytes"]
        ):
            raise ValueError(
                "workspace/code/stack/staging/communication physical bounds differ"
            )
        result[f"{row['card']}.{row['core']}"] = base
    return result


def accesses(context, token, base):
    request, step, layer = context["key"]
    slot = layer * 2 + (context["branch"] == "ffn")
    version = step * 80 + slot
    output = slot * SLOT
    rows = [
        *((o, "write", 80 * SLOT + off, 4) for o, off in context["gathered"]),
        (context["rms_read"], "read", 80 * SLOT, 96),
        (context["rms_write"], "write", 81 * SLOT, 96),
        (context["sink_read"], "read", 81 * SLOT, 96),
        (context["end"], "write", output, 96),
        *((o, "read", output + off, size) for o, off, size in context["consumers"]),
    ]
    return [
        (
            o,
            {
                "buffer_id": token,
                "mode": mode,
                "offset": off,
                "bytes": size,
                "address": base + off,
                "version": version,
            },
        )
        for o, mode, off, size in rows
    ]


def nested_bounds(programs, plan, catalog):
    retained = {
        (r["card"], r["core"]): r["retained_output_bound"]
        for r in headroom(plan)["bounds"]
    }
    maximum = 0
    for c in programs:
        used = Counter()
        used[0] += catalog["owner_roles"][c["role"]]["sinkhorn_temporary_bytes"]
        for r in c["internal"]:
            for core in range(r["core"], r["core"] + r["cores"]):
                used[core] += r["reservation_bytes_per_core"]
        for core, amount in used.items():
            maximum = max(maximum, amount + retained.get((c["end"]["card"], core), 0))
    if maximum > plan["hardware"]["memory_plan"]["per_core_staging_bytes"]:
        raise ValueError("nested mHC allocations exceed available staging")
    return maximum


def attach(plan, memory, placements):
    if plan.get("mhc_code_residency"):
        raise ValueError("mHC code policy already applied")
    catalog = json.loads(Path(__file__).with_name("mhc_code_images.json").read_text())
    programs = list(contexts(plan, placements))
    if len(programs) != 80 * plan["batch_size"] * plan["decode_steps"]:
        raise ValueError("incomplete continuous mHC programs")
    bound = nested_bounds(programs, plan, catalog)
    ops, budget = plan["operations"], plan["hardware"]["memory_plan"]
    slot = budget["per_core_code_image_bytes"]
    if (
        max((i["text_bytes"] + 63) // 64 * 64 for i in catalog["images"].values())
        > slot
    ):
        raise ValueError("continuous mHC executable exceeds code slot")
    original_count = len(ops)
    bases = workspace_bases(memory, plan["hardware"])
    plan["persistent_workspace_bases"] = bases
    backings = place_images(memory, "mhc", catalog["images"])

    def add(template, kind, name, deps, **fields):
        ident = len(ops)
        ops.append(
            {
                "id": ident,
                "kind": kind,
                "name": name,
                "deps": deps,
                **{
                    k: template[k]
                    for k in ("request", "step", "layer", "card", "core", "cores")
                },
                **fields,
            }
        )
        return ops[-1]

    final_tokens = {
        o["request"]: o
        for o in ops
        if o["name"] == "token.select" and o["step"] == plan["decode_steps"] - 1
    }
    leases = {}
    for request, final in sorted(final_tokens.items()):
        offset = (request // 8) * REQUEST_BYTES
        if offset + REQUEST_BYTES > budget["per_core_workspace_bytes"]:
            raise ValueError("persistent mHC request slots exceed workspace")
        base = bases[f"{final['card']}.0"] + offset
        token = f"mhc-state/{request}"
        acquire = add(
            final,
            "reserve",
            "state.mhc.acquire",
            [],
            core=0,
            cores=1,
            buffer_id=token,
            persistent_layout={
                "workspace_offset": offset,
                "bytes": REQUEST_BYTES,
                "address": base,
            },
            allocation_claims=[
                {
                    "pool": "workspace",
                    "core": 0,
                    "cores": 1,
                    "bytes_per_core": REQUEST_BYTES,
                }
            ],
        )
        release = add(
            final,
            "release",
            "state.mhc.release",
            [final["id"]],
            core=0,
            cores=1,
            buffer_id=token,
        )
        leases[request] = {"acquire": acquire["id"], "release": release["id"]}
    mappings, payload = [], 0
    for c in programs:
        end, source = c["end"], c["source"]
        variant = catalog["owner_roles"][c["role"]]
        token = f"mhc-code/{end['id']}"
        claims = [
            {"pool": "code", "core": core, "cores": 1, "bytes_per_core": slot}
            for core in c["physical"]
        ]
        claims.append(
            {
                "pool": "staging",
                "core": 0,
                "cores": 1,
                "bytes_per_core": variant["sinkhorn_temporary_bytes"],
            }
        )
        lease = ops[leases[end["request"]]["acquire"]]
        original_deps = list(source["deps"])
        acquire = add(
            end,
            "reserve",
            "code.mhc.acquire",
            [*original_deps, lease["id"]],
            buffer_id=token,
            allocation_claims=claims,
        )
        release = add(end, "release", "code.mhc.release", [end["id"]], buffer_id=token)
        loads = []
        for item in variant["images"]:
            core = c["physical"][item["native_core"]]
            image = catalog["images"][item["image"]]
            backing = backings[end["card"], item["image"]]
            ids = append_load(
                ops,
                {**end, "core": core, "cores": 1},
                acquire,
                image,
                backing,
                "mhc",
                group=True,
            )
            loads.append(
                {
                    "core": core,
                    "image": item["image"],
                    **dict(
                        zip(
                            (
                                "transfer_acquire",
                                "read",
                                "flow",
                                "visible",
                                "transfer_release",
                            ),
                            ids,
                            strict=True,
                        )
                    ),
                }
            )
            payload += backing["bytes"]
        ready = add(
            end, "barrier", "code.mhc.ready", [r["transfer_release"] for r in loads]
        )
        source["deps"].append(ready["id"])
        for op, access in accesses(
            c, lease["buffer_id"], lease["persistent_layout"]["address"]
        ):
            if "persistent_accesses" in op:
                raise ValueError("mHC persistent access already registered")
            op["persistent_accesses"] = [access]
        mappings.append(
            {
                "writer": end["id"],
                "source": source["id"],
                "source_original_deps": original_deps,
                "owner_role": c["role"],
                "first_lane": c["first"],
                "acquire": acquire["id"],
                "release": release["id"],
                "ready": ready["id"],
                "loads": loads,
            }
        )
    report = {
        "model": MODEL,
        "catalog": catalog,
        "contexts": mappings,
        "workspace_leases": leases,
        "original_operation_count": original_count,
        "expected_code_payload_bytes": payload,
        "nested_staging_bound_bytes": bound,
        "backings": list(
            {(v["card"], v["image"]): v for v in backings.values()}.values()
        ),
        "all_core_programs_covered": False,
        "coverage": "complete continuous 24 coefficient programs plus owner RMS/Sinkhorn; persistent pre/post/combine fields",
    }
    plan["mhc_code_residency"] = report
    memory["mhc_code_residency"] = {
        "model": MODEL,
        "backings": report["backings"],
        "all_core_programs_covered": False,
    }
    memory["persistent_mhc_workspace"] = {
        "bytes_per_request": REQUEST_BYTES,
        "source": "existing per_core_workspace_bytes reservation",
        "per_card_owner_bytes": {
            str(card): len(range(card, plan["batch_size"], 8)) * REQUEST_BYTES
            for card in range(8)
        },
    }
    return report
