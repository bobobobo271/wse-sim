"""Audit real continuous mHC images, arenas and production result lifetimes.

This is a storage-contract audit, not runtime code-residency execution evidence.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from fast_runtime.driver import load, sha, write
from fast_runtime.dense_code import headroom


def read(path):
    return json.loads(path.read_text())


def phase(name):
    return (
        int(name[1:3]) + 1
        if name.startswith("p")
        else {"gather": 25, "rms": 26, "sink": 27}[name.split("_")[0]]
    )


def native_contract(portfolio, catalog):
    programs = {p["program_id"]: p for p in catalog["programs"]}
    result = {}
    for entry in portfolio["entries"]:
        if entry["reference_summary"]["scope"] != "mhc_composite":
            continue
        root = Path(entry["native_command"][1])
        manifest = read(root / "manifest.json")
        program = programs[entry["id"]]
        if (
            sha(root / "manifest.json") != entry["native_input_manifest_sha256"]
            or program["native_manifest_sha256"]
            != entry["native_input_manifest_sha256"]
        ):
            raise ValueError("continuous mHC manifest changed")
        for name, digest in manifest["file_sha256"].items():
            if sha(root / name) != digest:
                raise ValueError(f"native input changed: {name}")
        if sha(root.parent / "origin/source.py") != manifest["source_sha256"]:
            raise ValueError("continuous PyPTO source differs from native manifest")
        graph_path = root.parent / "origin/graph.json"
        graph = read(graph_path)
        mapped = read(root / "mapped_operations.json")
        original_ops = {o["op_id"]: o for o in graph["operations"]}
        actual_ops = [o for group in mapped for o in group["operations"]]
        if len(actual_ops) != len(original_ops) or any(
            {k: v for k, v in op.items() if k not in ("pc_begin", "pc_end")}
            != {
                k: v
                for k, v in original_ops[op["op_id"]].items()
                if k not in ("pc_begin", "pc_end")
            }
            for op in actual_ops
        ):
            raise ValueError(
                "origin graph differs from sealed native mapped operations"
            )
        physical = manifest["physical_cores"]
        first = manifest["first_lane"]
        lanes = [(first + i) % 136 for i in range(24)]
        if physical != [0, *[c for c in lanes if c]]:
            raise ValueError("native physical core mapping differs")
        owners = {int(k): v for k, v in manifest["phase_owners"].items()}
        if any(physical[owners[i + 1]] != c for i, c in enumerate(lanes)) or any(
            owners[i] != 0 for i in (25, 26, 27)
        ):
            raise ValueError("RMS/Sinkhorn does not remain on the coefficient owner")
        regions = {
            (int(a), int(n), int(r))
            for a, n, r, tier in (
                line.split() for line in (root / "regions.tsv").read_text().splitlines()
            )
            if tier == "sram"
        }
        tensors = {t["tensor_id"]: t for t in graph["tensors"]}
        arenas, per_core = Counter(), Counter()
        for tensor in tensors.values():
            if not tensor["bytes"]:
                continue
            p = phase(tensor["tensor_id"])
            core = physical[owners[p]]
            size = (tensor["bytes"] + 255) // 256 * 256
            if (tensor["address"], size, core // 34 * 40 + core % 34) not in regions:
                raise ValueError(
                    "tensor allocation is outside sealed native SRAM regions"
                )
            arenas[p] += size
            per_core[core] += size
        mid, out = tensors["rms_mix"], tensors["sink_out_buffer"]
        for t in (mid, out):
            if (t["dtype"], t["shape"], t["bytes"]) != ("FP32", [1, 24], 96):
                raise ValueError(
                    "mHC handoff/output is not a complete FP32 coefficient vector"
                )
        if int((root / "core0/output_address.txt").read_text()) != out["address"]:
            raise ValueError("native checked output differs from the persistent result")
        images = []
        for item in program["images"]:
            core = item["native_core"]
            image = catalog["images"][item["image"]]
            if (
                sha(root / f"core{core}/kernel.elf") != item["image"]
                or int((root / f"core{core}/code_size.txt").read_text())
                != image["text_bytes"]
            ):
                raise ValueError(
                    "mHC image differs from its actual physical-core program"
                )
            images.append(
                {
                    "core": physical[core],
                    "native_core": core,
                    "image": item["image"],
                    "text_bytes": image["text_bytes"],
                    "native_data_bytes_including_resident_weights": per_core[
                        physical[core]
                    ],
                }
            )
        result[str(first)] = {
            "program_id": entry["id"],
            "manifest_sha256": sha(root / "manifest.json"),
            "origin_graph_sha256": sha(graph_path),
            "images": images,
            "data_bytes_by_native_phase": dict(arenas),
            "rms_output": mid,
            "final_output": out,
            "sinkhorn_temporary_bytes_excluding_persistent_output": arenas[27] - 256,
        }
    return result


def runtime_catalog(variants, portfolio_hash):
    """Derive compact runtime data only from the audited complete native images."""
    images, roles = {}, {}
    for first, variant in variants.items():
        lanes = [(int(first) + i) % 136 for i in range(24)]
        role = str(lanes.index(0)) if 0 in lanes else "none"
        for item in variant["images"]:
            images[item["image"]] = {
                "elf_sha256": item["image"],
                "text_bytes": item["text_bytes"],
            }
        row = {
            "reference_first_lane": int(first),
            "program_id": variant["program_id"],
            "manifest_sha256": variant["manifest_sha256"],
            "origin_graph_sha256": variant["origin_graph_sha256"],
            "images": [
                {"native_core": i["native_core"], "image": i["image"]}
                for i in variant["images"]
            ],
            "sinkhorn_temporary_bytes": variant[
                "sinkhorn_temporary_bytes_excluding_persistent_output"
            ],
        }
        if role in roles and roles[role]["images"] != row["images"]:
            raise ValueError("one mHC owner role has incompatible native executables")
        roles.setdefault(role, row)
    return {
        "schema_version": "wse-mhc-continuous-code-images-1",
        "portfolio_sha256": portfolio_hash,
        "images": images,
        "owner_roles": roles,
    }


def production_contract(bundle, variants):
    plan = load(bundle)
    ops = plan["operations"]
    placements = {r["tensor_id"]: r for r in read(bundle / "tensor_placement.json")}
    names = {(o["request"], o["step"], o["layer"], o["name"]): o for o in ops}
    successors = defaultdict(list)
    reserves_by_buffer = defaultdict(list)
    for o in ops:
        if o["kind"] == "reserve":
            reserves_by_buffer[o["buffer_id"]].append(o)
        for p in o["deps"]:
            successors[p].append(o)

    def owner_column(first):
        lanes = [(int(first) + i) % 136 for i in range(24)]
        return lanes.index(0) if 0 in lanes else None

    # The core programs use logical instance IDs; physical placement belongs to
    # the SoC route table. Prove identical ELF/arena geometry before reuse.
    classes = {}
    for first, variant in variants.items():
        key = owner_column(first)
        signature = [
            (
                i["native_core"],
                i["image"],
                i["text_bytes"],
                i["native_data_bytes_including_resident_weights"],
            )
            for i in variant["images"]
        ]
        if key in classes and classes[key][1] != signature:
            raise ValueError("same owner role has different executable images")
        classes.setdefault(key, (first, signature))
    output_bounds = {
        (r["card"], r["core"]): r["retained_output_bound"]
        for r in headroom(plan)["bounds"]
    }
    token_ids = {
        (o["request"], o["step"]): o["id"] for o in ops if o["name"] == "token.select"
    }
    final_paths = {}

    def final_consumer_path(request, store):
        token = token_ids[request, plan["decode_steps"] - 1]
        if not final_paths or final_paths.get("token") != token:
            tree, stack = {}, [token]
            while stack:
                node = stack.pop()
                for parent in ops[node]["deps"]:
                    if parent not in tree:
                        tree[parent] = node
                        stack.append(parent)
            final_paths.clear()
            final_paths.update(token=token, tree=tree)
        path = [store]
        while path[-1] != token:
            if path[-1] not in final_paths["tree"]:
                raise ValueError(
                    "final token does not wait for a persistent-result consumer"
                )
            path.append(final_paths["tree"][path[-1]])
        return path

    def path_to(node, ancestor):
        # Produce an actual dependency path, not an order-by-ID assumption.
        stack, seen, following = [node], set(), {}
        while stack:
            current = stack.pop()
            if current == ancestor:
                path = [ancestor]
                while path[-1] != node:
                    path.append(following[path[-1]])
                return path
            if current in seen:
                continue
            seen.add(current)
            for parent in ops[current]["deps"]:
                if parent not in seen:
                    following[parent] = current
                    stack.append(parent)
        raise ValueError("persistent mHC slot would be overwritten before its consumer")

    contexts, previous, previous_gather_reader = [], {}, {}
    for end in (o for o in ops if o["name"].endswith(".sinkhorn.sram_write")):
        branch = end["name"].split(".")[1]
        prefix = f"mhc.{branch}"
        key = (end["request"], end["step"], end["layer"])

        def get(suffix, key=key, prefix=prefix):
            return names[*key, prefix + suffix]

        projection = get(".coefficients")
        first = placements[projection["tp_tensor"]]["first_core"]
        reference_first, _ = classes[owner_column(first)]
        variant = variants[reference_first]
        physical = [0, *[c for c in ((first + i) % 136 for i in range(24)) if c]]
        rms_write, sink_read = get(".coefficient_rms.sram_write"), get(
            ".sinkhorn.sram_read"
        )
        rms_reserve = get(".coefficient_rms.reserve")
        source = get(".coefficients.activation_read")
        rms_read = get(".coefficient_rms.sram_read")
        raw_reuse_path = (
            path_to(source["id"], previous_gather_reader[end["request"]])
            if end["request"] in previous_gather_reader
            else []
        )
        previous_gather_reader[end["request"]] = rms_read["id"]
        internal = [rms_reserve]
        release_paths, gathered = [], []
        for release_id in projection["deps"]:
            release = ops[release_id]
            matches = reserves_by_buffer[release["buffer_id"]]
            if len(matches) != 1:
                raise ValueError("coefficient staging has no unique admission")
            internal.append(matches[0])
            release_paths.append(path_to(rms_reserve["id"], release_id))
            for ident in release["deps"]:
                store = ops[ident]
                if (
                    store["name"] != prefix + ".coefficients.gather_store"
                    or store["bytes"] != 4
                ):
                    raise ValueError("unclassified coefficient publication")
                gathered.append(
                    {
                        "writer": ident,
                        "offset": store["coefficient_index"] * 4,
                        "bytes": 4,
                    }
                )
        if sorted(g["offset"] for g in gathered) != list(range(0, 96, 4)):
            raise ValueError("gather arena has missing or duplicate coefficients")
        scratch = Counter()
        for reserve in internal:
            for core in range(reserve["core"], reserve["core"] + reserve["cores"]):
                scratch[core] += reserve["reservation_bytes_per_core"]
        scratch[0] += variant["sinkhorn_temporary_bytes_excluding_persistent_output"]
        bounds = [
            {
                "core": core,
                "all_internal_staging_sum": amount,
                "retained_outputs": output_bounds.get((end["card"], core), 0),
            }
            for core, amount in sorted(scratch.items())
        ]
        if any(
            r["all_internal_staging_sum"] + r["retained_outputs"]
            > plan["hardware"]["memory_plan"]["per_core_staging_bytes"]
            for r in bounds
        ):
            raise ValueError(
                "mHC internal allocations and retained outputs exceed staging"
            )
        reusable = previous.get(end["request"])
        reuse_path = path_to(rms_write["id"], reusable) if reusable is not None else []
        previous[end["request"]] = sink_read["id"]
        consumers = []
        for reserve in successors[end["id"]]:
            if reserve["kind"] != "reserve":
                raise ValueError("unclassified consumer of persistent mHC results")
            stem = reserve["name"].removesuffix(".reserve")
            store = names[
                reserve["request"],
                reserve["step"],
                reserve["layer"],
                stem + ".input_store",
            ]
            is_post = stem in ("mhc.attention.post", "mhc.ffn.post")
            if not is_post and stem not in (
                "attention.hc_pre_rms",
                "ffn.hc_pre_rms",
                "output.hc_pre_norm",
            ):
                raise ValueError("unknown mHC result field consumer")
            consumers.append(
                {
                    "store": store["id"],
                    "name": stem,
                    "offset": 16 if is_post else 0,
                    "bytes": 80 if is_post else 16,
                    "fields": ["post", "combine"] if is_post else ["pre"],
                    "visibility_path": path_to(store["id"], end["id"]),
                    "final_release_path": final_consumer_path(
                        end["request"], store["id"]
                    ),
                }
            )
        if len(consumers) != 2:
            raise ValueError("mHC result did not reach both expected consumers")
        requests = plan["batch_size"]
        card, local = end["request"] % 8, end["request"] // 8
        slot = end["layer"] * 2 + (branch == "ffn")
        contexts.append(
            {
                "request": end["request"],
                "step": end["step"],
                "layer": end["layer"],
                "branch": branch,
                "card": card,
                "core": 0,
                "production_first_lane": first,
                "reference_first_lane": int(reference_first),
                "physical_images": [
                    {**i, "core": physical[i["native_core"]]} for i in variant["images"]
                ],
                "native_program_id": variant["program_id"],
                "output_workspace_offset": (local * 82 + slot) * 256,
                "gather_workspace_offset": (local * 82 + 80) * 256,
                "intermediate_workspace_offset": (local * 82 + 81) * 256,
                "gather_writes": gathered,
                "gather_reuse_path": raw_reuse_path,
                "version": end["step"],
                "writer": end["id"],
                "rms_writer": rms_write["id"],
                "sinkhorn_reader": sink_read["id"],
                "intermediate_reuse_path": reuse_path,
                "consumers": consumers,
                "internal_staging_bounds": bounds,
                "coefficient_release_before_rms_admission_paths": release_paths,
                "prior_step_token_before_overwrite_paths": [
                    {
                        "role": role,
                        "writer": writer,
                        "path": path_to(
                            writer, token_ids[end["request"], end["step"] - 1]
                        ),
                    }
                    for role, writer in (
                        [
                            *(("raw_gather", g["writer"]) for g in gathered),
                            ("rms_mix", rms_write["id"]),
                            ("final_output", end["id"]),
                        ]
                        if end["step"]
                        else []
                    )
                ],
            }
        )
    if len(contexts) != 80 * plan["batch_size"] * plan["decode_steps"]:
        raise ValueError("incomplete mHC contexts")
    bound = plan["hardware"]["memory_plan"]["per_core_workspace_bytes"]
    cards = [
        {
            "card": card,
            "requests": len(range(card, requests, 8)),
            "persistent_bytes": len(range(card, requests, 8)) * 82 * 256,
        }
        for card in range(8)
    ]
    if any(c["persistent_bytes"] > bound for c in cards):
        raise ValueError("persistent mHC slots exceed existing workspace budget")
    return {
        "bundle_sha256": sha(bundle / "index.sha256.json"),
        "contexts": contexts,
        "per_card_owner_workspace": cards,
        "workspace_budget_per_core": bound,
        "cross_step_reuse_observed": plan["decode_steps"] > 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("portfolio", "catalog", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify-code-catalog", type=Path)
    args = parser.parse_args()
    catalog = read(args.catalog)
    if catalog["portfolio_sha256"] != sha(args.portfolio):
        raise ValueError("native catalog belongs to another portfolio")
    variants = native_contract(read(args.portfolio), catalog)
    if args.verify_code_catalog and read(args.verify_code_catalog) != runtime_catalog(
        variants, sha(args.portfolio)
    ):
        raise ValueError(
            "runtime mHC catalog differs from actual continuous native artifacts"
        )
    production = production_contract(args.bundle, variants)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(
        args.output,
        {
            "passed_storage_audit": True,
            "runtime_residency_executed_by_this_audit": False,
            "scope": "native exact allocations and production dependency paths; no new timing claim",
            "fields": {"pre": [0, 16], "post": [16, 16], "combine": [32, 64]},
            "native_variants": variants,
            "production": production,
        },
    )
    print(
        f"PASS storage audit: {len(variants)} native mappings, {len(production['contexts'])} production contexts; audit only, no runtime execution"
    )


if __name__ == "__main__":
    main()
