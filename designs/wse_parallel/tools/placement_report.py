"""Report the exported physical allocations, without inferred cache residence."""

from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def category(name):
    if re.search(r"(?:^|_)expert\d+_w[123](?:_packed|_scales)?$", name):
        return "routed_weight_and_scale"
    if name.endswith(("_table", "_table_scales")):
        return "engram_table_and_scale"
    if any(
        x in name
        for x in (
            "compressed_cache",
            "compressed_scales",
            "index_cache",
            "index_scales",
        )
    ):
        return "long_kv_and_index"
    if name.endswith(("cache", "cache_packed", "cache_scales")):
        return "swa_state"
    if re.search(
        r"(?:^|_)(?:wqa|wqb|wkv|wob|woa\d+|router|router_bias|ffn_gamma|qgamma|kvgamma|gamma|embedding|head)$",
        name,
    ) or re.search(
        r"(?:^|_)(?:shared_w[123](?:_packed|_scales)?|hc_(?:attn|ffn)_(?:fn|base|scale))$",
        name,
    ):
        return "dense_weight_and_scale"
    return "workspace_state_or_constant"


def report(output):
    output = Path(output)
    root = output / "bundle"
    graph = json.loads((root / "workload.json").read_text())
    decision = json.loads((root / "decision.json").read_text())
    regions = sorted(
        (int(a), int(a) + int(n), int(r), t)
        for a, n, r, t in (
            line.split() for line in (root / "regions.tsv").read_text().splitlines()
        )
    )
    starts = [r[0] for r in regions]
    active = decision.get("core_routers", [c * 160 for c in range(8)])
    totals, categories = Counter(), {}
    for begin, end, router, tier in regions:
        key = (router, tier)
        totals[key] += end - begin
        categories.setdefault(key, Counter())

    def account(begin, size, label):
        while size:
            index = bisect_right(starts, begin) - 1
            if index < 0 or not regions[index][0] <= begin < regions[index][1]:
                raise ValueError("unmapped allocation in capacity report")
            _, end, router, tier = regions[index]
            n = min(size, end - begin)
            categories[(router, tier)][label] += n
            begin += n
            size -= n

    tensor_rows = []
    for tensor in graph["tensors"]:
        if not tensor["bytes"]:
            continue
        label = category(tensor["tensor_id"])
        account(tensor["address"], tensor["bytes"], label)
        tensor_rows.append({**tensor, "report_category": label})
    for core in range(len(active)):
        g = json.loads((root / f"core{core}/graph.json").read_text())
        account(
            g["code_start"],
            int((root / f"core{core}/code_size.txt").read_text()),
            "code",
        )
    for key, total in totals.items():
        gap = total - sum(categories[key].values())
        if gap < 0:
            raise ValueError("capacity accounting double counted physical bytes")
        categories[key]["alignment_and_reserved_code_tail"] = gap
    reserve = decision.get("native_state_reserve_bytes_per_core")
    cores, cards = [], []
    for card in range(8):
        card_sram = 0
        for die in range(4):
            for core in range(34):
                router = card * 160 + die * 40 + core
                key = (router, "sram")
                modeled = router in active
                native = reserve if modeled else 0
                allocated = totals[key]
                counted = allocated + (native or 0)
                card_sram += counted
                cores.append(
                    {
                        "card": card,
                        "die": die,
                        "core": core,
                        "router": router,
                        "instantiated": modeled,
                        "allocated_bytes": allocated,
                        "assumed_native_reserve_bytes": native,
                        "counted_bytes": counted,
                        "limit_bytes": 100000000,
                        "within_counted_budget": counted <= 100000000,
                        "categories": dict(categories.get(key, {})),
                    }
                )
        hbm = sum(
            n
            for (router, tier), n in totals.items()
            if tier == "hbm" and router // 160 == card
        )
        hbm_categories = Counter()
        for (router, tier), values in categories.items():
            if tier == "hbm" and router // 160 == card:
                hbm_categories.update(values)
        cards.append(
            {
                "card": card,
                "counted_sram_bytes": card_sram,
                "hbm_bytes": hbm,
                "hbm_GB": hbm / 1e9,
                "hbm_GiB": hbm / (1 << 30),
                "hbm_limit_bytes": 128000000000,
                "within_counted_budget": hbm <= 128000000000,
                "hbm_categories": dict(hbm_categories),
            }
        )
    result = {
        "schema_version": "wse-placement-report-1",
        "allocated_capacity_passed": all(
            r["within_counted_budget"] for r in cores + cards
        ),
        "complete_physical_capacity_proof": False,
        "scope": "exported persistent allocations; no lifetime reclamation or inferred cache hit",
        "category_basis": "readable tensor-name grouping; exact tensor/dtype/address rows retained",
        "native_state_reserve_status": decision.get("reserve_status", "not audited"),
        "unaccounted": "native internal registers, queues and stack require complete core storage audit; assumed reserve is explicit",
        "units": "B internally; GB=10^9 B; GiB=2^30 B",
        "workload_sha256": hashlib.sha256(
            (root / "workload.json").read_bytes()
        ).hexdigest(),
        "cores": cores,
        "cards": cards,
    }
    (output / "memory_report.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "tensor_placement.json").write_text(
        json.dumps(tensor_rows, indent=2) + "\n"
    )
    return result
