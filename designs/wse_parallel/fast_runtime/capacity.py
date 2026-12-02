"""Full-shape capacity grid using the same per-core tensor placement as export."""

from math import ceil


def grid(report, steps):
    result = []
    for b in (1, 8, 64):
        for s in (32768, 131072, 1048576):
            cards = []
            for card, fixed in enumerate(report["per_card"]):
                requests = (b + 7 - card) // 8
                length = s + steps
                positions = 3 * (length // 2) + length
                kv_bytes = requests * positions * 356
                # Four independent contiguous page ranges per request. Round up
                # each range, then account for one 8-byte entry per 4 KiB page.
                pages = requests * (
                    3 * ceil((length // 2) * 356 / 4096) + ceil(length * 356 / 4096)
                )
                hbm = fixed["hbm_weight_bytes"] + pages * (4096 + 8)
                code_backings = report.get(
                    "code_backings",
                    report.get("engram_code_residency", {}).get("backings", []),
                )
                code_bytes = sum(
                    row["bytes"] for row in code_backings if row["card"] == card
                )
                if code_bytes:
                    hbm = ceil(hbm / 64) * 64 + code_bytes
                swa = requests * 40 * 128 * 512 * 2
                partial = requests * 3 * 2 * 512 * 2 * 4
                candidate = requests * (ceil(length / 8) + (2048 + 512) * 4)
                extra = sum(
                    ceil(ceil(n / 136) / 64) * 64 for n in (swa, partial, candidate)
                )
                max_core = max(
                    row["weight_bytes"] + row["reserved_bytes"] + extra
                    for row in report["per_core"]
                    if row["card"] == card
                )
                cards.append(
                    {
                        "card": card,
                        "kv_payload_B": kv_bytes,
                        "hbm_B": hbm,
                        "sram_max_core_B": max_core,
                        "fits": hbm <= 128_000_000_000 and max_core <= 100_000_000,
                    }
                )
            result.append(
                {
                    "batch": b,
                    "context": s,
                    "steps": steps,
                    "cards": cards,
                    "fits": all(c["fits"] for c in cards),
                }
            )
    return {
        "status": "capacity only; full checkpoint text placement with disabled branches excluded",
        "allocation": "4KiB per-source packed pages, 8B page entries, BF16 SWA reserve, compressor partials, candidate bitsets and indices; fixed per-core workspace/staging/code/stack/communication from audit",
        "grid": result,
    }
