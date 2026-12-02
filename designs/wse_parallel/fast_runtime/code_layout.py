"""Per-card HBM backing for executable images, separate from SRAM code slots."""


def place_images(memory, family, images):
    placements = memory.setdefault("code_backings", [])
    if any(row["family"] == family for row in placements):
        raise ValueError("code image family was already allocated")
    result = {}
    for card in memory["per_card"]:
        original = card["hbm_proposed_bytes"]
        offset = (original + 63) // 64 * 64
        seen = {}
        for key, image in sorted(images.items()):
            size = (image["text_bytes"] + 63) // 64 * 64
            digest = image["elf_sha256"]
            if digest not in seen:
                row = {
                    "family": family,
                    "card": card["card"],
                    "offset": offset,
                    "bytes": size,
                    "image": digest,
                    "hbm_port": 0,
                }
                placements.append(row)
                seen[digest] = row
                offset += size
            elif seen[digest]["bytes"] != size:
                raise ValueError("one code image has conflicting sizes")
            result[card["card"], key] = seen[digest]
        if offset > card["hbm_capacity_bytes"]:
            raise ValueError("code backing exceeds card HBM capacity")
        card["hbm_proposed_bytes"] = offset
        card["hbm_code_bytes"] = card.get("hbm_code_bytes", 0) + offset - original
    return result


def validate_backings(memory, legacy_backings=()):
    rows = memory.get("code_backings", legacy_backings)
    for card in memory["per_card"]:
        prior = card["hbm_proposed_bytes"] - card.get("hbm_code_bytes", 0)
        for row in sorted(
            (r for r in rows if r["card"] == card["card"]), key=lambda r: r["offset"]
        ):
            begin, end = row["offset"], row["offset"] + row["bytes"]
            if (
                begin != (prior + 63) // 64 * 64
                or row["bytes"] <= 0
                or row["bytes"] % 64
                or end > card["hbm_capacity_bytes"]
            ):
                raise ValueError("code backing overlaps data or exceeds HBM capacity")
            prior = end
        if prior != card["hbm_proposed_bytes"]:
            raise ValueError("code backing differs from capacity accounting")
