"""Resolve tensor extents against the authoritative native region map."""

from bisect import bisect_right


def mapped_tensors(tensors, placement):
    regions = sorted(placement)
    starts = [r[0] for r in regions]
    result = []
    for tensor in tensors:
        cursor = tensor["address"]
        if cursor is None:
            if tensor["bytes"] != 0 or tensor["storage"] != "alias_or_fused_predicate":
                raise ValueError(
                    "unallocated tensor is not an explicit fused predicate"
                )
            result.append(
                dict(tensor, origin_storage=tensor["storage"], placement_segments=[])
            )
            continue
        end = cursor + tensor["bytes"]
        segments = []
        while cursor < end:
            index = bisect_right(starts, cursor) - 1
            if index < 0:
                raise ValueError("tensor begins outside physical allocation")
            begin, size, router, tier = regions[index]
            stop = min(end, begin + size)
            if stop <= cursor:
                raise ValueError("tensor crosses an unallocated address gap")
            segments.append(
                {
                    "address": cursor,
                    "bytes": stop - cursor,
                    "tier": tier,
                    "router": router,
                    "owner_card": router // 160,
                    "die": router % 160 // 40,
                    "core": router % 40 if tier == "sram" else None,
                }
            )
            cursor = stop
        tiers = {s["tier"] for s in segments}
        result.append(
            dict(
                tensor,
                origin_storage=tensor["storage"],
                storage="external_"
                + (next(iter(tiers)) if len(tiers) == 1 else "partitioned"),
                placement_segments=segments,
            )
        )
    return result
