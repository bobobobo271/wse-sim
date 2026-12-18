"""Local mesh routes and periodic link service."""
from functools import lru_cache


@lru_cache(maxsize=4096)
def route(source, target):
    if not 0 <= source < 1280 or not 0 <= target < 1280:
        raise ValueError("router outside eight 40-router x four-die cards")
    path = []
    at = source

    def walk(dst, stride):
        nonlocal at
        while at != dst:
            nxt = at + (stride if at < dst else -stride)
            path.append((at, nxt))
            at = nxt

    def local(dst):
        if at // 8 != dst // 8:
            walk(at // 8 * 8 + 6, 1)
            walk(dst // 8 * 8 + 6, 8)
        walk(dst, 1)

    def die(dst_die):
        if at // 40 != dst_die:
            local(at // 40 * 40 + 38)
            walk(dst_die * 40 + 38, 40)

    if at // 160 != target // 160:
        die(at // 160 * 4)
        local(at // 160 * 160 + 39)
        walk(target // 160 * 160 + 39, 160)
    die(target // 40)
    local(target)
    return tuple(path)


def service_clock(t, calendar):
    if calendar is None:
        return t
    period, offset, span = calendar
    cycles, phase = divmod(t, period)
    return cycles * span + min(span, max(0, phase - offset))


def at_clock(target, calendar):
    if calendar is None:
        return target
    period, offset, span = calendar
    cycles, phase = divmod(target - 1, span)
    return cycles * period + offset + phase + 1
