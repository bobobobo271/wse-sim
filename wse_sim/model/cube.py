def div(n, d):
    return (n + d - 1) // d


def cube_block(m, k, n, k_tile):
    """CUBE TMATMUL with a CELL output, in core cycles."""
    nt, kt = div(n, 4), div(k, k_tile)
    uops = div(m, 16) * nt * kt
    if m <= 16:
        cycles = 55 + 2 * uops + 4 * (kt - 1) + (nt == 1 and kt > 1)
        return cycles, max(1, cycles - 56)
    if kt == 1:
        return 58 + 2 * uops - (k < k_tile), uops
    cycles = 51 + 2 * uops + 8 * kt - 2 * nt
    return cycles, cycles - 60
