"""Work and VEC service for the pinned 64-position online attention."""

BLOCK = 64
MODEL = "online-attention-64-v1"
SRAM_MODEL = "ssm-attention-d512-sram-v1"

# K512 head, measured with the explicit KV transpose and FP32 contractions.
# Columns: code reads (64 B), data reads/writes (128 B), probe doorbells,
# and the rounded non-SRAM part of the phase in core cycles. Calibrated on
# selected lengths 64, 65, 66 and 129 at 10 ns, using completed memory events.
LOCAL_SERVICE = {
    ("q_cast", 1): (152, 8, 16, 2, 202),
    ("scores", 64): (894, 35638, 6333, 6, 10687),
    ("update", 64): (48, 15, 70, 34, 2550),
    ("values", 64): (84, 1092, 1310, 2, 10550),
    ("accumulate", 64): (7, 19, 50, 4, 637),
    ("scores", 1): (684, 32, 560, 6, 3076),
    ("update", 1): (0, 21, 59, 34, 2529),
    ("values", 1): (0, 0, 31, 2, 538),
    ("accumulate", 1): (0, 0, 83, 4, 519),
    ("scores", 2): (683, 48, 607, 6, 3114),
    ("update", 2): (0, 22, 68, 34, 2465),
    ("values", 2): (0, 0, 30, 2, 539),
    ("accumulate", 2): (0, 0, 85, 4, 525),
    ("finish", 1): (0, 5, 110, 12, 1388),
}


def profile_supported(dim, length):
    return dim == 512 and BLOCK <= length <= 258 and length % BLOCK in (0, 1, 2)


def profile_workspace(length):
    # One published bound per full tile, plus the query, finish and short
    # tail. The reference counts include alignment and addressable tensors.
    return 704512 * (length // BLOCK) + 65536


def tail_cube_cycles(phase, shape):
    """Measured single native CUBE block for either exposed short tail."""
    m, k, n = shape
    if phase == "scores" and m == 1 and k == 512 and n in (1, 2):
        return 498
    if phase == "values" and m == 1 and k in (1, 2) and n == 512:
        return 310
    return None


def local_service(phase, offset, shape, probe_gates=False):
    heads, dim, count = shape
    if phase == "values":
        dim, count = count, dim
    if heads != 1 or dim != 512:
        raise ValueError("attention SRAM profile requires one 512-wide head per lane")
    if phase == "kv_cast":
        # The native input cast retains three SL2 ways at the end. The
        # whole contiguous cast is split here over streamed 64-row tiles.
        first = offset == 0
        code = 141 if first else 20 if count == BLOCK else 0
        rd, wr, gates, cycles = (
            count * 8,
            count * 32 - (176 if first else 0),
            2 if first else 0,
            (665 * count + 3) // 4,
        )
    else:
        code, rd, wr, gates, cycles = LOCAL_SERVICE[phase, count]
    reads = tuple(row for row in ((64, code, 0), (128, rd, 0)) if row[1])
    writes = ((128, 0, wr),) + (((4, 0, gates),) if probe_gates and gates else ())
    return reads, writes, cycles


def div(value, denominator):
    return (value + denominator - 1) // denominator


def phases(heads, dim, length):
    """Yield phase, tile offset and per-group shape in recurrence order."""
    yield "q_cast", None, (heads, dim, 1)
    for offset in range(0, length, BLOCK):
        valid = min(length - offset, BLOCK)
        yield "kv_cast", offset, (heads, dim, valid)
        yield "scores", offset, (heads, dim, valid)
        yield "update", offset, (heads, dim, valid)
        yield "values", offset, (heads, valid, dim)
        yield "accumulate", offset, (heads, dim, valid)
    yield "finish", None, (heads, dim, 1)


def cast_cycles(elements, to_bf16=False):
    # The diagnostic lowerer pads to 256 elements and splits at 4096.
    groups = div(elements, 256)
    return (13 if to_bf16 else 11) * div(groups, 16) + 8 * groups


def vector_cycles(phase, shape):
    heads, dim, valid = shape
    values = heads * dim
    per_head = 11 + div(heads, 32)
    per_value = 11 + div(values, 32)
    if phase == "q_cast":
        return cast_cycles(values), values
    if phase == "kv_cast":
        return cast_cycles(dim * valid), dim * valid
    if phase == "update":
        scores = heads * valid
        waves = div(scores, 32)
        width = 1 << (valid - 1).bit_length()
        reduction = 12 if width == 1 else 18 + div(35 * width, 32)
        # Scale and shift, row max/sum, compare/select, three running-stat
        # pointwise passes, two exponentials, BF16 round-trip before PV.
        # The two compare/select and exp pairs use block allocation windows.
        cycles = (
            2 * (11 + waves)
            + 2 * reduction
            + (27 + 2 * div(heads, 32))
            + 3 * per_head
            + (28 + 3 * div(heads, 32))
            + (28 + 3 * waves)
            + cast_cycles(scores, to_bf16=True)
            + cast_cycles(scores)
            - 4
        )
        return cycles, scores
    if phase == "accumulate":
        return 2 * per_value, values
    if phase == "finish":
        # Sink delta, exp, denominator add, divide and BF16 rounding.
        return (
            2 * per_head
            + 28
            + 3 * div(heads, 32)
            + 25
            + 2 * div(values, 32)
            + cast_cycles(values, to_bf16=True)
            + cast_cycles(values)
        ), values
    raise ValueError(f"unknown online attention vector phase {phase!r}")


STREAMED_MODEL = "ssm-attention-d512-streamed-v1"
STREAMED_WIDTHS = (128, 192, 193, 256, 257, 258)

# Streamed BF16 ingress, phase-gated at 10 ns. The tail starting at row
# 256 has a different scratch/eviction footprint from the one at row 192.
# Each value holds 64 B instruction reads, 128 B data reads/writes, and
# residual cycles after removing completed SRAM service and the exit probe.
STREAMED_SERVICE = {
    "q_cast": (152, 8, 16, 4),
    "finish": (0, 6, 77, 1127),
    "finish_tail": (0, 5, 102, 961),
    "first": {
        "kv_cast": (157, 1024, 2896, 13833),
        "scores": (888, 34614, 4288, 7442),
        "update": (44, 15, 70, 1167),
        "values": (84, 1092, 1310, 10450),
        "accumulate": (8, 19, 50, 526),
    },
    "middle": {
        "kv_cast": (32, 1024, 3062, 14931),
        "scores": (892, 34614, 4288, 7456),
        "update": (40, 15, 70, 1110),
        "values": (80, 1092, 1310, 10661),
        "accumulate": (8, 19, 50, 500),
    },
    "last": {
        "kv_cast": (32, 1024, 3062, 14931),
        "scores": (789, 34614, 4288, 7628),
        "update": (0, 15, 70, 1426),
        "values": (0, 1092, 1310, 11071),
        "accumulate": (0, 19, 50, 551),
    },
    "tail_1": {
        "kv_cast": (12, 8, 46, 324),
        "scores": (653, 16, 517, 2929),
        "update": (0, 21, 64, 1213),
        "values": (0, 0, 32, 486),
        "accumulate": (0, 0, 78, 398),
    },
    "tail_1_after_four": {
        "kv_cast": (12, 8, 39, 267),
        "scores": (654, 16, 529, 2824),
        "update": (0, 21, 60, 1269),
        "values": (0, 0, 29, 507),
        "accumulate": (0, 0, 78, 450),
    },
    "tail_2": {
        "kv_cast": (12, 16, 79, 544),
        "scores": (654, 16, 544, 2836),
        "update": (0, 22, 70, 1215),
        "values": (0, 0, 24, 535),
        "accumulate": (0, 0, 91, 364),
    },
}


def streamed_service(phase, offset, length):
    if offset is None:
        key = "finish_tail" if phase == "finish" and length % BLOCK else phase
        ledger = STREAMED_SERVICE[key]
    else:
        count = min(BLOCK, length - offset)
        if count == 1 and offset == 4 * BLOCK:
            position = "tail_1_after_four"
        elif count < BLOCK:
            position = f"tail_{count}"
        elif offset + count == length:
            position = "last"
        else:
            position = "first" if offset == 0 else "middle"
        ledger = STREAMED_SERVICE[position][phase]
    code, read, write, cycles = ledger
    return (
        tuple(row for row in ((64, code, 0), (128, read, 0)) if row[1]),
        ((128, 0, write),),
        cycles,
    )
