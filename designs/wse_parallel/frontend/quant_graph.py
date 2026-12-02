"""Checkpoint compressed-KV quantizer expressed in real PyPTO operations.

The FP4 storage tensor and its E4M3 scale tensor are separately addressable.
The caller controls their residence; this helper does not infer cache hits.
"""


def cast(s, name, value, dtype):
    return s.op(
        name, f'pl.cast({value}, target_type=pl.{dtype}, mode="rint")', s.shapes[value]
    )


def append_kv_pack(s, name, value, bf16=True):
    rows, cols = s.shapes[value]
    if cols % 16:
        raise ValueError("compressed KV requires complete 16-element scale blocks")
    if bf16:
        packed_input = cast(s, name + "_input_bf16", value, "BF16")
        value = cast(s, name + "_input_fp32", packed_input, "FP32")
    shape = (rows * cols // 16, 16)
    grouped = s.op(name + "_groups", f"pl.reshape({value}, {list(shape)})", shape)
    negative = s.op(name + "_negative", f"pl.mul({grouped}, -1.0)", shape)
    absolute = s.select(name + "_absolute", grouped, negative, grouped, negative, 4)
    maximum = s.op(name + "_amax", f"pl.row_max({absolute})", (shape[0], 1))
    clamped = s.clamp_scalar(name + "_nonzero", maximum, "maxs", 6 * 2**-9)
    unrounded = s.op(
        name + "_unrounded_scale", f"pl.mul({clamped}, {1/6!r})", (shape[0], 1)
    )
    scales = cast(s, name + "_scales", unrounded, "FP8E4M3FN")
    decoded_scale = cast(s, name + "_decoded_scales", scales, "FP32")
    normalized = s.op(
        name + "_normalized", f"pl.div({grouped}, {decoded_scale})", shape
    )
    lower = s.clamp_scalar(name + "_clip_low", normalized, "maxs", -6.0)
    upper = s.clamp_scalar(name + "_clip_high", lower, "mins", 6.0)
    packed = cast(s, name + "_packed", upper, "FP4")
    return packed, scales, decoded_scale


def append_kv_quant(s, name, value, bf16=True):
    rows, cols = s.shapes[value]
    shape = (rows * cols // 16, 16)
    packed, scales, decoded_scale = append_kv_pack(s, name, value, bf16)
    decoded = cast(s, name + "_decoded", packed, "FP32")
    scaled = s.op(name + "_scaled", f"pl.mul({decoded}, {decoded_scale})", shape)
    if bf16:
        rounded = cast(s, name + "_output_bf16", scaled, "BF16")
        scaled = cast(s, name + "_output_fp32", rounded, "FP32")
    output = s.op(name, f"pl.reshape({scaled}, {[rows,cols]})", (rows, cols))
    return output, packed, scales


def append_e8m0_scale(s, name, value):
    """Exact ceil power-of-two using eight device compare/select stages.

    Input is positive and clamped to at least 2**-126 by the caller. Each
    multiplication is by an exactly representable power of two. No approximate
    log/exp selects an exponent. UINT8 stores the E8M0 biased exponent.
    """
    shape = s.shapes[value]
    if shape[1] != 1:
        raise ValueError("scale input is one column per quantization group")
    scale = s.constant(name + "_minimum", shape, [[2.0**-126] for _ in range(shape[0])])
    exponent = s.constant(name + "_one", shape, [[1.0] for _ in range(shape[0])])
    for bit in range(7, -1, -1):
        step = 1 << bit
        p = name + f"_bit{bit}"
        if bit == 7:
            half = s.op(p + "_half", f"pl.mul({scale}, {2.0**64!r})", shape)
            candidate = s.op(p + "_candidate", f"pl.mul({half}, {2.0**64!r})", shape)
        else:
            candidate = s.op(p + "_candidate", f"pl.mul({scale}, {2.0**step!r})", shape)
        advanced = s.op(p + "_advanced", f"pl.add({exponent}, {float(step)!r})", shape)
        exponent = s.select(p + "_exponent", candidate, value, advanced, exponent, 2)
        scale = s.select(p + "_scale", candidate, value, candidate, scale, 2)
    doubled = s.op(name + "_double", f"pl.mul({scale}, 2.0)", shape)
    advanced = s.op(name + "_increment", f"pl.add({exponent}, 1.0)", shape)
    encoded = s.select(name + "_encoded", scale, value, advanced, exponent, 2)
    decoded = s.select(name + "_decoded", scale, value, doubled, scale, 2)
    return cast(s, name, encoded, "UINT8"), decoded


def append_mx_pack(s, name, value, kind):
    """Encode groups of 32 FP32 values to packed codes and E8M0 scales."""
    rows, cols = s.shapes[value]
    shape = (rows * cols // 32, 32)
    grouped = s.op(name + "_groups", f"pl.reshape({value}, {list(shape)})", shape)
    negative = s.op(name + "_negative", f"pl.mul({grouped}, -1.0)", shape)
    absolute = s.select(name + "_absolute", grouped, negative, grouped, negative, 4)
    maximum = s.op(name + "_amax", f"pl.row_max({absolute})", (shape[0], 1))
    limit = 6.0 if kind == "FP4" else 448.0
    clamped = s.clamp_scalar(
        name + "_nonzero", maximum, "maxs", 6 * 2**-126 if kind == "FP4" else 1e-4
    )
    unrounded = s.op(
        name + "_unrounded_scale", f"pl.mul({clamped}, {1/limit!r})", (shape[0], 1)
    )
    scales, decoded_scale = append_e8m0_scale(s, name + "_scales", unrounded)
    normalized = s.op(
        name + "_normalized", f"pl.div({grouped}, {decoded_scale})", shape
    )
    lower = s.clamp_scalar(name + "_clip_low", normalized, "maxs", -limit)
    upper = s.clamp_scalar(name + "_clip_high", lower, "mins", limit)
    packed = cast(s, name + "_packed", upper, kind)
    return packed, scales, decoded_scale


def activation_pack_source(width):
    from attention_graph import Source

    if width <= 0 or width % 32:
        raise ValueError("activation packing requires full groups of 32")
    s = Source()
    x = s.param("x", (1, width), "BF16")
    x = cast(s, "x_fp32", x, "FP32")
    packed, scales, _ = append_mx_pack(s, "activation", x, "FP8E4M3FN")
    return (
        s,
        s.render(
            packed, "DecodeActivationPack", "FP8E4M3FN", additional=[(scales, "UINT8")]
        ),
        packed,
        scales,
    )


def append_mx_quant(s, name, value, kind="FP4", bf16=True):
    """FP4 index query/key or FP8 SWA, groups of 32 with E8M0 scales."""
    rows, cols = s.shapes[value]
    if cols % 32 or kind not in ("FP4", "FP8E4M3FN"):
        raise ValueError("MX quantization requires complete 32-element blocks")
    if bf16:
        value = cast(s, name + "_input_bf16", value, "BF16")
        value = cast(s, name + "_input_fp32", value, "FP32")
    packed, scales, decoded_scale = append_mx_pack(s, name, value, kind)
    shape = (rows * cols // 32, 32)
    decoded = cast(s, name + "_decoded", packed, "FP32")
    scaled = s.op(name + "_scaled", f"pl.mul({decoded}, {decoded_scale})", shape)
    if bf16:
        scaled = cast(s, name + "_output_bf16", scaled, "BF16")
        scaled = cast(s, name + "_output_fp32", scaled, "FP32")
    output = s.op(name, f"pl.reshape({scaled}, {[rows,cols]})", (rows, cols))
    return output, packed, scales


def decode_e8m0_lookup(s, name, encoded):
    """Exact E8M0 decode through a resident 1 KiB device lookup table.

    Both the index load and table gather execute on the device. This is useful
    for the one/two scale values of a selected KV row; larger scale batches use
    the vector compare/select path. Code255 is the E8M0 NaN, not a finite scale.
    """
    shape = s.shapes[encoded]
    if shape[1] != 1 or not 1 <= shape[0] <= 4:
        raise ValueError("small scale lookup requires one to four rows")
    table = s.constant(
        "e8m0_decode_table",
        (256, 1),
        [[2.0 ** (i - 127)] for i in range(255)] + [[float("nan")]],
    )
    indices = cast(s, name + "_indices", encoded, "INT32")
    result = s.constant(
        name + "_lookup_buffer", shape, [[0.0] for _ in range(shape[0])]
    )
    for row in range(shape[0]):
        index = s.op(name + f"_index{row}", f"pl.read({indices}, [{row}, 0])", (1, 1))
        value = s.op(
            name + f"_value{row}", f"pl.view({table}, [1, 1], [{index}, 0])", (1, 1)
        )
        result = s.op(
            name if row + 1 == shape[0] else name + f"_row{row}",
            f"pl.assemble({result}, {value}, [{row}, 0])",
            shape,
        )
    return result


def decode_e8m0(s, name, encoded):
    shape = s.shapes[encoded]
    if shape[1] == 1 and 1 <= shape[0] <= 4:
        return decode_e8m0_lookup(s, name, encoded)
    remaining = cast(s, name + "_encoded_fp32", encoded, "FP32")
    scale = s.constant(name + "_minimum", shape, [[2.0**-127] for _ in range(shape[0])])
    for bit in range(7, -1, -1):
        step = 1 << bit
        p = name + f"_bit{bit}"
        threshold = s.constant(
            p + "_threshold", shape, [[float(step)] for _ in range(shape[0])]
        )
        if bit == 7:
            half = s.op(p + "_half", f"pl.mul({scale}, {2.0**64!r})", shape)
            candidate = s.op(p + "_candidate", f"pl.mul({half}, {2.0**64!r})", shape)
        else:
            candidate = s.op(p + "_candidate", f"pl.mul({scale}, {2.0**step!r})", shape)
        scale = s.select(p + "_scale", remaining, threshold, candidate, scale, 5)
        reduced = s.op(p + "_reduced", f"pl.sub({remaining}, {float(step)!r})", shape)
        remaining = s.select(
            p + "_remaining", remaining, threshold, reduced, remaining, 5
        )
    return scale


def read_mx(s, name, packed, encoded, rows, cols, output_dtype="FP32"):
    groups = rows * cols // 32
    values = cast(s, name + "_values", packed, "FP32")
    grouped = s.op(
        name + "_groups", f"pl.reshape({values}, {[groups,32]})", (groups, 32)
    )
    grouped_scales = s.op(
        name + "_encoded_groups", f"pl.reshape({encoded}, {[groups,1]})", (groups, 1)
    )
    scale = decode_e8m0(s, name + "_scale", grouped_scales)
    scaled = s.op(name + "_scaled", f"pl.mul({grouped}, {scale})", (groups, 32))
    bf = cast(s, name + "_bf16", scaled, "BF16")
    result = bf if output_dtype == "BF16" else cast(s, name + "_fp32", bf, "FP32")
    return s.op(name, f"pl.reshape({result}, {[rows,cols]})", (rows, cols))
