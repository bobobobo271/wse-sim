"""Device integer hash operators for the pinned Engram algorithm.

The caller supplies the checkpoint token compression map and per-layer odd
multipliers. Small synthetic maps are explicitly test data, not checkpoint IDs.
"""

from attention_graph import Source
from quant_graph import cast, read_mx, append_mx_quant, decode_e8m0


def rows_unpack_source(rows, cols):
    s = Source()
    scale_cols = cols // 32
    packed = s.param("packed_rows", (rows, cols), "FP8E4M3FN")
    scales = s.param("row_scales", (rows, scale_cols), "UINT8")
    output = read_mx(s, "engram_rows", packed, scales, rows, cols, "BF16")
    return (
        s.render(output, "EngramRowsUnpack", output_dtype="BF16"),
        output,
        s.constants,
    )


def integer_tile(s, name, operation, left, right):
    shape = s.shapes[left]
    lhs = s.op(name + "_lhs", f"pl.load({left}, [0, 0], {list(shape)})", shape)
    if operation == "xor":
        rhs = s.op(name + "_rhs", f"pl.load({right}, [0, 0], {list(shape)})", shape)
        tmp = s.op(
            name + "_tmp", f"pl.create_tile({list(shape)}, dtype=pl.INT64)", shape
        )
        expression = f"pl.xor({lhs}, {rhs}, {tmp})"
    elif operation == "rems":
        expression = f"pl.rems({lhs}, {right})"
    else:
        raise ValueError(operation)
    tile = s.op(name + "_tile", expression, shape)
    buffer = s.op(
        name + "_buffer", f"pl.create_tensor({list(shape)}, dtype=pl.INT64)", shape
    )
    return s.op(name, f"pl.store({tile}, [0, 0], {list(shape)}, {buffer})", shape)


def append_hash(s, prefix, tokens, multipliers, primes):
    """tokens=[current, previous, previous2, previous3], INT64[1,4]."""
    products = s.op(prefix + "_products", f"pl.mul({tokens}, {multipliers})", (1, 4))
    rolling = s.op(prefix + "_first", f"pl.view({products}, [1, 1], [0, 0])", (1, 1))
    results = []
    offset = 0
    for lookback, buckets in enumerate(primes, 1):
        part = s.op(
            f"{prefix}_part{lookback}",
            f"pl.view({products}, [1, 1], [0, {lookback}])",
            (1, 1),
        )
        rolling = integer_tile(s, f"{prefix}_xor{lookback}", "xor", rolling, part)
        for head, prime in enumerate(buckets):
            name = f"{prefix}_gram{lookback+1}_head{head}"
            remainder = integer_tile(s, name + "_mod", "rems", rolling, prime)
            results.append(s.op(name, f"pl.add({remainder}, {offset})", (1, 1)))
            offset += prime
    return results


def hash_source(primes):
    """Hash one steady-state window whose token IDs have been compressed."""
    s = Source()
    tokens = s.param("compressed_tokens", (1, 4), "INT64")
    multipliers = s.param("multipliers", (1, 4), "INT64")
    hashes = append_hash(s, "hash", tokens, multipliers, primes)
    shape = (1, len(hashes))
    out = s.param("row_ids", shape, "INT64")
    for col, hashed in enumerate(hashes):
        out = s.op(f"id_{col}", f"pl.assemble({out}, {hashed}, [0, {col}])", shape)
    return s.render(out, "EngramHash24", "INT64"), out


def decode_block_weight(s, prefix, packed, scales, output_rows, input_cols):
    """FP8 weights [out,in], one E8M0 scale per 32x32 block."""
    if output_rows % 32 or input_cols % 32:
        raise ValueError("this lowering requires complete weight scale blocks")
    groups = output_rows * input_cols // 1024
    encoded = s.op(
        prefix + "_scale_flat", f"pl.reshape({scales}, [{groups}, 1])", (groups, 1)
    )
    scale = decode_e8m0(s, prefix + "_scale", encoded)
    values = cast(s, prefix + "_values", packed, "FP32")
    output = s.constant(
        prefix + "_decoded_buffer",
        (output_rows, input_cols),
        [[0.0] * input_cols for _ in range(output_rows)],
    )
    if groups > 64:
        # Decode the scale grid once. A 32-row weight band shares one row of
        # the grid, so expand each scale across its 32 columns before applying
        # it to the band. This avoids one graph launch per 32x32 block while
        # keeping every packed byte, scale and arithmetic element on device.
        columns = input_cols // 32
        ones = s.constant(prefix + "_scale_columns", (1, 32), [[1.0] * 32])
        for row in range(0, output_rows, 32):
            p = f"{prefix}_r{row}"
            factors = s.op(
                p + "_scales",
                f"pl.view({scale}, [{columns}, 1], [{row//32*columns}, 0])",
                (columns, 1),
            )
            expanded = s.op(
                p + "_expanded", f"pl.mul({factors}, {ones})", (columns, 32)
            )
            factor = s.op(
                p + "_factor",
                f"pl.reshape({expanded}, [1, {input_cols}])",
                (1, input_cols),
            )
            block = s.op(
                p + "_values",
                f"pl.view({values}, [32, {input_cols}], [{row}, 0])",
                (32, input_cols),
            )
            decoded = s.op(
                p + "_decoded", f"pl.mul({block}, {factor})", (32, input_cols)
            )
            output = s.op(
                p + "_joined",
                f"pl.assemble({output}, {decoded}, [{row}, 0])",
                (output_rows, input_cols),
            )
        return s.op(
            prefix + "_transposed",
            f"pl.transpose({output}, axis1=0, axis2=1)",
            (input_cols, output_rows),
        )
    for row in range(0, output_rows, 32):
        for col in range(0, input_cols, 32):
            p = f"{prefix}_r{row}_c{col}"
            block = s.op(
                p + "_values", f"pl.view({values}, [32, 32], [{row}, {col}])", (32, 32)
            )
            group = (row // 32) * (input_cols // 32) + col // 32
            factor = s.op(
                p + "_scale", f"pl.view({scale}, [1, 1], [{group}, 0])", (1, 1)
            )
            decoded = s.op(p + "_decoded", f"pl.mul({block}, {factor})", (32, 32))
            output = s.op(
                p + "_joined",
                f"pl.assemble({output}, {decoded}, [{row}, {col}])",
                (output_rows, input_cols),
            )
    return s.op(
        prefix + "_transposed",
        f"pl.transpose({output}, axis1=0, axis2=1)",
        (input_cols, output_rows),
    )


def append_engram(s, prefix, x, hash_ids, table_rows):
    """Reduced hidden32, mHC4, head32; actual FP8 table and FP8 projection.

    Hash ids are integer tensors produced on device. The system placement
    maps table row ranges to physical HBM owners; this graph never scans it.
    """
    count = len(hash_ids)
    table = s.param(prefix + "_table", (table_rows, 32), "FP8E4M3FN")
    scales = s.param(prefix + "_table_scales", (table_rows, 1), "UINT8")
    joined = s.constant(
        prefix + "_rows_buffer", (count, 32), [[0.0] * 32 for _ in range(count)]
    )
    for j, hashed in enumerate(hash_ids):
        name = prefix + f"_lookup{j}"
        index = s.op(name + "_index", f"pl.read({hashed}, [0, 0])", (1, 1))
        values = s.op(
            name + "_packed", f"pl.view({table}, [1, 32], [{index}, 0])", (1, 32)
        )
        encoded = s.op(
            name + "_encoded", f"pl.view({scales}, [1, 1], [{index}, 0])", (1, 1)
        )
        row = read_mx(s, name, values, encoded, 1, 32)
        joined = s.op(
            name + "_joined", f"pl.assemble({joined}, {row}, [{j}, 0])", (count, 32)
        )
    flat = s.op(
        prefix + "_flat", f"pl.reshape({joined}, [1, {count*32}])", (1, count * 32)
    )
    activation, _, _ = append_mx_quant(s, prefix + "_activation", flat, "FP8E4M3FN")
    weight = s.param(prefix + "_wkv", (160, count * 32), "FP8E4M3FN")
    ws = s.param(prefix + "_wkv_scales", (5, count), "UINT8")
    decoded = decode_block_weight(s, prefix + "_weight", weight, ws, 160, count * 32)
    kv = s.op(prefix + "_kv_acc", f"pl.matmul({activation}, {decoded})", (1, 160))
    kv = cast(s, prefix + "_kv_bf16", kv, "BF16")
    kv = cast(s, prefix + "_kv", kv, "FP32")
    value = s.op(prefix + "_value", f"pl.view({kv}, [1, 32], [0, 128])", (1, 32))
    qweight = s.param(prefix + "_q_weight", (4, 32))
    kweight = s.param(prefix + "_k_weight", (4, 32))
    product = s.op(prefix + "_gate_weight", f"pl.mul({qweight}, {kweight})", (4, 32))
    output = s.constant(
        prefix + "_output_buffer", (4, 32), [[0.0] * 32 for _ in range(4)]
    )
    gamma = s.constant(prefix + "_ones", (1, 32), [[1.0] * 32])
    zero = s.constant(prefix + "_zero", (1, 1), [[0.0]])
    for copy in range(4):
        name = prefix + f"_copy{copy}"
        h = s.op(name + "_h", f"pl.view({x}, [1, 32], [{copy}, 0])", (1, 32))
        key = s.op(name + "_key", f"pl.view({kv}, [1, 32], [0, {copy*32}])", (1, 32))
        weight = s.op(
            name + "_weight", f"pl.view({product}, [1, 32], [{copy}, 0])", (1, 32)
        )
        # Keep the reference evaluation order: dot first, then both rstds.
        s.rms(name + "_hnorm", h, gamma)
        s.rms(name + "_knorm", key, gamma)
        hw = s.op(name + "_hw", f"pl.mul({h}, {weight})", (1, 32))
        hwk = s.op(name + "_hwk", f"pl.mul({hw}, {key})", (1, 32))
        dot = s.op(name + "_sum", f"pl.row_sum({hwk})", (1, 1))
        rstd = s.op(
            name + "_rstd", f"pl.mul({name}_hnorm_inv, {name}_knorm_inv)", (1, 1)
        )
        dot = s.op(name + "_normalized_dot", f"pl.mul({dot}, {rstd})", (1, 1))
        dot = s.op(name + "_dot", f"pl.mul({dot}, {32**-0.5!r})", (1, 1))
        neg = s.op(name + "_neg", f"pl.mul({dot}, -1.0)", (1, 1))
        absolute = s.select(name + "_abs", dot, neg, dot, neg, 4)
        clamped = s.clamp_scalar(name + "_clamped", absolute, "maxs", 1e-6)
        magnitude = s.unary(name + "_magnitude", clamped, "sqrt")
        negative = s.op(name + "_negative", f"pl.mul({magnitude}, -1.0)", (1, 1))
        signed = s.select(name + "_signed", dot, zero, negative, magnitude, 2)
        gate = s.sigmoid(name + "_gate", signed)
        delta = s.op(name + "_delta", f"pl.mul({value}, {gate})", (1, 32))
        result = s.op(name + "_result", f"pl.add({h}, {delta})", (1, 32))
        output = s.op(
            name + "_joined", f"pl.assemble({output}, {result}, [{copy}, 0])", (4, 32)
        )
    output = cast(s, prefix + "_output_bf16", output, "BF16")
    return cast(s, prefix + "_output", output, "FP32")


def gate_source(hidden, eps):
    """Post-projection Engram gate for one active text token, four HC streams."""
    s = Source(norm_eps=eps)
    shape = (4, hidden)
    scalar = (4, 1)
    residual = s.param("residual", shape, "BF16")
    s.param("projected_keys", shape, "BF16")
    s.param("projected_value", (1, hidden), "BF16")
    s.param("q_weight", shape, "BF16")
    s.param("k_weight", shape, "BF16")
    s.constant("zero", scalar, [[0.0]] * 4)
    h = cast(s, "h", residual, "FP32")
    keys = cast(s, "keys", "projected_keys", "FP32")
    value = cast(s, "value", "projected_value", "FP32")
    q = cast(s, "q", "q_weight", "FP32")
    k = cast(s, "k", "k_weight", "FP32")
    weight = s.op("weight", f"pl.mul({q}, {k})", shape)
    for operand in (h, keys):
        s.op(f"{operand}_square", f"pl.mul({operand}, {operand})", shape)
        s.op(f"{operand}_sum", f"pl.row_sum({operand}_square)", scalar)
        s.op(f"{operand}_mean", f"pl.mul({operand}_sum, {1/hidden!r})", scalar)
        s.op(f"{operand}_eps", f"pl.add({operand}_mean, {eps!r})", scalar)
        s.unary(f"{operand}_inv", f"{operand}_eps", "rsqrt")
    s.op("weighted_h", f"pl.mul({h}, {weight})", shape)
    s.op("products", f"pl.mul(weighted_h, {keys})", shape)
    s.op("dot_sum", "pl.row_sum(products)", scalar)
    s.op("rstd", f"pl.mul({h}_inv, {keys}_inv)", scalar)
    s.op("normalized_dot", "pl.mul(dot_sum, rstd)", scalar)
    dot = s.op("dot", f"pl.mul(normalized_dot, {hidden**-0.5!r})", scalar)
    neg = s.op("neg_dot", f"pl.mul({dot}, -1.0)", scalar)
    absolute = s.select("abs_dot", dot, neg, dot, neg, 4)
    clamped = s.clamp_scalar("clamped", absolute, "maxs", 1e-6)
    magnitude = s.unary("magnitude", clamped, "sqrt")
    negative = s.op("negative", f"pl.mul({magnitude}, -1.0)", scalar)
    signed = s.select("signed", dot, "zero", negative, magnitude, 2)
    gate = s.sigmoid("gate", signed)
    increment = s.op("increment", f"pl.mul({value}, {gate})", shape)
    updated = s.op("updated", f"pl.add({h}, {increment})", shape)
    out = cast(s, "engram_hidden", updated, "BF16")
    return s.render(out, "EngramNormalizedGate", "BF16"), out
