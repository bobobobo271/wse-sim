"""Independent full-width window normalization, packed storage and ring oracle."""

import numpy as np
import json
from math import prod

from mx_quant_pipeline import reference
from quant_pipeline import oracle, packed_oracle
from rope_fixture import frequencies
from window_graph import append_source, pack_source, unpack_source


def pack(rng, position, compressed, gamma=None):
    graph, source, out, scales = pack_source()
    x = rng.integers(-31, 32, (1, 512)).astype(np.float32) / 32
    if gamma is None:
        gamma = rng.integers(16, 49, (1, 512)).astype(np.float32) / 32
    norm = (
        x.astype(np.float64)
        * gamma
        / np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-20)
    )
    norm = oracle(norm.astype(np.float32), "BF16")
    cos, sin = frequencies(position, compressed)
    rotated = norm.copy()
    rotated[:, -64:] = (
        norm[:, -64:].copy().view(np.complex64) * (cos + 1j * sin)
    ).view(np.float32)
    _, packed, encoded = reference(oracle(rotated, "BF16"), "FP8E4M3FN")
    data = {
        name: np.asarray(value, np.float32) for name, value in graph.constants.items()
    }
    data.update(
        projection=packed_oracle(x, "BF16"),
        gamma=packed_oracle(gamma, "BF16"),
        cos=cos,
        sin=sin,
    )
    return (
        source,
        out,
        data,
        packed,
        {"width": 512, "position": position, "compressed": compressed},
        "|u1",
        {scales: encoded},
    )


def ring(rng):
    values = rng.integers(-448, 449, (128, 512)).astype(np.float32)
    values *= np.exp2(rng.integers(-12, 4, (128, 1))).astype(np.float32)
    return reference(values, "FP8E4M3FN")


def append(rng, slot):
    _, source, out, scales = append_source(slot)
    _, codes, scale = ring(rng)
    _, row, exp = reference(
        rng.standard_normal((1, 512), dtype=np.float32) * 3, "FP8E4M3FN"
    )
    result, factors = bytearray(codes), bytearray(scale)
    result[slot * 512 : (slot + 1) * 512] = row
    factors[slot * 16 : (slot + 1) * 16] = exp
    data = {"codes": row, "scales": exp, "ring_codes": codes, "ring_scales": scale}
    return (
        source,
        out,
        data,
        bytes(result),
        {"slot": slot},
        "|u1",
        {scales: bytes(factors)},
    )


def unpack(rng):
    graph, source, out = unpack_source()
    decoded, codes, scales = ring(rng)
    data = {
        name: np.asarray(value, np.float32) for name, value in graph.constants.items()
    }
    data.update(ring_codes=codes, ring_scales=scales)
    return (
        source,
        out,
        data,
        packed_oracle(decoded, "BF16"),
        {"rows": 128, "width": 512},
        "<u2",
        {},
    )


def inputs(root):
    tensors = json.loads((root / "bundle/workload.json").read_text())["tensors"]
    core = root / "reference/core0"
    initial = dict(
        line.split() for line in (core / "initial_memory.tsv").read_text().splitlines()
    )
    sizes = {"UINT8": 1, "FP8E4M3FN": 1, "BF16": 2, "FP32": 4}
    return {
        t["tensor_id"]: (core / initial[str(t["address"])]).read_bytes()[
            : prod(t["shape"]) * sizes[t.get("dtype", "FP32")]
        ]
        for t in tensors
        if str(t["address"]) in initial
    }


def bf16(data, shape):
    return (
        (np.frombuffer(data, "<u2").astype(np.uint32) << 16)
        .view(np.float32)
        .reshape(shape)
    )


def decode(codes, scales):
    raw = np.frombuffer(codes, np.uint8).reshape(-1, 32)
    exponent, mantissa = (raw & 127) >> 3, raw & 7
    values = np.where(
        exponent == 0,
        mantissa.astype(np.float32) / 512,
        (1 + mantissa.astype(np.float32) / 8) * np.exp2(exponent.astype(np.int32) - 7),
    ).astype(np.float32)
    values = np.copysign(values, np.where(raw & 128, -1, 1)).astype(np.float32)
    shifts = np.frombuffer(scales, np.uint8).astype(np.int32) - 127
    if np.any((raw & 127) == 127) or np.any(shifts == 128):
        raise ValueError("nonfinite SWA code or scale")
    return oracle(np.ldexp(values, shifts[:, None]), "BF16")


def check_outputs(root, role):
    data = inputs(root)
    info = json.loads((root / "validation.json").read_text())
    if role == "pack":
        x, gamma = (bf16(data[name], (1, 512)) for name in ("projection", "gamma"))
        norm = (
            x.astype(np.float64)
            * gamma
            / np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-20)
        )
        norm = oracle(norm.astype(np.float32), "BF16")
        cos, sin = (
            np.frombuffer(data[n], "<f4").reshape(1, 32) for n in ("cos", "sin")
        )
        norm[:, -64:] = (
            norm[:, -64:].copy().view(np.complex64) * (cos + 1j * sin)
        ).view(np.float32)
        _, codes, scales = reference(oracle(norm, "BF16"), "FP8E4M3FN")
        expected = {"window_packed": codes, "window_scales": scales}
    elif role.startswith("append"):
        slot = info["slot"]
        codes, scales = bytearray(data["ring_codes"]), bytearray(data["ring_scales"])
        codes[slot * 512 : (slot + 1) * 512] = data["codes"]
        scales[slot * 16 : (slot + 1) * 16] = data["scales"]
        expected = {"updated_codes": bytes(codes), "updated_scales": bytes(scales)}
    else:
        values = decode(data["ring_codes"], data["ring_scales"])
        expected = {"window_bf16": packed_oracle(values, "BF16")}
    for name, value in expected.items():
        if (root / f"execution.core0.tensor_{name}.bin").read_bytes() != value:
            raise ValueError("native SWA codes, scales or decoded output differs")
