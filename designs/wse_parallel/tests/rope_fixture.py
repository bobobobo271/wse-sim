"""Independent NumPy complex-number oracle for checkpoint query RoPE."""

import math

import numpy as np

from quant_pipeline import oracle, packed_oracle
from rope_graph import rope_source, rope_graph


def frequencies(position, compressed):
    dim, base = 64, 160000 if compressed else 10000
    frequency = 1 / np.power(
        np.float32(base), np.arange(0, dim, 2, dtype=np.float32) / dim
    )
    if compressed:

        def corrected(rotations):
            return (
                dim * math.log(65536 / (rotations * 2 * math.pi)) / (2 * math.log(base))
            )

        low = max(math.floor(corrected(32)), 0)
        high = min(math.ceil(corrected(1)), dim - 1)
        ramp = np.clip(
            (np.arange(dim // 2, dtype=np.float32) - low) / max(high - low, 1e-3), 0, 1
        )
        frequency = frequency / 16 * ramp + frequency * (1 - ramp)
    phase = np.float32(position) * frequency
    return np.cos(phase).reshape(1, -1), np.sin(phase).reshape(1, -1)


def fixture(rng, position=127, compressed=False, inverse=False):
    source, out = rope_source(inverse=inverse)
    x = oracle(rng.standard_normal((1, 512), dtype=np.float32) * 3, "BF16")
    cos, sin = frequencies(position, compressed)
    result = x.copy()
    pair = x[:, -64:].copy().view(np.complex64)
    rotation = (cos + 1j * sin).astype(np.complex64)
    if inverse:
        rotation = rotation.conj()
    result[:, -64:] = (pair * rotation).view(np.float32)
    result = oracle(result, "BF16")
    if inverse:
        from mx_quant_pipeline import reference

        result, _, _ = reference(result, "FP8E4M3FN")
    graph, _ = rope_graph(inverse=inverse)
    constants = {
        name: np.asarray(value, np.float32) for name, value in graph.constants.items()
    }
    return (
        source,
        out,
        {"x": packed_oracle(x, "BF16"), "cos": cos, "sin": sin, **constants},
        packed_oracle(result, "BF16"),
        {
            "width": 512,
            "rotary": 64,
            "position": position,
            "compressed": compressed,
            "inverse": inverse,
        },
        "<u2",
    )
