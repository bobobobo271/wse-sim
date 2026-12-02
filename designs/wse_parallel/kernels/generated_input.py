"""Versioned synthetic input bytes; neither kernel computation nor timing.

The C++ paged store regenerates these bytes at the ordinary timed read's
visibility point. The device still addresses and transfers the full tensor.
"""

from dataclasses import dataclass
import struct

KINDS = {
    "fp32-dyadic-v1": "FP32",
    "bf16-dyadic-v1": "BF16",
    "fp4-e2m1-v1": "FP4",
    "fp8-e4m3fn-v1": "FP8E4M3FN",
    "e8m0-v1": "UINT8",
}
MASK = (1 << 64) - 1


def mix(value):
    value = (value + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


@dataclass(frozen=True)
class GeneratedInput:
    kind: str
    seed: int

    def validate(self, dtype):
        if (
            self.kind not in KINDS
            or KINDS[self.kind] != dtype
            or not 0 <= self.seed <= MASK
        ):
            raise ValueError("invalid generated input kind, dtype or seed")

    def bytes(self, size):
        """Small oracle inputs only; full tensor export stores a descriptor."""
        result = bytearray()
        width = (
            4
            if self.kind == "fp32-dyadic-v1"
            else 2 if self.kind == "bf16-dyadic-v1" else 1
        )
        if size % width or size > 64 << 20:
            raise ValueError("reference materialization size/alignment")
        self.validate(KINDS.get(self.kind))
        for i in range(size // width):
            bits = mix((self.seed + i) & MASK)
            if width > 1:
                raw = struct.pack("<f", (bits % 15 - 7) / 32)
                result.extend(raw if width == 4 else raw[2:])
            elif self.kind == "e8m0-v1":
                result.append(123 + bits % 4)
            elif self.kind == "fp8-e4m3fn-v1":
                result.append((bits & 128) | (1 + (bits >> 8) % 126))
            else:
                lo = (bits & 8) | (1 + (bits >> 8) % 7)
                hi = ((bits >> 16) & 8) | (1 + (bits >> 24) % 7)
                result.append(lo | (hi << 4))
        return bytes(result)


def validate_descriptors(root, graph, hashes):
    path = root / "core0/generated_memory.tsv"
    expected, intervals = [], []
    for tensor in graph["tensors"]:
        init = tensor.get("initialization")
        if init is None:
            continue
        value = GeneratedInput(init["generator"], init["seed"])
        value.validate(tensor["dtype"])
        width = {"FP32": 32, "BF16": 16, "FP4": 4, "FP8E4M3FN": 8, "UINT8": 8}[
            tensor["dtype"]
        ]
        size = (tensor["valid_elements"] * width + 7) // 8
        if set(init) != {"generator", "seed", "bytes"} or init["bytes"] != size:
            raise ValueError("generated tensor extent differs from logical dtype/shape")
        start = tensor["address"]
        expected.append(f"{start} {size} {value.seed} {value.kind}\n")
        intervals.append((start, start + size))
    if expected or path.exists():
        if (
            "core0/generated_memory.tsv" not in hashes
            or not expected
            or path.read_text() != "".join(expected)
        ):
            raise ValueError("missing, unhashed or inconsistent synthetic descriptors")
    return sorted(intervals)
