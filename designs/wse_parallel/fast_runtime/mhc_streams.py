"""Native lane profiles for the full-width, four-stream residual path."""

MODEL = "ssm-mhc-four-stream-d5120-v1"
HIDDEN = 5120
NORM_EPS = 1e-20
RESIDUAL_BYTES = 4 * HIDDEN * 2
WEIGHT_BYTES = 4 * HIDDEN * 4
GAMMA_BYTES = HIDDEN * 2
GAMMA_LAYOUT = "replicated per card, one resident BF16 vector per layer branch"
FP32_ABSOLUTE_TOLERANCE = 1e-6

# Local read/write beats, remaining core cycles, aligned data allocation.
PROFILES = {
    "mhc-pre": (((64, 842, 0), (128, 1800, 0)), ((128, 0, 4901),), 57653, 422912),
    "mhc-post": (((64, 758, 0), (128, 4414, 0)), ((128, 0, 9930),), 57967, 703488),
    "mhc-coeff-rms": (((64, 532, 0), (128, 1692, 0)), ((128, 0, 3994),), 66005, 310272),
    "mhc-coeff-shard": (
        ((64, 2437, 0), (128, 1620, 0)),
        ((128, 0, 2945),),
        93469,
        303360,
    ),
}
LAYOUT = "contiguous"
SHARD_LAYOUT = "resident contiguous FP32 coefficient vector"
SHARD_TILE = (1, 128, 1)


def witness(opcode):
    return opcode.replace("-", "_")


def workspace(opcode):
    return PROFILES[opcode][3] - {
        "mhc-coeff-shard": WEIGHT_BYTES,
    }.get(opcode, 0)
