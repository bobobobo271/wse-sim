"""Resident BF16 vocabulary projection, with a bounded FP32 execution tile."""

MODEL = "ssm-lm-head-k5120-n950-n951-v1"
HIDDEN = 5120
K_TILE = 128
N_TILE = 32
WEIGHT_LAYOUT = "K-major contiguous per cyclic vocabulary shard"
NORM_MODEL = "ssm-hc-pre-rms-d5120-v1"
NORM_EPS = 1e-20
GAMMA_LAYOUT = "replicated per card, resident on owner core zero"
NORM = (((64, 847, 0), (128, 1800, 0)), ((128, 0, 5205),), 59601, 443392)
GAMMA_BYTES = HIDDEN * 2
NORM_WORKSPACE = NORM[3] - GAMMA_BYTES

# Per-lane reads, writes, residual core cycles, native mapped SRAM bytes.
PROFILES = {
    950: (((64, 9949, 0), (128, 232579, 0)), ((128, 0, 277978),), 1759995, 9777408),
    951: (((64, 10099, 0), (128, 235138, 0)), ((128, 0, 261272),), 1802098, 9787648),
}


def workspace(columns):
    data = PROFILES[columns][3]
    resident = columns * HIDDEN * 2
    return (data - resident + 255) // 256 * 256
