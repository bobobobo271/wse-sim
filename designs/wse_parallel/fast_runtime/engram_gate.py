"""Owner-core profile for the complete Engram gate and BF16 residual update."""

MODEL = "ssm-engram-normalized-gate-d5120-v1"
HIDDEN = 5120
SHAPE = (4, HIDDEN)
NORM_EPS = 1e-20
WEIGHT_BYTES = 2 * 4 * HIDDEN
WEIGHT_LAYOUT = "replicated per card, Engram gate weights on owner core"
INPUT_BYTES = 2 * (4 + 5) * HIDDEN
OUTPUT_BYTES = 2 * 4 * HIDDEN
READS = ((64, 625, 0), (128, 12025, 0))
WRITES = ((128, 0, 21691),)
RESIDUAL_CYCLES = 136217
# The two BF16 parameters are resident and excluded from dynamic allocation.
SCRATCH_BYTES = 1572352 - OUTPUT_BYTES - 2 * WEIGHT_BYTES
