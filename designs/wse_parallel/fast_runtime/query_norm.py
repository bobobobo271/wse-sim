"""BF16 query RMSNorm on the request owner's core zero."""

MODEL = "ssm-query-rms-bf16-1280-v1"
WIDTH = 1280
EPS = 1e-20
GAMMA_BYTES = 2 * WIDTH
# Read beats, write beats, non-SRAM core cycles, total data allocation.
PROFILE = (((64, 83, 0), (128, 59, 0)), ((128, 0, 393),), 6906, 46592)
