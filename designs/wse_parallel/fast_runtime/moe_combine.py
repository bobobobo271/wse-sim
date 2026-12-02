"""One owner-core combine after the six weighted BF16 results arrive."""

MODEL = "ssm-moe-owner-combine-d5120-v1"
HIDDEN = 5120
SHAPE = (1, HIDDEN)
INPUTS = 7
TENSOR_BYTES = 2 * HIDDEN
# Inputs plus FP32 casts and accumulators. The final BF16 output is written
# directly to the request's owner workspace, outside the reusable scratch.
SCRATCH_BYTES = INPUTS * (TENSOR_BYTES + 2 * 4 * HIDDEN)
OUTPUT_BYTES = TENSOR_BYTES
# Full fused native window, 10 ns SRAM first response and seed 1017.
READS = ((64, 79, 0), (128, 1520, 0))
WRITES = ((128, 0, 4400),)
RESIDUAL_CYCLES = 20363
