"""Resident Engram FP8/E8M0 row decode on the owner core."""

MODEL = "ssm-engram-unpack-24x256-v1"
SHAPE = (24, 256)
QUANT_BLOCK = 32
OUTPUT_BYTES = 2 * SHAPE[0] * SHAPE[1]
SCRATCH_BYTES = 137984 - OUTPUT_BYTES
# Full fused native window, 10 ns SRAM first response and seed 1017.
READS = ((64, 1088, 0), (128, 552, 0))
WRITES = ((128, 0, 1820),)
RESIDUAL_CYCLES = 13466
