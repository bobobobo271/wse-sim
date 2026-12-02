"""Local storage and lane occupancy for the one-token N32 SwiGLU lowering."""

SWIGLU_MODEL = "ssm-bf16-swiglu-n32-v1"
# A single enclosing native gate, seed 1017 and local SRAM at 10 ns.
# Tuples hold (beat bytes, reads, writes). Exclude the exit doorbell.
LANES = {
    "shared": (((64, 64, 0), (128, 15, 0)), ((128, 0, 34),), 1416),
    "expert": (((64, 69, 0), (128, 16, 0)), ((128, 0, 36),), 1552),
}
