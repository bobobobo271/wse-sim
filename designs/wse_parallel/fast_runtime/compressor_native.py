"""Native short output shards and source-owned KV compressor state."""

MODEL = "ssm-compressor-cyclic-k5120-d512-v1"
HIDDEN = 5120
WIDTH = 512
SOURCE_LAYERS = (2, 8, 14, 20)
RATIO_TWO_LAYERS = SOURCE_LAYERS[:3]
NORM_EPS = 1e-20
PANEL_LAYOUT = "cyclic BF16 output rows materialized in K-major order"
GAMMA_LAYOUT = "replicated per card, compressor BF16 normalization on owner"
GAMMA_BYTES = 2 * WIDTH
STATE_SLOT_BYTES = 2 * WIDTH * 4  # FP32 latent and FP32 score at one position.

# ((local read beats), (local write beats), non-SRAM core cycles, data bytes).
PROFILES = {
    "proj-3-bf16": (((64, 653, 0), (128, 1014, 0)), ((128, 0, 2239),), 31874, 222976),
    "proj-3-fp32": (((64, 649, 0), (128, 1005, 0)), ((128, 0, 2231),), 31674, 221440),
    "proj-4-bf16": (((64, 647, 0), (128, 1229, 0)), ((128, 0, 2535),), 33238, 253696),
    "proj-4-fp32": (((64, 643, 0), (128, 1220, 0)), ((128, 0, 2527),), 33026, 252160),
    "pool1": (((64, 64, 0), (128, 24, 0)), ((128, 0, 137),), 3302, 19456),
    "pool2": (((64, 112, 0), (128, 80, 0)), ((128, 0, 545),), 5693, 60416),
}


def witness(opcode):
    return "compressor_" + opcode.replace("-", "_")


def state_offset(request, layer, slot):
    state = request // 8 * len(RATIO_TWO_LAYERS) + RATIO_TWO_LAYERS.index(layer)
    return (2 * state + slot) * STATE_SLOT_BYTES
