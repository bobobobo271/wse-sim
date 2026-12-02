"""Owner-local packed index scoring and short-context selection."""

MODEL = "ssm-index-packed-short-context-v1"
HEADS = 32
DIM = 128
BLOCK = 8
TOPK = 512
CANDIDATE_BUDGET = 2048
ROW_BYTES = DIM // 2 + DIM // 32
WIDTHS = (64, 65, 128, 129, 130)
CANDIDATE_SLOT_BYTES = 768  # 130 FP32 flags rounded up to 256 B.
NAMES = {
    "dot": "index.score",
    "reduce": "index.rectify_weight_reduce",
    "candidate": "index.candidate_blocks",
    "mask": "index.candidate_mask",
    "select-all": "index.select",
}
RESULTS = {
    "dot": ("score_bf16", "bf16"),
    "reduce": ("reduced_bf16", "bf16"),
    "candidate": ("candidate_mask", "fp32"),
    "mask": ("masked_bf16", "bf16"),
    "select-all": ("selected", "int32"),
}


def shape(role, width):
    return {
        "dot": (HEADS, DIM, width),
        "reduce": (HEADS, width),
        "candidate": (1, width),
        "mask": (1, width),
        "select-all": (1, width),
    }[role]


def input_bytes(role, width):
    return {
        "dot": ROW_BYTES * (HEADS + width),
        "reduce": 2 * HEADS * (width + 1),
        "candidate": 2 * width,
        "mask": 6 * width,
        "select-all": 0,  # A shape-specialized enumeration with no dynamic operands.
    }[role]


def witness(role, width):
    return f"index_native_{role.replace('-', '_')}_{width}"


# Measured full native windows at 660 ticks, by (role, valid position count).
# Each value is (read beats, write beats, remaining core cycles, data bytes).
PROFILES = {
    ("dot", 64): (((64, 1389, 0), (128, 1860, 0)), ((128, 0, 5272),), 38558, 364032),
    ("dot", 65): (((64, 1462, 0), (128, 4975, 0)), ((128, 0, 7562),), 45175, 510208),
    ("dot", 128): (((64, 1658, 0), (128, 20755, 0)), ((128, 0, 8984),), 54545, 621312),
    ("dot", 129): (((64, 1774, 0), (128, 21487, 0)), ((128, 0, 13582),), 75169, 824832),
    ("dot", 130): (((64, 1750, 0), (128, 21101, 0)), ((128, 0, 12519),), 72647, 759808),
    ("reduce", 64): (((64, 212, 0), (128, 49, 0)), ((128, 0, 770),), 6325, 71680),
    ("reduce", 65): (((64, 219, 0), (128, 61, 0)), ((128, 0, 1148),), 8233, 85504),
    ("reduce", 128): (((64, 328, 0), (128, 82, 0)), ((128, 0, 1736),), 12682, 137472),
    ("reduce", 129): (((64, 343, 0), (128, 102, 0)), ((128, 0, 2359),), 15893, 159488),
    ("reduce", 130): (((64, 345, 0), (128, 109, 0)), ((128, 0, 2361),), 15553, 159488),
    ("candidate", 128): (((64, 70, 0), (128, 15, 0)), ((128, 0, 43),), 804, 5888),
    ("candidate", 129): (((64, 71, 0), (128, 19, 0)), ((128, 0, 50),), 910, 7168),
    ("candidate", 130): (((64, 71, 0), (128, 19, 0)), ((128, 0, 50),), 910, 7168),
    ("mask", 128): (((64, 38, 0), (128, 20, 0)), ((128, 0, 24),), 578, 5632),
    ("mask", 129): (((64, 38, 0), (128, 25, 0)), ((128, 0, 30),), 612, 6912),
    ("mask", 130): (((64, 38, 0), (128, 25, 0)), ((128, 0, 30),), 612, 6912),
    ("select-all", 64): (((64, 27, 0), (128, 8, 0)), ((128, 0, 10),), 154, 2304),
    ("select-all", 65): (((64, 27, 0), (128, 9, 0)), ((128, 0, 12),), 152, 2560),
    ("select-all", 128): (((64, 27, 0), (128, 8, 0)), ((128, 0, 12),), 152, 2560),
    ("select-all", 129): (((64, 27, 0), (128, 9, 0)), ((128, 0, 14),), 221, 2816),
    ("select-all", 130): (((64, 27, 0), (128, 9, 0)), ((128, 0, 14),), 221, 2816),
}
