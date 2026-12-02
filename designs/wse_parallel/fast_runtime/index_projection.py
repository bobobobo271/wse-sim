"""BF16 single-column indexer projections with resident cyclic weights."""

MODEL = "ssm-index-projection-bf16-n1-v1"
PANEL_LAYOUT = "cyclic BF16 output rows materialized in K-major order"
PROFILES = {
    "key": (((64, 35, 0), (128, 25, 0)), ((128, 0, 40),), 1540, 7936),
    "weight": (((64, 641, 0), (128, 347, 0)), ((128, 0, 1003),), 25726, 161536),
}
# (logical K, logical N, actual K tile)
GEOMETRY = {"key": (512, 128, 512), "weight": (5120, 32, 128)}
ROLES = {"index.key_projection": "key", "index.weights": "weight"}


def witness(opcode):
    return f"index_projection_{opcode}"
