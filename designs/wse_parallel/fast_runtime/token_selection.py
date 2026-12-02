"""Complete local argmax kernels for the checkpoint's cyclic vocabulary TP."""

MODEL = "ssm-cyclic-greedy-129280-v1"
VOCAB = 129280
LANES = 136
PAIR_BYTES = 8  # FP32 score and an exact FP32 encoding of the token ID.
TOKEN_BYTES = 4  # INT32 at the feedback boundary.

# Local histogram, residual cycles, and mapped local data allocation.
# These include both reductions and index selection, calibrated at 10 ns.
SHARD = (((64, 65, 0), (128, 140, 0)), ((128, 0, 243),), 4378, 43008)
MERGE = (((64, 53, 0), (128, 44, 0)), ((128, 0, 58),), 1949, 11776)
PROFILES = {950: SHARD, 951: SHARD, LANES: MERGE}
