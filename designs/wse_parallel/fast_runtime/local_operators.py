"""Local reference kernels for mHC coefficient gates and Engram hashing."""

from math import isqrt


MODEL = "ssm-local-mhc-engram-v1"
CONTINUOUS_MODEL = "ssm-sinkhorn-after-rms-d5120-v1"
# These early IFU transactions remain real SRAM traffic in the fast plan. They
# are scheduled before RMS, not deleted from the continuous Sinkhorn window.
CONTINUOUS_PREFETCH_BEATS = ((64, 296, 0),)
# Sum of the ordinary native allocation regions, excluding the separate code region.
SRAM_DATA_BYTES = {
    "sinkhorn": 60928,
    "sinkhorn-after-rms": 60928,
    "engram_hash24": 182272,
}
# Each tuple is (request bytes, reads, writes) in one single-core invocation.
# Calibrated separately from the intrinsic occupancy with SRAM first response 10 ns.
PROFILES = {
    "sinkhorn": (
        ((64, 950, 0), (128, 237, 0)),
        ((128, 0, 714),),
        16909,
        (1, 24),
        "fp32",
    ),
    # Same arithmetic after the full D5120 owner RMS program. IFU has already
    # fetched part of this code; the live cache also carries older dirty data.
    # Keep this context distinct from the independently validated cold entry.
    "sinkhorn-after-rms": (
        ((64, 664, 0), (128, 237, 0)),
        ((128, 0, 761),),
        17352,
        (1, 24),
        "fp32",
    ),
    "engram_hash24": (
        ((8, 62, 0), (64, 186, 0), (128, 54, 0)),
        ((8, 0, 55), (128, 0, 86)),
        6297,
        (1, 24),
        "int64",
    ),
}


def bucket_primes(config):
    next_prime = config["engram_vocab_size"] - 1
    tables = {}
    for layer, rows in zip(
        config["engram_layer_ids"], config["engram_num_embeddings"], strict=True
    ):
        table = []
        for _ in range(config["engram_max_ngram_size"] - 1):
            gram = []
            for _ in range(config["engram_n_heads"]):
                next_prime += 1
                while any(next_prime % d == 0 for d in range(2, isqrt(next_prime) + 1)):
                    next_prime += 1
                gram.append(next_prime)
            table.append(tuple(gram))
        if sum(map(sum, table)) != rows:
            raise ValueError("Engram bucket allocation does not match checkpoint")
        tables[layer] = tuple(table)
    return tables


def hash_multipliers(layer, lookbacks, vocab):
    import numpy as np

    rng = np.random.default_rng(10007 * layer)
    bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
    return tuple(
        int(x) for x in 2 * rng.integers(0, bound, lookbacks, dtype=np.int64) + 1
    )


def hash_rows(compressed_tokens, multipliers, buckets):
    products = [t * m for t, m in zip(compressed_tokens, multipliers, strict=True)]
    rolling, *history = products
    rows, offset = [], 0
    for token, gram in zip(history, buckets, strict=True):
        rolling ^= token
        for prime in gram:
            rows.append(offset + rolling % prime)
            offset += prime
    return rows
