"""Real PyPTO RMSNorm graph; explicit FP32 diagnostic precision."""

import pypto.language as pl


@pl.program
class NormGraph:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, x: pl.Tensor[[1, 32], pl.FP32], gamma: pl.Tensor[[1, 32], pl.FP32]
    ) -> pl.Tensor[[1, 32], pl.FP32]:
        squared = pl.mul(x, x)
        total = pl.row_sum(squared)
        mean = pl.mul(total, 0.03125)
        shifted = pl.add(mean, 1e-6)
        stat = pl.load(shifted, [0, 0], [1, 1])
        inv_tile = pl.rsqrt(stat)
        inv_tensor = pl.create_tensor([1, 1], dtype=pl.FP32)
        inv = pl.store(inv_tile, [0, 0], [1, 1], inv_tensor)
        normalized = pl.mul(x, inv)
        result = pl.mul(normalized, gamma)
        return result
