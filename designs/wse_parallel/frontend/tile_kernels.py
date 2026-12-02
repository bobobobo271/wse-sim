"""PyPTO kernels for the attention/MoE device lowering path."""

import pypto.language as pl


@pl.program
class TileMatmul:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(
        self, a: pl.Tensor[[4, 4], pl.FP32], b: pl.Tensor[[4, 8], pl.FP32]
    ) -> pl.Tensor[[4, 8], pl.FP32]:
        c = pl.matmul(a, b)
        return c


@pl.program
class VectorExp:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[1, 32], pl.FP32]) -> pl.Tensor[[1, 32], pl.FP32]:
        y = pl.exp(x)
        return y
