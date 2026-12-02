"""Real PyPTO input for the scalar FP32 bring-up kernel (not decode)."""

import pypto.language as pl


@pl.program
class GemmProbe:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(
        self,
        a: pl.Tensor[[2, 2], pl.FP32],
        b: pl.Tensor[[2, 2], pl.FP32],
    ) -> pl.Tensor[[2, 2], pl.FP32]:
        c = pl.matmul(a, b)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def launch(
        self,
        a: pl.Tensor[[2, 2], pl.FP32],
        b: pl.Tensor[[2, 2], pl.FP32],
    ) -> pl.Tensor[[2, 2], pl.FP32]:
        c = self.gemm(a, b)
        return c
