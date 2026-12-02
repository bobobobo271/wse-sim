"""Frozen diagnostic windows and full-plan benchmark. Shapes in elements."""


def cases(plan):
    def op(i, kind, shape, **kwargs):
        return dict(
            id=i,
            name=kind,
            kind=kind,
            shape=shape,
            card=0,
            die=0,
            core=0,
            cores=1,
            request=0,
            step=0,
            layer=0,
            deps=[],
            dtype="BF16",
            **kwargs,
        )

    def case(ops):
        return {
            k: v for k, v in {**plan, "operations": ops}.items() if k != "output_ids"
        }

    yield "compute", case(
        [
            op(0, "gemm", [1, 5120, 2304]),
            op(1, "gemm", [7, 129, 257]),
            {**op(2, "vector", [16128]), "deps": [0, 1]},
        ]
    )
    yield "KV-index-Engram", case(
        [
            op(i, "hbm", [n], bytes=n)
            for i, n in enumerate((1048576 * 68, 512 * 288, 8 * 256))
        ]
    )
    yield "EP-hotspot", case(
        [
            {
                **op(i, "network", [10240], bytes=10240),
                "src_card": i,
                "dst_card": 0,
                "src": i * 160,
                "dst": 0,
                "card": i,
            }
            for i in range(8)
        ]
    )
    yield "full", plan
