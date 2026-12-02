"""Capture full-shape compute templates in the installed PyPTO frontend.

Memory, collective and dynamic control are target scheduling operations. A
template describes logical (unpacked) arithmetic; weight precision and scale
packing are separate attributes on the target descriptor.
"""

from pathlib import Path
import sys

from .tp import ROUTER_CORES


class Templates:
    def __init__(self, folder, deps):
        sys.path.insert(0, str(deps / "pypto/python"))
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
        from pypto import ir, language
        from attention_graph import Source

        self.ir = ir
        self.language = language
        self.Source = Source
        self.folder = folder
        self.folder.mkdir(exist_ok=True)
        self.records = {}

    def store(self, key, source):
        program = self.language.parse_program(source)
        fn = program.get_function("kernel")
        printed = self.ir.python_print(program)
        (self.folder / (key + ".py")).write_text(source)
        (self.folder / (key + ".ir")).write_text(printed)
        if not fn.body.stmts:
            raise ValueError("empty PyPTO program")
        self.records[key] = {
            "program": f"ir/{key}.ir",
            "statements": len(fn.body.stmts),
            "logical_input_shapes": [
                [int(d.value) for d in p.type.shape] for p in fn.params
            ],
        }
        return fn

    def matmul(self, m, k, n, *, dtype="BF16"):
        key = f"gemm_{m}_{k}_{n}"
        if dtype != "BF16":
            key += "_" + dtype.lower()
        if key not in self.records:
            s = self.Source()
            s.param("activation", (m, k), dtype)
            s.param("weight", (k, n), dtype)
            s.op("product", "pl.matmul(activation, weight)", (m, n))
            fn = self.store(key, s.render("product"))
            if fn.body.stmts[0].value.op.name != "tensor.matmul":
                raise ValueError("expected PyPTO tensor.matmul")
        (rows, inner), (other, cols) = self.records[key]["logical_input_shapes"]
        if inner != other:
            raise ValueError("IR contraction dimension mismatch")
        return key, [rows, inner, cols]

    def model_composites(self, hidden, experts):
        from mhc_graph import mhc_source
        from moe_graph import (
            append_router,
            resident_owner_source,
            resident_panel_source,
        )

        self.store("mhc", mhc_source(hidden))
        s = self.Source()
        s.param("x", (1, hidden))
        output = append_router(s, "x", experts)
        self.store("router", s.render(output))
        if experts == 384:
            _, panel, _ = resident_panel_source(hidden, experts // ROUTER_CORES)
            _, owner, _ = resident_owner_source()
            self.store("resident_router_panel", panel)
            self.store("resident_router_owner", owner)
        s = self.Source()
        s.param("x", (1, hidden))
        s.param("gamma", (1, hidden))
        s.rms("norm", "x", "gamma")
        self.store("norm", s.render("norm"))
