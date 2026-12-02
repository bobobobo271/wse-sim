"""Executable reduced layer-0 attention graph, explicitly FP32 diagnostic.

The operator order follows the pinned checkpoint's Attention.forward. This
stage omits quantization deliberately and is not the model acceptance mode.
position is the new input token's position; history contains position tokens.
"""

import ast


class Source:
    def __init__(self, norm_eps=1e-20, tensor_parallel=1):
        self.params, self.lines, self.shapes = [], [], {}
        self.constants = {}
        self.norm_eps = norm_eps
        if tensor_parallel not in (1, 2):
            raise ValueError("current explicit output-column partition supports TP1/2")
        self.tensor_parallel = tensor_parallel

    def constant(self, name, shape, values):
        self.param(name, shape)
        self.constants[name] = values
        return name

    def param(self, name, shape, dtype="FP32"):
        if name in self.shapes:
            if self.shapes[name] != tuple(shape):
                raise ValueError("parameter shape conflict")
            return name
        self.params.append(f"{name}: pl.Tensor[{list(shape)}, pl.{dtype}]")
        self.shapes[name] = tuple(shape)
        return name

    def op(self, name, expression, shape):
        if (
            self.tensor_parallel > 1
            and expression.startswith("pl.matmul(")
            and shape[1] >= 32
        ):
            call = ast.parse(expression, mode="eval").body
            if len(call.args) != 2 or not all(
                isinstance(a, ast.Name) for a in call.args
            ):
                raise ValueError("TP matmul requires explicit tensor operands")
            left, right = (a.id for a in call.args)
            k, n = self.shapes[right]
            result = self.constant(
                name + "_tp_buffer", shape, [[0.0] * shape[1] for _ in range(shape[0])]
            )
            width = (n + self.tensor_parallel - 1) // self.tensor_parallel
            for core, begin in enumerate(range(0, n, width)):
                count = min(width, n - begin)
                prefix = name + f"_tp{core}_"
                weight = self.raw_op(
                    prefix + "weight",
                    f"pl.view({right}, {[k, count]}, [0, {begin}])",
                    (k, count),
                )
                partial = self.raw_op(
                    prefix + "partial",
                    f"pl.matmul({left}, {weight})",
                    (shape[0], count),
                )
                output = name if begin + count == n else name + f"_join{core}"
                result = self.raw_op(
                    output, f"pl.assemble({result}, {partial}, [0, {begin}])", shape
                )
            return result
        return self.raw_op(name, expression, shape)

    def raw_op(self, name, expression, shape):
        self.lines.append(f"        {name} = {expression}")
        self.shapes[name] = tuple(shape)
        return name

    def import_fragment(self, fragment, prefix, bindings=None):
        """Compose real PyPTO source while preserving loop-carried SSA inputs.

        Names are rewritten through Python's AST, never substring replacement.
        A bound parameter is the producing IR value in this program; it is not
        a separately initialized tensor or a host-provided intermediate.
        """
        bindings = bindings or {}
        names = {name: bindings.get(name, prefix + name) for name in fragment.shapes}
        for old, new in bindings.items():
            if old not in fragment.shapes or self.shapes[new] != fragment.shapes[old]:
                raise ValueError("fragment binding shape mismatch")

        class Rename(ast.NodeTransformer):
            def visit_Name(self, node):  # noqa: N802 - ast.NodeTransformer protocol
                return ast.copy_location(
                    ast.Name(id=names.get(node.id, node.id), ctx=node.ctx), node
                )

        for parameter in fragment.params:
            name, annotation = parameter.split(":", 1)
            if name in bindings:
                continue
            if names[name] in self.shapes:
                raise ValueError("fragment parameter name collision")
            self.params.append(names[name] + ":" + annotation)
            self.shapes[names[name]] = fragment.shapes[name]
        for line in fragment.lines:
            node = Rename().visit(ast.parse(line.strip()))
            self.lines.append("        " + ast.unparse(ast.fix_missing_locations(node)))
        for name, shape in fragment.shapes.items():
            self.shapes[names[name]] = shape
        for name, values in fragment.constants.items():
            if name not in bindings:
                self.constants[names[name]] = values
        return names

    def unary(self, name, value, op):
        shape = self.shapes[value]
        self.op(name + "_tile", f"pl.load({value}, [0, 0], {list(shape)})", shape)
        self.op(name + "_value", f"pl.{op}({name}_tile)", shape)
        self.op(
            name + "_buffer", f"pl.create_tensor({list(shape)}, dtype=pl.FP32)", shape
        )
        return self.op(
            name, f"pl.store({name}_value, [0, 0], {list(shape)}, {name}_buffer)", shape
        )

    def rms(self, name, value, gamma):
        rows, cols = self.shapes[value]
        self.op(name + "_sq", f"pl.mul({value}, {value})", (rows, cols))
        self.op(name + "_sum", f"pl.row_sum({name}_sq)", (rows, 1))
        self.op(name + "_mean", f"pl.mul({name}_sum, {1/cols!r})", (rows, 1))
        self.op(name + "_eps", f"pl.add({name}_mean, {self.norm_eps!r})", (rows, 1))
        self.unary(name + "_inv", name + "_eps", "rsqrt")
        self.op(name + "_unit", f"pl.mul({value}, {name}_inv)", (rows, cols))
        return self.op(name, f"pl.mul({name}_unit, {gamma})", (rows, cols))

    def sigmoid(self, name, value):
        shape = self.shapes[value]
        self.op(name + "_neg", f"pl.mul({value}, -1.0)", shape)
        self.op(name + "_exp", f"pl.exp({name}_neg)", shape)
        self.op(name + "_den", f"pl.add({name}_exp, 1.0)", shape)
        return self.unary(name, name + "_den", "recip")

    def select(self, name, left, right, yes, no, mode):
        shape = self.shapes[left]
        for n in dict.fromkeys((left, right, yes, no)):
            self.op(name + "_load_" + n, f"pl.load({n}, [0, 0], {list(shape)})", shape)
        self.op(
            name + "_mask",
            f"pl.cmp({name}_load_{left}, {name}_load_{right}, cmp_type={mode})",
            shape,
        )
        self.op(
            name + "_selected",
            f"pl.sel({name}_mask, {name}_load_{yes}, {name}_load_{no})",
            shape,
        )
        self.op(
            name + "_buffer", f"pl.create_tensor({list(shape)}, dtype=pl.FP32)", shape
        )
        return self.op(
            name,
            f"pl.store({name}_selected, [0, 0], {list(shape)}, {name}_buffer)",
            shape,
        )

    def clamp_scalar(self, name, value, operation, scalar):
        shape = self.shapes[value]
        self.op(name + "_tile", f"pl.load({value}, [0, 0], {list(shape)})", shape)
        self.op(name + "_value", f"pl.{operation}({name}_tile, {scalar!r})", shape)
        self.op(
            name + "_buffer", f"pl.create_tensor({list(shape)}, dtype=pl.FP32)", shape
        )
        return self.op(
            name, f"pl.store({name}_value, [0, 0], {list(shape)}, {name}_buffer)", shape
        )

    def render(
        self, output, classname="AttentionGraph", output_dtype="FP32", *, additional=()
    ):
        outputs = [(output, output_dtype), *additional]
        types = [
            f"pl.Tensor[{list(self.shapes[name])}, pl.{dtype}]"
            for name, dtype in outputs
        ]
        annotation = types[0] if len(types) == 1 else f"tuple[{', '.join(types)}]"
        result = ", ".join(name for name, _ in outputs)
        return (
            "import pypto.language as pl\n@pl.program\nclass " + classname + ":\n"
            "    @pl.function(type=pl.FunctionType.InCore)\n"
            f"    def kernel(self, {', '.join(self.params)}) -> {annotation}:\n"
            + "\n".join(self.lines)
            + f"\n        return {result}\n"
        )


def append_attention(s, position=127, input_name="x", extra_kv=None, packed_swa=False):
    if position < 127:
        raise ValueError("this first attention diagnostic requires a full SWA window")
    for name, shape in {
        "gamma": (1, 32),
        "qgamma": (1, 32),
        "kvgamma": (1, 32),
        "wqa": (32, 32),
        "wqb": (32, 64),
        "wkv": (32, 32),
        "rope": (32, 32),
        "inverse_rope": (32, 32),
        "cache": (128, 32),
        "sink0": (1, 1),
        "sink1": (1, 1),
        "woa0": (32, 16),
        "woa1": (32, 16),
        "wob": (32, 32),
        "out_buffer": (1, 32),
    }.items():
        if name != "cache" or not packed_swa:
            s.param(name, shape)
    s.rms("normalized", input_name, "gamma")
    s.op("qa", "pl.matmul(normalized, wqa)", (1, 32))
    s.rms("qr", "qa", "qgamma")
    s.op("queries", "pl.matmul(qr, wqb)", (1, 64))
    s.op("kv_projected", "pl.matmul(normalized, wkv)", (1, 32))
    s.rms("kv_normalized", "kv_projected", "kvgamma")
    s.op("kv_new", "pl.matmul(kv_normalized, rope)", (1, 32))
    if packed_swa:
        from quant_graph import append_mx_quant, read_mx

        s.param("cache_packed", (128, 32), "FP8E4M3FN")
        s.param("cache_scales", (128, 1), "UINT8")
        _, packed, scales = append_mx_quant(s, "kv_quantized", "kv_new", "FP8E4M3FN")
        updated = s.op(
            "cache_packed_updated",
            f"pl.assemble(cache_packed, {packed}, [{position%128}, 0])",
            (128, 32),
        )
        scale_update = s.op(
            "cache_scales_updated",
            f"pl.assemble(cache_scales, {scales}, [{position%128}, 0])",
            (128, 1),
        )
        read_mx(s, "kv_updated", updated, scale_update, 128, 32)
    else:
        s.op(
            "kv_updated", f"pl.assemble(cache, kv_new, [{position%128}, 0])", (128, 32)
        )
    kv, count = "kv_updated", 128
    if extra_kv is not None:
        selected = extra_kv(s, "normalized", "qr")
        extra = s.shapes[selected][0]
        count += extra
        s.constant(
            "attention_join_buffer", (count, 32), [[0.0] * 32 for _ in range(count)]
        )
        joined = s.op(
            "attention_window",
            "pl.assemble(attention_join_buffer, kv_updated, [0, 0])",
            (count, 32),
        )
        kv = s.op(
            "attention_kv", f"pl.assemble({joined}, {selected}, [128, 0])", (count, 32)
        )
    s.op("kt", f"pl.transpose({kv}, axis1=0, axis2=1)", (32, count))
    assembled = "out_buffer"
    for head in range(2):
        p = f"h{head}"
        s.op(p + "q", f"pl.view(queries, [1, 32], [0, {head*32}])", (1, 32))
        s.op(p + "rot", f"pl.matmul({p}q, rope)", (1, 32))
        s.op(p + "scores", f"pl.matmul({p}rot, kt)", (1, count))
        s.op(p + "scaled", f"pl.mul({p}scores, {32**-0.5!r})", (1, count))
        s.op(p + "max", f"pl.row_max({p}scaled)", (1, 1))
        s.op(p + "shifted", f"pl.sub({p}scaled, {p}max)", (1, count))
        s.op(p + "exp", f"pl.exp({p}shifted)", (1, count))
        s.op(p + "sum", f"pl.row_sum({p}exp)", (1, 1))
        s.op(p + "sink_delta", f"pl.sub(sink{head}, {p}max)", (1, 1))
        s.op(p + "sink_exp", f"pl.exp({p}sink_delta)", (1, 1))
        s.op(p + "denom", f"pl.add({p}sum, {p}sink_exp)", (1, 1))
        s.op(p + "prob", f"pl.div({p}exp, {p}denom)", (1, count))
        s.op(p + "weighted", f"pl.matmul({p}prob, {kv})", (1, 32))
        s.op(p + "unrot", f"pl.matmul({p}weighted, inverse_rope)", (1, 32))
        s.op(p + "projected", f"pl.matmul({p}unrot, woa{head})", (1, 16))
        assembled = s.op(
            p + "assembled",
            f"pl.assemble({assembled}, {p}projected, [0, {head*16}])",
            (1, 32),
        )
    s.op("output", f"pl.matmul({assembled}, wob)", (1, 32))
    return "output"


def attention_source(position=127):
    s = Source()
    s.param("x", (1, 32))
    append_attention(s, position)
    return s.render("output")
