"""Static FP32 tensor/Tile subset lowering from real PyPTO IR.

Each supported IR operation emits actual BlockISA. Scalar copies are device
instructions too. This diagnostic precision mode is explicit; quantized model
coverage must be added separately and cannot be inferred from this module.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

from tile_codegen import Program
from generated_input import GeneratedInput

DTYPES = {
    "FP32": (1, 32),
    "BF16": (5, 16),
    "FP8E4M3FN": (7, 8),
    "FP4": (11, 4),
    "UINT8": (27, 8),
    "INT32": (17, 32),
    "INT64": (16, 64),
}


@dataclass
class Tensor:
    address: int
    shape: tuple
    name: str
    initialized: bool = True
    dtype: str = "FP32"
    storage_elements: int = 0
    initialized_spans: tuple = ()

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def logical_bytes(self):
        return (self.size * DTYPES[self.dtype][1] + 7) // 8


@dataclass
class Predicate:
    left: Tensor
    right: Tensor
    mode: int
    shape: tuple
    name: str


@dataclass
class ScalarValue(Tensor):
    """A scalar IR value held in device memory, never read by the exporter."""


def shape_of(value):
    return (
        tuple(int(d.value) for d in value.type.shape)
        if hasattr(value.type, "shape")
        else (1, 1)
    )


def scalar_copy(code, pairs):
    """Pairs are source/destination byte addresses, never values."""
    for source, dest in pairs:
        code.scalar()
        code.immediate(11, source)
        code.immediate(13, dest)
        code.emit("OP_LWI", RegDst=14, SrcL=11, simm12=0)
        code.emit("OP_SWI", SrcL=14, SrcR=13, simm12=0)
        code.end()


class GraphLowering:
    def __init__(
        self,
        program,
        ssm,
        inputs,
        directory,
        function="kernel",
        *,
        code_start=0x3000000,
        backing_bytes=64 << 20,
        data_start=0x100000,
        observations=None,
    ):
        from pypto import DataType, ir

        self.ir, self.DataType = ir, DataType
        self.program, self.inputs = program, inputs
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if (
            not (
                64 << 20 <= backing_bytes <= 2 << 40 and backing_bytes % (64 << 20) == 0
            )
            or not 0x100000 < code_start < backing_bytes
            or not 0 < data_start < code_start
        ):
            raise ValueError("unsupported finite diagnostic address space")
        self.backing_bytes = backing_bytes
        self.observations = None if observations is None else set(observations)
        self.code = Program(ssm, entry=code_start)
        self.cursor = data_start
        self.bindings, self.tensors, self.operations = {}, [], []
        self.function = program.get_function(function)
        self.loads = []
        self.generated = []
        self.last_producer = {}
        for param in self.function.params:
            dtype = {str(getattr(DataType, key)): key for key in DTYPES}.get(
                str(param.type.dtype)
            )
            if dtype is None:
                raise ValueError("unsupported parameter dtype")
            tensor = self.allocate(
                param.name, shape_of(param), dtype, padded=dtype != "FP32"
            )
            array = inputs[param.name]
            if isinstance(array, GeneratedInput):
                array.validate(dtype)
                self.tensors[-1]["initialization"] = {
                    "generator": array.kind,
                    "seed": array.seed,
                    "bytes": tensor.logical_bytes,
                }
                self.generated.append(
                    f"{tensor.address} {tensor.logical_bytes} {array.seed} {array.kind}\n"
                )
                self.bindings[param.name] = tensor
                continue
            if dtype == "FP32":
                if tuple(array.shape) != tensor.shape or str(array.dtype) != "float32":
                    raise ValueError(f"input shape/dtype mismatch: {param.name}")
                raw = array.astype("<f4").tobytes()
            else:
                if not isinstance(array, bytes) or len(array) != tensor.logical_bytes:
                    raise ValueError(
                        "packed parameter requires exact raw storage bytes"
                    )
                raw = array + bytes(
                    tensor.storage_elements * DTYPES[dtype][1] // 8 - len(array)
                )
            filename = f"input_{len(self.loads):03d}.bin"
            (self.directory / filename).write_bytes(raw)
            self.loads.append(f"{tensor.address} {filename}\n")
            self.bindings[param.name] = tensor

    def allocate(self, name, shape, dtype="FP32", padded=False):
        elements = math.prod(shape)
        storage_elements = ((elements + 255) // 256 * 256) if padded else elements
        size = (storage_elements * DTYPES[dtype][1] + 7) // 8
        address = (self.cursor + 255) & ~255
        # The native finisher and SYS launch ABI occupy this MMIO page even
        # when the finite host backing exceeds256MiB. It is never tensor RAM.
        if address < 0x10010000 and address + size > 0x10000000:
            address = 0x10010000
        self.cursor = address + size
        if self.cursor >= self.code.entry:
            raise ValueError(
                f"tensor backing overlaps code: {name} end={self.cursor} code={self.code.entry}"
            )
        tensor = Tensor(
            address, tuple(shape), name, dtype=dtype, storage_elements=storage_elements
        )
        self.tensors.append(
            {
                "tensor_id": name,
                "address": address,
                "shape": list(shape),
                "bytes": size,
                "dtype": dtype,
                "valid_elements": elements,
                "storage_elements": storage_elements,
                "storage": "external_sram",
            }
        )
        return tensor

    def expression(self, arg):
        if isinstance(arg, self.ir.Var):
            return self.bindings[arg.name]
        if isinstance(arg, self.ir.MakeTuple):
            return tuple(self.expression(e) for e in arg.elements)
        if isinstance(arg, self.ir.Neg):
            value = self.expression(arg.operand)
            if not isinstance(value, int | float):
                raise ValueError("nonconstant scalar negation")
            return -value
        if hasattr(arg, "value"):
            return arg.value
        raise ValueError(f"unsupported IR expression {type(arg)}")

    def packed_copy(self, src, result, offsets):
        scalar_copy(
            self.code,
            (
                (src.address + 4 * i, result.address + 4 * n)
                for n, i in enumerate(offsets)
            ),
        )

    def copy_rectangle(
        self, source, dest, rows, cols, source_stride=None, dest_stride=None
    ):
        limit = min(32, 65536 // (4 * (1 << (cols - 1).bit_length())))
        if limit < 1:
            raise ValueError("copy row exceeds tile capacity; column tiling required")
        if rows > limit:
            for offset in range(0, rows, limit):
                self.copy_rectangle(
                    source
                    + offset * (cols * 4 if source_stride is None else source_stride),
                    dest + offset * (cols * 4 if dest_stride is None else dest_stride),
                    min(limit, rows - offset),
                    cols,
                    source_stride,
                    dest_stride,
                )
                self.code.memory_barrier()
            return
        self.code.load(source, rows, cols, layout=0, stride_bytes=source_stride)
        self.code.store(dest, rows, cols, layout=0, source=0, stride_bytes=dest_stride)

    def packed_rectangle(
        self, source, dest, rows, cols, dtype, source_stride, dest_stride
    ):
        bits = DTYPES[dtype][1]
        if cols * bits % 8 or source_stride * bits % 8 or dest_stride * bits % 8:
            raise ValueError("packed rectangle must be byte aligned")
        width = cols * bits // 8
        # Packed tensors are byte strings here: UINT8 TLOAD/TSTORE preserves
        # every bit, including two FP4 values per byte and floating NaN bits.
        # The external stride and final partial rectangle stay explicit.
        source_bytes, dest_bytes = source_stride * bits // 8, dest_stride * bits // 8
        for row in range(0, rows, 32):
            for col in range(0, width, 256):
                height, count = min(32, rows - row), min(256, width - col)
                self.code.load(
                    source + row * source_bytes + col,
                    height,
                    count,
                    dtype=DTYPES["UINT8"][0],
                    element_bytes=1,
                    layout=0,
                    stride_bytes=source_bytes,
                )
                self.code.store(
                    dest + row * dest_bytes + col,
                    height,
                    count,
                    dtype=DTYPES["UINT8"][0],
                    element_bytes=1,
                    layout=0,
                    source=0,
                    stride_bytes=dest_bytes,
                )
                self.code.memory_barrier()

    def indexed_rectangle(self, source, dest, shape, offset):
        if source.dtype not in ("FP32", "INT32", "INT64", "UINT8", "FP8E4M3FN", "BF16"):
            raise ValueError("dynamic rectangle requires byte-aligned elements")
        if any(
            isinstance(v, ScalarValue) and v.dtype not in ("INT32", "INT64")
            for v in offset
        ):
            raise ValueError("dynamic indices must be device integer values")
        width = DTYPES[source.dtype][1] // 8
        for row in range(shape[0]):
            for col in range(shape[1]):
                self.code.scalar()
                self.code.immediate(
                    11, source.address + width * (row * source.shape[1] + col)
                )
                for value, stride in zip(
                    offset, (source.shape[1] * width, width), strict=True
                ):
                    if isinstance(value, ScalarValue):
                        self.code.immediate(17, value.address)
                        self.code.emit(
                            "OP_LDI" if value.dtype == "INT64" else "OP_LWI",
                            RegDst=14,
                            SrcL=17,
                            simm12=0,
                        )
                        self.code.immediate(16, stride)
                        self.code.emit("OP_MUL", RegDst=15, SrcL=14, SrcR=16)
                        self.code.emit(
                            "OP_ADD", RegDst=11, SrcL=11, SrcR=15, SrcRType=3
                        )
                    else:
                        self.code.immediate(16, value * stride)
                        self.code.emit("OP_ADD", RegDst=11, SrcL=11, SrcR=16)
                self.code.immediate(13, dest.address + width * (row * shape[1] + col))
                self.code.emit(
                    {8: "OP_LDI", 4: "OP_LWI", 2: "OP_LHUI", 1: "OP_LBUI"}[width],
                    RegDst=14,
                    SrcL=11,
                    simm12=0,
                )
                self.code.emit(
                    {8: "OP_SDI", 4: "OP_SWI", 2: "OP_SHI", 1: "OP_SBI"}[width],
                    SrcL=14,
                    SrcR=13,
                    simm12=0,
                )
                self.code.end()

    def integer_binary(self, opname, a, b, out):
        operation = {
            "mul": "OP_MUL",
            "add": "OP_ADD",
            "sub": "OP_SUB",
            "xor": "OP_XOR",
            "rems": "OP_REM",
        }[opname]
        for row in range(out.shape[0]):
            for col in range(out.shape[1]):
                self.code.scalar()
                for reg, value in ((14, a), (15, b)):
                    if isinstance(value, Tensor):
                        if value.dtype != "INT64" or any(
                            x not in (1, y)
                            for x, y in zip(value.shape, out.shape, strict=True)
                        ):
                            raise ValueError("integer broadcast shape/dtype")
                        address = value.address + 8 * (
                            (row % value.shape[0]) * value.shape[1]
                            + col % value.shape[1]
                        )
                        self.code.immediate(11, address)
                        self.code.emit("OP_LDI", RegDst=reg, SrcL=11, simm12=0)
                    elif isinstance(value, int):
                        self.code.immediate(reg, value)
                    else:
                        raise ValueError("integer arithmetic needs integer operands")
                self.code.emit(
                    operation,
                    RegDst=16,
                    SrcL=14,
                    SrcR=15,
                    **({"SrcRType": 3} if opname in ("add", "sub", "xor") else {}),
                )
                self.code.immediate(13, out.address + 8 * (row * out.shape[1] + col))
                self.code.emit("OP_SDI", SrcL=16, SrcR=13, simm12=0)
                self.code.end()

    def untiled_matmul(self, name, a, b, out, m, n, k):
        if k & (k - 1):
            padded_k = 1 << (k - 1).bit_length()
            padded_a = self.allocate(name + "_padded_k_a", (m, padded_k))
            padded_b = self.allocate(name + "_padded_k_b", (padded_k, n))
            for padded in (padded_a, padded_b):
                filename = f"padding_{len(self.loads):03d}.bin"
                (self.directory / filename).write_bytes(bytes(padded.size * 4))
                self.loads.append(f"{padded.address} {filename}\n")
            self.copy_rectangle(
                a.address, padded_a.address, m, k, dest_stride=padded_k * 4
            )
            self.copy_rectangle(b.address, padded_b.address, k, n)
            self.code.memory_barrier()
            a, b, k = padded_a, padded_b, padded_k
        if n & (n - 1):
            padded_n = 1 << (n - 1).bit_length()
            padded_b = self.allocate(name + "_padded_b", (k, padded_n))
            padded_d = self.allocate(name + "_padded_d", (m, padded_n))
            filename = f"padding_{len(self.loads):03d}.bin"
            (self.directory / filename).write_bytes(bytes(padded_b.size * 4))
            self.loads.append(f"{padded_b.address} {filename}\n")
            self.copy_rectangle(
                b.address, padded_b.address, k, n, dest_stride=padded_n * 4
            )
            self.code.memory_barrier()
            self.code.matmul(
                a.address, padded_b.address, padded_d.address, m, padded_n, k
            )
            self.code.memory_barrier()
            self.copy_rectangle(
                padded_d.address, out.address, m, n, source_stride=padded_n * 4
            )
        else:
            self.code.matmul(a.address, b.address, out.address, m, n, k)

    def tiled_matmul(self, a, b, out):
        """Bounded M32/K128/N64 native tiles, with explicit FP32 K reduction.

        Scratch is reused inside this kernel. Every refill, zero fill, partial
        sum and output copy is an actual device instruction/memory operation.
        """
        m, k = a.shape
        n = b.shape[1]
        name = out.name
        aa = self.allocate(name + "_a_tile", (32, 128))
        bb = self.allocate(name + "_b_tile", (128, 64))
        partial = self.allocate(name + "_partial_tile", (32, 64))
        accum = self.allocate(name + "_accum_tile", (32, 64))
        zero = self.allocate(name + "_zero_tile", (128, 64))
        filename = f"padding_{len(self.loads):03d}.bin"
        (self.directory / filename).write_bytes(bytes(zero.logical_bytes))
        self.loads.append(f"{zero.address} {filename}\n")
        for mi in range(0, m, 32):
            mm = min(32, m - mi)
            for ni in range(0, n, 64):
                nn = min(64, n - ni)
                npad = 1 << (nn - 1).bit_length()
                # Padding columns survive all subsequent writes of valid cols.
                if nn != npad:
                    self.copy_rectangle(zero.address, bb.address, 128, npad)
                    self.code.memory_barrier()
                ki = 0
                while ki < k:
                    kk = min(128, 1 << (k - ki).bit_length() - 1)
                    self.copy_rectangle(
                        a.address + 4 * (mi * k + ki),
                        aa.address,
                        mm,
                        kk,
                        source_stride=k * 4,
                    )
                    self.copy_rectangle(
                        b.address + 4 * (ki * n + ni),
                        bb.address,
                        kk,
                        nn,
                        source_stride=n * 4,
                        dest_stride=npad * 4,
                    )
                    self.code.memory_barrier()
                    target = accum if ki == 0 else partial
                    self.code.matmul(
                        aa.address, bb.address, target.address, mm, npad, kk
                    )
                    self.code.memory_barrier()
                    if ki:
                        self.code.binary(
                            "add",
                            accum.address,
                            partial.address,
                            accum.address,
                            mm,
                            npad,
                        )
                        self.code.memory_barrier()
                    ki += kk
                self.copy_rectangle(
                    accum.address,
                    out.address + 4 * (mi * n + ni),
                    mm,
                    nn,
                    source_stride=npad * 4,
                    dest_stride=n * 4,
                )
                self.code.memory_barrier()

    def resident_bf16_projection(self, a, b, out):
        """Stream K-major BF16 weights through bounded K128/N32 scratch."""
        hidden = a.shape[1]
        columns = b.shape[1]
        if a.shape != (1, hidden) or b.shape[0] != hidden or hidden % 128:
            raise ValueError("BF16 projection requires M1 and full K128 tiles")
        name = out.name
        widened = self.allocate(name + "_wide_tile", (128, 32))
        partial = self.allocate(name + "_partial", (1, 32))
        accum = self.allocate(name + "_accum", (1, 32))
        bf16 = DTYPES["BF16"][0]
        pitch = columns * 2
        if columns % 32:
            tail = self.allocate(name + "_tail", (128, 32), "BF16")
            filename = f"padding_{len(self.loads):03d}.bin"
            (self.directory / filename).write_bytes(bytes(tail.logical_bytes))
            self.loads.append(f"{tail.address} {filename}\n")
        for first in range(0, columns, 32):
            valid = min(32, columns - first)
            for k in range(0, hidden, 128):
                addr = b.address + k * pitch + first * 2
                stride = pitch
                if valid < 32:
                    self.packed_rectangle(
                        addr, tail.address, 128, valid, "BF16", columns, 32
                    )
                    addr, stride = tail.address, 64
                self.code.convert_matrix(
                    addr,
                    widened.address,
                    128,
                    32,
                    bf16,
                    DTYPES["FP32"][0],
                    2,
                    4,
                    source_stride=stride,
                )
                self.code.memory_barrier()
                self.code.matmul(
                    a.address + 4 * k,
                    widened.address,
                    partial.address if k else accum.address,
                    1,
                    32,
                    128,
                )
                self.code.memory_barrier()
                if k:
                    self.code.binary(
                        "add", accum.address, partial.address, accum.address, 1, 32
                    )
                    self.code.memory_barrier()
            self.copy_rectangle(accum.address, out.address + 4 * first, 1, valid)
            self.code.memory_barrier()

    def router_panel_matmul(self, a, b, out):
        """Contiguous M1/N48 router panel with unchanged K128 reduction order."""
        _, k = a.shape
        n = 48
        accum = self.allocate(out.name + "_accum_tile", (1, 64))
        partial = self.allocate(out.name + "_partial_tile", (1, 64))
        for offset in range(0, k, 128):
            last = offset + 128 == k
            target = partial if offset else out if last else accum
            # A 48-column CUBE result has no legal envelope. Both pieces
            # read directly from the same 48-column FP32 backing.
            for column, cols in ((0, 32), (32, 16)):
                self.code.matmul(
                    a.address + 4 * offset,
                    b.address + 4 * (offset * n + column),
                    target.address + 4 * column,
                    1,
                    cols,
                    128,
                    b_stride=4 * n,
                )
            self.code.memory_barrier()
            if offset:
                self.code.binary(
                    "add",
                    accum.address,
                    partial.address,
                    (out if last else accum).address,
                    1,
                    n,
                )
                self.code.memory_barrier()

    def broadcast(self, tensor, shape):
        if tensor.dtype != "FP32":
            raise ValueError("packed operands require explicit cast before arithmetic")
        if tensor.shape == shape:
            return tensor
        if (
            len(shape) != 2
            or len(tensor.shape) != 2
            or any(a not in (1, b) for a, b in zip(tensor.shape, shape, strict=False))
        ):
            raise ValueError("unsupported broadcast")
        expanded = self.allocate(tensor.name + f"_broadcast_{len(self.tensors)}", shape)
        r, c = tensor.shape
        if c == shape[1]:
            self.copy_rectangle(
                tensor.address, expanded.address, *shape, source_stride=0
            )
        elif (
            r == shape[0]
            and r >= 256
            and shape[1] <= 256
            and not shape[1] & (shape[1] - 1)
        ):
            for row in range(0, r, 32):
                self.code.expand_rows(
                    tensor.address + row * 4,
                    expanded.address + row * shape[1] * 4,
                    min(32, r - row),
                    shape[1],
                )
                self.code.memory_barrier()
        else:
            for row in range(shape[0]):
                # A strided TLSU gather of repeated one-element rows materializes
                # the broadcast. Both the reads and writes use real queues.
                self.code.load(
                    tensor.address + (row % r) * 4,
                    shape[1],
                    1,
                    layout=0,
                    stride_bytes=0,
                )
                self.code.store(
                    expanded.address + row * shape[1] * 4,
                    1,
                    shape[1],
                    layout=0,
                    source=0,
                )
        return expanded

    def reduction(self, name, source, output, opcode):
        """Reduce every column through legal M32 tiles, including wide norms.

        Intermediate partials live in explicitly allocated external storage.
        The resulting reduction tree has a declared FP32 accumulation order;
        it is executed and timed by the core, including all staging copies.
        """
        rows, cols = source.shape
        # Pinned SSM VecRowReduce.h limits a reduction to256 source CELLs.
        # A FP32 CUBE_M32 column is one CELL, independently of tile capacity.
        if cols > 256:
            groups = math.ceil(cols / 256)
            partials = self.allocate(name + "_partials", (rows, groups))
            for group, begin in enumerate(range(0, cols, 256)):
                width = min(256, cols - begin)
                chunk = self.allocate(name + f"_chunk{group}", (rows, width))
                reduced = self.allocate(name + f"_partial{group}", (rows, 1))
                self.copy_rectangle(
                    source.address + begin * 4,
                    chunk.address,
                    rows,
                    width,
                    source_stride=cols * 4,
                )
                self.code.memory_barrier()
                self.reduction(name + f"_chunk{group}", chunk, reduced, opcode)
                self.code.memory_barrier()
                self.copy_rectangle(
                    reduced.address,
                    partials.address + group * 4,
                    rows,
                    1,
                    dest_stride=groups * 4,
                )
                self.code.memory_barrier()
            self.reduction(name + "_merge", partials, output, opcode)
            return
        if cols & (cols - 1):
            padded_cols = 1 << (cols - 1).bit_length()
            padded = self.allocate(name + "_reduction_padding", (rows, padded_cols))
            neutral = 0.0 if opcode == "sum" else -math.inf
            filename = f"padding_{len(self.loads):03d}.bin"
            (self.directory / filename).write_bytes(
                struct.pack("<f", neutral) * padded.size
            )
            self.loads.append(f"{padded.address} {filename}\n")
            self.copy_rectangle(
                source.address, padded.address, rows, cols, dest_stride=padded_cols * 4
            )
            self.code.memory_barrier()
            source = padded
        self.code.reduce_rows(opcode, source.address, output.address, *source.shape)

    def scalar_pointwise(self, source, output, shape, opcode, scalar):
        rows, cols = shape
        if self.code.capacity(rows, 1 << (cols - 1).bit_length(), 4, 0) > 65536:
            for offset in range(0, rows * cols, 4096):
                width = min(4096, rows * cols - offset)
                self.scalar_pointwise(
                    source + offset * 4, output + offset * 4, (1, width), opcode, scalar
                )
                self.code.memory_barrier()
            return
        self.code.load(source, rows, cols, layout=0)
        self.code.tile_scalar(opcode, float(scalar), rows, cols)
        self.code.store(output, rows, cols, layout=0, source=0)

    def lower(self):
        from pypto import ir

        results = []
        for statement in self.function.body.stmts:
            if isinstance(statement, ir.ReturnStmt):
                results = [self.expression(v) for v in statement.value]
                continue
            if not isinstance(statement, ir.AssignStmt) or not isinstance(
                statement.value, ir.Call
            ):
                raise ValueError(f"unsupported graph statement {type(statement)}")
            call = statement.value
            name, opname = statement.var.name, call.op.name
            opname = opname.replace("block.", "tile.")
            if opname.endswith("_scalar"):
                opname = opname[:-7]
            args = [self.expression(arg) for arg in call.args]
            shape = shape_of(statement.var)
            self.code.op_id = f"{self.function.name}:{len(self.operations)}"
            start = self.code.entry + len(self.code.code)
            self.code.memory_barrier()

            def tensor_args(values):
                for arg in values:
                    if isinstance(arg, Tensor | Predicate):
                        yield arg
                    elif isinstance(arg, tuple):
                        yield from tensor_args(arg)

            inputs = [arg.name for arg in tensor_args(args)]
            deps = sorted(
                {self.last_producer[n] for n in inputs if n in self.last_producer}
            )
            alias_ops = {
                "tensor.reshape",
                "tile.load",
                "tensor.assemble",
                "tile.cmp",
                "tile.store",
            }
            dtype = {str(getattr(self.DataType, key)): key for key in DTYPES}.get(
                str(statement.var.type.dtype), str(statement.var.type.dtype)
            )
            if opname not in alias_ops and dtype not in DTYPES:
                raise ValueError(f"no lowering for dtype {dtype}")
            out = (
                None
                if opname in alias_ops
                else self.allocate(
                    name,
                    shape,
                    dtype,
                    padded=opname == "tensor.cast" or dtype != "FP32",
                )
            )
            if opname == "tensor.view" and dtype != "FP32":
                filename = f"padding_{len(self.loads):03d}.bin"
                (self.directory / filename).write_bytes(
                    bytes(out.storage_elements * DTYPES[dtype][1] // 8)
                )
                self.loads.append(f"{out.address} {filename}\n")
            mixed_bf16_matmul = (
                opname == "tensor.matmul"
                and tuple(arg.dtype for arg in args) == ("FP32", "BF16")
                and dtype == "FP32"
            )
            if (
                not mixed_bf16_matmul
                and opname
                not in {
                    "tensor.cast",
                    "tensor.reshape",
                    "tensor.view",
                    "tensor.read",
                    "tensor.assemble",
                    "tile.store",
                    "tile.xor",
                    "tile.rems",
                    "tensor.mul",
                    "tensor.add",
                    "tensor.sub",
                    "tile.load",
                }
                and any(isinstance(a, Tensor) and a.dtype != "FP32" for a in args)
            ):
                raise ValueError("packed operand requires explicit typed cast")
            for index, arg in enumerate(args):
                if (
                    isinstance(arg, Tensor)
                    and not arg.initialized
                    and not (opname == "tile.store" and index == 3)
                    and not (opname == "tile.xor" and index == 2)
                    and not (opname == "tensor.assemble" and index == 0)
                ):
                    raise ValueError(
                        f"read of uninitialized tensor {arg.name} in {opname}"
                    )
            if dtype == "INT64" and opname in {
                "tensor.mul",
                "tensor.add",
                "tensor.sub",
                "tile.xor",
                "tile.rems",
            }:
                self.integer_binary(opname.split(".")[1], args[0], args[1], out)
            elif opname == "tensor.cast":
                a = args[0]
                if call.kwargs.get("mode") != 1 or a.shape != shape:
                    raise ValueError(
                        "TCVT currently requires shape-preserving nearest-even cast"
                    )
                source = a
                if a.storage_elements % 256:
                    if a.dtype != "FP32":
                        raise ValueError("packed source must declare its CELL padding")
                    source = self.allocate(name + "_cast_padding", shape, padded=True)
                    filename = f"padding_{len(self.loads):03d}.bin"
                    (self.directory / filename).write_bytes(
                        bytes(source.storage_elements * 4)
                    )
                    self.loads.append(f"{source.address} {filename}\n")
                    self.copy_rectangle(a.address, source.address, *shape)
                    self.code.memory_barrier()
                src, sbits = DTYPES[a.dtype]
                dst, dbits = DTYPES[dtype]
                count = math.ceil(math.prod(shape) / 256) * 256
                for offset in range(0, count, 4096):
                    length = min(4096, count - offset)
                    self.code.convert(
                        source.address + offset * sbits // 8,
                        out.address + offset * dbits // 8,
                        1,
                        length,
                        src,
                        dst,
                        sbits / 8,
                        dbits / 8,
                    )
                    self.code.memory_barrier()
            elif mixed_bf16_matmul:
                a, b = args
                if (
                    shape != (1, b.shape[1])
                    or call.kwargs.get("a_trans")
                    or call.kwargs.get("b_trans")
                    or call.kwargs.get("c_matrix_nz")
                ):
                    raise ValueError("mixed BF16 projection contract")
                self.resident_bf16_projection(a, b, out)
            elif opname == "tensor.matmul":
                a, b = args
                m, k = a.shape
                bk, n = b.shape
                if k != bk or shape != (m, n) or any(call.kwargs.values()):
                    raise ValueError("matmul contract")
                if any(x.dtype != "FP32" for x in (a, b, out)):
                    raise ValueError(
                        "matmul requires explicit FP32 arithmetic contract"
                    )
                nk, nn = 1 << (k - 1).bit_length(), 1 << (n - 1).bit_length()
                if m == 1 and n == 48 and k % 128 == 0:
                    self.router_panel_matmul(a, b, out)
                elif (
                    m > 32
                    or max(
                        self.code.capacity(m, nk, 4, 22 if m <= 16 else 21),
                        self.code.capacity(nk, nn, 4, 23),
                        self.code.capacity(m, nn, 4, 22 if m <= 16 else 21),
                    )
                    > 65536
                ):
                    self.tiled_matmul(a, b, out)
                else:
                    self.untiled_matmul(name, a, b, out, m, n, k)
            elif opname in {
                "tensor.add",
                "tensor.sub",
                "tensor.mul",
                "tensor.div",
                "tile.add",
                "tile.sub",
                "tile.mul",
                "tile.div",
            }:
                a, b = args
                a = self.broadcast(a, shape)
                op = opname.split(".")[1]
                if isinstance(b, Tensor):
                    b = self.broadcast(b, shape)
                    self.code.memory_barrier()
                    self.code.binary(op, a.address, b.address, out.address, *shape)
                else:
                    self.scalar_pointwise(a.address, out.address, shape, op, b)
            elif opname in {"tensor.row_sum", "tensor.row_max"}:
                self.reduction(name, args[0], out, opname.split("_")[1])
            elif opname in {
                "tensor.exp",
                "tile.exp",
                "tile.sqrt",
                "tile.rsqrt",
                "tile.log",
                "tile.recip",
            }:
                self.code.unary(
                    opname.split(".")[1], args[0].address, out.address, *shape
                )
            elif opname == "tile.cmp":
                a, b = args
                if a.shape != b.shape:
                    raise ValueError("comparison shapes")
                out = Predicate(a, b, int(call.kwargs.get("cmp_type", 0)), shape, name)
            elif opname in {"tile.maxs", "tile.mins"}:
                a, b = args
                self.scalar_pointwise(a.address, out.address, shape, opname[5:-1], b)
            elif opname == "tile.sel":
                mask, a, b = args
                if (
                    not isinstance(mask, Predicate)
                    or a.shape != shape
                    or b.shape != shape
                ):
                    raise ValueError("select requires a live comparison predicate")
                self.code.compare_select(
                    mask.left.address,
                    mask.right.address,
                    a.address,
                    b.address,
                    out.address,
                    *shape,
                    mask.mode,
                )
            elif opname == "tensor.reshape":
                if math.prod(shape) != args[0].size:
                    raise ValueError("reshape elements")
                out = Tensor(
                    args[0].address,
                    shape,
                    name,
                    dtype=args[0].dtype,
                    storage_elements=args[0].storage_elements,
                )
            elif opname == "tensor.transpose":
                a, axis1, axis2 = args
                if (axis1, axis2) != (0, 1) or len(a.shape) != 2:
                    raise ValueError("transpose axes")
                r, c = a.shape
                for column in range(c):
                    for row in range(0, r, 4096):
                        count = min(4096, r - row)
                        self.code.load(
                            a.address + (row * c + column) * 4,
                            count,
                            1,
                            layout=0,
                            stride_bytes=c * 4,
                        )
                        self.code.store(
                            out.address + (column * r + row) * 4,
                            1,
                            count,
                            layout=0,
                            source=0,
                        )
                        if r > 4096:
                            self.code.memory_barrier()
            elif opname == "tensor.view":
                a, requested, offset = args
                if len(a.shape) != 2 or any(
                    not isinstance(offset[i], ScalarValue)
                    and (offset[i] < 0 or offset[i] + shape[i] > a.shape[i])
                    for i in (0, 1)
                ):
                    raise ValueError("view bounds")
                if any(isinstance(v, ScalarValue) for v in offset):
                    self.indexed_rectangle(a, out, shape, offset)
                elif a.dtype != "FP32":
                    bits = DTYPES[a.dtype][1]
                    first = (offset[0] * a.shape[1] + offset[1]) * bits
                    if first % 8:
                        raise ValueError("packed view begins inside a byte")
                    self.packed_rectangle(
                        a.address + first // 8,
                        out.address,
                        *shape,
                        a.dtype,
                        a.shape[1],
                        shape[1],
                    )
                else:
                    self.copy_rectangle(
                        a.address + (offset[0] * a.shape[1] + offset[1]) * 4,
                        out.address,
                        *shape,
                        source_stride=a.shape[1] * 4,
                    )
            elif opname == "tensor.read":
                a, offset = args
                if a.dtype not in ("FP32", "INT32", "INT64") or len(offset) != 2:
                    raise ValueError("read requires a two-dimensional 32-bit tensor")
                self.indexed_rectangle(a, out, (1, 1), offset)
                out = ScalarValue(
                    out.address,
                    out.shape,
                    out.name,
                    dtype=out.dtype,
                    storage_elements=out.storage_elements,
                )
            elif opname == "tensor.assemble":
                target, source, offset = args
                if len(shape) != 2 or any(
                    offset[i] < 0 or offset[i] + source.shape[i] > shape[i]
                    for i in (0, 1)
                ):
                    raise ValueError("assemble bounds")
                # Explicit persistent-buffer mutation, with a new IR state name.
                # The SYS boundary orders readers of the previous version.
                if source.dtype != target.dtype:
                    raise ValueError("assemble storage dtype mismatch")
                out = Tensor(
                    target.address,
                    shape,
                    name,
                    initialized=target.initialized,
                    dtype=target.dtype,
                    storage_elements=target.storage_elements,
                )
                if not target.initialized:
                    spans = [
                        *target.initialized_spans,
                        *(
                            (
                                (offset[0] + row) * shape[1] + offset[1],
                                (offset[0] + row) * shape[1]
                                + offset[1]
                                + source.shape[1],
                            )
                            for row in range(source.shape[0])
                        ),
                    ]
                    merged = []
                    for begin, end in sorted(spans):
                        if merged and begin <= merged[-1][1]:
                            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                        else:
                            merged.append((begin, end))
                    out.initialized_spans = tuple(merged)
                    out.initialized = merged == [(0, math.prod(shape))]
                if target.dtype != "FP32":
                    bits = DTYPES[target.dtype][1]
                    first = (offset[0] * shape[1] + offset[1]) * bits
                    if first % 8:
                        raise ValueError("packed assemble begins inside a byte")
                    self.packed_rectangle(
                        source.address,
                        out.address + first // 8,
                        *source.shape,
                        target.dtype,
                        source.shape[1],
                        shape[1],
                    )
                else:
                    self.copy_rectangle(
                        source.address,
                        out.address + 4 * (offset[0] * shape[1] + offset[1]),
                        *source.shape,
                        dest_stride=shape[1] * 4,
                    )
            elif opname == "tile.load":
                a, offset, requested = args[:3]
                if tuple(offset) != (0, 0) or tuple(requested) != a.shape:
                    raise ValueError("tile.load full view only")
                out = Tensor(
                    a.address,
                    shape,
                    name,
                    dtype=a.dtype,
                    storage_elements=a.storage_elements,
                )
            elif opname in {"tensor.create", "tile.create", "tile.create_tile"}:
                out.initialized = False
            elif opname == "tile.store":
                a, offset, requested, target = args
                if (
                    a.shape != shape
                    or target.shape != shape
                    or tuple(offset) != (0, 0)
                    or tuple(requested) != shape
                ):
                    raise ValueError("tile.store full view only")
                out = Tensor(
                    target.address,
                    shape,
                    name,
                    dtype=target.dtype,
                    storage_elements=target.storage_elements,
                )
                target.initialized = True
                if target.dtype != a.dtype:
                    raise ValueError("tile.store dtype mismatch")
                if a.dtype == "FP32":
                    self.copy_rectangle(a.address, out.address, *shape)
                else:
                    self.packed_rectangle(
                        a.address, out.address, *shape, a.dtype, shape[1], shape[1]
                    )
            else:
                raise ValueError(
                    f"no lowering for {opname}; cannot claim model coverage"
                )
            self.bindings[name] = out
            if opname in alias_ops:
                self.tensors.append(
                    {
                        "tensor_id": name,
                        "address": getattr(out, "address", None),
                        "shape": list(shape),
                        "dtype": (
                            "predicate" if isinstance(out, Predicate) else out.dtype
                        ),
                        "bytes": 0,
                        "logical_bytes": (
                            math.prod(shape) * 4
                            if isinstance(out, Predicate)
                            else out.logical_bytes
                        ),
                        "storage": "alias_or_fused_predicate",
                        "aliases": [
                            arg.name
                            for arg in args
                            if isinstance(arg, Tensor | Predicate)
                        ],
                    }
                )
            self.last_producer[name] = self.code.op_id
            self.operations.append(
                {
                    "op_id": self.code.op_id,
                    "pypto_op": opname,
                    "output": name,
                    "inputs": inputs,
                    "dependencies": deps,
                    "shape": list(shape),
                    "address": getattr(out, "address", None),
                    "pc_begin": start,
                    "pc_end": self.code.entry + len(self.code.code),
                }
            )
        if not results or not all(isinstance(value, Tensor) for value in results):
            raise ValueError("missing tensor result")
        if any(not value.initialized for value in results):
            raise ValueError("function returned an incompletely initialized tensor")
        for declared, value in zip(self.function.return_types, results, strict=True):
            if (
                not hasattr(declared, "shape")
                or tuple(int(d.value) for d in declared.shape) != value.shape
                or str(declared.dtype) != str(getattr(self.DataType, value.dtype))
            ):
                raise ValueError(
                    "function return shape/dtype differs from device result"
                )
        result = results[0]  # The finisher's primary output retains its existing ABI.
        self.code.op_id = "finisher"
        self.code.finish()
        self.code.save(self.directory)
        (self.directory / "initial_memory.tsv").write_text("".join(self.loads))
        if self.generated:
            (self.directory / "generated_memory.tsv").write_text(
                "".join(self.generated)
            )
        (self.directory / "output_address.txt").write_text(str(result.address) + "\n")
        (self.directory / "ir.py").write_text(ir.python_print(self.program))
        observed = {
            name: t
            for name, t in self.bindings.items()
            if isinstance(t, Tensor)
            and (self.observations is None or name in self.observations)
        }
        if self.observations is not None and set(observed) != self.observations:
            raise ValueError("unknown or non-tensor observation")
        if any(t.logical_bytes > 64000000 for t in observed.values()):
            raise ValueError(
                "large tensors require an explicit bounded observation selection"
            )
        (self.directory / "dump_ranges.tsv").write_text(
            "".join(
                f"{t.address} {t.logical_bytes} tensor_{name}\n"
                for name, t in observed.items()
            )
        )
        (self.directory / "graph.json").write_text(
            json.dumps(
                {
                    "schema_version": "wse-ir-graph-diagnostic-1",
                    "precision_mode": (
                        "declared_mixed_diagnostic"
                        if any(
                            t["dtype"] not in ("FP32", "predicate")
                            for t in self.tensors
                        )
                        else "declared_fp32_diagnostic"
                    ),
                    "tensors": self.tensors,
                    "operations": self.operations,
                    "output": result.name,
                    **(
                        {
                            "additional_returns": [
                                {
                                    "name": value.name,
                                    "address": value.address,
                                    "shape": list(value.shape),
                                    "dtype": value.dtype,
                                }
                                for value in results[1:]
                            ]
                        }
                        if len(results) > 1
                        else {}
                    ),
                    "return_contract": {
                        "shape": list(result.shape),
                        "dtype": result.dtype,
                    },
                    "tensor_end": self.cursor,
                    "code_start": self.code.entry,
                    "backing_bytes": self.backing_bytes,
                    "observations": {
                        "mode": (
                            "all-tensors"
                            if self.observations is None
                            else "selected-tensors"
                        ),
                        "names": list(observed),
                        "per_tensor_limit_bytes": 64000000,
                        "purpose": "post-drain functional snapshots; timed accesses remain fully traced",
                    },
                },
                indent=2,
            )
            + "\n"
        )
        return result
