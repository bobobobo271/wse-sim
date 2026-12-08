"""Native BlockISA tile code generation against the locked SSM encoding table.

Block headers and tile binders follow tests/cross_model/src/v058_cube_single.S
and v058_tepl_sfu_binary_unary_profiles.S in the locked source tree. Dimensions,
addresses, storage widths and operation selection are supplied by real IR.
"""

import hashlib
import importlib.util
import json
import struct
import math
import sys
from artifact_io import InstructionSpool


class Program:
    def __init__(self, ssm, entry=0x80000):
        path = ssm / "scripts/generate_pyc_block_elf.py"
        spec = importlib.util.spec_from_file_location("native_encoder", path)
        self.encoder = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.encoder
        spec.loader.exec_module(self.encoder)
        self.table = json.loads(
            (ssm / "model/pyc/davo/tables/pto_decode_table.json").read_text()
        )
        self.entry, self.code, self.listing = entry, bytearray(), InstructionSpool()
        self.op_id = "unassigned"
        self.forms = {}
        self.word_masks = {}
        for form in self.table["forms"]:
            if form.get("executable") and form.get("length_bits") == 32:
                self.word_masks.setdefault(int(form["combined_mask"], 0), set()).add(
                    int(form["combined_match"], 0)
                )

    def emit(self, symbol, **fields):
        if symbol not in self.forms:
            self.forms[symbol] = self.encoder._form_by_symbol(self.table, symbol)
        form = self.forms[symbol]
        self.word(int.from_bytes(self.encoder._encode(form, fields), "little"), symbol)

    def word(self, word, description):
        if not any(word & mask in values for mask, values in self.word_masks.items()):
            raise ValueError(f"unrecognized current-ISA encoding {word:#x}")
        self.listing.append(
            {
                "pc": self.entry + len(self.code),
                "word": f"{word:08x}",
                "description": description,
                "op_id": self.op_id,
            }
        )
        self.code.extend(struct.pack("<I", word))

    def scalar(self):
        self.emit("OP_BSTART_FALL")

    def memory_barrier(self):
        """Conservative graph boundary using the model's serialized SYS block.

        BCtrl stops younger block allocation until this SYS block retires.
        In-order BROB retirement includes the older external WRSP obligations.
        The ADDI is a real instruction; no host wait or synthetic time is used.
        """
        self.emit("OP_BSTART_SYS")
        self.emit("OP_ADDI", RegDst=20, SrcL=0, uimm12=0)
        self.end()

    def end(self):
        self.emit("OP_BSTOP")

    def immediate(self, reg, value):
        if int(value) != value:
            raise ValueError("ISA immediate requires an integral value")
        value = int(value)
        if not 0 <= value < 1 << 64:
            raise ValueError("immediate exceeds unsigned 64-bit register")
        if value >= 1 << 32:
            # Keep all existing 32-bit encodings unchanged. Construct wider
            # physical addresses with actual 64-bit scalar instructions.
            chunks = []
            while value >= 4096:
                chunks.append(value & 4095)
                value >>= 12
            self.emit("OP_ADDI", RegDst=reg, SrcL=0, uimm12=value)
            for chunk in reversed(chunks):
                self.emit("OP_SLLI", RegDst=reg, SrcL=reg, shamt=12)
                if chunk:
                    self.emit("OP_ADDI", RegDst=reg, SrcL=reg, uimm12=chunk)
            return
        self.emit("OP_LUI", RegDst=reg, imm20=value >> 12)
        if value & 4095:
            self.emit("OP_ADDI", RegDst=reg, SrcL=reg, uimm12=value & 4095)

    def dims(self, a, b, c):
        for i, value in enumerate((a, b, c)):
            self.emit(f"OP_B_DIM_LB{i}", RegSrc=0, uimm17=value)

    @staticmethod
    def capacity(rows, cols, element_bytes, layout):
        if layout == 22:
            cell_rows, cell_cols = 16, int(8 / element_bytes)
        elif layout == 21:
            cell_rows, cell_cols = 32, int(4 / element_bytes)
        elif layout == 23:
            cell_rows, cell_cols = int(16 / element_bytes), 8
        elif layout == 0:
            return max(
                128, 1 << (math.ceil(rows * cols * element_bytes) - 1).bit_length()
            )
        else:
            raise ValueError("unsupported load layout")
        size = math.ceil(rows / cell_rows) * math.ceil(cols / cell_cols) * 128
        return max(128, 1 << (size - 1).bit_length())

    def binder(self, capacity, source0=None, source1=None, destination=0):
        if capacity and (
            capacity > 65536 or capacity < 128 or capacity & (capacity - 1)
        ):
            raise ValueError("illegal local tile capacity")
        size = capacity.bit_length() - 7 if capacity else 0
        func = 6 if source0 is None else (5 if source1 is None else 4)
        word = 0x80213 | (func << 12) | (size << 15) | (destination << 7)
        if source0 is not None:
            word |= source0 << 20
        if source1 is not None:
            word |= source1 << 26
        self.word(
            word,
            f"B.IOT PE0 capacity={capacity} src={source0},{source1} dst={destination}",
        )

    def load(
        self,
        address,
        rows,
        cols,
        dtype=1,
        element_bytes=4,
        layout=22,
        stride_bytes=None,
        destination=0,
    ):
        physical_cols = 1 << (cols - 1).bit_length() if layout == 0 else cols
        capacity = self.capacity(rows, physical_cols, element_bytes, layout)
        self.scalar()
        self.immediate(11, address)
        self.immediate(
            17, cols * element_bytes if stride_bytes is None else stride_bytes
        )
        self.end()
        self.word((dtype << 27) | 0x11181, "TLOAD")
        if layout:
            self.word(0x01F01023 | (layout << 7), "B.DATR CELL conversion")
        self.emit("OP_B_DIM_LB0", RegSrc=0, uimm17=cols)
        self.emit("OP_B_DIM_LB1", RegSrc=0, uimm17=rows)
        self.emit("OP_BIOR", RegDst=0, RegSrc0=11, RegSrc1=17, RegSrc2=0)
        if not layout:
            self.emit("OP_B_DIM_LB2", RegSrc=0, uimm17=physical_cols)
        self.binder(capacity, destination=destination)
        self.end()

    def store(
        self,
        address,
        rows,
        cols,
        dtype=1,
        element_bytes=4,
        layout=25,
        source=16,
        physical_cols=None,
        stride_bytes=None,
    ):
        self.scalar()
        self.immediate(13, address)
        self.immediate(
            17, cols * element_bytes if stride_bytes is None else stride_bytes
        )
        self.end()
        self.word((dtype << 27) | 0x111181, "TSTORE")
        if layout:
            self.word(0x01F01023 | (layout << 7), "B.DATR CELL to row major")
        self.emit("OP_B_DIM_LB0", RegSrc=0, uimm17=cols)
        self.emit("OP_B_DIM_LB1", RegSrc=0, uimm17=rows)
        self.emit("OP_BIOR", RegDst=0, RegSrc0=13, RegSrc1=17, RegSrc2=0)
        if not layout:
            self.emit(
                "OP_B_DIM_LB2",
                RegSrc=0,
                uimm17=physical_cols or (1 << (cols - 1).bit_length()),
            )
        self.binder(0, source0=source)
        self.end()

    def matmul(self, a, b, output, m, n, k, dtype=1, element_bytes=4, *, b_stride=None):
        layout = 22 if m <= 16 else 21
        self.load(a, m, k, dtype, element_bytes, layout=layout)
        self.load(b, k, n, dtype, element_bytes, layout=23, stride_bytes=b_stride)
        self.word((dtype << 27) | 0x31181, "TMATMUL")
        self.dims(m, n, k)
        self.binder(self.capacity(m, n, 4, layout), source0=1, source1=0, destination=1)
        self.end()
        self.store(output, m, n, layout=25 if layout == 22 else 24)

    def expand_rows(self, source, output, rows, cols):
        """FP32 COPY expansion from one value per row, using native TROWEXPAND.

        Encoding and single-source binder follow v058_tepl_expand_copy.S.
        M32 layout keeps each broadcast row in its physical CELL word lane.
        """
        if not 1 <= rows <= 32 or not 1 <= cols <= 256 or cols & (cols - 1):
            raise ValueError("row expansion requires bounded rows and aligned pitch")
        if rows != 32:
            # Native unary expansion's M32 execution uses the valid row count
            # as its physical pitch. Retain the exact copy decomposition for
            # a partial M32 tile rather than consuming that unsupported layout.
            for row in range(rows):
                self.load(source + row * 4, cols, 1, layout=0, stride_bytes=0)
                self.store(output + row * cols * 4, 1, cols, layout=0, source=0)
            return
        self.load(source, rows, 1, layout=21)
        self.word(0x0C419181, "TROWEXPAND FP32 COPY")
        self.dims(cols, rows, cols)
        self.binder(self.capacity(rows, cols, 4, 21), source0=0)
        self.end()
        self.store(output, rows, cols, layout=24, source=0)

    def binary(self, opcode, a, b, output, rows, cols):
        # Pointwise operations may flatten a contiguous external tensor. This
        # avoids RowMajor pitch holes in the native linear CELL splitter while
        # keeping the source/destination descriptors exact and legal.
        if (
            rows >= 256
            or (rows > 1 and cols & (cols - 1))
            or self.capacity(min(rows, 32), 1 << (cols - 1).bit_length(), 4, 0) > 65536
        ):
            for offset in range(0, rows * cols, 4096):
                self.binary(
                    opcode,
                    a + offset * 4,
                    b + offset * 4,
                    output + offset * 4,
                    1,
                    min(4096, rows * cols - offset),
                )
                self.memory_barrier()
            return

        if rows > 32:
            for offset in range(0, rows, 32):
                delta = offset * cols * 4
                self.binary(
                    opcode,
                    a + delta,
                    b + delta,
                    output + delta,
                    min(32, rows - offset),
                    cols,
                )
                self.memory_barrier()
            return
        words = {
            "add": 0x08019181,
            "sub": 0x08119181,
            "mul": 0x08219181,
            "div": 0x08319181,
            "max": 0x08B19181,
            "min": 0x08C19181,
        }
        self.load(a, rows, cols, layout=0)
        self.load(b, rows, cols, layout=0)
        self.word(words[opcode], "T" + opcode.upper())
        self.dims(cols, rows, 1 << (cols - 1).bit_length())
        self.binder(
            self.capacity(rows, 1 << (cols - 1).bit_length(), 4, 0),
            source0=1,
            source1=0,
        )
        self.end()
        self.store(output, rows, cols, layout=0, source=0)

    def compare_select(self, a, b, yes, no, output, rows, cols, mode):
        if (
            rows >= 256
            or (rows > 1 and cols & (cols - 1))
            or self.capacity(min(rows, 32), 1 << (cols - 1).bit_length(), 4, 0) > 65536
        ):
            for offset in range(0, rows * cols, 4096):
                delta = offset * 4
                self.compare_select(
                    a + delta,
                    b + delta,
                    yes + delta,
                    no + delta,
                    output + delta,
                    1,
                    min(4096, rows * cols - offset),
                    mode,
                )
                self.memory_barrier()
            return
        if rows > 32:
            for offset in range(0, rows, 32):
                delta = offset * cols * 4
                self.compare_select(
                    a + delta,
                    b + delta,
                    yes + delta,
                    no + delta,
                    output + delta,
                    min(32, rows - offset),
                    cols,
                    mode,
                )
                self.memory_barrier()
            return
        if mode not in range(6):
            raise ValueError("invalid comparison mode")
        # PyPTO: EQ NE LT LE GT GE; the pinned ISA encodes GT before LE.
        mode = (0, 1, 2, 4, 3, 5)[mode]
        self.load(a, rows, cols, layout=0)
        self.load(b, rows, cols, layout=0)
        self.word(0x08D19181, "TCMP FP32")
        self.word((mode << 29) | 0x01F01023, "B.DATR comparison")
        self.dims(cols, rows, 1 << (cols - 1).bit_length())
        self.binder(
            self.capacity(rows, 1 << (cols - 1).bit_length(), 4, 0),
            source0=1,
            source1=0,
        )
        self.end()
        self.load(yes, rows, cols, layout=0)
        self.load(no, rows, cols, layout=0)
        self.word(0x09A19181, "TSEL FP32 predicate/true/false")
        self.dims(cols, rows, 1 << (cols - 1).bit_length())
        self.word(
            (2 << 20) | (1 << 26) | (4 << 12) | (1 << 9) | 0x13,
            "B.IOT prefix predicate T3 / true T2",
        )
        self.binder(self.capacity(rows, 1 << (cols - 1).bit_length(), 4, 0), source0=0)
        self.end()
        self.store(output, rows, cols, layout=0, source=0)

    def reduce_rows(self, opcode, a, output, rows, cols):
        if cols > 256:
            raise ValueError(
                "native row reduction exceeds256 source CELLs; lower a partial-reduction tree"
            )
        # CUBE_M32 admits at most 32 valid rows. Split the complete operation
        # into legal tiles; all rows and their external traffic are retained.
        if rows > 32:
            for offset in range(0, rows, 32):
                self.reduce_rows(
                    opcode,
                    a + offset * cols * 4,
                    output + offset * 4,
                    min(32, rows - offset),
                    cols,
                )
                self.memory_barrier()
            return
        words = {"sum": 0x0C019181, "max": 0x0C119181}
        self.load(a, rows, cols, layout=21)
        self.word(words[opcode], "TROW" + opcode.upper())
        self.dims(cols, rows, cols)
        self.binder(self.capacity(rows, 1, 4, 21), source0=0)
        self.end()
        self.store(output, rows, 1, layout=24, source=0)

    def convert(
        self,
        a,
        output,
        rows,
        cols,
        source_dtype,
        target_dtype,
        source_bytes,
        target_bytes,
    ):
        # Elementwise conversion uses complete M32 chains. The backing ABI
        # reserves/pads both operands to 32 * padded_cols elements.
        padded_cols = math.ceil(rows * cols / 256) * 8
        self.convert_matrix(
            a,
            output,
            32,
            padded_cols,
            source_dtype,
            target_dtype,
            source_bytes,
            target_bytes,
        )

    def convert_matrix(
        self,
        a,
        output,
        rows,
        cols,
        source_dtype,
        target_dtype,
        source_bytes,
        target_bytes,
        *,
        source_stride=None,
    ):
        self.load(
            a,
            rows,
            cols,
            source_dtype,
            source_bytes,
            layout=21,
            stride_bytes=source_stride,
        )
        self.word((source_dtype << 27) | 0x01B19181, "TCVT")
        self.word((target_dtype << 20) | 0x1023, "B.DATR destination dtype / RNE")
        self.emit("OP_B_DIM_LB0", RegSrc=0, uimm17=cols)
        self.emit("OP_B_DIM_LB1", RegSrc=0, uimm17=rows)
        self.binder(self.capacity(rows, cols, target_bytes, 21), source0=0)
        self.end()
        self.store(output, rows, cols, target_dtype, target_bytes, layout=24, source=0)

    def tile_scalar(self, opcode, value, rows, cols):
        words = {
            "add": 0x0A019181,
            "sub": 0x0A119181,
            "mul": 0x0A219181,
            "div": 0x0A319181,
            "max": 0x0AB19181,
            "min": 0x0AC19181,
        }
        self.scalar()
        self.immediate(20, struct.unpack("<I", struct.pack("<f", value))[0])
        self.end()
        self.word(words[opcode], "T" + opcode.upper() + "S")
        self.dims(cols, rows, 1 << (cols - 1).bit_length())
        self.emit("OP_BIOR", RegDst=0, RegSrc0=20, RegSrc1=0, RegSrc2=0)
        self.binder(self.capacity(rows, 1 << (cols - 1).bit_length(), 4, 0), source0=0)
        self.end()

    def unary(self, opcode, input_address, output_address, rows, cols):
        if (
            rows >= 256
            or (rows > 1 and cols & (cols - 1))
            or self.capacity(min(rows, 32), 1 << (cols - 1).bit_length(), 4, 0) > 65536
        ):
            for offset in range(0, rows * cols, 4096):
                self.unary(
                    opcode,
                    input_address + offset * 4,
                    output_address + offset * 4,
                    1,
                    min(4096, rows * cols - offset),
                )
                self.memory_barrier()
            return
        if rows > 32:
            for offset in range(0, rows, 32):
                delta = offset * cols * 4
                self.unary(
                    opcode,
                    input_address + delta,
                    output_address + delta,
                    min(32, rows - offset),
                    cols,
                )
                self.memory_barrier()
            return
        words = {
            "exp": 0x09219181,
            "log": 0x09319181,
            "sqrt": 0x09519181,
            "rsqrt": 0x09619181,
            "recip": 0x09419181,
        }
        self.load(input_address, rows, cols, layout=0)
        # The pinned TimingSim vector contract implements exp2/log2. Explicit
        # native TMULS instructions implement PyPTO's natural exp/log.
        if opcode == "exp":
            self.tile_scalar("mul", math.log2(math.e), rows, cols)
        self.word(words[opcode], "T" + opcode.upper())
        self.dims(cols, rows, 1 << (cols - 1).bit_length())
        self.binder(self.capacity(rows, 1 << (cols - 1).bit_length(), 4, 0), source0=0)
        self.end()
        if opcode == "log":
            self.tile_scalar("mul", math.log(2), rows, cols)
        self.store(output_address, rows, cols, layout=0, source=0)

    def finish(self):
        self.scalar()
        self.immediate(18, 0x10009000)
        self.immediate(19, 0x5555)
        self.emit("OP_SWI", SrcL=19, SrcR=18, simm12=0)
        self.end()
        # A waiting core may fetch beyond its final SYS gate long before the
        # finisher retires. Zero padding has no block header, so the native IFU
        # scans beyond the executable allocation. A legal direct self-branch
        # bounds speculation inside this image. It is architectural code and
        # is included in the ELF, instruction map and SRAM accounting.
        self.emit("OP_BSTART_SPLIT_DIRECT", simm25=0)
        self.end()

    def gate(self, operation, complete=False):
        """Versioned software launch ABI, through a real timed scalar store.

        First retire a serialized block so older TLSU writes are acknowledged.
        The second SYS block holds younger allocation until this doorbell gets
        WRSP. The SoC may withhold that response on explicit DAG dependencies.
        """
        self.memory_barrier()
        self.emit("OP_BSTART_SYS")
        self.immediate(18, 0x1000A004 if complete else 0x1000A000)
        self.immediate(19, operation)
        self.emit("OP_SWI", SrcL=19, SrcR=18, simm12=0)
        self.end()

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "code_size.txt").write_text(str(len(self.code)) + "\n")
        payload = bytes(self.code) + bytes(256)
        (directory / "kernel.elf").write_bytes(
            self.encoder._elf(payload, self.encoder.ElfLayout(entry_pc=self.entry))
        )
        self.listing.save(directory / "instructions.json")
        (directory / "isa_catalog.json").write_text(
            json.dumps(
                [
                    {
                        "mask": f["combined_mask"],
                        "match": f["combined_match"],
                        "form_id": f["form_id"],
                    }
                    for f in self.table["forms"]
                    if f.get("executable") and f.get("length_bits") == 32
                ],
                indent=2,
            )
            + "\n"
        )
        return hashlib.sha256((directory / "kernel.elf").read_bytes()).hexdigest()


def lower_matmul(program, ssm, output):
    import numpy as np
    from pypto import DataType, ir

    function = program.get_function("gemm")
    assign, ret = function.body.stmts
    if not isinstance(assign, ir.AssignStmt) or assign.value.op.name != "tensor.matmul":
        raise ValueError("expected PyPTO matmul")
    if any(p.type.dtype != DataType.FP32 for p in function.params):
        raise ValueError("FP32 bring-up kernel")
    (m, k), (bk, n) = [[int(d.value) for d in p.type.shape] for p in function.params]
    if bk != k or not ret.value[0].same_as(assign.var):
        raise ValueError("inconsistent input/output IR")
    code = Program(ssm)
    code.op_id = "gemm:0"
    code.matmul(0x20000, 0x21000, 0x22000, m, n, k)
    code.finish()
    code.save(output)
    a = (np.arange(m * k, dtype=np.float32).reshape(m, k) - 7) / 4
    b = (11 - np.arange(k * n, dtype=np.float32).reshape(k, n)) / 4
    for name, data in (("a", a), ("b", b), ("expected", a @ b)):
        (output / (name + ".bin")).write_bytes(data.astype("<f4").tobytes())
    (output / "ir.py").write_text(ir.python_print(program))
