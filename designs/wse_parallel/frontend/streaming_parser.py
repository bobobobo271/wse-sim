"""Bound host AST memory for this frontend's generated straight-line programs.

Every statement is parsed by the pinned PyPTO ASTParser/IRBuilder, exactly as
the @pl.program decorator does. Only Python bytecode compilation and retaining
the complete Python AST are avoided. This is not a general Python parser.
"""

import ast

from pypto import ir, language as pl
from pypto.language.parser.ast_parser import ASTParser
from pypto.language.parser.decorator import _extract_function_type_from_decorator


def parse_generated_program(source, filename="<string>"):
    lines = source.splitlines()
    if len(lines) < 7 or lines[:2] != ["import pypto.language as pl", "@pl.program"]:
        raise ValueError("streaming parser requires the generated PyPTO program header")
    header = ast.parse("\n".join(lines[:5]) + "\n        pass\n", filename)
    cls = header.body[1]
    if not isinstance(cls, ast.ClassDef) or len(cls.body) != 1:
        raise ValueError("streaming parser requires one generated class method")
    function = cls.body[0]
    if not isinstance(function, ast.FunctionDef) or function.name != "kernel":
        raise ValueError("streaming parser requires the generated kernel method")

    def statements():
        for number, line in enumerate(lines[5:], 6):
            if not line.startswith("        ") or not line[8:].strip():
                raise ValueError(f"unsupported generated statement on line {number}")
            parsed = ast.parse(line[8:], filename)
            if len(parsed.body) != 1 or not isinstance(
                parsed.body[0], ast.Assign | ast.Return
            ):
                raise ValueError(
                    "streaming parser supports assignments and final return only"
                )
            node = parsed.body[0]
            if isinstance(node, ast.Return) and number != len(lines):
                raise ValueError("return must be the final generated statement")
            ast.increment_lineno(node, number - 1)
            for child in ast.walk(node):
                if hasattr(child, "col_offset"):
                    child.col_offset += 8
                    child.end_col_offset += 8
            yield node

    # ASTParser consumes func_def.body as an iterable. Scope and type checking
    # remain live across statements, including device tokens and cache versions.
    function.body = statements()
    parser = ASTParser(
        filename,
        lines,
        global_vars={"kernel": ir.GlobalVar("kernel")},
        closure_vars={"pl": pl},
    )
    parsed = parser.parse_function(
        function, func_type=_extract_function_type_from_decorator(function)
    )
    if parser.external_funcs:
        raise ValueError("generated streaming subset does not admit external functions")
    return ir.Program([parsed], cls.name, ir.Span(filename, 2, 0))
