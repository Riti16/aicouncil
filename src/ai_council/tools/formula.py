"""Safe evaluation of the decision model's formula.

The formula comes from a model, so it is treated as untrusted text. It is parsed with
Python's ``ast`` module and accepted only if every node is plain arithmetic on declared
variable names: numbers, + - * / **, brackets, and min, max, abs. Anything else (attribute
access, indexing, other calls, comparisons, strings) is rejected before it can run. Numbers
are turned into floats so ``**`` overflows quickly instead of building huge integers.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Callable

MAX_LENGTH = 300
MAX_NODES = 120
FUNCTIONS = {"min": min, "max": max, "abs": abs}
_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant, *_OPERATORS)

Formula = Callable[[dict[str, float]], float]


class FormulaError(ValueError):
    pass


_SIGNS = str.maketrans({"×": "*", "·": "*", "⋅": "*", "∙": "*", "÷": "/", "−": "-", "–": "-", "—": "-", "$": None, "`": None})
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_FUNCTION_CASE = re.compile(r"\b(min|max|abs)\s*\(", re.IGNORECASE)


def normalize(formula: str) -> str:
    """Accept the notations models commonly write instead of plain Python arithmetic.

    "profit = a * b" keeps the right-hand side; ^ is a power; x, ÷ and dash signs become
    operators; "$" is dropped; "55%" becomes (55/100); MAX( becomes max(.
    """
    text = formula.strip().translate(_SIGNS)
    if text.count("=") == 1 and not re.search(r"[<>!]=", text):
        text = text.split("=", 1)[1]
    text = text.replace("^", "**")
    text = _PERCENT.sub(r"(\1/100)", text)
    text = _FUNCTION_CASE.sub(lambda m: m.group(1).lower() + "(", text)
    return text.strip()


def parse(formula: str, variables: set[str]) -> ast.Expression:
    text = normalize(formula)
    if not text:
        raise FormulaError("the formula is empty")
    if len(text) > MAX_LENGTH:
        raise FormulaError("the formula is too long")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"the formula is not valid arithmetic ({e.msg})") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise FormulaError("the formula is too complex")
    for node in nodes:
        if not isinstance(node, _ALLOWED):
            raise FormulaError(f"the formula uses something other than arithmetic ({type(node).__name__})")
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            raise FormulaError("the formula contains something that is not a number")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords or not node.args:
                raise FormulaError("the formula may only call min, max or abs")
        if isinstance(node, ast.Name) and node.id not in variables and node.id not in FUNCTIONS:
            raise FormulaError(f"the formula uses '{node.id}', which is not one of the variables")
    return tree


def used_variables(tree: ast.Expression) -> set[str]:
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in calls}


class _Floats(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        return ast.copy_location(ast.Constant(float(node.value)), node)


def compile_formula(formula: str, variables: set[str]) -> Formula:
    """Return ``f(values) -> float``. ``f`` returns NaN when the arithmetic fails (e.g. x/0)."""
    tree = ast.fix_missing_locations(_Floats().visit(parse(formula, variables)))
    code = compile(tree, "<decision model>", "eval")
    scope = {"__builtins__": {}, **FUNCTIONS}

    def evaluate(values: dict[str, float]) -> float:
        try:
            result = eval(code, scope, values)  # noqa: S307 - the tree was checked to be arithmetic only
            result = float(result)
        except (ArithmeticError, ValueError, TypeError):
            return math.nan
        return result if math.isfinite(result) else math.nan

    return evaluate
