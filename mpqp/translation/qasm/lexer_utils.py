import ast
from collections.abc import Iterable
from typing import Any


qasm_expression_function_names = frozenset(
    {
        "abs",
        "acos",
        "arccos",
        "arcsin",
        "arctan",
        "asin",
        "atan",
        "ceil",
        "ceiling",
        "cos",
        "exp",
        "floor",
        "ln",
        "log",
        "sign",
        "sin",
        "sqrt",
        "tan",
    }
)


def evaluate_qasm_expression(expression: str, variables: Iterable[str] = ()) -> Any:
    """Evaluate the supported arithmetic subset of an OpenQASM expression.

    The evaluator accepts numeric literals, declared symbols, ``pi``, arithmetic
    operators, and the mathematical functions supported by MPQP's QASM parser.
    It deliberately rejects attributes, comprehensions, subscripting, and all
    other Python constructs.

    Args:
        expression: Expression to evaluate.
        variables: Symbol names declared by the QASM program.

    Returns:
        A numeric or symbolic value.

    Raises:
        ValueError: If the expression contains an unsupported construct or name.
    """
    import numpy as np
    from sympy import (
        Abs,
        Symbol,
        acos,
        asin,
        atan,
        ceiling,
        cos,
        exp,
        floor,
        log,
        sign,
        sin,
        sqrt,
        tan,
    )

    functions: dict[str, Any] = {
        "abs": Abs,
        "acos": acos,
        "arccos": acos,
        "arcsin": asin,
        "arctan": atan,
        "asin": asin,
        "atan": atan,
        "ceil": ceiling,
        "ceiling": ceiling,
        "cos": cos,
        "exp": exp,
        "floor": floor,
        "ln": log,
        "log": log,
        "sign": sign,
        "sin": sin,
        "sqrt": sqrt,
        "tan": tan,
    }
    symbols = {name: Symbol(name) for name in variables}

    try:
        root = ast.parse(expression.replace("^", "**"), mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"Invalid OpenQASM expression: {expression}") from error

    def evaluate(node: ast.AST) -> Any:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float, complex))
            and not isinstance(node.value, bool)
        ):
            return node.value
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return np.pi
            if node.id in symbols:
                return symbols[node.id]
            raise ValueError(f"Unknown name in OpenQASM expression: {node.id}")
        if isinstance(node, ast.UnaryOp):
            operand = evaluate(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left**right
            if isinstance(node.op, ast.Mod):
                return left % right
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in functions
            and not node.keywords
        ):
            return functions[node.func.id](*(evaluate(arg) for arg in node.args))
        raise ValueError(
            f"Unsupported construct in OpenQASM expression: {ast.dump(node)}"
        )

    return evaluate(root)


# List of token names
tokens = (
    'OPENQASM',
    'QREG',
    'CREG',
    'GATE',
    'OPAQUE',
    'MEASURE',
    'RESET',
    'BARRIER',
    'EXPER',
    'IF',
    'EQ',
    'PI',
    'REALN',
    'INTN',
    'PLUS',
    'MINUS',
    'MUL',
    'DIV',
    'POW',
    'LBRACE',
    'RBRACE',
    'LPAREN',
    'RPAREN',
    'LBRACKET',
    'RBRACKET',
    'ARROW',
    'COMMA',
    'SEMICOLON',
    'ID',
    'PRAGMA_MPQP',
)

# Reserved words
reserved = {
    'OPENQASM': 'OPENQASM',
    'qreg': 'QREG',
    'creg': 'CREG',
    'gate': 'GATE',
    'opaque': 'OPAQUE',
    'measure': 'MEASURE',
    'reset': 'RESET',
    'barrier': 'BARRIER',
    'experiment': 'EXPER',
    'if': 'IF',
    'pi': 'PI',
    '->': 'ARROW',
}


def t_REALN(t) -> float:  # pyright: ignore[reportMissingParameterType]
    r'\d+\.\d+'
    t.value = float(t.value)
    return t


def t_INTN(t) -> int:  # pyright: ignore[reportMissingParameterType]
    r'\d+'
    t.value = int(t.value)
    return t


def t_newline(t):  # pyright: ignore[reportMissingParameterType]
    r'\n+'
    t.lexer.lineno += len(t.value)


def t_ID(t):  # pyright: ignore[reportMissingParameterType]
    r'[a-zA-Z_\u0370-\u03ff][a-zA-Z0-9_\u0370-\u03ff]*'
    t.type = reserved.get(t.value, 'ID')  # Check for reserved words
    return t


# Error handling rule
def t_error(t):  # pyright: ignore[reportMissingParameterType]
    print(f"Illegal character '{t.value[0]}' at line {t.lineno}")
    t.lexer.skip(1)


# A string containing ignored characters (spaces and tabs)
t_ignore = ' \t'
# Regular expression rules for simple tokens
t_OPENQASM = r'OPENQASM'
t_PI = r'pi'
t_QREG = r'qreg'
t_CREG = r'creg'
t_GATE = r'gate'
t_OPAQUE = r'opaque'
t_MEASURE = r'measure'
t_RESET = r'reset'
t_BARRIER = r'barrier'
t_EXPER = r'experiment'
t_IF = r'if'
t_EQ = r'=='
t_PLUS = r'\+'
t_MUL = r'\*'
t_POW = r'\*\*|\^'
t_LBRACE = r'\{'
t_RBRACE = r'\}'
t_LPAREN = r'\('
t_RPAREN = r'\)'
t_ARROW = r'->'
t_LBRACKET = r'\['
t_RBRACKET = r'\]'
t_COMMA = r','
t_SEMICOLON = r';'
t_MINUS = r'-'
t_DIV = r'/'
t_PRAGMA_MPQP = r'\#pragma\s+mpqp[^\n]*'

from mpqp.gates import *

single_qubits_gate_qasm = {
    "h": H,
    "x": X,
    "y": Y,
    "z": Z,
    "s": S,
    "sdg": S_dagger,
    "id": Id,
    "t": T,
}

two_qubits_gate_qasm = {
    "cx": CNOT,
    "swap": SWAP,
    "cz": CZ,
}

one_parametrized_gate_qasm = {
    "p": P,
    "rx": Rx,
    "ry": Ry,
    "rz": Rz,
    "prx": PRX,
}

two_qubits_parametrized_gate_qasm = {
    "cp": CP,
    "rzz": Rzz,
}


u_gate_qasm = {
    "U": U,
    "u": U,
    "u1": U,
    "u2": U,
    "u3": U,
}

gate_qasm = {
    "ccx": TOF,
}

LexToken = Any


def check_num_expr(token: LexToken) -> bool:
    return (
        token != 'MINUS'
        and token != 'PLUS'
        and token != 'DIV'
        and token != 'MUL'
        and token != 'POW'
        and token != 'REALN'
        and token != 'INTN'
        and token != 'PI'
    )


def check_Id(tokens: list[LexToken], idx: int) -> bool:
    return (
        tokens[idx].type != 'ID'
        or tokens[idx + 1].type != 'LBRACKET'
        or tokens[idx + 2].type != 'INTN'
        or tokens[idx + 3].type != 'RBRACKET'
    )
