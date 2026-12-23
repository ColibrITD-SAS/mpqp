from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from venv import logger

import numpy as np
from ply.lex import lex

if TYPE_CHECKING:
    from mpqp.core.circuit import QCircuit

from mpqp.core.languages import Language
from mpqp.core.instruction import Barrier
from mpqp.gates import *
from mpqp.measures import *
from mpqp.translation.qasm.lexer_utils import *
from mpqp.translation.qasm.open_qasm_2_and_3 import (
    remove_include_and_comment,
    remove_user_gates,
)

# TODO:
# if: not handle
# barrier: handled for all qubits ("q"), not for multiple qubits ("q[0],q[1]")
# no ID name handle for qreg or creg

lexer = None
openqasm3_variables = None


def lex_openqasm(input_string: str) -> list[LexToken]:
    global lexer
    if lexer is None:
        lexer = lex()
    lexer.input(input_string)
    tokens = []
    tok = lexer.token()
    while tok:
        tokens.append(tok)
        tok = lexer.token()
    return tokens


def qasm2_parse(input_string: str) -> QCircuit:
    """
    Parses an OpenQASM 2.0 formatted string and returns a MPQP circuit.

    Args:
        input_string: The OpenQASM 2.0 source code to be parsed.

    Returns:
        QCircuit object representing the parsed QASM input.

    Raises:
        SyntaxError: If the input string does not conform to OpenQASM 2.0 format or contains syntactical issues.

    Example:
        >>> qasm_code = '''
        ... OPENQASM 2.0;
        ... qreg q[2];
        ... creg c[2];
        ... h q[0];
        ... cx q[0], q[1];
        ... measure q -> c;
        ... '''
        >>> print(qasm2_parse(qasm_code)) # doctest: +NORMALIZE_WHITESPACE
             ┌───┐     ┌─┐
        q_0: ┤ H ├──■──┤M├───
             └───┘┌─┴─┐└╥┘┌─┐
        q_1: ─────┤ X ├─╫─┤M├
                  └───┘ ║ └╥┘
        c: 2/═══════════╩══╩═
                        0  1

    """
    from mpqp.core.circuit import QCircuit

    input_string = remove_user_gates(input_string, skip_qelib1=True)
    input_string, gphase = remove_include_and_comment(input_string)
    tokens = lex_openqasm(input_string)
    if (
        tokens[0].type != 'OPENQASM'
        and tokens[1].type != 'REALN'
        and tokens[1].value != '2.0'
        and tokens[2].type != 'SEMICOLON'
    ):
        raise SyntaxError('Invalid OpenQASM, must start with OPENQASM 2.0;')

    idx = 3
    circuit = QCircuit()
    circuit.input_g_phase = gphase
    i_max = len(tokens)
    while idx < i_max:
        logger.debug(circuit)
        logger.debug('================================')
        logger.debug('new line:', tokens[idx].value, idx)
        idx = _TokenSwitch(circuit, tokens, idx)

    return circuit


def _convert_qasm3_instructions(
    string: str, language: Language = Language.QASM3
) -> tuple[str, list[str], int | None, int | None]:
    """This function iterates through the program line by line and removes qasm3 specific instructions before parsing.
    Here are handled the following features:
        - Merge measurement instructions for better MPQP translation
        - Compile and returns all of the variables in the program
        - Handle Braket custom gates when parsing Braket-generated QASM.
    """
    variables = []
    nb_qubits = None
    nb_cbits = None
    converted_lines = []
    identifier = r"[^\W\d]\w*"
    input_declaration = re.compile(rf"input\s+\S+\s+(?P<name>{identifier})\s*;")
    register_declaration = re.compile(
        rf"(?P<kind>qubit|bit)(?:\s*\[\s*(?P<size>\d+)\s*\])?"
        rf"\s+(?P<name>{identifier})\s*;"
    )
    measurement_assignment = re.compile(
        rf"(?P<classical>{identifier}\s*\[\s*\d+\s*\])\s*=\s*"
        rf"measure\s+(?P<quantum>{identifier}\s*\[\s*\d+\s*\])\s*;"
    )

    for raw_line in string.split("\n"):
        line = raw_line.strip()
        if line.startswith("input"):
            match = input_declaration.fullmatch(line)
            if match is None:
                raise SyntaxError(f"Invalid QASM3 input declaration: {line}")
            variables.append(match.group("name"))
        elif line.startswith("qubit") or line.startswith("bit"):
            match = register_declaration.fullmatch(line)
            if match is None:
                raise SyntaxError(f"Invalid QASM3 register declaration: {line}")
            size = int(match.group("size") or 1)
            if match.group("kind") == "qubit":
                if nb_qubits is not None:
                    raise NotImplementedError(
                        "Multiple quantum registers are not supported in QASM3."
                    )
                nb_qubits = size
            else:
                if nb_cbits is not None:
                    raise NotImplementedError(
                        "Multiple classical registers are not supported in QASM3."
                    )
                nb_cbits = size
        elif "measure" in line:
            match = measurement_assignment.fullmatch(line)
            if match is None:
                converted_lines.append(line)
            else:
                converted_lines.append(
                    f'measure {match.group("quantum")} '
                    f'-> {match.group("classical")};'
                )
        elif language == Language.BRAKET and line.startswith("#pragma braket"):
            from mpqp.translation.qasm.qasm_to_braket import (
                braket_custom_gates_to_mpqp,
            )

            custom_gate = braket_custom_gates_to_mpqp(line)
            converted_lines.append(
                "#pragma mpqp" + repr(custom_gate).replace('\n', ' ')
            )
        elif line:
            converted_lines.append(line)

    return "\n".join(converted_lines), variables, nb_qubits, nb_cbits


def convert_qasm3_instructions(
    string: str, language: Language = Language.QASM3
) -> tuple[str, list[str]]:
    """Normalize QASM3-only instructions before parsing.

    Args:
        string: OpenQASM 3 source code.
        language: Source SDK dialect when provider-specific pragmas are present.

    Returns:
        The normalized source code and declared input variable names.
    """
    converted, variables, _, _ = _convert_qasm3_instructions(string, language)
    return converted, variables


def transpile_qasm3_circuit(input: str, language: Language) -> str:
    from mpqp.translation.qasm.open_qasm_2_and_3 import (
        qasm_code,
        Instr,
        _replace_header,  # pyright: ignore[reportPrivateUsage]
    )

    if re.search(r"if\s*\(.*?\)\s*{[^}]*}", input, flags=re.DOTALL):
        raise ValueError("\"If\" instructions aren't handled")
    if language not in {Language.QISKIT, Language.BRAKET}:
        return remove_user_gates(input, language=language)
    if language == Language.QISKIT:

        lines = input.split(";")
        lines.insert(1, "\n" + qasm_code(Instr.QISKIT_CUSTOM_INCLUDE))
        input = ";".join(lines)
    elif language == Language.BRAKET:
        from mpqp.translation.qasm.open_qasm_2_and_3 import qasm_code

        lines = input.split(";")
        lines.insert(1, "\n" + qasm_code(Instr.BRAKET_INVERSE_CUSTOM_INCLUDE))
        input = ";".join(lines)

    input = _replace_header(input)
    input = remove_user_gates(input, language=language)
    return input


def qasm3_parse(input_string: str, language: Language = Language.QASM3) -> QCircuit:
    from mpqp.core.circuit import QCircuit

    input_string = transpile_qasm3_circuit(input_string, language=language)
    input_string, gphase = remove_include_and_comment(input_string)
    input_string, var, nb_qubits, nb_cbits = _convert_qasm3_instructions(
        input_string, language
    )
    tokens = lex_openqasm(input_string)
    if (
        len(tokens) < 3
        or tokens[0].type != 'OPENQASM'
        or tokens[1].type != 'REALN'
        or tokens[1].value != 3.0
        or tokens[2].type != 'SEMICOLON'
    ):
        raise SyntaxError('Invalid OpenQASM, must start with OPENQASM 3.0;')

    idx = 3
    circuit = QCircuit()
    circuit.input_g_phase = gphase
    i_max = len(tokens)
    while idx < i_max:
        logger.debug(circuit)
        logger.debug('================================')
        logger.debug('new line:', tokens[idx].value, idx)
        idx = _TokenSwitch(circuit, tokens, idx, var)

    if nb_qubits is not None:
        if circuit.nb_qubits > nb_qubits:
            raise ValueError(
                f"QASM3 circuit uses {circuit.nb_qubits} qubits but declares "
                f"a register of size {nb_qubits}."
            )
        if circuit.nb_qubits < nb_qubits:
            circuit.nb_qubits = nb_qubits
    if nb_cbits is not None:
        if circuit.nb_cbits > nb_cbits:
            raise ValueError(
                f"QASM3 circuit uses {circuit.nb_cbits} classical bits but "
                f"declares a register of size {nb_cbits}."
            )
        if circuit.nb_cbits < nb_cbits:
            circuit.nb_cbits = nb_cbits

    return circuit


def _TokenSwitch(
    circuit: QCircuit, tokens: list[LexToken], idx: int, var: Sequence[str] = ()
) -> int:
    token = tokens[idx]
    if token.type == 'QREG':
        return _TokenQREG(circuit, tokens, idx)
    elif token.type == 'CREG':
        return _TokenCREG(circuit, tokens, idx)
    elif token.type == 'MEASURE':
        return _TokenMeasure(circuit, tokens, idx)
    elif token.type == 'BARRIER':
        return _TokenBarrier(circuit, tokens, idx)
    elif token.type == 'ID':
        return _TokenGate(circuit, tokens, idx, var)
    elif token.type == 'PRAGMA_MPQP':
        return _TokenCustom(circuit, tokens, idx)
    else:
        raise SyntaxError(f"Invalid token: {idx} {token.type}")


def _TokenQREG(circuit: QCircuit, tokens: list[LexToken], idx: int) -> int:
    if idx < len(tokens) and tokens[idx].type == 'QREG':
        if check_Id(tokens, idx + 1) and tokens[idx + 5].type != 'SEMICOLON':
            raise SyntaxError(
                'must  have a qreg with the number of qubit such as "qreg ID[INTN];": '
                + f'{" ".join(str(token.value) for token in tokens[idx : idx + 5])}'
            )
        circuit.nb_qubits += tokens[idx + 3].value
    return idx + 6


def _TokenCREG(circuit: QCircuit, tokens: list[LexToken], idx: int) -> int:
    idx += 1
    if check_Id(tokens, idx) or tokens[idx + 4].type != 'SEMICOLON':
        raise SyntaxError(' '.join(str(token.value) for token in tokens[idx : idx + 4]))
    circuit.nb_cbits = tokens[idx + 2].value
    return idx + 5


def _TokenMeasure(circuit: QCircuit, tokens: list[LexToken], idx: int) -> int:
    targets = []
    c_targets = []
    while tokens[idx].type == 'MEASURE':
        if targets is None:
            break
        idx += 1
        while tokens[idx].type != 'SEMICOLON' and tokens[idx].type != 'ARROW':
            if tokens[idx].type == 'ID' and tokens[idx + 1].type == 'ARROW':
                targets = None
                idx += 1
                break
            if check_Id(tokens, idx):
                raise SyntaxError(
                    ' '.join(str(token.value) for token in tokens[idx : idx + 4])
                )
            targets.append(tokens[idx + 2].value)
            idx += 4
            if tokens[idx].type == 'COMMA':
                idx += 1

        if tokens[idx].type == 'ARROW':
            idx += 1
            while tokens[idx].type != 'SEMICOLON':
                if tokens[idx].type == 'ID' and tokens[idx + 1].type == 'SEMICOLON':
                    c_targets = []
                    idx += 1
                    break
                if check_Id(tokens, idx):
                    raise SyntaxError(
                        ' '.join(str(token.value) for token in tokens[idx : idx + 4])
                    )
                c_targets.append(tokens[idx + 2].value)
                idx += 4
                if tokens[idx].type == 'COMMA':
                    idx += 1
        if idx + 1 == len(tokens):
            break
        idx += 1
    if targets == []:
        if c_targets == []:
            raise ValueError(
                "Cannot have a dynamic sized quantum register and a set sized classical register."
            )
        circuit.add(BasisMeasure())
    else:
        if c_targets == []:
            circuit.add(BasisMeasure(targets))
        else:
            circuit.add(BasisMeasure(targets, c_targets))
    return idx + 1


def _TokenBarrier(circuit: QCircuit, tokens: list[LexToken], idx: int) -> int:
    idx += 2
    while (
        tokens[idx].type != 'SEMICOLON'
    ):  # 3M-TODO: to be removed if we handle multi target
        idx += 1
    if tokens[idx].type != 'SEMICOLON':
        raise SyntaxError(f"Barrier: {idx} {tokens[idx]}")
    circuit.add(Barrier())
    return idx + 1


def _TokenGate(
    circuit: QCircuit, tokens: list[LexToken], idx: int, var: Sequence[str] = ()
) -> int:
    token = tokens[idx]
    idx += 1
    token_value = token.value.lower()
    if token_value in single_qubits_gate_qasm:
        return _Gate_single_qubits(circuit, token_value, tokens, idx)
    elif token_value in two_qubits_gate_qasm:
        return _Gate_two_qubits(circuit, token_value, tokens, idx)
    elif token_value in one_parametrized_gate_qasm:
        return _Gate_one_parametrized(circuit, token_value, tokens, idx, var)
    elif token_value in u_gate_qasm:
        return _Gate_U(circuit, token_value, tokens, idx, var)
    elif token_value in two_qubits_parametrized_gate_qasm:
        return _Gate_two_qubits_parametrized(circuit, token_value, tokens, idx, var)
    elif token_value == "ccx":
        return _Gate_tof(circuit, tokens, idx)
    else:
        raise ValueError(
            f"Gate is not defined/handled at the time of usage: {token_value}"
        )


def _Gate_single_qubits(
    circuit: QCircuit, gate_str: str, tokens: list[LexToken], idx: int
) -> int:
    if tokens[idx].type == 'ID' and tokens[idx + 1].type == 'SEMICOLON':
        for i in range(circuit.nb_qubits):
            circuit.add(single_qubits_gate_qasm[gate_str](i))
        return idx + 2

    multi = False
    while tokens[idx].type != 'SEMICOLON':
        if multi:
            if tokens[idx].type != 'COMMA':
                raise SyntaxError(f"Gate_single_qubits: {idx} {tokens[idx]}")
            idx += 1
        if check_Id(tokens, idx):
            raise SyntaxError(
                f'Gate_single_qubits: {" ".join(str(token.value) for token in tokens[idx : idx + 4])}'
            )
        circuit.add(single_qubits_gate_qasm[gate_str](tokens[idx + 2].value))
        idx += 4
        multi = True
    return idx + 1


def _Gate_two_qubits_parametrized(
    circuit: QCircuit,
    gate_str: str,
    tokens: list[LexToken],
    idx: int,
    var: Sequence[str] = (),
) -> int:
    if tokens[idx].type != 'LPAREN':
        raise SyntaxError(f"Gate_one_parametrized: {idx} {tokens[idx]}")
    idx += 1
    parameter, idx = _eval_expr(tokens, idx, var)
    if len(parameter) == 1:
        parameter = parameter[0]
    if (
        check_Id(tokens, idx)
        or tokens[idx + 4].type != 'COMMA'
        or check_Id(tokens, idx + 5)
    ):
        raise SyntaxError(
            f'Gate_two_qubits: {" ".join(str(token.value) for token in tokens[idx : idx + 10])}'
        )

    control = tokens[idx + 2].value
    target = tokens[idx + 7].value
    circuit.add(two_qubits_parametrized_gate_qasm[gate_str](parameter, control, target))
    return idx + 10


def _Gate_two_qubits(
    circuit: QCircuit, gate_str: str, tokens: list[LexToken], idx: int
) -> int:
    if (
        check_Id(tokens, idx)
        or tokens[idx + 4].type != 'COMMA'
        or check_Id(tokens, idx + 5)
    ):
        raise SyntaxError(
            f'Gate_two_qubits: {" ".join(str(token.value) for token in tokens[idx : idx + 10])}'
        )

    control = tokens[idx + 2].value
    target = tokens[idx + 7].value
    circuit.add(two_qubits_gate_qasm[gate_str](control, target))
    return idx + 10


def _Gate_tof(circuit: QCircuit, tokens: list[LexToken], idx: int) -> int:

    if (
        check_Id(tokens, idx)
        or tokens[idx + 4].type != 'COMMA'
        or check_Id(tokens, idx + 5)
    ):
        raise SyntaxError(
            f'Gate_tof: {" ".join(str(token.value) for token in tokens[idx : idx + 10])}'
        )

    qubits = []
    multi = False
    while tokens[idx].type != 'SEMICOLON':
        if multi:
            if tokens[idx].type != 'COMMA':
                raise SyntaxError(f"Gate_single_qubits: {idx} {tokens[idx]}")
            idx += 1
        if check_Id(tokens, idx):
            raise SyntaxError(
                f'_Gate_tof: {" ".join(str(token.value) for token in tokens[idx : idx + 4])}'
            )
        qubits.append(tokens[idx + 2].value)
        idx += 4
        multi = True

    if len(qubits) < 2:
        raise SyntaxError("TOF: missing control or target qubit")

    control = qubits[:-1]
    target = qubits[-1]
    circuit.add(TOF(control, target))
    return idx + 1


def _eval_expr(
    tokens: list[LexToken], idx: int, var: Sequence[str] = ()
) -> tuple[Any, int]:
    expr = ""
    open_paren = 0
    parameters = []
    variables = set(var)
    while tokens[idx].type != 'RPAREN' or open_paren > 0:

        if tokens[idx].type == 'COMMA':
            parameters.append(expr)
            expr = ""
            idx += 1
            continue
        if tokens[idx].type == 'LPAREN':
            open_paren += 1
            expr += "("
        elif tokens[idx].type == 'RPAREN':
            open_paren -= 1
            expr += ")"
        elif tokens[idx].type == 'ID':
            if (
                tokens[idx].value in variables
                or tokens[idx].value in qasm_expression_function_names
            ):
                expr += tokens[idx].value
            elif tokens[idx].value == 'e':
                expr += 'e'
                idx += 1

                if tokens[idx].type in ('PLUS', 'MINUS'):
                    expr += tokens[idx].value
                    idx += 1
                if tokens[idx].type not in ('INTN', 'REALN'):
                    raise SyntaxError("Invalid scientific notation")

                expr += str(tokens[idx].value)
            else:
                raise ValueError(f"Variable: {tokens[idx].value} not found.")

        elif check_num_expr(tokens[idx].type):
            raise SyntaxError(f"not a nb or expr: {idx}, {tokens[idx]}")
        elif tokens[idx].type == 'PI':
            expr += "pi"
        elif tokens[idx].type == 'POW':
            expr += "**"
        else:
            expr += str(tokens[idx].value)
        idx += 1
    parameters.append(expr)
    try:
        result = [evaluate_qasm_expression(param, variables) for param in parameters]
    except Exception as error:
        raise ValueError(
            f"Expression: {expr} couldn't be evaluated, either a variable is not declared or it is not a correct expression."
        ) from error
    return result, idx + 1


def _Gate_one_parametrized(
    circuit: QCircuit,
    gate_str: str,
    tokens: list[LexToken],
    idx: int,
    var: Sequence[str] = (),
) -> int:
    if tokens[idx].type != 'LPAREN':
        raise SyntaxError(f"Gate_one_parametrized: {idx} {tokens[idx]}")
    idx += 1
    parameter, idx = _eval_expr(tokens, idx, var)

    if check_Id(tokens, idx):
        raise SyntaxError(
            f'Gate_two_qubits: {" ".join(token.value for token in tokens[idx : idx + 3])}'
        )
    target = tokens[idx + 2].value
    if one_parametrized_gate_qasm[gate_str] == PRX:
        circuit.add(PRX(parameter[0], parameter[1], target))
    else:
        circuit.add(
            one_parametrized_gate_qasm[gate_str](
                parameter[0], target
            )  # pyright: ignore[reportCallIssue]
        )
    return idx + 5


def _Gate_U(
    circuit: QCircuit,
    gate_str: str,
    tokens: list[LexToken],
    idx: int,
    var: Sequence[str] = (),
) -> int:
    if tokens[idx].type != 'LPAREN':
        raise SyntaxError(f"Gate_U: {idx} {tokens[idx]}")
    idx += 1

    theta, phi, lbda = 0, 0, 0
    parameters, idx = _eval_expr(tokens, idx, var)
    if gate_str == 'u1':
        (lbda,) = parameters
    elif gate_str == 'u2':
        phi, lbda = parameters
        theta = np.pi / 2
    elif gate_str == 'u3' or gate_str == 'u' or gate_str == 'U':
        theta, phi, lbda = parameters

    if check_Id(tokens, idx):
        raise SyntaxError(
            f'GateU:  {" ".join(str(token.value) for token in tokens[idx : idx + 4])}'
        )
    target = tokens[idx + 2].value
    circuit.add(U(theta, phi, lbda, target))
    return idx + 5


def _TokenCustom(circuit: QCircuit, tokens: list[LexToken], idx: int) -> int:
    raw = tokens[idx].value.strip()

    if not raw.startswith("#pragma mpqp"):
        raise SyntaxError(f"Unknown pragma: {raw}")

    expr = raw[len("#pragma mpqp") :].strip().removesuffix(";").rstrip()

    try:
        custom_gate_call = ast.parse(expr, mode="eval").body
        if not (
            isinstance(custom_gate_call, ast.Call)
            and isinstance(custom_gate_call.func, ast.Name)
            and custom_gate_call.func.id == "CustomGate"
            and len(custom_gate_call.args) in {2, 3}
            and not custom_gate_call.keywords
        ):
            raise ValueError("Expected a CustomGate constructor.")

        matrix_call = custom_gate_call.args[0]
        if not (
            isinstance(matrix_call, ast.Call)
            and isinstance(matrix_call.func, ast.Name)
            and matrix_call.func.id == "array"
            and len(matrix_call.args) == 1
            and not matrix_call.keywords
        ):
            raise ValueError("Expected an array literal for the gate matrix.")

        matrix = np.array(ast.literal_eval(matrix_call.args[0]))
        targets = ast.literal_eval(custom_gate_call.args[1])
        label = (
            ast.literal_eval(custom_gate_call.args[2])
            if len(custom_gate_call.args) == 3
            else None
        )
        if not isinstance(targets, (int, list)) or (
            isinstance(targets, list)
            and not all(isinstance(target, int) for target in targets)
        ):
            raise ValueError("CustomGate targets must be integers.")
        if label is not None and not isinstance(label, str):
            raise ValueError("CustomGate label must be a string.")
        gate = CustomGate(matrix, targets, label)
    except (SyntaxError, TypeError, ValueError) as error:
        raise SyntaxError(f"Invalid MPQP custom gate pragma: {expr}") from error

    circuit.add(gate)
    return idx + 1


def parse_qasm2_gates(code: str) -> tuple[str, float]:
    import re

    from mpqp.translation.qasm.open_qasm_2_and_3 import (
        Instr,
        parse_gphase_instruction,
        qasm_code,
        remove_include_and_comment,
        remove_user_gates,
    )

    code, gphase = remove_include_and_comment(code)

    lines = code.split(";")
    lines.insert(1, qasm_code(Instr.QISKIT_CUSTOM_INCLUDE))
    code = ";".join(lines)

    code = remove_user_gates(code)

    clean_code = []
    to_add = True

    for line in code.split("\n"):
        if line.startswith("gphase"):
            match = re.match(r"\s*(\w+)\s*", line)
            if match:
                gphase = parse_gphase_instruction(gphase, line, match)
            to_add = False
        elif line.startswith(";"):
            to_add = False
        elif "//" in line:
            line = line[:13]

        if to_add == True:
            clean_code.append(line)
        to_add = True

    return "\n".join(clean_code), gphase
