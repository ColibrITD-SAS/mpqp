from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import numpy as np

from mpqp.core.instruction.gates.custom_controlled_gate import CustomControlledGate
from mpqp.core.instruction.gates.controlled_gate import ControlledGate
from mpqp.core.instruction.gates.native_gates import (
    ComposedGate,
    NativeGate,
    RotationGate,
)

if TYPE_CHECKING:
    from mpqp.core.circuit import QCircuit
    from sympy import Expr

from mpqp.core.instruction import Instruction, Measure
from mpqp.core.instruction.breakpoint import Breakpoint
from mpqp.core.instruction.gates import *
from mpqp.core.instruction.gates.gate import SingleQubitGate
from mpqp.core.instruction.measurement import BasisMeasure, ExpectationMeasure
from mpqp.core.languages import Language
from mpqp.translation.qasm.lexer_utils import qasm_expression_function_names


QASM3_RESERVED_IDENTIFIERS = frozenset(
    {
        "OPENQASM",
        "barrier",
        "bit",
        "box",
        "break",
        "c",
        "cal",
        "case",
        "const",
        "continue",
        "ctrl",
        "def",
        "defcal",
        "default",
        "delay",
        "duration",
        "else",
        "end",
        "euler",
        "extern",
        "false",
        "float",
        "for",
        "gate",
        "if",
        "in",
        "include",
        "input",
        "int",
        "inv",
        "let",
        "measure",
        "negctrl",
        "output",
        "pi",
        "pow",
        "q",
        "qubit",
        "reset",
        "return",
        "stretch",
        "switch",
        "tau",
        "true",
        "uint",
        "while",
        "π",
        "τ",
        "ℇ",
        *qasm_expression_function_names,
    }
)


def _validate_qasm3_variable_name(variable: Expr) -> str:
    name = str(variable)
    if not re.fullmatch(r"[a-zA-Z_\u0370-\u03ff][a-zA-Z0-9_\u0370-\u03ff]*", name):
        raise ValueError(f"Invalid OpenQASM 3 input variable name: {name!r}.")
    if name in QASM3_RESERVED_IDENTIFIERS:
        raise ValueError(f"Reserved OpenQASM 3 input variable name: {name!r}.")
    return name


def float_to_qasm_str(f: float) -> str:
    if f.is_integer():
        return str(int(f))
    elif round(f % np.pi, 5) == 0:
        return f"{int(f/np.pi)}*pi" if f != np.pi else "pi"
    else:
        return f"pi/{int(1 / f * np.pi)}" if (np.pi * (1 / f)).is_integer() else str(f)


def parameter_to_qasm_str(parameter: Expr | float | int) -> str:
    """Serialize a numeric or symbolic gate parameter for OpenQASM.

    Symbolic expressions use OpenQASM's ``**`` exponent operator while numeric
    values retain the compact multiples-of-pi formatting historically used by
    the QASM2 exporter.
    """
    from sympy import Expr, sstr

    if isinstance(parameter, Expr):
        expression = sstr(parameter)
        qasm_function_names = {
            "acos": "arccos",
            "asin": "arcsin",
            "atan": "arctan",
            "log": "ln",
        }
        return re.sub(
            r"\b(?:acos|asin|atan|log)\b",
            lambda match: qasm_function_names[match.group(0)],
            expression,
        )
    return float_to_qasm_str(float(parameter))


def _simplify_instruction_to_qasm(
    instruction: SingleQubitGate | BasisMeasure,
    targets: dict[int, int],
    c_targets: dict[int, int],
) -> str:
    instruction_str = instruction.to_other_language(Language.QASM2)
    if TYPE_CHECKING:
        assert isinstance(instruction_str, str)
    instruction_str = "\n" + instruction_str.split(" ")[0]

    final_str = ""

    while any(target != 0 for target in targets.values()):
        final_str += instruction_str + " "
        if all(target != 0 for target in targets.values()):
            final_str += "q"
            targets = {key: value - 1 for key, value in targets.items()}
            if isinstance(instruction, BasisMeasure):
                final_str += f" -> c"
                c_targets = {key: value - 1 for key, value in c_targets.items()}
            final_str += ";"
        else:
            for key, target in targets.items():
                if target != 0:
                    final_str += f"q[{key}],"
                    targets[key] -= 1
            final_str = final_str[:-1]
            if isinstance(instruction, BasisMeasure):
                final_str += " -> "
                for key, c_target in c_targets.items():
                    if c_target != 0:
                        final_str += f"c[{key}],"
                        c_targets[key] -= 1
                final_str = final_str[:-1]
            final_str += ";"

    return final_str


def _instruction_to_qasm2(instruction: Instruction) -> tuple[str, float]:
    if isinstance(instruction, (Breakpoint, ExpectationMeasure)):
        return "", 0
    elif isinstance(instruction, (CustomGate, CustomControlledGate)):
        qasm_str_gphase = instruction.to_other_language(Language.QASM2)
        if TYPE_CHECKING:
            assert isinstance(qasm_str_gphase, tuple)
        return "\n" + qasm_str_gphase[0], qasm_str_gphase[1]
    else:
        instruction = instruction.to_other_language(Language.QASM2)
        if TYPE_CHECKING:
            assert isinstance(instruction, str)
        return "\n" + instruction, 0


def _instruction_to_qasm3(instruction: Instruction) -> tuple[str, float]:
    if isinstance(instruction, (Breakpoint, ExpectationMeasure)):
        return "", 0

    if isinstance(instruction, CustomControlledGate):
        instruction = instruction.to_custom_gate()
    if isinstance(instruction, CustomGate):
        if instruction.free_symbols:
            raise ValueError(
                "Custom gates defined with symbolic variables cannot be "
                "exported to QASM3."
            )
        pragma = repr(instruction).replace("\n", " ")
        return f"\n#pragma mpqp{pragma};", 0

    if isinstance(instruction, BasisMeasure):
        c_targets = (
            instruction.c_targets
            if instruction.c_targets is not None
            else list(range(len(instruction.targets)))
        )
        measurements = "\n".join(
            f"c[{c_target}] = measure q[{target}];"
            for target, c_target in zip(instruction.targets, c_targets)
        )
        return "\n" + measurements, 0

    if isinstance(instruction, ParametrizedGate) and isinstance(
        instruction, NativeGate
    ):
        parameters = (
            [instruction.theta]
            if isinstance(instruction, RotationGate)
            else instruction.parameters
        )
        gate = instruction.qasm2_gate
        gate += "(" + ",".join(map(parameter_to_qasm_str, parameters)) + ")"

        connections = []
        if isinstance(instruction, ControlledGate):
            connections.extend(instruction.controls)
        connections.extend(instruction.targets)
        qubits = ",".join(f"q[{qubit}]" for qubit in connections)
        return f"\n{gate} {qubits};", 0

    translated = instruction.to_other_language(Language.QASM2)
    if TYPE_CHECKING:
        assert isinstance(translated, str)
    return "\n" + translated, 0


def _instruction_to_qasm(
    instruction: Instruction, language: Language
) -> tuple[str, float]:
    if language == Language.QASM2:
        return _instruction_to_qasm2(instruction)
    if language == Language.QASM3:
        return _instruction_to_qasm3(instruction)
    raise ValueError(f"Unsupported QASM language: {language}")


def _qasm_header(qcircuit: QCircuit, language: Language) -> str:
    if language == Language.QASM2:
        header = (
            "OPENQASM 2.0;"
            + '\ninclude "qelib1.inc";'
            + f"\nqreg q[{qcircuit.nb_qubits}];"
        )
        if qcircuit.nb_cbits != 0:
            header += f"\ncreg c[{qcircuit.nb_cbits}];"
        return header

    if language == Language.QASM3:
        header = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        for variable in sorted(qcircuit.variables(), key=str):
            header += f"\ninput float[64] {_validate_qasm3_variable_name(variable)};"
        header += f"\nqubit[{qcircuit.nb_qubits}] q;"
        if qcircuit.nb_cbits != 0:
            header += f"\nbit[{qcircuit.nb_cbits}] c;"
        return header

    raise ValueError(f"Unsupported QASM language: {language}")


def mpqp_to_qasm(
    qcircuit: QCircuit,
    language: Language,
    simplify: bool = False,
    skip_pre_measure: bool = False,
    skip_measurements: bool = False,
) -> tuple[str, float]:
    """Convert an MPQP circuit directly to OpenQASM 2 or OpenQASM 3.

    Args:
        qcircuit: Circuit to convert.
        language: QASM version to generate.
        simplify: Whether to merge repeated single-qubit QASM2 instructions.
        skip_pre_measure: Whether to omit basis-change instructions.
        skip_measurements: Whether to omit measurements.

    Returns:
        The generated QASM program and its generated global phase.

    Raises:
        ValueError: If ``language`` is not a QASM language.
        NotImplementedError: If QASM3 simplification is requested.
    """
    if language not in {Language.QASM2, Language.QASM3}:
        raise ValueError(f"Unsupported QASM language: {language}")
    if simplify and language == Language.QASM3:
        raise NotImplementedError("QASM3 instruction simplification is not supported.")

    if qcircuit.noises:
        logging.warning(
            "Instructions such as noise are not supported by %s hence have "
            "been ignored.",
            language.name,
        )

    qasm_str = _qasm_header(qcircuit, language)
    qasm_measure = ""
    previous = None
    targets = {i: 0 for i in range(qcircuit.nb_qubits)}
    c_targets = {i: 0 for i in range(qcircuit.nb_qubits)}
    gphase = qcircuit.input_g_phase if language == Language.QASM3 else 0.0

    circuit_instructions = qcircuit.with_measurement(deep_copy=False)
    for circuit_instruction in circuit_instructions:
        if not skip_pre_measure and isinstance(circuit_instruction, Measure):
            for pre_measure in circuit_instruction.pre_measure:
                qasm, phase = _instruction_to_qasm(pre_measure, language)
                targets = {i: 0 for i in range(qcircuit.nb_qubits)}
                c_targets = {i: 0 for i in range(qcircuit.nb_qubits)}
                qasm_str += qasm
                gphase += phase
        if skip_measurements and isinstance(circuit_instruction, Measure):
            continue

        instructions = [circuit_instruction]
        if isinstance(circuit_instruction, ComposedGate):
            instructions = circuit_instruction.decompose()

        for instruction in instructions:
            if simplify:
                if isinstance(instruction, (SingleQubitGate, BasisMeasure)):
                    if previous is None:
                        previous = instruction
                    elif type(instruction) != type(previous) or (
                        isinstance(instruction, ParametrizedGate)
                        and instruction.parameters
                        != previous.parameters  # pyright: ignore[reportAttributeAccessIssue]
                    ):
                        if isinstance(previous, BasisMeasure):
                            qasm_measure += _simplify_instruction_to_qasm(
                                previous, targets, c_targets
                            )
                        else:
                            qasm_str += _simplify_instruction_to_qasm(
                                previous, targets, c_targets
                            )
                        targets = {i: 0 for i in range(qcircuit.nb_qubits)}
                        c_targets = {i: 0 for i in range(qcircuit.nb_qubits)}
                        previous = instruction

                    for target in instruction.targets:
                        targets[target] += 1
                    if isinstance(instruction, BasisMeasure):
                        if instruction.c_targets is not None:
                            for c_target in instruction.c_targets:
                                c_targets[c_target] += 1
                        else:
                            for i in range(len(instruction.targets)):
                                c_targets[i] += 1
                else:
                    if previous:
                        if isinstance(previous, BasisMeasure):
                            qasm_measure += _simplify_instruction_to_qasm(
                                previous, targets, c_targets
                            )
                        else:
                            qasm_str += _simplify_instruction_to_qasm(
                                previous, targets, c_targets
                            )
                        previous = None
                        targets = {i: 0 for i in range(qcircuit.nb_qubits)}
                        c_targets = {i: 0 for i in range(qcircuit.nb_qubits)}
                    qasm, phase = _instruction_to_qasm(instruction, language)
                    if isinstance(instruction, BasisMeasure):
                        qasm_measure += qasm
                    else:
                        qasm_str += qasm
                    gphase += phase
            else:
                qasm, phase = _instruction_to_qasm(instruction, language)
                if isinstance(instruction, BasisMeasure):
                    qasm_measure += qasm
                else:
                    qasm_str += qasm
                gphase += phase

    if previous:
        qasm_str += _simplify_instruction_to_qasm(previous, targets, c_targets)

    if gphase != 0:
        if language == Language.QASM2:
            qasm_str += f"\n// gphase:{gphase}"
        else:
            qasm_str += f"\ngphase({gphase});"
    qasm_str += qasm_measure

    return qasm_str, gphase


def mpqp_to_qasm2(
    qcircuit: QCircuit,
    simplify: bool = False,
    skip_pre_measure: bool = False,
    skip_measurements: bool = False,
) -> tuple[str, float]:
    """Convert an MPQP circuit to OpenQASM 2.

    Args:
        qcircuit: Circuit to convert.
        simplify: Whether to merge repeated single-qubit instructions.
        skip_pre_measure: Whether to omit basis-change instructions.
        skip_measurements: Whether to omit measurements.

    Returns:
        The generated QASM2 program and its generated global phase.
    """
    return mpqp_to_qasm(
        qcircuit,
        Language.QASM2,
        simplify,
        skip_pre_measure,
        skip_measurements,
    )


def mpqp_to_qasm3(
    qcircuit: QCircuit,
    skip_pre_measure: bool = False,
    skip_measurements: bool = False,
) -> tuple[str, float]:
    """Convert an MPQP circuit directly to OpenQASM 3.

    Symbolic parameters are declared as 64-bit floating-point inputs and their
    expressions are preserved in gate arguments.

    Args:
        qcircuit: Circuit to convert.
        skip_pre_measure: Whether to omit basis-change instructions.
        skip_measurements: Whether to omit measurements.

    Returns:
        The generated QASM3 program and its generated global phase.
    """
    return mpqp_to_qasm(
        qcircuit,
        Language.QASM3,
        skip_pre_measure=skip_pre_measure,
        skip_measurements=skip_measurements,
    )
