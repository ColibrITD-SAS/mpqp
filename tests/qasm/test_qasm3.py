import inspect
from pathlib import Path

import numpy as np
import pytest
from sympy import asin, log, sin, sqrt, symbols

from mpqp import BasisMeasure, CNOT, H, X
from mpqp.core.circuit import QCircuit
from mpqp.core.instruction.gates import native_gates
from mpqp.core.instruction.gates.custom_gate import CustomGate
from mpqp.core.instruction.gates.native_gates import (
    CP,
    CRk,
    CRk_dagger,
    P,
    PRX,
    Rk,
    Rk_dagger,
    Rx,
    Rxx,
    Ry,
    Ryy,
    Rz,
    Rzz,
    U,
)
from mpqp.core.instruction.gates.parametrized_gate import ParametrizedGate
from mpqp.core.languages import Language
from mpqp.translation.qasm.qasm_to_mpqp import qasm3_parse


def test_parametrized_translation():
    from sympy import Symbol

    a = Symbol("a")
    b = Symbol("b")

    circuit = QCircuit(
        [
            Rx(a, 0),
            Ry(a + b, 0),
            PRX(2 * a, -3 * b, 0),
            Rzz(a - b, 0, 1),
            Rx(a**2, 1),
        ]
    )

    qasm = circuit.to_other_language(Language.QASM3)

    assert (
        qasm
        == """OPENQASM 3.0;
include "stdgates.inc";

input float[64] a;
input float[64] b;
qubit[2] q;
rx(a) q[0];
ry(a + b) q[0];
rz(3*b) q[0];
rx(2*a) q[0];
rz(-3*b) q[0];
cx q[0],q[1];
rz(a - b) q[1];
cx q[0],q[1];
rx(a**2) q[1];"""
    )
    assert QCircuit.from_other_language(qasm) == QCircuit(
        [
            Rx(a, 0),
            Ry(a + b, 0),
            Rz(3 * b, 0),
            Rx(2 * a, 0),
            Rz(-3 * b, 0),
            CNOT(0, 1),
            Rz(a - b, 1),
            CNOT(0, 1),
            Rx(a**2, 1),
        ]
    )


def test_qasm3_round_trip_symbolic_functions():
    theta = symbols("theta")
    expression = sin(theta) + asin(theta) + log(theta) + sqrt(theta)
    circuit = QCircuit([Rx(expression, 0)])

    qasm = circuit.to_other_language(Language.QASM3)
    parsed = QCircuit.from_other_language(qasm)

    assert "arcsin(theta)" in qasm
    assert "ln(theta)" in qasm
    assert parsed == circuit


@pytest.mark.parametrize(
    "declaration",
    ["input  float[64] theta;", "input\tfloat[64]\ttheta;"],
)
def test_qasm3_input_declaration_accepts_valid_whitespace(declaration: str):
    theta = symbols("theta")
    qasm = f'''OPENQASM 3.0;
include "stdgates.inc";
{declaration}
qubit[1] q;
rx(theta) q[0];'''

    assert QCircuit.from_other_language(qasm) == QCircuit([Rx(theta, 0)])


def test_qasm3_parser_preserves_declared_register_sizes():
    qasm = '''OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[4] c;
x q[0];'''

    circuit = QCircuit.from_other_language(qasm)

    assert circuit.instructions == [X(0)]
    assert circuit.nb_qubits == 3
    assert circuit.nb_cbits == 4


def test_qasm3_comments_do_not_become_instructions():
    qasm = '''OPENQASM 3.0;
qubit[1] q;
// disabled; x q[0];'''

    circuit = QCircuit.from_other_language(qasm)

    assert circuit.instructions == []
    assert circuit.nb_qubits == 1


def test_qasm3_user_gate_is_expanded():
    qasm = '''OPENQASM 3.0;
include "stdgates.inc";
gate my_h a { h a; }
qubit[1] q;
my_h q[0];'''

    assert QCircuit.from_other_language(qasm) == QCircuit([H(0)])


@pytest.mark.parametrize("name", ["pi", "q", "sin", "input"])
def test_qasm3_export_rejects_reserved_variable_names(name: str):
    circuit = QCircuit([Rx(symbols(name), 0)])

    with pytest.raises(ValueError, match="Reserved OpenQASM 3 input variable name"):
        circuit.to_other_language(Language.QASM3)


def test_qasm3_global_phase_round_trip():
    circuit = QCircuit([X(0)])
    circuit.input_g_phase = 0.37

    qasm = circuit.to_other_language(Language.QASM3)
    parsed = QCircuit.from_other_language(qasm)

    assert "gphase(0.37);" in qasm
    assert parsed.input_g_phase == pytest.approx(0.37)


def test_qasm3_global_phase_supports_math_functions():
    qasm = '''OPENQASM 3.0;
qubit[1] q;
gphase(sin(pi/2));
x q[0];'''

    assert QCircuit.from_other_language(qasm).input_g_phase == pytest.approx(1.0)


def test_qasm3_parser_rejects_wrong_header():
    qasm = '''OPENQASM 2.0;
qubit[1] q;
x q[0];'''

    with pytest.raises(SyntaxError, match="must start with OPENQASM 3.0"):
        qasm3_parse(qasm)


def test_qasm3_custom_gate_pragma_does_not_execute_code(tmp_path: Path):
    output = (tmp_path / "payload.npy").as_posix()
    qasm = f'''OPENQASM 3.0;
qubit[1] q;
#pragma mpqp(np.save("{output}", array([1])), CustomGate(array([[1., 0.], [0., 1.]]), [0]))[1];'''

    with pytest.raises(SyntaxError, match="Invalid MPQP custom gate pragma"):
        QCircuit.from_other_language(qasm)

    assert not (tmp_path / "payload.npy").exists()


def test_qasm3_measurement_targets():
    circuit = QCircuit([Rx(0.5, 1), BasisMeasure([1, 0], [0, 1])])

    qasm = circuit.to_other_language(Language.QASM3)

    assert (
        qasm
        == """OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] c;
rx(0.5) q[1];
c[0] = measure q[1];
c[1] = measure q[0];"""
    )
    assert QCircuit.from_other_language(qasm) == circuit


def test_qasm3_custom_gate_round_trip():
    matrix = np.array(
        [[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]],
        dtype=float,
    )
    circuit = QCircuit([CustomGate(matrix, [0, 1])])

    qasm = circuit.to_other_language(Language.QASM3)
    parsed = QCircuit.from_other_language(qasm)

    assert "#pragma mpqpCustomGate(" in qasm
    assert len(parsed.instructions) == 1
    assert isinstance(parsed.instructions[0], CustomGate)
    assert np.array_equal(parsed.instructions[0].matrix, matrix)


def test_all_parametrized_native_gates_qasm3_round_trip_matrix():
    parameters = symbols("p cp u rx ry rz rxx ryy rzz prx rk rk_dagger crk crk_dagger")
    (
        p,
        cp,
        u,
        rx,
        ry,
        rz,
        rxx,
        ryy,
        rzz,
        prx,
        rk,
        rk_dagger,
        crk,
        crk_dagger,
    ) = parameters
    gates = [
        P(p, 0),
        CP(cp, 3, 0),
        U(u, u, u, 1),
        Rx(rx, 2),
        Ry(ry, 3),
        Rz(rz, 0),
        Rxx(rxx, 0, 2),
        Ryy(ryy, 3, 1),
        Rzz(rzz, 2, 3),
        PRX(prx, prx, 0),
        Rk(rk, 1),
        Rk_dagger(rk_dagger, 2),
        CRk(crk, 3, 1),
        CRk_dagger(crk_dagger, 2, 0),
    ]
    expected_gate_types = {type(gate) for gate in gates}
    native_gate_types = {
        gate_type
        for gate_type in vars(native_gates).values()
        if inspect.isclass(gate_type)
        and gate_type.__module__ == native_gates.__name__
        and issubclass(gate_type, ParametrizedGate)
        and not inspect.isabstract(gate_type)
    }
    assert expected_gate_types == native_gate_types

    circuit = QCircuit(gates)
    qasm = circuit.to_other_language(Language.QASM3)
    round_trip = QCircuit.from_other_language(qasm)

    rng = np.random.default_rng(20261223)
    values = {parameter: rng.uniform(0.25, 2.0) for parameter in parameters}
    expected_matrix = circuit.subs(values).to_matrix()
    round_trip_matrix = round_trip.subs(values).to_matrix()

    assert round_trip.variables() == set(parameters)
    assert np.allclose(round_trip_matrix, expected_matrix)
