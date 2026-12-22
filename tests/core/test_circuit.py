from __future__ import annotations

import random
import sys
from copy import deepcopy
from numbers import Complex
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
import numpy.typing as npt
import pytest
from qiskit import ClassicalRegister
from qiskit import QuantumCircuit as QiskitCircuit
from qiskit import QuantumRegister
from qiskit.circuit.random import random_circuit as random_qiskit_circuit
from sympy import symbols

from mpqp.core.instruction.gates.custom_gate import CustomGate
from mpqp.execution.devices import (
    ATOSDevice,
    AvailableDevice,
    AWSDevice,
    GOOGLEDevice,
    IBMDevice,
    QUANTINUUMDevice,
)
from tests._translation import (
    NATIVE_LANGUAGES,
    reference_unitary,
    translated_unitary,
    translation_measurement_flags,
)

if TYPE_CHECKING:
    from braket.circuits import Circuit as BraketCircuit
    from cirq.circuits.circuit import Circuit as cirq_Circuit
    from cirq.circuits.moment import Moment
    from qat.core.wrappers.circuit import Circuit as myQLM_Circuit
    from sympy import Expr

from mpqp import (
    CNOT,
    CZ,
    SWAP,
    TOF,
    AmplitudeDamping,
    ATOSDevice,
    Barrier,
    BasisMeasure,
    BitFlip,
    CRk,
    Depolarizing,
    ExpectationMeasure,
    Gate,
    H,
    IBMDevice,
    Id,
    Instruction,
    Language,
    Measure,
    Observable,
    P,
    PhaseDamping,
    QCircuit,
    Result,
    Rx,
    Ry,
    Rz,
    S,
    T,
    U,
    X,
    Y,
    Z,
    pI,
    pX,
    pZ,
    run,
)
from mpqp.core.instruction.gates.gate import SingleQubitGate
from mpqp.core.instruction.gates.native_gates import NATIVE_GATES
from mpqp.noise import NoiseModel
from mpqp.tools import NumberQubitsError
from mpqp.tools.circuit import (
    compute_expected_matrix,
    random_circuit,
    statevector_from_random_circuit,
)
from mpqp.tools.display import one_lined_repr
from mpqp.tools.errors import NonReversibleWarning
from mpqp.tools.generics import Matrix, OneOrMany
from mpqp.tools.maths import matrix_eq

theta, phi, alpha = symbols("theta phi alpha")


@pytest.fixture
def list_qiskit_funky_circuits() -> list[QiskitCircuit]:
    qreg_q = QuantumRegister(4, 'q')
    creg_c = ClassicalRegister(4, 'c')
    qiskit_circuit_1 = QiskitCircuit(qreg_q, creg_c)
    from qiskit.circuit.library import RC3XGate

    pi = np.pi

    qiskit_circuit_1.sxdg(qreg_q[0])
    qiskit_circuit_1.sx(qreg_q[1])
    qiskit_circuit_1.sdg(qreg_q[2])
    qiskit_circuit_1.s(qreg_q[3])
    qiskit_circuit_1.append(RC3XGate(), [qreg_q[0], qreg_q[1], qreg_q[2], qreg_q[3]])
    qiskit_circuit_1.z(qreg_q[0])
    qiskit_circuit_1.s(qreg_q[1])
    qiskit_circuit_1.rxx(pi / 2, qreg_q[2], qreg_q[3])
    qiskit_circuit_1.id(qreg_q[2])
    qiskit_circuit_1.rx(pi / 2, qreg_q[0])
    qiskit_circuit_1.rz(pi / 2, qreg_q[1])
    qiskit_circuit_1.p(pi / 2, qreg_q[0])
    qiskit_circuit_1.rzz(pi / 2, qreg_q[2], qreg_q[3])
    qiskit_circuit_1.rzz(pi / 2, qreg_q[1], qreg_q[2])
    qiskit_circuit_1.rxx(pi / 2, qreg_q[0], qreg_q[1])
    qiskit_circuit_1.append(RC3XGate(), [qreg_q[0], qreg_q[1], qreg_q[2], qreg_q[3]])
    qiskit_circuit_1.rccx(qreg_q[1], qreg_q[2], qreg_q[3])
    qiskit_circuit_1.ccx(qreg_q[0], qreg_q[1], qreg_q[2])
    qiskit_circuit_1.swap(qreg_q[0], qreg_q[1])
    qiskit_circuit_1.cx(qreg_q[2], qreg_q[3])
    qiskit_circuit_1.x(qreg_q[1])
    qiskit_circuit_1.h(qreg_q[0])
    qiskit_circuit_1.id(qreg_q[2])
    qiskit_circuit_1.id(qreg_q[3])

    return [qiskit_circuit_1]


@pytest.fixture
def list_braket_funky_circuits() -> list[BraketCircuit]:
    from braket.circuits import Circuit as BraketCircuit
    from braket.circuits import Noise as BraketNoise
    from braket.circuits.gate import Gate as BraketGate

    braket_circuit1 = BraketCircuit().h(0).x(control=0, target=1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit1.ry(angle=0.13, target=2, control=(0, 1))
    braket_circuit1.x(0, power=1 / 5)

    braket_circuit2 = BraketCircuit()
    braket_circuit2.ccnot(0, 1, 2)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cnot(0, 1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cphaseshift(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cphaseshift00(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cphaseshift01(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cphaseshift10(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cswap(0, 1, 2)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.swap(0, 1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.phaseshift(0, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cy(0, 1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.cz(0, 1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.ecr(0, 1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.rx(0, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.ry(0, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.rz(0, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.h(range(3))  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.i([0, 1, 2])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.iswap(0, 1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.x([1, 2])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.y([1, 2])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.z([1, 2])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.s([0, 1, 2])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.si([0, 1])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.t([0, 1])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.ti([0, 1])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.v([0, 1, 2])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.vi([0, 1, 2])  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.xx(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.xy(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.yy(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.zz(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.gpi(0, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.gpi2(0, 0.15)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit2.ms(0, 1, 0.15, 0.15, 0.15)  # type: ignore[reportAttributeAccessIssue]

    my_unitary = np.array([[0, 1], [1, 0]])
    braket_circuit3 = BraketCircuit()
    braket_circuit3.unitary(matrix=my_unitary, targets=[0])  # type: ignore[reportAttributeAccessIssue]
    QCircuit.from_other_language(braket_circuit3)

    braket_circuit4 = BraketCircuit().h(0).cnot(0, 1).measure(0)  # type: ignore[reportAttributeAccessIssue]

    braket_circuit5 = BraketCircuit().x(0).x(1).depolarizing(0, probability=0.1)  # type: ignore[reportAttributeAccessIssue]

    noise = BraketNoise.PhaseDamping(gamma=0.1)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit6 = BraketCircuit().x(0).y(1).cnot(0, 2).x(1).z(2)  # type: ignore[reportAttributeAccessIssue]
    braket_circuit6.apply_gate_noise(noise, target_gates=BraketGate.X)  # type: ignore[reportAttributeAccessIssue]

    braket_circuit7 = BraketCircuit().pswap(0, 1, 0.15)  # type: ignore[reportAttributeAccessIssue]

    return [
        braket_circuit1,
        braket_circuit2,
        braket_circuit3,
        braket_circuit4,
        braket_circuit5,
        braket_circuit6,
        braket_circuit7,
    ]


@pytest.fixture
def list_cirq_funky_circuits() -> list[cirq_Circuit | Moment]:
    import cirq

    q0, q1, q2 = cirq.LineQubit.range(3)

    cirq_circuit_1 = cirq.Circuit()

    cirq_circuit_1.append(cirq.X(q0))
    cirq_circuit_1.append(cirq.Y(q0))
    cirq_circuit_1.append(cirq.Z(q0))
    cirq_circuit_1.append(cirq.H(q0))
    cirq_circuit_1.append(cirq.S(q0))
    cirq_circuit_1.append(cirq.S(q0) ** -1)
    cirq_circuit_1.append(cirq.T(q0))
    cirq_circuit_1.append(cirq.T(q0) ** -1)
    cirq_circuit_1.append(cirq.rx(np.pi / 4)(q0))
    cirq_circuit_1.append(cirq.ry(np.pi / 4)(q0))
    cirq_circuit_1.append(cirq.rz(np.pi / 4)(q0))

    cirq_circuit_1.append(cirq.CX(q0, q1))
    cirq_circuit_1.append(cirq.ControlledGate(cirq.Y).on(q0, q1))
    cirq_circuit_1.append(cirq.CZ(q0, q1))
    cirq_circuit_1.append(cirq.ControlledGate(cirq.H).on(q0, q1))
    cirq_circuit_1.append(cirq.SWAP(q0, q1))
    cirq_circuit_1.append(cirq.ControlledGate(cirq.rz(np.pi / 4)).on(q0, q1))

    cirq_circuit_1.append(cirq.CCX(q0, q1, q2))
    cirq_circuit_1.append(cirq.CSWAP(q0, q1, q2))

    qubit = cirq.LineQubit(0)
    cirq_circuit_2 = cirq.Circuit()
    cirq_circuit_2.append(cirq.H(qubit))
    cirq_circuit_2.append(cirq.measure(qubit))

    q0, q1 = cirq.LineQubit.range(2)
    moment = cirq.Moment([cirq.H(q0), cirq.H(q1)])

    return [cirq_circuit_1, cirq_circuit_2, moment]


@pytest.fixture
def list_myqlm_funky_circuits() -> list[myQLM_Circuit]:
    from qat.lang.AQASM import CCNOT  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import CNOT  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import PH  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import RX  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import RY  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import RZ  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import SWAP  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import H  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import I  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import Program  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import S  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import T  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import X  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import Y  # pyright: ignore[reportAttributeAccessIssue]
    from qat.lang.AQASM import Z  # pyright: ignore[reportAttributeAccessIssue]

    prog = Program()
    qbits = prog.qalloc(3)

    prog.apply(I, qbits[0])
    prog.apply(X, qbits[0])
    prog.apply(Y, qbits[0])
    prog.apply(Z, qbits[0])
    prog.apply(H, qbits[0])
    prog.apply(S, qbits[0])
    prog.apply(S.dag(), qbits[0])
    prog.apply(T, qbits[0])
    prog.apply(T.dag(), qbits[0])
    prog.apply(RX(np.pi / 4), qbits[0])
    prog.apply(RY(np.pi / 4), qbits[0])
    prog.apply(RZ(np.pi / 4), qbits[0])
    prog.apply(PH(np.pi / 3), qbits[0])
    prog.apply(CNOT, qbits[0], qbits[1])
    prog.apply(SWAP, qbits[0], qbits[1])
    prog.apply(CCNOT, qbits[0], qbits[1], qbits[2])
    myqlm_circuit_1 = prog.to_circ()

    prog = Program()
    qbits = prog.qalloc(3)
    prog.apply(Y.ctrl(), qbits[0], qbits[1])
    prog.apply(Z.ctrl(), qbits[0], qbits[1])
    prog.apply(H.ctrl(), qbits[0], qbits[1])
    prog.apply(RZ(np.pi / 4).ctrl(), qbits[0], qbits[1])
    prog.apply(PH(np.pi / 4).ctrl(), qbits[0], qbits[1])
    myqlm_circuit_2 = prog.to_circ()

    prog = Program()
    qbits = prog.qalloc(3)

    prog.apply(I, qbits[0])
    prog.apply(X, qbits[0])
    prog.apply(Y, qbits[0])
    prog.apply(Z, qbits[0])
    results = prog.calloc(2)
    prog.measure(qbits[0], results[0])
    myqlm_circuit_3 = prog.to_circ()

    return [myqlm_circuit_1, myqlm_circuit_2, myqlm_circuit_3]


@pytest.mark.parametrize(
    "init_param, printed_result_filename",
    [
        (0, "empty"),
        ([], "empty"),
        ([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1)], "cnots"),
        ([CNOT(0, 1), X(0), BasisMeasure([0, 1], shots=100)], "measure"),
        ([CNOT(1, 2), Barrier(), X(0)], "barrier"),
    ],
)
def test_init_right(
    init_param: int | Sequence[Instruction], printed_result_filename: str
):
    with open(
        f"tests/core/test_circuit/init-{printed_result_filename}.txt",
        "r",
        encoding="utf-8",
    ) as f:
        assert str(QCircuit(init_param)) == f.read()


@pytest.mark.parametrize(
    "init_param",
    [1.0, X(0), -1],
)
def test_init_wrong(init_param: int | Sequence[Instruction]):
    with pytest.raises(ValueError):
        QCircuit(init_param)


def test_empty_noise_targets_do_not_expand_with_circuit():
    circuit = QCircuit([BitFlip(0.5, targets=[])])

    assert circuit.nb_qubits == 0

    circuit.add(X(2))

    assert circuit.nb_qubits == 3
    assert circuit.noises[0].targets == []


@pytest.mark.parametrize(
    "init_circuit, added_gates, printed_result_filename",
    [
        (QCircuit(2), X(0), "X"),
        (
            QCircuit([X(0)], nb_qubits=2),
            [CNOT(0, 1), BasisMeasure([0, 1], shots=100)],
            "list",
        ),
    ],
)
def test_add(
    init_circuit: QCircuit,
    added_gates: OneOrMany[Instruction],
    printed_result_filename: str,
):
    with open(
        f"tests/core/test_circuit/add-{printed_result_filename}.txt",
        "r",
        encoding="utf-8",
    ) as f:
        init_circuit.add(added_gates)
        assert str(init_circuit) == f.read()


def test_remove_instructions():
    circuit = QCircuit([X(0), H(1), CNOT(0, 1)])

    circuit.remove(H(1))
    assert circuit.instructions == [X(0), CNOT(0, 1)]

    circuit.remove([X(0), CNOT(0, 1)])
    assert circuit.instructions == []

    with pytest.raises(ValueError):
        circuit.remove(X(0))


def test_pop_instructions_by_index():
    first_h, second_h = H(0), H(0)
    measurement = BasisMeasure([0, 1])
    circuit = QCircuit([first_h, X(1), second_h, measurement])

    assert circuit.pop(2) is second_h
    assert circuit.instructions == [H(0), X(1), measurement]
    assert circuit.measurements == [measurement]

    assert circuit.pop(0) is first_h
    assert circuit.instructions == [X(1), measurement]
    assert circuit.measurements == [measurement]

    assert circuit.pop() is measurement
    assert circuit.instructions == [X(1)]
    assert circuit.measurements == []
    assert circuit.nb_qubits == 2
    assert circuit.nb_cbits == 0

    assert circuit.pop(-1) == X(1)
    assert circuit.instructions == []
    assert circuit.nb_qubits == 0


def test_pop_keeps_measurement_indexes_consistent():
    measurement = BasisMeasure([0], shots=10)
    circuit = QCircuit([X(0), measurement, H(0)])

    circuit.pop(0)

    assert circuit.instructions == [measurement, H(0)]
    assert circuit.measurements == [measurement]


@pytest.mark.parametrize("index", [3, -4])
def test_pop_out_of_range(index: int):
    circuit = QCircuit([X(0), H(1), CNOT(0, 1)])

    with pytest.raises(IndexError):
        circuit.pop(index)

    assert circuit.instructions == [X(0), H(1), CNOT(0, 1)]


def test_pop_empty_circuit():
    with pytest.raises(IndexError):
        QCircuit(2).pop()


def test_pop_preserves_explicit_dimensions():
    circuit = QCircuit(
        [X(0), BasisMeasure([0, 1], c_targets=[0, 1])], nb_qubits=4, nb_cbits=3
    )

    circuit.pop()
    circuit.pop()

    assert circuit.nb_qubits == 4
    assert circuit.nb_cbits == 3


def test_pop_without_recomputing_dimensions():
    circuit = QCircuit([H(0), X(3), BasisMeasure([0, 1, 2, 3])])

    circuit.pop(recompute_dimensions=False)
    circuit.pop(recompute_dimensions=False)

    assert circuit.instructions == [H(0)]
    assert circuit.measurements == []
    assert circuit.nb_qubits == 4
    assert circuit.nb_cbits == 4

    circuit.add(X(1))
    circuit.pop()

    assert circuit.nb_qubits == 1
    assert circuit.nb_cbits == 0


def test_variables_follow_pop():
    theta = symbols("theta")
    circuit = QCircuit([Rx(theta, 0), X(0)])

    assert circuit.variables() == {theta}
    circuit.pop(0)
    assert circuit.variables() == set()


def test_remove_recomputes_dynamic_dimensions():
    measurement = BasisMeasure([0])
    circuit = QCircuit([measurement])

    circuit.remove(measurement)

    assert circuit.nb_qubits == 0
    assert circuit.nb_cbits == 0

    replacement = BasisMeasure([0])
    circuit.add(replacement)

    assert replacement.c_targets == [0]
    assert circuit.nb_qubits == 1
    assert circuit.nb_cbits == 1


def test_remove_recomputes_highest_used_qubit():
    highest_gate = X(3)
    circuit = QCircuit([highest_gate, X(0)])

    circuit.remove(highest_gate)

    assert circuit.nb_qubits == 1


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("with_measurement", [False, True])
def test_remove_retains_noise_width(dimension: int, with_measurement: bool):
    noises = [Depolarizing(0.1, dimension=dimension), BitFlip(0.1)]
    circuit = QCircuit(noises)
    assert circuit.nb_qubits == dimension
    if with_measurement:
        circuit.add(BasisMeasure())
    circuit.add([X(0), X(4)])

    circuit.remove(X(4))

    assert circuit.gates == [X(0)]
    assert circuit.nb_qubits == dimension
    assert all(noise.targets == list(range(dimension)) for noise in noises)
    if with_measurement:
        assert circuit.measurements[0].targets == list(range(dimension))
        assert circuit.nb_cbits == dimension

    circuit.remove(X(0))
    assert circuit.gates == []
    assert circuit.nb_qubits == dimension


def test_remove_retains_explicit_noise_targets():
    noise = Depolarizing(0.1, targets=[1, 4], dimension=2)
    circuit = QCircuit([X(6), noise])

    circuit.remove(X(6))

    assert circuit.nb_qubits == 5
    assert noise.targets == [1, 4]


@pytest.mark.parametrize(
    "noise", [BitFlip(0.1), AmplitudeDamping(0.1), PhaseDamping(0.1)]
)
def test_remove_retains_single_qubit_noise_width(noise: NoiseModel):
    circuit = QCircuit([X(3), noise])

    circuit.remove(X(3))

    assert circuit.nb_qubits == 1
    assert noise.targets == [0]


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("nb_qubits", [1, 2])
def test_remove_preserves_observable_width(nb_qubits: int):
    observable = Observable(np.diag([1] + [-1] * (2**nb_qubits - 1)))
    measurement = ExpectationMeasure(observable)
    gate = X(nb_qubits - 1)
    circuit = QCircuit([gate, measurement])

    circuit.remove(gate)

    assert circuit.nb_qubits == nb_qubits
    assert measurement.targets == list(range(nb_qubits))
    assert run(circuit, IBMDevice.AER_SIMULATOR).expectation_values == pytest.approx(1)

    circuit.remove(measurement)
    assert circuit.nb_qubits == 0


def test_remove_preserves_explicit_dimensions():
    gate = X(3)
    measurement = BasisMeasure([3], [2])
    circuit = QCircuit([gate, measurement], nb_qubits=5, nb_cbits=4)

    circuit.remove([gate, measurement])

    assert circuit.nb_qubits == 5
    assert circuit.nb_cbits == 4


def test_instructions_cannot_be_modified_directly():
    circuit = QCircuit([X(0)])

    circuit.instructions.append(H(0))

    assert circuit.instructions == [X(0)]
    with pytest.raises(AttributeError):
        circuit.instructions = [H(0)]  # type: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    "circuit, instructions, measurements, measurements_last",
    [
        (
            QCircuit([X(0), BasisMeasure([0], shots=100), H(0)]),
            [X(0), BasisMeasure([0], shots=100), H(0)],
            [BasisMeasure([0], shots=100)],
            [X(0), H(0), BasisMeasure([0], shots=100)],
        )
    ],
)
def test_instructions_and_measurements_are_exposed_separately(
    circuit: QCircuit,
    instructions: list[Instruction],
    measurements: list[Measure],
    measurements_last: list[Instruction],
):
    assert repr(circuit.instructions) == repr(instructions)
    assert repr(circuit.measurements) == repr(measurements)
    assert repr(circuit.with_measurement(deep_copy=False)) == repr(measurements_last)
    assert repr(circuit.with_measurement()) == repr(measurements_last)


@pytest.mark.parametrize(
    "instructions, result",
    [
        ([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1), CNOT(2, 3)], 3),
        ([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1)], 3),
        ([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1), X(2)], 3),
        ([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1), Barrier(), X(2)], 4),
        ([CNOT(0, 1), CNOT(1, 2), CNOT(2, 3), X(0), X(0)], 3),
    ],
)
def test_depth(instructions: list[Instruction], result: int):
    assert QCircuit(instructions).depth() == result


@pytest.mark.parametrize(
    "circuit, result",
    [
        (QCircuit([CNOT(0, 1), CNOT(1, 2)]), (3, 0)),
        (QCircuit(3, nb_cbits=2), (3, 2)),
    ],
)
def test_size(circuit: QCircuit, result: tuple[int, Optional[int]]):
    assert circuit.size() == result


@pytest.mark.parametrize(
    "circuit, result",
    [
        (QCircuit([CNOT(0, 1), CNOT(1, 2), X(1), CNOT(1, 2)]), 4),
    ],
)
def test_len(circuit: QCircuit, result: int):
    assert len(circuit) == result


@pytest.mark.parametrize(
    "inst_list_1, inst_list_2",
    [
        ([CNOT(0, 1), CNOT(1, 2)], [X(1), CNOT(1, 2)]),
    ],
)
def test_append(inst_list_1: list[Instruction], inst_list_2: list[Instruction]):
    circ = QCircuit(inst_list_1)
    circ.append(QCircuit(inst_list_2))
    assert str(circ) == str(QCircuit(inst_list_1 + inst_list_2))
    assert str(QCircuit(inst_list_1) + QCircuit(inst_list_2)) == str(
        QCircuit(inst_list_1 + inst_list_2)
    )


@pytest.mark.parametrize(
    "inst_list_1, inst_list_2, inst_list_result",
    [
        (
            [CNOT(0, 1), CNOT(1, 2)],
            [X(1), CNOT(1, 2)],
            [CNOT(0, 1), CNOT(1, 2), X(4), CNOT(4, 5)],
        ),
    ],
)
def test_tensor(
    inst_list_1: list[Instruction],
    inst_list_2: list[Instruction],
    inst_list_result: list[Instruction],
):
    assert str(QCircuit(inst_list_1).tensor(QCircuit(inst_list_2))) == str(
        QCircuit(inst_list_result)
    )
    assert str(QCircuit(inst_list_1) @ (QCircuit(inst_list_2))) == str(
        QCircuit(inst_list_result)
    )


@pytest.fixture
def states() -> list[npt.NDArray[np.complex128]]:
    return [
        (np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])),
        (np.array([1, 0, 0, 1]) / np.sqrt(2)),
        (statevector_from_random_circuit(1)),
        (statevector_from_random_circuit(2)),
        (statevector_from_random_circuit(4)),
        (statevector_from_random_circuit(6)),
        (np.array([1 / 2, np.sqrt(3) / 2])),
        (np.array([1, 1j]) / np.sqrt(2)),
    ]


@pytest.mark.provider("qiskit")
def test_initializer(states: list[npt.NDArray[np.complex128]]):
    for state in states:
        qc = QCircuit.initializer(state)
        res = run(qc, IBMDevice.AER_SIMULATOR_STATEVECTOR)
        if TYPE_CHECKING:
            assert isinstance(res, Result)
        state_vector_initialized = res.state_vector.vector
        assert matrix_eq(state, state_vector_initialized)


@pytest.mark.parametrize(
    "circuit, filter, count",
    [
        (
            QCircuit(
                [X(0), Y(1), Z(2), CNOT(0, 1), SWAP(0, 1), CZ(1, 2), X(2), X(1), X(0)]
            ),
            (),
            9,
        ),
        (
            QCircuit(
                [X(0), Y(1), Z(2), CNOT(0, 1), SWAP(0, 1), CZ(1, 2), X(2), X(1), X(0)]
            ),
            (X,),
            4,
        ),
    ],
)
def test_count(circuit: QCircuit, filter: tuple[type[Gate]], count: int):
    assert circuit.count_gates(*filter) == count


@pytest.mark.parametrize(
    "circuit, result_repr",
    [
        (
            QCircuit(
                [
                    BasisMeasure([0, 1], shots=1000),
                    ExpectationMeasure(
                        Observable(np.identity(2, dtype=np.complex128)), [1], shots=1000
                    ),
                ]
            ),
            "[BasisMeasure([0, 1], shots=1000), ExpectationMeasure("
            "Observable(array([[1.+0.j, 0.+0.j], [0.+0.j, 1.+0.j]]), 'observable_0'), [1], shots=1000)]",
        )
    ],
)
def test_get_measurements(circuit: QCircuit, result_repr: str):
    assert one_lined_repr(circuit.measurements) == result_repr


@pytest.mark.parametrize(
    "circuit, expected_indexes, expected_measurements",
    [
        (
            QCircuit(
                [X(0), BasisMeasure([0], shots=100), H(0), BasisMeasure([0], shots=200)]
            ),
            [1, 3],
            [BasisMeasure([0], shots=100), BasisMeasure([0], shots=200)],
        ),
        (
            QCircuit(
                [BasisMeasure([0], shots=100), H(0), BasisMeasure([0], shots=200)]
            ),
            [0, 2],
            [BasisMeasure([0], shots=100), BasisMeasure([0], shots=200)],
        ),
        (
            QCircuit(
                [
                    X(0),
                    H(1),
                    BasisMeasure([0], shots=100),
                    X(1),
                    BasisMeasure([0], shots=100),
                ]
            )
            + QCircuit([H(0), BasisMeasure([0], shots=100)]),
            [2, 4, 6],
            [
                BasisMeasure([0], shots=100),
                BasisMeasure([0], shots=100),
                BasisMeasure([0], shots=100),
            ],
        ),
    ],
)
def test_measurement_indexes_are_updated(
    circuit: QCircuit, expected_indexes: list[int], expected_measurements: list[Measure]
):
    assert (
        circuit._measurement_indexes  # pyright: ignore[reportPrivateUsage]
        == expected_indexes
    )
    assert repr(circuit.measurements) == repr(expected_measurements)


@pytest.mark.parametrize(
    "circuit, printed_result_filename",
    [
        (QCircuit([X(0), CNOT(0, 1), BasisMeasure([0, 1], shots=100)]), "all"),
    ],
)
def test_without_measurements(circuit: QCircuit, printed_result_filename: str):
    with open(
        f"tests/core/test_circuit/wo_meas-{printed_result_filename}.txt",
        "r",
        encoding="utf-8",
    ) as f:
        assert str(circuit.without_measurements(deep_copy=False)) == f.read()


def test_variables_follow_add_and_remove():
    theta_gate = Rx(theta, 0)
    phi_gate = Rz(phi, 0)
    circuit = QCircuit([theta_gate])

    assert circuit.variables() == {theta}

    circuit.add(phi_gate)
    assert circuit.variables() == {theta, phi}

    circuit.remove(theta_gate)
    assert circuit.variables() == {phi}


def test_variables_follow_shared_gate_mutation():
    gate = Rx(theta, 0)
    circuits = [QCircuit([gate]), QCircuit([gate])]
    assert all(circuit.variables() == {theta} for circuit in circuits)

    gate.parameters[0] = phi

    assert all(circuit.variables() == {phi} for circuit in circuits)


def test_variables_follow_parameter_list_replacement():
    gate = Rx(0.5, 0)
    circuit = QCircuit([gate])
    assert circuit.variables() == set()

    parameters: list[Expr | float] = [theta + phi]
    gate.parameters = parameters
    assert circuit.variables() == {theta, phi}

    parameters[0] = alpha
    assert circuit.variables() == {alpha}

    parameters = [0.5]
    gate.parameters = parameters
    assert circuit.variables() == set()


@pytest.mark.parametrize("deep_copy", [False, True])
def test_variables_follow_copy_ownership(deep_copy: bool):
    gate = Rx(theta, 0)
    circuit = QCircuit([gate, BasisMeasure([0])])
    copied = circuit.without_measurements(deep_copy=deep_copy)
    assert circuit.variables() == copied.variables() == {theta}

    gate.parameters[0] = phi

    assert circuit.variables() == {phi}
    assert copied.variables() == ({theta} if deep_copy else {phi})


def test_variables_follow_shared_instruction_storage():
    circuit = QCircuit([Rx(theta, 0), X(0)])
    copied = circuit.without_noises(deep_copy=False)
    assert circuit.variables() == copied.variables() == {theta}

    copied.remove(copied.gates[0])
    copied.add(Ry(phi, 0))

    assert circuit.variables() == copied.variables() == {phi}


def test_variables_follow_deep_copy_instruction_ownership():
    circuit = QCircuit([Rx(theta, 0)])
    assert circuit.variables() == {theta}
    copied = circuit.without_noises(deep_copy=True)
    copied_gate = copied.gates[0]
    assert isinstance(copied_gate, Rx)

    copied_gate.parameters[0] = phi

    assert circuit.variables() == {theta}
    assert copied.variables() == {phi}


def test_variables_does_not_change_circuit_equality():
    circuit = QCircuit([Rx(theta, 0)])
    equivalent = QCircuit([Rx(theta, 0)])

    assert circuit.variables() == {theta}

    assert circuit == equivalent


def test_variables_from_expressions():
    circuit = QCircuit([Ry(theta, 0), Ry(phi, 0)])
    assert circuit.variables() == {theta, phi}

    circuit.add([X(0), Rz(theta + phi + alpha, 0)])
    assert circuit.variables() == {theta, phi, alpha}


def test_variables_same_variable_in_several_parameters():
    circuit = QCircuit([U(theta, theta, phi, 0)])
    assert circuit.variables() == {theta, phi}

    circuit.remove(U(theta, theta, phi, 0))
    assert circuit.variables() == set()


def test_variables_follow_remove_and_insert():
    circuit = QCircuit([Ry(theta, 0), X(0), Ry(phi, 0), Rz(theta, 0)])

    circuit.remove(X(0))
    assert circuit.variables() == {theta, phi}

    circuit.remove(Ry(theta, 0))
    assert circuit.variables() == {theta, phi}

    circuit._insert_instruction(0, Rx(alpha, 0))  # pyright: ignore[reportPrivateUsage]
    assert circuit.variables() == {theta, phi, alpha}

    circuit.remove(Rz(theta, 0))
    assert circuit.variables() == {phi, alpha}


def test_variables_without_measurements():
    circuit = QCircuit(
        [Ry(theta, 0), BasisMeasure([0], shots=10), Ry(phi, 0)], nb_qubits=1
    )
    assert circuit.variables() == {theta, phi}

    without = circuit.without_measurements()
    assert without.variables() == {theta, phi}


def test_variables_returns_independent_set():
    circuit = QCircuit([Rx(theta, 0)])
    variables = circuit.variables()

    circuit.add(Ry(phi, 0))
    assert variables == {theta}

    variables.clear()
    assert circuit.variables() == {theta, phi}


@pytest.mark.parametrize(
    "substitutions, expected_variables",
    [
        ({theta: 1}, {phi}),
        ({theta: phi}, {phi}),
        ({theta: 1, phi: 2}, set()),
    ],
)
def test_variables_are_updated_after_substitution(
    substitutions: dict[Expr | str, Complex],
    expected_variables: set[Expr],
):
    circuit = QCircuit([Rx(theta + phi, 0), Rz(theta, 0)])
    assert circuit.variables() == {theta, phi}

    substituted = circuit.subs(substitutions)

    assert substituted.variables() == expected_variables
    assert circuit.variables() == {theta, phi}


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR_STATEVECTOR,
            marks=pytest.mark.provider("qiskit"),
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR,
            marks=pytest.mark.provider("braket"),
        ),
        pytest.param(
            QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
            marks=pytest.mark.provider("quantinuum"),
        ),
    ],
)
def test_transpiled_circuit_reuse_across_parameter_values(device: AvailableDevice):
    circuit = QCircuit([Ry(theta, 0)])
    cached_circuit = circuit.transpiled_for_device(device)
    assert circuit.transpiled_for_device(device) is cached_circuit

    for angle, expected_probability in ((0.0, 0.0), (np.pi, 1.0)):
        result = run(circuit, device, values={theta: angle})
        assert result.probabilities[1] == pytest.approx(expected_probability)
        assert circuit.transpiled_circuit[device] is cached_circuit

    assert circuit.variables() == {theta}


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR_STATEVECTOR, marks=pytest.mark.provider("qiskit")
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ],
)
@pytest.mark.parametrize("cache_state", ["empty", "symbolic", "bound"])
@pytest.mark.parametrize("string_key", [False, True])
def test_transpiled_values_preserve_cache_and_symbolic_template(
    device: AvailableDevice, cache_state: str, string_key: bool
):
    parameter = symbols("parameter", real=True)
    circuit = QCircuit([Ry(2 * parameter, 0)])
    if cache_state != "empty":
        circuit.transpiled_for_device(device)
    if cache_state == "bound":
        circuit.bind_parameters(device, {parameter: np.pi / 4})
    cached = circuit.transpiled_circuit.get(device)

    for angle, expected in [(0.0, 0.0), (np.pi / 2, 1.0), (0.0, 0.0)]:
        bound = circuit.transpiled_for_device(
            device, values={str(parameter) if string_key else parameter: angle}
        )
        if cached is None:
            cached = circuit.transpiled_circuit[device]
        assert circuit.transpiled_circuit[device] is cached
        assert circuit.transpiled_for_device(device, values=None) is cached
        assert bound is not cached
        if isinstance(bound, QiskitCircuit):
            from qiskit.quantum_info import Statevector

            probability = Statevector(bound).probabilities()[1]
            assert isinstance(cached, QiskitCircuit)
            if cache_state == "bound":
                assert Statevector(cached).probabilities()[1] == pytest.approx(0.5)
            else:
                assert len(cached.parameters) == 1
        else:
            from braket.circuits import Circuit

            assert isinstance(bound, Circuit)
            assert isinstance(cached, Circuit)
            probability = abs(bound.to_unitary()[1, 0]) ** 2
            if cache_state == "bound":
                assert abs(cached.to_unitary()[1, 0]) ** 2 == pytest.approx(0.5)
            else:
                assert len(cached.parameters) == 1
        assert probability == pytest.approx(expected)
        assert circuit.variables() == {parameter}

    circuit.add(X(0))
    updated = circuit.transpiled_for_device(device, values={parameter: 0.0})
    if isinstance(updated, QiskitCircuit):
        from qiskit.quantum_info import Statevector

        assert Statevector(updated).probabilities()[1] == pytest.approx(1.0)
    else:
        from braket.circuits import Circuit

        assert isinstance(updated, Circuit)
        assert abs(updated.to_unitary()[1, 0]) ** 2 == pytest.approx(1.0)


@pytest.mark.provider("qiskit")
def test_transpiled_empty_values_use_original_template():
    circuit = QCircuit([Ry(theta, 0)])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    circuit.bind_parameters(device, {theta: 0.5})
    cached = circuit.transpiled_for_device(device)
    explicit = circuit.transpiled_for_device(device, values={})
    assert isinstance(explicit, QiskitCircuit)
    assert len(explicit.parameters) == 1
    assert circuit.transpiled_for_device(device, values=None) is cached


@pytest.mark.provider("qiskit")
def test_transpiled_expression_values_keep_selected_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    from unittest.mock import Mock

    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.quantum_info import SparsePauliOp, Statevector

    # Keep real transpilation while forbidding authentication or backend discovery.
    lookup = Mock(side_effect=AssertionError("Unexpected backend lookup"))
    monkeypatch.setattr("mpqp.execution.connection.ibm_connection.get_backend", lookup)
    backend = GenericBackendV2(2, seed=235)
    circuit = QCircuit([Ry(2 * theta, 0)])
    prepared = circuit.transpiled_for_device(
        IBMDevice.IBM_LEAST_BUSY,
        backend_sim=backend,
        values={2 * theta: np.pi},
    )
    assert isinstance(prepared, QiskitCircuit)
    assert prepared.num_qubits == 2
    assert prepared.layout is not None
    observable = SparsePauliOp("Z").apply_layout(prepared.layout)
    assert Statevector(prepared).expectation_value(observable) == pytest.approx(-1.0)
    lookup.assert_not_called()


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR_STATEVECTOR, marks=pytest.mark.provider("qiskit")
        ),
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ],
)
def test_prepared_circuit_detects_shared_gate_target_edits(device: AvailableDevice):
    gate = X(0)
    circuit = QCircuit([gate], nb_qubits=2)
    circuit.transpiled_for_device(device)
    clone = circuit.without_measurements(deep_copy=False)
    gate.targets = [1]

    for current in (circuit, clone):
        assert run(current, device).probabilities == pytest.approx([0, 1, 0, 0])


@pytest.mark.provider("cirq")
def test_implicit_cirq_cache_detects_gate_edits():
    circuit = QCircuit([X(0)], nb_qubits=2)
    device = GOOGLEDevice.CIRQ_LOCAL_SIMULATOR
    assert run(circuit, device).probabilities == pytest.approx([0, 0, 1, 0])
    circuit.instructions[0].targets = [1]
    assert run(circuit, device).probabilities == pytest.approx([0, 1, 0, 0])


@pytest.mark.provider("qiskit")
def test_prepared_circuit_detects_parameter_edits():
    gate = Ry(0.0, 0)
    circuit = QCircuit([gate])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    template = circuit.transpiled_for_device(device)
    gate.parameters[0] = np.pi
    assert run(circuit, device).probabilities == pytest.approx([0, 1])
    assert circuit.transpiled_for_device(device) is not template


@pytest.mark.provider("qiskit")
def test_user_gate_subclass_preserves_binding_and_tracks_extra_state():
    from mpqp.core._keys import object_key

    class MyRy(Ry):
        def __init__(self):
            super().__init__(theta, 0)
            self.extra_parameter = 0.0

    gate = MyRy()
    circuit = QCircuit([gate])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    for angle, expected in [(0.0, 0.0), (np.pi, 1.0)]:
        circuit.bind_parameters(device, {theta: angle})
        assert run(circuit, device).probabilities[1] == pytest.approx(expected)
    before = object_key(circuit)
    gate.extra_parameter = 1.0
    assert object_key(circuit) != before
    template = circuit.transpiled_for_device(device)
    assert isinstance(template, QiskitCircuit)
    assert len(template.parameters) == 1


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR_STATEVECTOR, marks=pytest.mark.provider("qiskit")
        ),
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
    ],
)
def test_circuit_equality_ignores_execution_preparation(device: AvailableDevice):
    circuit = QCircuit([X(0)])
    other = QCircuit([X(0)])
    circuit.transpiled_for_device(device)
    run(circuit, device)
    assert circuit == other
    assert eval(repr(circuit)) == circuit
    other.add(X(0))
    assert circuit != other


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("shots", [0, 100])
def test_direct_binding_executes_cached_circuit_without_substitution(
    monkeypatch: pytest.MonkeyPatch, shots: int
):
    circuit = QCircuit([Ry(theta, 0), BasisMeasure(shots=shots)])
    device = IBMDevice.AER_SIMULATOR
    circuit.bind_parameters(device, {theta: np.pi})

    def unexpected_substitution(*_args: Any, **_kwargs: Any):
        raise AssertionError("A bound provider circuit needs no MPQP substitution")

    monkeypatch.setattr(QCircuit, "subs", unexpected_substitution)
    assert run(circuit, device).probabilities == pytest.approx([0, 1])


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "targets,nb_qubits,optim_diagonal",
    [([0], 2, False), ([1], 2, False), ([0], 1, True)],
)
def test_direct_binding_survives_observable_preparation(
    targets: list[int], nb_qubits: int, optim_diagonal: bool
):
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    measurement = ExpectationMeasure(
        Observable(pZ), targets=targets, optim_diagonal=optim_diagonal
    )
    circuit = QCircuit([Ry(theta, targets[0]), measurement], nb_qubits=nb_qubits)
    for value, expected in [(0.0, 1.0), (np.pi, -1.0)]:
        circuit.bind_parameters(device, {theta: value})
        assert run(circuit, device).expectation_values == pytest.approx(expected)
    assert circuit.variables() == {theta}
    assert run(
        circuit, device, values={theta: 0.0}
    ).expectation_values == pytest.approx(1)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR_STATEVECTOR, marks=pytest.mark.provider("qiskit")
        ),
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ],
)
@pytest.mark.parametrize("targets", [[0, 2], [2, 0]])
@pytest.mark.parametrize("shots", [0, 100])
@pytest.mark.parametrize("diagonal", [False, True])
def test_bound_observable_cache_survives_target_preparation(
    monkeypatch: pytest.MonkeyPatch,
    device: AvailableDevice,
    targets: list[int],
    shots: int,
    diagonal: bool,
):
    observable = Observable((pZ if diagonal else pX) @ pI)
    measurement = ExpectationMeasure(
        observable,
        targets=targets,
        shots=shots,
        optim_diagonal=diagonal,
    )
    circuit = QCircuit([Ry(theta, targets[0]), measurement], nb_qubits=3)

    def unexpected_substitution(*_args: Any, **_kwargs: Any):
        raise AssertionError("Observable preparation must preserve the native binding")

    values = [(0.0, 1), (np.pi, -1)] if diagonal else [(np.pi / 2, 1), (-np.pi / 2, -1)]
    for value, expected in values:
        circuit.bind_parameters(device, {theta: value})
        cached = circuit.transpiled_circuit[device]
        with monkeypatch.context() as patch:
            patch.setattr(QCircuit, "subs", unexpected_substitution)
            assert run(circuit, device).expectation_values == pytest.approx(
                expected, abs=1e-6
            )
        assert circuit.transpiled_circuit[device] is cached
    assert circuit.variables() == {theta}
    assert measurement.targets == targets


@pytest.mark.provider("qiskit")
def test_bind_parameters_updates_cached_provider_circuit():
    from qiskit.quantum_info import Statevector

    circuit = QCircuit([Ry(theta, 0)])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    circuit.transpiled_for_device(device)

    assert circuit.bind_parameters(device, {theta: 0.5}) is None
    bound = circuit.transpiled_circuit[device]

    assert isinstance(bound, QiskitCircuit)
    assert Statevector(bound).probabilities()[1] == pytest.approx(np.sin(0.25) ** 2)


@pytest.mark.provider("qiskit")
def test_bound_observable_preserves_prepared_noise_model():
    circuit = QCircuit(
        [
            Ry(theta, 0),
            BitFlip(0.25),
            ExpectationMeasure(Observable(pZ)),
        ]
    )
    device = IBMDevice.AER_SIMULATOR_DENSITY_MATRIX
    for value, expected in [(0.0, 0.5), (np.pi, -0.5)]:
        circuit.bind_parameters(device, {theta: value})
        assert run(circuit, device).expectation_values == pytest.approx(expected)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR_STATEVECTOR, marks=pytest.mark.provider("qiskit")
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
    ],
)
def test_cached_circuit_can_be_bound_repeatedly(device: AvailableDevice):
    circuit = QCircuit([Ry(theta, 0)])
    for value, expected in ((0.0, 0.0), (np.pi, 1.0)):
        assert circuit.bind_parameters(device, {theta: value}) is None
        assert run(circuit, device).probabilities[1] == pytest.approx(expected)

    assert circuit.variables() == {theta}
    circuit.add(X(0))
    circuit.bind_parameters(device, {theta: 0.0})
    assert run(circuit, device).probabilities[1] == pytest.approx(1)


@pytest.mark.provider("quantinuum")
def test_cached_tket_template_can_be_bound_repeatedly():
    from pytket import Circuit
    from sympy import pi

    from mpqp.execution.devices import QUANTINUUMDevice

    circuit = QCircuit([Ry(theta, 0)])
    device = QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR
    # Use a native template so this test is independent of Qiskit interop versions.
    template = Circuit(1).Ry(theta / pi, 0)
    circuit.transpiled_circuit[device] = template

    for value, expected in ((0.0, 0.0), (np.pi, 1.0)):
        circuit.bind_parameters(device, {theta: value})
        assert run(circuit, device).probabilities[1] == pytest.approx(expected)

    assert template.free_symbols() == {theta}
    assert circuit.variables() == {theta}


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
        pytest.param(ATOSDevice.MYQLM_CLINALG, marks=pytest.mark.provider("myqlm")),
    ],
)
def test_cached_circuit_accepts_empty_run_values(device: AvailableDevice):
    circuit = QCircuit([X(0)])
    run(circuit, device)

    assert run(circuit, device, values={}).probabilities[1] == pytest.approx(1)


@pytest.mark.provider("cirq")
def test_cached_symbolic_cirq_circuit_runs_with_different_values():
    circuit = QCircuit([Ry(theta, 0)])
    device = GOOGLEDevice.CIRQ_LOCAL_SIMULATOR
    circuit.transpiled_for_device(device)

    for value, expected in ((0.0, 0.0), (np.pi, 1.0)):
        assert run(circuit, device, values={theta: value}).probabilities[
            1
        ] == pytest.approx(expected)
    assert circuit.variables() == {theta}


@pytest.mark.provider("qiskit")
def test_substitution_discards_cached_provider_parameters():
    circuit = QCircuit([Ry(theta, 0)])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    template = circuit.transpiled_for_device(device)

    substituted = circuit.subs({theta: np.pi})

    assert run(substituted, device).probabilities[1] == pytest.approx(1)
    assert circuit.variables() == {theta}
    assert circuit.transpiled_for_device(device) is template


@pytest.mark.provider("qiskit")
def test_cached_run_preserves_expression_substitution():
    circuit = QCircuit([Ry(theta + phi, 0)])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    circuit.transpiled_for_device(device)

    assert run(circuit, device, values={theta + phi: np.pi}).probabilities[
        1
    ] == pytest.approx(1)


@pytest.mark.provider("cirq")
def test_resizing_qubits_after_run_discards_cached_circuit():
    circuit = QCircuit([X(0)])
    device = GOOGLEDevice.CIRQ_LOCAL_SIMULATOR
    run(circuit, device)

    circuit.nb_qubits = 2

    assert np.allclose(run(circuit, device).amplitudes, [0, 0, 1, 0])


@pytest.mark.provider("qiskit")
def test_resizing_cbits_discards_cached_registers():
    circuit = QCircuit([X(0), BasisMeasure(shots=100)])
    device = IBMDevice.AER_SIMULATOR
    circuit.transpiled_for_device(device)

    circuit.nb_cbits = 3

    translated = circuit.transpiled_for_device(device)
    assert isinstance(translated, QiskitCircuit)
    assert translated.num_clbits == 3


@pytest.mark.provider("braket")
@pytest.mark.parametrize("deep_copy", [False, True])
def test_without_noises_discards_cached_noise_instructions(deep_copy: bool):
    circuit = QCircuit([X(0), BitFlip(0.5), BasisMeasure(shots=100)])
    device = AWSDevice.BRAKET_LOCAL_SIMULATOR
    template = circuit.transpiled_for_device(device)

    clean = circuit.without_noises(deep_copy=deep_copy)

    assert run(clean, device).counts == [0, 100]
    assert circuit.is_noisy
    assert circuit.transpiled_for_device(device) is template


@pytest.mark.provider("qiskit")
def test_transpiled_circuit_cache_is_per_device():
    circuit = QCircuit([X(0)])
    devices = (
        IBMDevice.AER_SIMULATOR_STATEVECTOR,
        IBMDevice.AER_SIMULATOR,
    )
    templates = [circuit.transpiled_for_device(device) for device in devices]

    assert set(circuit.transpiled_circuit) == set(devices)
    assert templates[0] is not templates[1]

    circuit.add(X(0))
    assert circuit.transpiled_circuit == {}


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("mutation", ["pop", "remove"])
def test_transpiled_circuit_cache_is_cleared_by_removal(mutation: str):
    circuit = QCircuit([X(0), X(0)])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    circuit.transpiled_for_device(device)

    if mutation == "pop":
        circuit.pop()
    else:
        circuit.remove(X(0))

    assert circuit.transpiled_circuit == {}


@pytest.mark.provider("qiskit")
def test_shallow_copy_has_independent_transpilation_cache():
    circuit = QCircuit([X(0)])
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    template = circuit.transpiled_for_device(device)
    clone = circuit.without_measurements(deep_copy=False)

    clone.add(X(0))

    assert clone.transpiled_circuit == {}
    assert circuit.transpiled_circuit[device] is template


@pytest.mark.provider("qiskit")
def test_without_measurements_invalidates_only_clone_transpilation_cache():
    circuit = QCircuit([X(0), BasisMeasure([0], shots=100)])
    device = IBMDevice.AER_SIMULATOR
    template = circuit.transpiled_for_device(device)

    clone = circuit.without_measurements(deep_copy=False)

    assert clone.measurements == []
    assert clone.transpiled_circuit == {}
    assert circuit.transpiled_circuit[device] is template


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "circuit, result_type, result_repr",
    [
        (
            QCircuit([X(0), CNOT(0, 1)]),
            QiskitCircuit,
            (
                "[CircuitInstruction(operation=Instruction(name='x', num_qubits=1,"
                " num_clbits=0, params=[]), qubits=(<Qubit register=(2, \"q\"), index=0>,),"
                " clbits=()), CircuitInstruction(operation=Instruction(name='cx',"
                " num_qubits=2, num_clbits=0, params=[]), qubits=(<Qubit register=(2,"
                " \"q\"), index=0>, <Qubit register=(2, \"q\"), index=1>), clbits=())]"
            ),
        ),
    ],
)
def test_to_other_language_qiskit(
    circuit: QCircuit, result_type: type, result_repr: str
):
    converted_circuit = circuit.to_other_language(Language.QISKIT)
    assert type(converted_circuit) == result_type
    assert repr(converted_circuit.data) == result_repr


def _circuit_with_intermediate_measurement() -> QCircuit:
    return QCircuit([X(0), BasisMeasure([0], [0], shots=1)]) + QCircuit([X(0)])


@pytest.fixture
def list_braket_circuit() -> list[tuple[QCircuit, type, str]]:
    from braket.circuits import Circuit as BraketCircuit

    return [
        (
            QCircuit([CNOT(0, 1), Depolarizing(0.5, [0, 1])]),
            BraketCircuit,
            ("""\
T  : │         0         │
            ┌───────────┐ 
q0 : ───●───┤ DEPO(0.5) ├─
        │   └───────────┘ 
      ┌─┴─┐ ┌───────────┐ 
q1 : ─┤ X ├─┤ DEPO(0.5) ├─
      └───┘ └───────────┘ 
T  : │         0         │"""),
        ),
        (
            QCircuit([CNOT(0, 1), Depolarizing(0.5, [0, 1], dimension=2)]),
            BraketCircuit,
            ("""\
T  : │         0         │
            ┌───────────┐ 
q0 : ───●───┤ DEPO(0.5) ├─
        │   └─────┬─────┘ 
      ┌─┴─┐ ┌─────┴─────┐ 
q1 : ─┤ X ├─┤ DEPO(0.5) ├─
      └───┘ └───────────┘ 
T  : │         0         │"""),
        ),
        (
            QCircuit(
                [CNOT(0, 1), Depolarizing(0.5, [0, 1], dimension=2, gates=[CNOT])]
            ),
            BraketCircuit,
            ("""\
T  : │         0         │
            ┌───────────┐ 
q0 : ───●───┤ DEPO(0.5) ├─
        │   └─────┬─────┘ 
      ┌─┴─┐ ┌─────┴─────┐ 
q1 : ─┤ X ├─┤ DEPO(0.5) ├─
      └───┘ └───────────┘ 
T  : │         0         │"""),
        ),
    ]


@pytest.mark.provider("braket")
def test_to_other_language_braket(
    list_braket_circuit: list[tuple[QCircuit, type, str]],
):
    for circuit, result_type, result_repr in list_braket_circuit:
        converted_circuit = circuit.to_other_language(Language.BRAKET)
        assert type(converted_circuit) == result_type
        assert str(converted_circuit) == result_repr


def _create_large_circuits_for_tests() -> tuple[QiskitCircuit, QiskitCircuit]:
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.library import RC3XGate, RZZGate

    qreg_q = QuantumRegister(4, 'q')
    creg_c = ClassicalRegister(4, 'c')
    circuit = QiskitCircuit(qreg_q, creg_c)

    circuit.sxdg(qreg_q[0])
    circuit.sx(qreg_q[1])
    circuit.sdg(qreg_q[2])
    circuit.s(qreg_q[3])
    circuit.append(RC3XGate(), [qreg_q[0], qreg_q[1], qreg_q[2], qreg_q[3]])
    circuit.z(qreg_q[0])
    circuit.s(qreg_q[1])
    circuit.rxx(np.pi / 2, qreg_q[2], qreg_q[3])
    circuit.id(qreg_q[2])
    circuit.rx(np.pi / 2, qreg_q[0])
    circuit.rz(np.pi / 2, qreg_q[1])
    circuit.p(np.pi / 2, qreg_q[0])
    circuit.rzz(np.pi / 2, qreg_q[2], qreg_q[3])
    circuit.rzz(np.pi / 2, qreg_q[1], qreg_q[2])
    circuit.rxx(np.pi / 2, qreg_q[0], qreg_q[1])
    circuit.append(RC3XGate(), [qreg_q[0], qreg_q[1], qreg_q[2], qreg_q[3]])
    circuit.rccx(qreg_q[1], qreg_q[2], qreg_q[3])
    circuit.ccx(qreg_q[0], qreg_q[1], qreg_q[2])
    circuit.swap(qreg_q[0], qreg_q[1])
    circuit.cx(qreg_q[2], qreg_q[3])
    circuit.x(qreg_q[1])
    circuit.h(qreg_q[0])
    circuit.id(qreg_q[2])
    circuit.id(qreg_q[3])

    circuit_2 = QiskitCircuit(qreg_q, creg_c)
    with circuit_2.if_test((creg_c, 0)):
        circuit_2.append(RZZGate(np.pi / 2), [qreg_q[1], qreg_q[2]])

    return circuit, circuit_2


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "circuit, expected_output",
    [
        (random_qiskit_circuit(2, 5), None),
        (random_qiskit_circuit(5, 5), None),
        (random_qiskit_circuit(10, 5), None),
        (_create_large_circuits_for_tests()[0], None),
        (_create_large_circuits_for_tests()[1], "\"If\" instructions aren't handled"),
    ],
)
def test_from_qiskit(circuit: QiskitCircuit, expected_output: Optional[str]):
    from qiskit.quantum_info import Operator

    if not isinstance(expected_output, str):
        qcircuit = QCircuit.from_other_language(circuit)
        assert Operator(circuit).equiv(
            Operator(qcircuit.to_other_language(Language.QISKIT))
        )
    else:
        with pytest.raises(ValueError, match=expected_output):
            QCircuit.from_other_language(circuit)


@pytest.mark.parametrize(
    "circuit, expected_output",
    [
        (
            "OPENQASM 2.0;\nqreg q[2];\nh q[0];\ncx q[0],q[1];",
            QCircuit([H(0), CNOT(0, 1)]),
        ),
        (
            "// Generated from Cirq v1.3.0\n\nOPENQASM 2.0;\n\n// Qubits: [q0, q1]\nqreg q[2];\nh q[0];\ncx q[0],q[1];",
            QCircuit([H(0), CNOT(0, 1)]),
        ),
        (
            """OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[4];
            creg c[4];
            z q[0];
            s q[1];
            id q[2];
            rxx(pi/2) q[2], q[3];
            rzz(pi/2) q[0], q[1];
            rx(pi/2) q[0];
            rccx q[1], q[2], q[3];
            p(pi/2) q[0];
            rz(pi/2) q[1];
            tdg q[2];
            ccx q[0], q[1], q[2];
            swap q[0], q[1];
            cx q[2], q[3];
            x q[1];
            h q[0];
            id q[2];
            id q[3];""",
            QCircuit(
                [
                    Z(0),
                    S(1),
                    Id(2),
                    H(2),
                    H(3),
                    CNOT(2, 3),
                    Rz(np.pi / 2, 3),
                    CNOT(2, 3),
                    H(3),
                    H(2),
                    CNOT(0, 1),
                    Rz(np.pi / 2, 1),
                    CNOT(0, 1),
                    Rx(np.pi / 2, 0),
                    U(np.pi / 2, 0, np.pi, 3),
                    U(0, 0, np.pi / 4, 3),
                    CNOT(2, 3),
                    U(0, 0, -np.pi / 4, 3),
                    CNOT(1, 3),
                    U(0, 0, np.pi / 4, 3),
                    CNOT(2, 3),
                    U(0, 0, -np.pi / 4, 3),
                    U(np.pi / 2, 0, np.pi, 3),
                    P(np.pi / 2, 0),
                    Rz(np.pi / 2, 1),
                    P(-np.pi / 4, 2),
                    TOF([0, 1], 2),
                    SWAP(0, 1),
                    CNOT(2, 3),
                    X(1),
                    H(0),
                    Id(2),
                    Id(3),
                ]
            ),
        ),
        (
            "OPENQASM 3.0;include \"stdgates.inc\";qubit[2] q;h q[0];cx q[0], q[1];",
            QCircuit([H(0), CNOT(0, 1)]),
        ),
        (
            "//Generated with Qiskit\n\nOPENQASM 3.0;include \"stdgates.inc\";\n//Qubits\nqubit[2] q;h q[0];cx q[0], q[1];",
            QCircuit([H(0), CNOT(0, 1)]),
        ),
    ],
)
def test_from_qasm(circuit: str, expected_output: QCircuit):
    qcircuit = QCircuit.from_other_language(circuit)
    assert matrix_eq(qcircuit.to_matrix(), expected_output.to_matrix())


@pytest.fixture
def list_random_cirq_circuit() -> list["cirq_Circuit"]:
    from cirq.testing.random_circuit import random_circuit as random_cirq_circuit

    return [
        random_cirq_circuit(2, 5, 0.5),
        random_cirq_circuit(10, 5, 0.5),
    ]


@pytest.mark.provider("cirq")
def test_from_cirq(list_random_cirq_circuit: list[cirq_Circuit]):
    from cirq.protocols.unitary_protocol import unitary

    for circuit in list_random_cirq_circuit:
        qcircuit = QCircuit.from_other_language(circuit)
        cirq_circuit = qcircuit.to_other_language(Language.CIRQ)
        assert matrix_eq(unitary(cirq_circuit), unitary(circuit))


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "circuit",
    [
        QCircuit([H(0), CNOT(0, 1)]),
        random_circuit(None, 2, use_all_qubits=True),
        random_circuit(None, 10, use_all_qubits=True),
    ],
)
def test_from_braket(circuit: QCircuit):
    circ_to_test = circuit.to_other_language(Language.BRAKET)
    qcircuit = QCircuit.from_other_language(circ_to_test)
    assert matrix_eq(qcircuit.to_matrix(), circuit.to_matrix())


@pytest.mark.provider("myqlm")
@pytest.mark.parametrize(
    "circuit",
    [
        QCircuit([H(0), CNOT(0, 1)]),
        random_circuit(None, 2),
        random_circuit(None, 10),
    ],
)
def test_from_myqlm(circuit: QCircuit):
    circ_to_test = circuit.to_other_language(Language.MY_QLM)
    qcircuit = QCircuit.from_other_language(circ_to_test)
    assert matrix_eq(qcircuit.to_matrix(), circuit.to_matrix())


@pytest.mark.provider("qiskit")
def test_from_other_language_qiskit_circuits(
    list_qiskit_funky_circuits: list[QiskitCircuit],
):
    for qiskit_circuit in list_qiskit_funky_circuits:
        QCircuit.from_other_language(qiskit_circuit)


@pytest.mark.provider("braket")
def test_from_other_language_braket_circuits(
    list_braket_funky_circuits: list["BraketCircuit"],
):
    for i in range(len(list_braket_funky_circuits)):
        if i == 0:
            with pytest.raises(
                ValueError,
                match="Gates not defined/handled at the time of usage: ccry, ccry",
            ):
                QCircuit.from_other_language(list_braket_funky_circuits[i])
        elif i == 6:
            with pytest.raises(
                ValueError,
                match="Gates not defined/handled at the time of usage: pswap, pswap",
            ):
                QCircuit.from_other_language(list_braket_funky_circuits[i])
        else:
            QCircuit.from_other_language(list_braket_funky_circuits[i])


@pytest.mark.provider("cirq")
def test_from_other_language_cirq_circuits(
    list_cirq_funky_circuits: list[cirq_Circuit],
):
    for circ in list_cirq_funky_circuits:
        QCircuit.from_other_language(circ)


@pytest.mark.provider("myqlm")
def test_from_other_language_myqlm_circuits(
    list_myqlm_funky_circuits: list[myQLM_Circuit],
):
    for circ in list_myqlm_funky_circuits:
        QCircuit.from_other_language(circ)


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "circuit, expected_str",
    [
        (
            QCircuit(
                [H(i) for i in range(3)]
                + [
                    PhaseDamping(0.32, list(range(3))),
                    PhaseDamping(0.45, [0, 1]),
                ]
            ),
            "[PhaseDamping(0.32, [0]), PhaseDamping(0.45, [0]), PhaseDamping(0.32, [1]), PhaseDamping(0.45, [1]), PhaseDamping(0.32, [2])]",
        )
    ],
)
def test_from_other_language_noise_braket(circuit: QCircuit, expected_str: str):
    braket_circuit = circuit.to_other_language(Language.BRAKET)
    qc = QCircuit.from_other_language(braket_circuit)

    assert str(qc.noises) == expected_str


@pytest.mark.parametrize(
    "circuit, printed_result_filename",
    [(QCircuit([X(0), CNOT(0, 1), BasisMeasure([0, 1], shots=100)]), "all")],
)
def test_to_qasm_2(circuit: QCircuit, printed_result_filename: str):
    with open(
        f"tests/core/test_circuit/{printed_result_filename}.qasm2",
        "r",
        encoding="utf-8",
    ) as f:
        qasm2 = circuit.to_other_language(Language.QASM2)
        assert isinstance(qasm2, str)
        assert qasm2 == f.read()


@pytest.mark.parametrize(
    "circuit, printed_result_filename",
    [
        (QCircuit([X(0), CNOT(0, 1), BasisMeasure([0, 1], shots=100)]), "all"),
        (
            QCircuit(
                [
                    T(0),
                    CNOT(0, 1),
                    X(0),
                    H(1),
                    Z(2),
                    CZ(2, 1),
                    SWAP(2, 0),
                    CNOT(0, 2),
                    Ry(3.14 / 2, 2),
                    S(1),
                    H(3),
                    CNOT(1, 2),
                    Rx(3.14, 1),
                    CNOT(3, 0),
                    Rz(3.14, 0),
                    BasisMeasure([0, 1, 2, 3], shots=2000),
                ]
            ),
            "lot_of_gates",
        ),
    ],
)
def test_to_qasm_3(circuit: QCircuit, printed_result_filename: str):
    with open(
        f"tests/core/test_circuit/{printed_result_filename}.qasm3",
        "r",
        encoding="utf-8",
    ) as f:
        qasm3 = circuit.to_other_language(Language.QASM3)
        assert isinstance(qasm3, str)
        assert qasm3.strip() == f.read().strip()


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "measure",
    [BasisMeasure(), ExpectationMeasure(Observable(1 * pI @ pZ + 1 * pI @ pI))],
)
def test_measure_no_target_qiskit(measure: Measure):
    exec_measure_no_target(measure, IBMDevice.AER_SIMULATOR)


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "measure",
    [BasisMeasure(), ExpectationMeasure(Observable(1 * pI @ pZ + 1 * pI @ pI))],
)
def test_measure_no_target_braket(measure: Measure):
    exec_measure_no_target(measure, AWSDevice.BRAKET_LOCAL_SIMULATOR)


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "measure",
    [BasisMeasure(), ExpectationMeasure(Observable(1 * pI @ pZ + 1 * pI @ pI))],
)
def test_measure_no_target_cirq(measure: Measure):
    exec_measure_no_target(measure, GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)


@pytest.mark.provider("myqlm")
@pytest.mark.parametrize(
    "measure",
    [BasisMeasure(), ExpectationMeasure(Observable(1 * pI @ pZ + 1 * pI @ pI))],
)
def test_measure_no_target_myqlm(measure: Measure):
    exec_measure_no_target(measure, ATOSDevice.MYQLM_CLINALG)


def exec_measure_no_target(measure: Measure, device: AvailableDevice):
    circuit = QCircuit(2)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    circuit.add(measure)

    if isinstance(measure, ExpectationMeasure):
        isinstance(run(circuit, device).expectation_values, float)
    else:
        assert (
            run(
                circuit, device
            ).job.measure.nb_qubits  # pyright: ignore[reportOptionalMemberAccess]
            == circuit.nb_qubits
        )


@pytest.mark.parametrize(
    "component",
    [
        Depolarizing(0.3),
        BitFlip(0.05),
        AmplitudeDamping(0.2),
        Barrier(),
        BasisMeasure(),
    ],
)
def test_instruction_no_target(component: Instruction | NoiseModel):
    circuit = QCircuit(2)
    circuit.add(component)

    qubits = list(range(circuit.nb_qubits))
    for instruction in circuit.instructions:
        assert qubits == instruction.targets
    for noise in circuit.noises:
        assert qubits == noise.targets

    circuit.nb_qubits += 1
    qubits = list(range(circuit.nb_qubits))
    for instruction in circuit.instructions:
        assert qubits == instruction.targets
    for noise in circuit.noises:
        assert qubits == noise.targets


@pytest.mark.parametrize(
    "circuit, expected_matrix",
    [
        (QCircuit([H(0)]), H(0).to_matrix()),
        (QCircuit([CNOT(0, 1)]), CNOT(0, 1).to_matrix()),
        (
            QCircuit([H(0), CNOT(0, 1)]),
            np.dot(
                CNOT(0, 1).to_matrix(), np.kron(H(0).to_matrix(), Id(0).to_matrix())
            ),
        ),
        (QCircuit([Id(0)]), Id(0).to_matrix()),
        (QCircuit([SWAP(0, 1)]), SWAP(0, 1).to_matrix()),
        (QCircuit([]), np.array([[1]])),
        (
            QCircuit([Rz(np.pi / 4, 0)]),
            Rz(np.pi / 4, 0).to_matrix(),
        ),
        (
            QCircuit([Ry(np.pi / 2, 0)]),
            Ry(np.pi / 2, 0).to_matrix(),
        ),
        (
            QCircuit([TOF([0, 1], 2)]),
            TOF([0, 1], 2).to_matrix(),
        ),
        (
            QCircuit([TOF([0, 2], 1)]),
            TOF([0, 2], 1).to_matrix(),
        ),
    ],
)
def test_to_matrix(circuit: QCircuit, expected_matrix: Matrix):
    matrix_eq(circuit.to_matrix(), expected_matrix)


def test_to_matrix_random():
    gates = [gate for gate in NATIVE_GATES if issubclass(gate, SingleQubitGate)]
    for _ in range(10):
        qcircuit = random_circuit(gates, nb_qubits=4)
        expected_matrix = compute_expected_matrix(qcircuit)
        matrix_eq(qcircuit.to_matrix(), expected_matrix)


def test_to_matrix_gphase():
    gates = [gate for gate in NATIVE_GATES if issubclass(gate, SingleQubitGate)]
    for _ in range(10):
        qcircuit = random_circuit(gates, nb_qubits=4)
        qcircuit.input_g_phase = random.random()
        expected_matrix = compute_expected_matrix(qcircuit)
        assert matrix_eq(
            qcircuit.to_matrix(), expected_matrix * np.exp(1j * qcircuit.input_g_phase)
        )


@pytest.mark.parametrize(
    "circuit, expected_inverse",
    [
        (
            QCircuit([H(0), CNOT(0, 1)]),
            QCircuit([CNOT(0, 1), H(0)]),
        ),
        (
            QCircuit([S(0), CZ(0, 1), H(1), Ry(4.56, 1)]),
            QCircuit(
                [
                    Ry(4.56, 1),
                    H(1),
                    CZ(0, 1),
                    S(0),
                ]
            ),
        ),
        (
            QCircuit([S(0), CZ(0, 1), H(1), BasisMeasure([0, 1, 2, 3], shots=2000)]),
            QCircuit(
                [
                    H(1),
                    CZ(0, 1),
                    S(0),
                    BasisMeasure([0, 1, 2, 3], shots=2000),
                ]
            ),
        ),
        (
            QCircuit([S(0), CRk(2, 1, 2), Barrier(), H(1), Ry(4.56, 1)]),
            QCircuit(
                [
                    Ry(4.56, 1),
                    H(1),
                    Barrier(),
                    CRk(2, 1, 2),
                    S(0),
                ]
            ),
        ),
    ],
)
def test_inverse(circuit: QCircuit, expected_inverse: QCircuit):
    if any(not isinstance(inst, (Gate, Barrier)) for inst in circuit.instructions):
        with pytest.warns(NonReversibleWarning):
            inverse_circuit = circuit.inverse()
    else:
        inverse_circuit = circuit.inverse()
    for inverse_inst, expected_inst in zip(
        inverse_circuit.instructions,
        expected_inverse.instructions,
    ):
        if isinstance(expected_inst, Gate) and isinstance(inverse_inst, Gate):
            assert matrix_eq(
                expected_inst.to_matrix().transpose().conjugate(),
                inverse_inst.to_matrix(),
            ), f"Expected {repr(expected_inst)}, but got {repr(inverse_inst)}"
        else:
            assert (
                expected_inst == inverse_inst
            ), f"Expected {repr(expected_inst)}, but got {repr(inverse_inst)}"


def test_inverse_random():
    for _ in range(10):
        qcircuit = random_circuit(nb_qubits=4)
        inverse_circuit = qcircuit.inverse()
        for inverse_inst, expected_inst in zip(
            inverse_circuit.instructions,
            reversed(qcircuit.instructions),
        ):
            if isinstance(expected_inst, Gate) and isinstance(inverse_inst, Gate):
                assert matrix_eq(
                    expected_inst.to_matrix().transpose().conjugate(),
                    inverse_inst.to_matrix(),
                ), f"Expected {repr(expected_inst)}, but got {repr(inverse_inst)}"
            else:
                assert expected_inst == inverse_inst


@pytest.mark.parametrize(
    "circuit, expected_qubits",
    [
        (QCircuit(), 0),
        (QCircuit([H(0)]), 1),
        (QCircuit([H(1)]), 2),
        (QCircuit([S(0), CZ(0, 2), H(1), Ry(4.56, 1)]), 3),
        (QCircuit([S(0), CZ(0, 1), H(3)]), 4),
        (
            QCircuit([S(0), CRk(2, 1, 2), Barrier(), H(1), Ry(4.56, 1)]),
            3,
        ),
    ],
)
def test_qubits_dynamic_circuit(circuit: QCircuit, expected_qubits: int):
    assert circuit.nb_qubits == expected_qubits
    circuit.add(H(expected_qubits))
    assert circuit.nb_qubits == expected_qubits + 1


@pytest.mark.parametrize(
    "circuit, expected_qubits",
    [
        (QCircuit(0), 0),
        (QCircuit([H(0)], nb_qubits=1), 1),
        (QCircuit([H(1)], nb_qubits=2), 2),
        (QCircuit([S(0), CZ(0, 2), H(1), Ry(4.56, 1)], nb_qubits=3), 3),
        (
            QCircuit(
                [S(0), CZ(0, 1), H(1), BasisMeasure([0, 1, 2, 3], shots=2000)],
                nb_qubits=4,
            ),
            4,
        ),
        (
            QCircuit(
                [S(0), CRk(2, 1, 2), Barrier(), H(1), Ry(4.56, 1), BasisMeasure()],
                nb_qubits=3,
            ),
            3,
        ),
    ],
)
def test_qubits_not_dynamic_circuit(circuit: QCircuit, expected_qubits: int):
    assert circuit.nb_qubits == expected_qubits
    with pytest.raises(NumberQubitsError):
        circuit.add(H(expected_qubits))


@pytest.mark.parametrize(
    "circuit, expected_qubits",
    [
        (QCircuit(), 0),
        (QCircuit([H(1)]), 2),
        (QCircuit([S(0), CZ(0, 2), H(1), Ry(4.56, 1)]), 3),
        (QCircuit([S(0), CZ(0, 1), H(1), BasisMeasure([0, 1, 2, 3], shots=2000)]), 4),
        (
            QCircuit(
                [S(0), CRk(2, 1, 2), Barrier(), H(1), Ry(4.56, 1), BasisMeasure()]
            ),
            3,
        ),
    ],
)
def test_qubits_dynamic_to_not_dynamic_circuit(circuit: QCircuit, expected_qubits: int):
    assert circuit.nb_qubits == expected_qubits
    circuit.nb_qubits = expected_qubits
    with pytest.raises(NumberQubitsError):
        circuit.add(H(expected_qubits))


@pytest.mark.parametrize(
    "circuit, expected_cbits",
    [
        (QCircuit(), 0),
        (QCircuit([BasisMeasure([0], [0], shots=2000)]), 1),
        (QCircuit([BasisMeasure([0, 1], [0, 1], shots=2000)]), 2),
        (
            QCircuit(
                [
                    BasisMeasure([0], [0], shots=2000),
                    BasisMeasure([1, 2], [1, 2], shots=2000),
                ]
            ),
            3,
        ),
        (
            QCircuit(
                [
                    BasisMeasure([0], [0], shots=2000),
                    BasisMeasure([0, 1], [0, 1], shots=2000),
                ]
            ),
            2,
        ),
        (
            QCircuit([BasisMeasure([0, 1, 2, 3], [0, 1, 2, 3], shots=2000)]),
            4,
        ),
        (
            QCircuit([BasisMeasure()], nb_qubits=3),
            3,
        ),
    ],
)
def test_cbits_dynamic_circuit(circuit: QCircuit, expected_cbits: int):
    assert circuit.nb_qubits == expected_cbits
    circuit.add(BasisMeasure([0], [expected_cbits]))
    assert circuit.nb_cbits == expected_cbits + 1


@pytest.mark.parametrize(
    "circuit, expected_cbits",
    [
        (QCircuit(nb_cbits=0), 0),
        (QCircuit([BasisMeasure([0], [0], shots=2000)], nb_cbits=1), 1),
        (QCircuit([BasisMeasure([0, 1], [0, 1], shots=2000)], nb_cbits=2), 2),
        (
            QCircuit(
                [
                    BasisMeasure([0], [0], shots=2000),
                    BasisMeasure([1, 2], [1, 2], shots=2000),
                ],
                nb_cbits=3,
            ),
            3,
        ),
        (
            QCircuit(
                [
                    BasisMeasure([0], [0], shots=2000),
                    BasisMeasure([0, 1], [0, 1], shots=2000),
                ],
                nb_cbits=2,
            ),
            2,
        ),
        (
            QCircuit(
                [BasisMeasure([0, 1, 2, 3], [0, 1, 2, 3], shots=2000)],
                nb_cbits=4,
            ),
            4,
        ),
        (
            QCircuit(
                [BasisMeasure()],
                nb_cbits=3,
            ),
            3,
        ),
    ],
)
def test_cbits_undersized_static_circuit(circuit: QCircuit, expected_cbits: int):
    assert circuit.nb_cbits == expected_cbits
    with pytest.raises(ValueError):
        circuit.add(BasisMeasure([expected_cbits], [expected_cbits]))


@pytest.mark.parametrize(
    "circuit, expected_cbits",
    [
        (QCircuit(), 0),
        (QCircuit([BasisMeasure([0], [0], shots=2000)]), 1),
        (QCircuit([BasisMeasure([0, 1], [0, 1], shots=2000)]), 2),
        (
            QCircuit(
                [
                    BasisMeasure([0], [0], shots=2000),
                    BasisMeasure([1, 2], [1, 2], shots=2000),
                ]
            ),
            3,
        ),
        (
            QCircuit(
                [
                    BasisMeasure([0], [0], shots=2000),
                    BasisMeasure([0, 1], [0, 1], shots=2000),
                ]
            ),
            2,
        ),
        (
            QCircuit([BasisMeasure([0, 1, 2, 3], [0, 1, 2, 3], shots=2000)]),
            4,
        ),
        (
            QCircuit([BasisMeasure()], nb_qubits=3),
            3,
        ),
    ],
)
def test_cbits_dynamic_toggled_off_undersized_circuit(
    circuit: QCircuit, expected_cbits: int
):
    assert circuit.nb_qubits == expected_cbits
    circuit.nb_qubits = expected_cbits
    with pytest.raises(ValueError):
        circuit.add(BasisMeasure([expected_cbits], [expected_cbits]))


@pytest.mark.provider("cirq")
@pytest.mark.parametrize("size", list(range(1, 6)))
def test_cirq_custom_gate_transpilation(size: int):
    from mpqp.tools import rand_unitary_matrix

    m = rand_unitary_matrix(2**size)
    targets = list(range(size))

    c = QCircuit([CustomGate(m, targets)])
    cc = c.to_other_language(Language.CIRQ)
    ccc = QCircuit.from_other_language(cc)
    assert matrix_eq(m, ccc.to_matrix())


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
def test_translation_global_phase_and_unused_qubits(language: Language):
    circuit = QCircuit([X(0)], nb_qubits=3)
    circuit.input_g_phase = 0.37
    original = deepcopy(circuit)
    expected = np.exp(0.37j) * np.kron(X(0).to_canonical_matrix(), np.eye(4))
    np.testing.assert_allclose(
        reference_unitary(circuit), expected, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        translated_unitary(circuit, language), expected, atol=1e-10, rtol=1e-10
    )
    assert circuit == original


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
@pytest.mark.parametrize('skip_pre_measure', [False, True])
def test_translation_dynamic_basis_change(language: Language, skip_pre_measure: bool):
    from mpqp import HadamardBasis

    circuit = QCircuit(
        [H(2), H(0), BasisMeasure([2, 0], shots=16, basis=HadamardBasis())], nb_qubits=3
    )
    original = deepcopy(circuit)
    np.testing.assert_allclose(
        translated_unitary(circuit, language, skip_pre_measure=skip_pre_measure),
        reference_unitary(circuit, include_pre_measure=not skip_pre_measure),
        atol=1e-10,
        rtol=1e-10,
    )
    assert circuit == original


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
def test_translation_empty_circuit_with_declared_qubits(language: Language):
    np.testing.assert_allclose(
        translated_unitary(QCircuit(3), language), np.eye(8), atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
def test_translation_barrier_preserves_quantum_state(language: Language):
    circuit = QCircuit([H(0), Barrier(), CNOT(0, 1)])
    np.testing.assert_allclose(
        translated_unitary(circuit, language),
        reference_unitary(circuit),
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.provider('mimiq')
def test_mimiq_native_translation_and_zero_shots():
    import mimiqcircuits as mc

    from mpqp.gates import Rxx

    circuit = QCircuit([Rxx(0.3, 2, 0), BasisMeasure(shots=0)], nb_qubits=4)
    translated = circuit.to_other_language(Language.MIMIQ, skip_measurements=True)
    assert isinstance(next(iter(translated)).operation, mc.GateRXX)
    assert translated.num_qubits() == 4
    assert not any(isinstance(i.operation, mc.Measure) for i in translated)
    assert isinstance(circuit.to_other_language(Language.MIMIQ), mc.Circuit)


@pytest.mark.provider('mimiq')
def test_mimiq_translation_rejects_zero_qubits():
    with pytest.raises(ValueError, match='at least one qubit'):
        QCircuit(0).to_other_language(Language.MIMIQ)


@pytest.mark.provider('mimiq')
@pytest.mark.parametrize('skip_pre_measure', [False, True])
def test_mimiq_translation_can_omit_expectation_measurement(skip_pre_measure: bool):
    import mimiqcircuits as mc

    from tests._translation import mimiq_circuit_unitary

    measurement = ExpectationMeasure(Observable([1.0, -1.0, -1.0, 1.0]), [1, 0])
    circuit = QCircuit([H(0), measurement])
    original = deepcopy(circuit)
    translated = circuit.to_other_language(
        Language.MIMIQ,
        skip_measurements=True,
        skip_pre_measure=skip_pre_measure,
    )
    expected = QCircuit([H(0)] if skip_pre_measure else [H(0), SWAP(0, 1)], nb_qubits=2)

    np.testing.assert_allclose(
        mimiq_circuit_unitary(translated, 2),
        reference_unitary(expected),
        atol=1e-12,
        rtol=1e-12,
    )
    assert not any(isinstance(i.operation, mc.Measure) for i in translated)
    assert circuit == original


@pytest.mark.provider('mimiq')
def test_mimiq_translation_rejects_unskipped_expectation_measurement():
    circuit = QCircuit([H(0), ExpectationMeasure(Observable([1.0, -1.0]))])
    with pytest.raises(NotImplementedError, match='BasisMeasure only'):
        circuit.to_other_language(Language.MIMIQ)


@pytest.mark.provider('mimiq')
@pytest.mark.parametrize('target_bit', [None, 0, 3])
@pytest.mark.parametrize('skip_measurements', [False, True])
def test_mimiq_translation_preserves_classical_width(
    target_bit: Optional[int], skip_measurements: bool
):
    import mimiqcircuits as mc

    circuit = QCircuit([H(0)], nb_cbits=4)
    if target_bit is not None:
        circuit.add(BasisMeasure([0], [target_bit], shots=16))
    original = deepcopy(circuit)
    translated = circuit.to_other_language(
        Language.MIMIQ, skip_measurements=skip_measurements
    )
    assert translated.num_bits() == 4
    measurements = [i for i in translated if isinstance(i.operation, mc.Measure)]
    expected_targets = (
        [] if skip_measurements or target_bit is None else [((0,), (target_bit,))]
    )
    assert [(i.qubits, i.bits) for i in measurements] == expected_targets
    measured_bits = {bit for i in measurements for bit in i.bits}
    assert all(
        measured_bits.isdisjoint(i.bits)
        for i in translated
        if not isinstance(i.operation, mc.Measure)
    )
    assert circuit == original


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
def test_translation_keeps_measurements_terminal(language: Language):
    flags = translation_measurement_flags(
        _circuit_with_intermediate_measurement(), language
    )
    assert sum(flags) == 1
    assert flags[-1]
    assert not any(flags[:-1])


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
def test_translation_can_omit_measurements(language: Language):
    flags = translation_measurement_flags(
        _circuit_with_intermediate_measurement(), language, skip_measurements=True
    )
    assert flags
    assert not any(flags)


@pytest.mark.provider("qiskit")
@pytest.mark.skipif(
    "--long-local" not in sys.argv and "--long" not in sys.argv,
    reason="LaTeX rendering requires the local document tools",
)
def test_display_latex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from PIL import Image

    monkeypatch.chdir(tmp_path)
    circuit = QCircuit([H(0), CNOT(0, 1), BasisMeasure()])
    try:
        image = circuit.display("latex")
    except Exception:
        error_log = tmp_path / "latex_error.log"
        if error_log.is_file():
            print(error_log.read_text(encoding="utf-8", errors="replace"))
        raise

    assert isinstance(image, Image.Image)
    with image:
        assert image.width > 0
        assert image.height > 0
