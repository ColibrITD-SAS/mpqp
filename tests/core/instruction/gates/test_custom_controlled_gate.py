from typing import Any, Type

import numpy as np
import pytest
from numpy import array  # pyright: ignore[reportUnusedImport]

from mpqp.core.circuit import QCircuit
from mpqp.core.languages import Language
from mpqp.gates import *
from mpqp.tools.maths import closest_unitary, rand_unitary_matrix
from tests._translation import (
    NATIVE_LANGUAGES,
    assert_gate_translation,
    assert_mimiq_gate_matrix,
    assert_unitary_equivalent,
    reference_unitary,
)

CONTROLLED_TRANSLATION_GATES = [
    CustomControlledGate([0, 2], X(1)),
    CustomControlledGate([0, 1], X(2)),
    CustomControlledGate([1, 2], X(0)),
    CustomControlledGate(2, CustomGate(np.diag([1, 1j]), [0])),
    CustomControlledGate(
        [1], CustomGate(closest_unitary(rand_unitary_matrix(4)), [0, 2])
    ),
    CustomControlledGate(
        [2], CustomGate(closest_unitary(rand_unitary_matrix(4)), [0, 1])
    ),
    CustomControlledGate(
        [0], CustomGate(closest_unitary(rand_unitary_matrix(4)), [1, 2])
    ),
    CustomControlledGate(
        [1], CustomGate(closest_unitary(rand_unitary_matrix(8)), [0, 2, 3])
    ),
]


@pytest.mark.parametrize(
    "gate",
    [
        (CustomControlledGate([0, 1], CustomGate(np.array([[1, 0], [0, -1]]), 2))),
        (CustomControlledGate([0], CustomGate(np.array([[1, 0], [0, -1]]), 2))),
        (CustomControlledGate(0, Z(2))),
        (CustomControlledGate(1, Rz(np.pi, 2))),
        (CustomControlledGate(1, SWAP(0, 2))),
    ],
)
def test_gate_repr(gate: CustomControlledGate) -> None:
    assert gate == eval(gate.__repr__())


@pytest.mark.parametrize(
    "gate",
    [CustomControlledGate(3, TOF([0, 1], 2)), CustomControlledGate(3, CNOT(0, 1))],
)
def test_controlled_gate_repr(gate: CustomControlledGate) -> None:
    assert isinstance(gate.non_controlled_gate, X)


@pytest.mark.parametrize(
    "gate, args",
    [
        (CNOT, (-1, 0)),
        (TOF, ([1, -1], 0)),
        (CustomControlledGate, (-10, Z(0))),
        (CustomControlledGate, ([0, 1, -3], S(2))),
    ],
)
def test_negative_indices(gate: Type[Gate], args: tuple[Any]):
    with pytest.raises(ValueError):
        gate(*args)


@pytest.mark.parametrize(
    "gate, expected",
    [
        (CustomControlledGate(0, Y(1)), CustomControlledGate(0, Y(1))),
        (CustomControlledGate(1, Ry(np.pi, 0)), CustomControlledGate(1, Ry(-np.pi, 0))),
        (
            CustomControlledGate(2, CustomGate(S(0).to_matrix(), [0])),
            CustomControlledGate(2, CustomGate(S_dagger(0).to_matrix(), [0])),
        ),
    ],
)
def test_inverse(gate: CustomControlledGate, expected: CustomControlledGate):
    assert gate.inverse() == expected


def test_print_keeps_custom_gate_controls_visible():
    circuit = QCircuit(
        [CustomControlledGate([0, 2], CustomGate(np.diag([1, -1]), [1]))]
    )

    drawing = str(circuit)

    assert drawing.count("■") == 2
    assert "Unitary" in drawing


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
@pytest.mark.parametrize('gate', CONTROLLED_TRANSLATION_GATES)
def test_controlled_gate_forward_translation(
    gate: CustomControlledGate, language: Language
):
    assert_gate_translation(gate, language)


@pytest.mark.provider('mimiq')
@pytest.mark.parametrize(
    'gate',
    [
        CustomControlledGate([2, 0], Ry(0.7, 1)),
        CustomControlledGate([2, 0], CustomGate(np.diag([1, 1j]), [1])),
    ],
)
def test_mimiq_custom_controlled_gate_direct_conversion(gate: CustomControlledGate):
    assert_mimiq_gate_matrix(gate)


@pytest.mark.parametrize(
    'language',
    [
        pytest.param(
            Language.QISKIT, id='qiskit', marks=pytest.mark.provider('qiskit')
        ),
        pytest.param(Language.CIRQ, id='cirq', marks=pytest.mark.provider('cirq')),
        pytest.param(
            Language.BRAKET, id='braket', marks=pytest.mark.provider('braket')
        ),
        pytest.param(Language.QASM2, id='qasm2', marks=pytest.mark.provider('qasm2')),
        pytest.param(Language.QASM3, id='qasm3', marks=pytest.mark.provider('qasm3')),
    ],
)
@pytest.mark.parametrize('gate', CONTROLLED_TRANSLATION_GATES)
def test_controlled_gate_roundtrip(
    gate: CustomControlledGate, language: Language, request: pytest.FixtureRequest
):
    circuit = QCircuit([gate])
    converted = QCircuit.from_other_language(circuit.to_other_language(language))
    expected = reference_unitary(circuit)
    actual = reference_unitary(converted)
    # Verify target order and relative phases before classifying the separate
    # known Qiskit import problem with custom-gate definition phases.
    assert_unitary_equivalent(actual, expected)
    if language == Language.QISKIT and isinstance(gate.non_controlled_gate, CustomGate):
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason='Qiskit import through QASM drops custom-gate definition phase',
            )
        )
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)
