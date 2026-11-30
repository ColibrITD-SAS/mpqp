"""Native MIMIQ translation without execution or cloud authentication."""

from __future__ import annotations

import subprocess
import sys
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import NDArray
from sympy import symbols

from mpqp import BasisMeasure, HadamardBasis, Language, QCircuit
from mpqp.gates import *
from mpqp.tools.generics import classproperty
from mpqp.translation.mimiq import mpqp_to_mimiq

mc = pytest.importorskip('mimiqcircuits')
pytestmark = pytest.mark.provider('mimiq')

if TYPE_CHECKING:
    from mimiqcircuits import Gate as MimiqGate


def translated_matrix(circuit: QCircuit) -> NDArray[np.complex128]:
    translated = mpqp_to_mimiq(circuit, skip_measurements=True)
    width = circuit.nb_qubits
    dimension = 2**width
    matrix = np.eye(dimension, dtype=np.complex128)
    for instruction in translated:
        if not isinstance(instruction.operation, mc.Gate):
            continue
        targets = tuple(instruction.qubits)
        axes = targets + tuple(q for q in range(width) if q not in targets) + (width,)
        tensor = matrix.reshape((2,) * width + (dimension,)).transpose(axes)
        operation = instruction.operation
        raw_matrix = operation.matrix()
        gate = np.asarray(raw_matrix.tolist(), dtype=np.complex128)
        tensor = (gate @ tensor.reshape(2 ** len(targets), -1)).reshape(tensor.shape)
        matrix = tensor.transpose(np.argsort(axes)).reshape(dimension, dimension)
    return matrix


TRANSLATED_GATES = [
    X(0),
    Y(2),
    Z(1),
    H(0),
    S(1),
    S_dagger(2),
    T(0),
    P(0.3, 1),
    Rx(0.4, 2),
    Ry(-0.2, 0),
    Rz(0.8, 1),
    PRX(0.3, -0.5, 2),
    U(0.2, 0.4, -0.7, 0),
    Rk(3, 1),
    Rk_dagger(3, 1),
    Rxx(0.3, 2, 0),
    Ryy(0.7, 0, 2),
    Rzz(-0.6, 2, 1),
    CNOT(2, 0),
    CP(0.3, 2, 0),
    CZ(0, 2),
    SWAP(2, 0),
    TOF([2, 0], 1),
    CustomControlledGate([2, 0], Ry(0.7, 1)),
    CustomGate(np.array([[0, 1j], [1j, 0]]), [2]),
    Id(2),
    CRk(3, 2, 0),
    CRk_dagger(3, 0, 2),
    CustomControlledGate([2, 0], CustomGate(np.diag([1, 1j]), [1])),
]


@pytest.mark.parametrize("gate", TRANSLATED_GATES)
def test_translation_matches_circuit_matrix(gate: Gate):
    circuit = QCircuit([H(0), Ry(0.43, 1), Rx(0.27, 2), gate], nb_qubits=4)
    expected = circuit.to_matrix()[:, 0]
    original = deepcopy(circuit)
    actual = translated_matrix(circuit)[:, 0]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert circuit == original


@pytest.mark.parametrize("gate", TRANSLATED_GATES)
def test_direct_gate_conversion_matches_canonical_matrix(gate: Gate):
    original = deepcopy(gate)
    translated = gate.to_other_language(Language.MIMIQ)
    assert isinstance(translated, mc.Gate)
    actual = np.asarray(translated.matrix().tolist(), dtype=np.complex128)
    expected = np.asarray(gate.to_canonical_matrix(), dtype=np.complex128)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert gate == original


class InheritedH(H):
    pass


class InheritedXX(Rxx):
    pass


@pytest.mark.parametrize(
    'gate, native_type',
    [(InheritedH(0), mc.GateH), (InheritedXX(0.3, 2, 0), mc.GateRXX)],
)
def test_inherited_gate_equivalence_keeps_native_operation(
    gate: Gate, native_type: type[MimiqGate]
):
    translated = mpqp_to_mimiq(QCircuit([gate]))
    assert isinstance(next(iter(translated)).operation, native_type)
    np.testing.assert_allclose(
        translated_matrix(QCircuit([gate])), QCircuit([gate]).to_matrix(), atol=1e-12
    )


def test_gate_equivalence_override_is_used_by_circuit_translation():
    lookups: list[bool] = []

    class NativeH(H):
        @classproperty
        def mimiq_gate(cls) -> type[MimiqGate]:
            lookups.append(True)
            return mc.GateH

    translated = mpqp_to_mimiq(QCircuit([NativeH(0)]))
    assert isinstance(next(iter(translated)).operation, mc.GateH)
    assert lookups


def test_composed_gate_without_native_equivalence_is_decomposed():
    class DecomposedXX(Rxx):
        @classproperty
        def mimiq_gate(cls) -> type[MimiqGate]:
            raise NotImplementedError

    gate = DecomposedXX(0.37, 2, 0)
    circuit = QCircuit([gate])
    translated = mpqp_to_mimiq(circuit)
    assert not any(isinstance(item.operation, mc.GateRXX) for item in translated)
    np.testing.assert_allclose(
        translated_matrix(circuit), circuit.to_matrix(), atol=1e-12
    )


theta = symbols('theta')


@pytest.mark.parametrize(
    'gate, expected, value',
    [
        (Rx(theta, 0), Rx(0.37, 0), 0.37),
        (Rk(theta, 0), Rk(3, 0), 3),
        (Rk_dagger(theta, 0), Rk_dagger(3, 0), 3),
        (PRX(theta, -0.2, 0), PRX(0.37, -0.2, 0), 0.37),
        (U(theta, -0.2, 0.4, 0), U(0.37, -0.2, 0.4, 0), 0.37),
    ],
)
def test_symbolic_gate_conversion_preserves_parameters(
    gate: Gate, expected: Gate, value: float
):
    translated = gate.to_other_language(Language.MIMIQ)
    assert isinstance(translated, mc.Gate)
    evaluated = translated.evaluate({theta: value})
    np.testing.assert_allclose(
        np.asarray(evaluated.matrix().tolist(), dtype=np.complex128),
        np.asarray(expected.to_canonical_matrix(), dtype=np.complex128),
        atol=1e-12,
    )


def test_global_phase_and_unused_qubits():
    circuit = QCircuit([X(0)], nb_qubits=3)
    circuit.input_g_phase = 0.37
    expected = np.zeros(8, dtype=complex)
    expected[4] = np.exp(0.37j)
    np.testing.assert_allclose(translated_matrix(circuit)[:, 0], expected, atol=1e-12)
    assert circuit.input_g_phase == 0.37


def test_dynamic_basis_change_spans_the_circuit():
    circuit = QCircuit(
        [H(2), H(0), BasisMeasure([2, 0], shots=16, basis=HadamardBasis())], nb_qubits=3
    )
    original = deepcopy(circuit)
    expected = np.zeros(8, dtype=np.complex128)
    expected[[0, 2]] = 1 / np.sqrt(2)
    np.testing.assert_allclose(translated_matrix(circuit)[:, 0], expected, atol=1e-12)
    assert circuit == original


def test_native_translation_and_zero_shots():
    circuit = QCircuit([Rxx(0.3, 2, 0), BasisMeasure(shots=0)], nb_qubits=4)
    translated = mpqp_to_mimiq(circuit, skip_measurements=True)
    assert isinstance(next(iter(translated)).operation, mc.GateRXX)
    assert translated.num_qubits() == 4
    assert not any(isinstance(i.operation, mc.Measure) for i in translated)
    assert isinstance(circuit.to_other_language(Language.MIMIQ), mc.Circuit)


def test_empty_circuit_with_declared_qubits():
    np.testing.assert_array_equal(
        translated_matrix(QCircuit(3))[:, 0], np.eye(1, 8, 0)[0]
    )
    with pytest.raises(ValueError, match='at least one qubit'):
        mpqp_to_mimiq(QCircuit(0))


def test_barrier_preserves_quantum_state():
    from mpqp import Barrier

    circuit = QCircuit([H(0), Barrier(), CNOT(0, 1)])
    np.testing.assert_allclose(
        translated_matrix(circuit)[:, 0],
        np.array([1, 0, 0, 1]) / np.sqrt(2),
        atol=1e-12,
    )


def test_mpqp_import_does_not_load_optional_mimiq_sdks():
    script = """
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'mimiqcircuits', 'exaqt'}:
        raise RuntimeError('Optional SDK imported while loading MPQP: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from mpqp import H, Language, QCircuit
assert H(0) == H(0)
assert H(0).to_dict()["targets"] == [0]
assert Language.MIMIQ.name == 'MIMIQ'
"""
    subprocess.run(
        [sys.executable, '-c', script], check=True, capture_output=True, timeout=30
    )
