"""Native MIMIQ translation without execution or cloud authentication."""

import subprocess
import sys
from copy import deepcopy
import numpy as np
import pytest
from numpy.typing import NDArray
from mpqp import (
    CNOT,
    CP,
    CZ,
    PRX,
    SWAP,
    TOF,
    BasisMeasure,
    CustomControlledGate,
    CustomGate,
    Gate,
    H,
    HadamardBasis,
    Language,
    P,
    QCircuit,
    Rk,
    Rk_dagger,
    Rx,
    Rxx,
    Ry,
    Ryy,
    Rz,
    Rzz,
    S,
    S_dagger,
    T,
    U,
    X,
    Y,
    Z,
)
from mpqp.translation.mimiq import mpqp_to_mimiq

mc = pytest.importorskip('mimiqcircuits')
pytestmark = pytest.mark.provider('mimiq')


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


@pytest.mark.parametrize(
    'gate',
    [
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
    ],
)
def test_translation_matches_circuit_matrix(gate: Gate):
    circuit = QCircuit([H(0), Ry(0.43, 1), Rx(0.27, 2), gate], nb_qubits=4)
    expected = circuit.to_matrix()[:, 0]
    original = deepcopy(circuit)
    actual = translated_matrix(circuit)[:, 0]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert circuit == original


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
from mpqp import Language, QCircuit
assert Language.MIMIQ.name == 'MIMIQ'
"""
    subprocess.run(
        [sys.executable, '-c', script], check=True, capture_output=True, timeout=30
    )
