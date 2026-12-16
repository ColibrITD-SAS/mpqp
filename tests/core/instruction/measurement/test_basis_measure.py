import numpy as np
import pytest

from mpqp import (
    ATOSDevice,
    AWSDevice,
    BasisMeasure,
    ComputationalBasis,
    GOOGLEDevice,
    HadamardBasis,
    IBMDevice,
    QCircuit,
    run,
)
from mpqp.core.instruction.gates.native_gates import X
from mpqp.execution.devices import AvailableDevice
from mpqp.measures import Basis


def test_basis_measure_init():
    measure = BasisMeasure([0, 1], shots=1025, basis=ComputationalBasis())
    assert measure.targets == [0, 1]
    assert measure.shots == 1025
    assert isinstance(measure.basis, ComputationalBasis)


def test_basis_measure_init_fails_duplicate_c_targets():
    with pytest.raises(ValueError, match="Duplicate registers in targets"):
        BasisMeasure(targets=[0, 1], c_targets=[2, 2, 3], shots=1024)


def test_basis_measure_repr():
    measure = BasisMeasure([0, 1], shots=1025)
    representation = repr(measure)
    assert representation == "BasisMeasure([0, 1], shots=1025)"


def test_fixed_basis_defaults_to_first_qubits():
    assert BasisMeasure(basis=ComputationalBasis(2)).targets == [0, 1]


def test_fixed_basis_copies_explicit_targets():
    targets = [2, 0]
    measure = BasisMeasure(targets, basis=ComputationalBasis(2))
    targets.reverse()
    assert measure.targets == [2, 0]


@pytest.mark.parametrize("targets", [[0], [0, 1, 2]])
def test_fixed_basis_rejects_mismatched_target_count(targets: list[int]):
    with pytest.raises(ValueError, match="Size mismatch between target and basis"):
        BasisMeasure(targets, basis=ComputationalBasis(2))


def test_dynamic_basis_uses_explicit_subsystem_width():
    measure = BasisMeasure([2, 0], basis=HadamardBasis())
    assert measure.basis.nb_qubits == 2
    assert measure.pre_measure[0].targets == [2, 0]


@pytest.mark.provider("qiskit")
def test_fixed_basis_measures_the_requested_qubit():
    measure = BasisMeasure([2], basis=ComputationalBasis(1), shots=32)
    circuit = QCircuit([X(2), measure], nb_qubits=3)
    assert run(circuit, IBMDevice.AER_SIMULATOR).counts == [0, 32]


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("targets", [[2, 0], [0, 2]])
def test_custom_basis_follows_explicit_target_order(targets: list[int]):
    # This basis change flips the first logical qubit of the measured subsystem.
    basis = Basis(list(np.eye(4, dtype=np.complex128)[[2, 3, 0, 1]]))
    measure = BasisMeasure(targets, c_targets=[1, 0], basis=basis, shots=32)
    assert measure.targets == targets
    assert measure.pre_measure[0].targets == targets
    assert measure.c_targets == [1, 0]

    circuit = QCircuit([measure], nb_qubits=3)
    # MPQP's Aer result uses classical bits in c0, c1 order: only c1 is set.
    assert run(circuit, IBMDevice.AER_SIMULATOR).counts == [0, 32, 0, 0]


def qcircuit_basis_measure() -> list[tuple[QCircuit, list[int]]]:
    return [
        (
            QCircuit(
                [X(0), X(1), X(2), X(3), BasisMeasure([3], shots=1024)], nb_qubits=4
            ),
            [0, 1024],
        ),
        (
            QCircuit(
                [X(0), X(1), X(2), X(3), BasisMeasure([1], shots=1024)], nb_qubits=4
            ),
            [0, 1024],
        ),
        (
            QCircuit(
                [X(0), X(1), X(2), X(3), BasisMeasure([0, 1], shots=1024)], nb_qubits=4
            ),
            [0, 0, 0, 1024],
        ),
        (
            QCircuit(
                [X(0), X(1), X(2), X(3), BasisMeasure([2, 3], shots=1024)], nb_qubits=4
            ),
            [0, 0, 0, 1024],
        ),
        (
            QCircuit(
                [X(0), X(1), X(2), X(3), BasisMeasure([1, 2, 3], shots=1024)],
                nb_qubits=4,
            ),
            [0, 0, 0, 0, 0, 0, 0, 1024],
        ),
    ]


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "qcircuit, result_count",
    qcircuit_basis_measure(),
)
def test_basis_measure_not_all_targets_qiskit(
    qcircuit: QCircuit, result_count: list[int]
):
    exec_basis_measure_not_all_targets(IBMDevice.AER_SIMULATOR, qcircuit, result_count)


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "qcircuit, result_count",
    qcircuit_basis_measure(),
)
def test_basis_measure_not_all_targets_cirq(
    qcircuit: QCircuit, result_count: list[int]
):
    exec_basis_measure_not_all_targets(
        GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, qcircuit, result_count
    )


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "qcircuit, result_count",
    qcircuit_basis_measure(),
)
def test_basis_measure_not_all_targets_braket(
    qcircuit: QCircuit, result_count: list[int]
):
    exec_basis_measure_not_all_targets(
        AWSDevice.BRAKET_LOCAL_SIMULATOR, qcircuit, result_count
    )


@pytest.mark.provider("atos")
@pytest.mark.parametrize(
    "qcircuit, result_count",
    qcircuit_basis_measure(),
)
def test_basis_measure_not_all_targets_atos(
    qcircuit: QCircuit, result_count: list[int]
):
    exec_basis_measure_not_all_targets(ATOSDevice.MYQLM_CLINALG, qcircuit, result_count)


def exec_basis_measure_not_all_targets(
    provider: AvailableDevice, qcircuit: QCircuit, result_count: list[int]
):
    result = run(qcircuit, provider)
    assert result.counts == result_count
