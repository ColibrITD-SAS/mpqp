import numpy as np
import pytest
from numpy.testing import assert_allclose

from mpqp import (
    AWSDevice,
    ExpectationMeasure,
    GOOGLEDevice,
    IBMDevice,
    Observable,
    QCircuit,
    QUANTINUUMDevice,
    pI,
    pX,
    pY,
    pZ,
    run,
)
from mpqp.execution.devices import AvailableDevice
from mpqp.execution.job import Job, JobType
from mpqp.tools.circuit import random_circuit
from mpqp.tools.pauli_grouping import (
    build_pauli_grouping_result,
    build_pauli_monomial_expectation_value,
)


@pytest.mark.parametrize(
    "probabilities, shots, expected_error",
    [
        ([0.8, 0.2], 100, 0.08),
        ([0.8, 0.2], 0, 0.0),
        ([1.0, 0.0], 100, 0.0),
        ([1.0 + 1e-12, 0.0], 100, 0.0),
    ],
)
def test_pauli_standard_error(
    probabilities: list[float], shots: int, expected_error: float
):
    _, errors = build_pauli_monomial_expectation_value(
        probabilities, {"pZ": np.array([1, -1], dtype=np.int8)}, shots
    )

    assert errors == pytest.approx({"pZ": expected_error})


def test_single_term_observables_keep_their_own_scalar_error():
    measure = ExpectationMeasure(
        [Observable(pZ, label="Z"), Observable(pX, label="X")], shots=100
    )
    job = Job(
        JobType.OBSERVABLE,
        QCircuit([measure]),
        IBMDevice.AER_SIMULATOR,
    )

    result = build_pauli_grouping_result(
        job,
        expectation_values={"pZ": 1.0, "pX": 0.0},
        variance={"pZ": 0.1, "pX": 0.2},
    )

    assert result.expectation_values == pytest.approx({"Z": 1.0, "X": 0.0})
    assert result.error == pytest.approx({"Z": 0.1, "X": 0.2})


def test_single_term_observable_returns_scalar_error():
    measure = ExpectationMeasure(Observable(pZ, label="Z"), shots=100)
    job = Job(JobType.OBSERVABLE, QCircuit([measure]), IBMDevice.AER_SIMULATOR)

    result = build_pauli_grouping_result(
        job,
        expectation_values={"pZ": 1.0},
        variance={"pZ": 0.1},
    )

    assert result.expectation_values == pytest.approx(1.0)
    assert result.error == pytest.approx(0.1)


def test_multi_term_observable_returns_all_its_monomial_errors():
    measure = ExpectationMeasure(Observable(pZ + pX, label="Z+X"), shots=100)
    job = Job(JobType.OBSERVABLE, QCircuit([measure]), IBMDevice.AER_SIMULATOR)

    result = build_pauli_grouping_result(
        job,
        expectation_values={"pZ": 0.4, "pX": 0.3},
        variance={"pZ": 0.1, "pX": 0.2},
    )

    assert result.expectation_values == pytest.approx(0.7)
    assert result.error == pytest.approx({"pZ": 0.1, "pX": 0.2})


def test_mixed_observables_keep_scalar_and_monomial_errors():
    measure = ExpectationMeasure(
        [
            Observable(pZ, label="Z"),
            Observable(pX + pY, label="X+Y"),
        ],
        shots=100,
    )
    job = Job(JobType.OBSERVABLE, QCircuit([measure]), IBMDevice.AER_SIMULATOR)

    result = build_pauli_grouping_result(
        job,
        expectation_values={"pZ": 1.0, "pX": 0.3, "pY": -0.2},
        variance={"pZ": 0.1, "pX": 0.2, "pY": 0.3},
    )

    assert result.expectation_values == pytest.approx({"Z": 1.0, "X+Y": 0.1})
    assert isinstance(result.error, dict)
    assert result.error["Z"] == pytest.approx(0.1)
    assert result.error["X+Y"] == pytest.approx({"pX": 0.2, "pY": 0.3})


@pytest.mark.provider("qiskit")
def test_expectation_qiskit():
    exec_expectation_value_check(IBMDevice.AER_SIMULATOR)


@pytest.mark.provider("cirq")
def test_expectation_cirq():
    exec_expectation_value_check(GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)


@pytest.mark.provider("braket")
def test_expectation_braket():
    exec_expectation_value_check(AWSDevice.BRAKET_LOCAL_SIMULATOR)


@pytest.mark.provider("quantinuum")
def test_expectation_quantinuum():
    exec_expectation_value_check(QUANTINUUMDevice.TKET_QULACS_SIMULATOR)


def exec_expectation_value_check(device: AvailableDevice):
    circuit = random_circuit(nb_qubits=3)
    string = pX @ pI @ pZ + pX @ pZ @ pZ + pI @ pZ @ pZ
    str2 = pI @ pZ @ pZ - 2 * pY @ pZ @ pZ + 3 * pX @ pY @ pZ
    str3 = pX @ pX @ pX + pX @ pI @ pX + pI @ pX @ pX
    obs = [Observable(string), Observable(str2), Observable(str3)]
    true_result = run(
        circuit + QCircuit([ExpectationMeasure(obs)]), device
    ).expectation_values
    single_exp_values = []
    for observable in obs:
        single_exp_values.append(
            run(
                circuit + QCircuit([ExpectationMeasure(observable)]),
                device,
            ).expectation_values
        )
    assert isinstance(true_result, dict)
    # Cirq's default simulator uses single precision.
    assert_allclose(
        [true_result[f"observable_{i}"] for i in range(len(obs))],
        single_exp_values,
        rtol=0,
        atol=1e-6,
    )
