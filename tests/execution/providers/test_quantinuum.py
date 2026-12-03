"""Add ``--long`` to the CLI arguments to run the remote tests (disabled by
default because they require a configured Quantinuum Nexus account and project).
"""

import sys

import numpy as np
import pytest
from sympy import Expr, Symbol

from mpqp import (
    CNOT,
    BasisMeasure,
    CircuitBinding,
    ExpectationMeasure,
    H,
    IBMDevice,
    Observable,
    QCircuit,
    QUANTINUUMDevice,
    Ry,
    X,
    get_remote_result,
    pX,
    pZ,
    run,
    submit,
)
from mpqp.core.instruction.measurement.pauli_string import CommutingTypes
from mpqp.execution.job import Job, JobType
from mpqp.execution.providers.quantinuum import check_job_compatibility
from mpqp.tools.errors import DeviceJobIncompatibleError
from mpqp.tools.maths import matrix_eq

pytestmark = pytest.mark.provider("quantinuum")


@pytest.mark.parametrize(
    "device",
    [
        QUANTINUUMDevice.TKET_AER_SIMULATOR,
        QUANTINUUMDevice.TKET_QULACS_SIMULATOR,
    ],
)
def test_local_tket_sample(device: QUANTINUUMDevice):
    result = run(
        QCircuit([X(0), BasisMeasure([0], shots=100)]),
        device,
    )

    assert result.counts == [0, 100]
    assert result.probabilities.tolist() == [0, 1]
    assert result.shots == 100


@pytest.mark.parametrize(
    "device",
    [
        QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
        QUANTINUUMDevice.TKET_QULACS_SIMULATOR,
    ],
)
def test_local_tket_state_vector(device: QUANTINUUMDevice):
    result = run(
        QCircuit([H(0), CNOT(0, 1)]),
        device,
    )

    expected = np.array([2**-0.5, 0, 0, 2**-0.5])
    assert matrix_eq(result.amplitudes, expected)
    assert matrix_eq(result.probabilities, np.abs(expected) ** 2)
    assert result.shots == 0


def test_circuit_binding_sample():
    binding = CircuitBinding(
        [QCircuit(1), QCircuit([X(0)])],
        measurements=BasisMeasure([0], shots=100),
    )

    result = run(binding, QUANTINUUMDevice.TKET_AER_SIMULATOR)

    assert [item.counts for item in result.results] == [[100, 0], [0, 100]]


def test_circuit_binding_state_vector():
    theta = Symbol("theta")
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        values=[{theta: 0.0}, {theta: np.pi}],
    )

    result = run(binding, QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR)

    assert matrix_eq(result[0].amplitudes, np.array([1, 0]))
    assert matrix_eq(result[1].amplitudes, np.array([0, 1]))


def test_pseudo_circuit_binding_unrolls_and_binds_values():
    theta = Symbol("theta")
    values: list[dict[Expr, float]] = [{theta: 0.0}, {theta: np.pi}]
    binding = CircuitBinding(QCircuit([Ry(theta, 0)]), values=values)
    result = run(binding, QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR)
    assert len(result) == 2


def test_circuit_binding_observable():
    binding = CircuitBinding(
        [QCircuit(1), QCircuit([X(0)])],
        measurements=ExpectationMeasure(Observable(pZ), shots=0),
    )

    result = run(binding, QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR)

    assert [item.expectation_values for item in result.results] == [1, -1]


@pytest.mark.parametrize(
    ("job", "message"),
    [
        (
            Job(JobType.STATE_VECTOR, QCircuit(1), IBMDevice.AER_SIMULATOR),
            "must correspond to a `QUANTINUUMDevice`",
        ),
        (
            Job(
                JobType.SAMPLE,
                QCircuit([ExpectationMeasure(Observable(pZ), shots=100)]),
                QUANTINUUMDevice.TKET_AER_SIMULATOR,
            ),
            "SAMPLE job requires",
        ),
        (
            Job(
                JobType.SAMPLE,
                QCircuit([BasisMeasure([0], shots=100)]),
                QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
            ),
            "does not support `SAMPLE` jobs",
        ),
        (
            Job(
                JobType.STATE_VECTOR,
                QCircuit(1),
                QUANTINUUMDevice.TKET_AER_SIMULATOR,
            ),
            "does not support `STATE_VECTOR` jobs",
        ),
        (
            Job(
                JobType.OBSERVABLE,
                QCircuit([ExpectationMeasure(Observable(pX), shots=0)]),
                QUANTINUUMDevice.H1_EMULATOR,
            ),
            "does not handle exact observable jobs",
        ),
        (
            Job(
                JobType.OBSERVABLE,
                QCircuit([ExpectationMeasure(Observable(pX), shots=100)]),
                QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
            ),
            "does not support sampled observable jobs",
        ),
        (
            Job(
                JobType.OBSERVABLE,
                QCircuit(
                    [
                        ExpectationMeasure(
                            Observable(pX),
                            shots=100,
                            commuting_type=CommutingTypes.FULL,
                        )
                    ]
                ),
                QUANTINUUMDevice.H1_EMULATOR,
            ),
            "qubit-wise commuting",
        ),
    ],
)
def test_job_compatibility(job: Job, message: str):
    with pytest.raises(DeviceJobIncompatibleError, match=message):
        check_job_compatibility(job)


@pytest.mark.parametrize(
    "device",
    [
        QUANTINUUMDevice.TKET_AER_SIMULATOR,
        QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
        QUANTINUUMDevice.TKET_QULACS_SIMULATOR,
    ],
)
def test_local_tket_exact_observables(device: QUANTINUUMDevice):
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                [
                    Observable(pX, label="X"),
                    Observable(np.diag([1, -1]), label="Z"),
                ],
                shots=0,
            ),
        ]
    )

    result = run(circuit, device)

    assert isinstance(result.expectation_values, dict)
    assert np.isclose(result.expectation_values["X"], 1)
    assert np.isclose(result.expectation_values["Z"], 0)
    assert result.error == {"X": 0, "Z": 0}
    assert result.shots == 0


@pytest.mark.parametrize(
    "device",
    [
        QUANTINUUMDevice.TKET_AER_SIMULATOR,
        QUANTINUUMDevice.TKET_QULACS_SIMULATOR,
    ],
)
def test_local_tket_sampled_observables(device: QUANTINUUMDevice):
    shots = 1000
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                Observable(pX + pZ),
                shots=shots,
            ),
        ]
    )

    result = run(circuit, device)

    assert isinstance(result.expectation_values, float)
    assert isinstance(result.error, float)
    assert np.isclose(result.expectation_values, 1, atol=0.15)

    sampled_z_expectation = result.expectation_values
    expected_variance = (1 - sampled_z_expectation**2) / shots

    assert np.isclose(result.error, expected_variance)
    assert result.shots == shots


@pytest.mark.skipif(
    "--long" not in sys.argv,
    reason="requires a configured Quantinuum Nexus account and project",
)
def test_remote_quantinuum_jobs():
    sample_result = run(
        QCircuit([X(0), BasisMeasure([0], shots=100)]),
        QUANTINUUMDevice.NEXUS_AER_SIMULATOR,
    )
    assert isinstance(sample_result.job.id, str)
    assert sample_result.job.id
    assert sample_result.counts == [0, 100]

    state_vector_result = run(
        QCircuit([H(0), CNOT(0, 1)]),
        QUANTINUUMDevice.NEXUS_AER_STATEVECTOR_SIMULATOR,
    )
    assert matrix_eq(
        state_vector_result.amplitudes,
        np.array([2**-0.5, 0, 0, 2**-0.5]),
    )

    sampled_circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(Observable(pX + 2 * pZ), shots=100),
        ]
    )
    job_id, sampled_job = submit(
        sampled_circuit,
        QUANTINUUMDevice.NEXUS_AER_SIMULATOR,
    )
    assert sampled_job.id == job_id

    sampled_result = get_remote_result(sampled_job)
    assert sampled_result.job.id == job_id
    assert isinstance(sampled_result.expectation_values, float)
    assert np.isclose(sampled_result.expectation_values, 1, atol=0.3)


@pytest.mark.parametrize("shots", [0, 100])
@pytest.mark.parametrize("targets", [[1], [2, 0]])
def test_binding_observables_use_resolved_targets(shots: int, targets: list[int]):
    observable = Observable(pZ if len(targets) == 1 else pZ @ pZ)
    measure = ExpectationMeasure(observable, targets=targets, shots=shots)
    circuit = QCircuit([X(targets[0])], nb_qubits=3)
    inner = CircuitBinding(circuit, measurements=measure)
    binding = CircuitBinding([inner, inner])
    device = (
        QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR
        if shots == 0
        else QUANTINUUMDevice.TKET_AER_SIMULATOR
    )
    result = run(binding, device)
    assert [r.expectation_values for r in result] == pytest.approx([-1, -1])
    assert [r.shots for r in result] == [shots, shots]
    assert measure.targets == targets
    assert measure.observables[0].nb_qubits == len(targets)


def test_binding_validates_all_observable_measurements():
    from mpqp.execution.runner import generate_job

    measures = [
        ExpectationMeasure(Observable(pZ), shots=100),
        ExpectationMeasure(
            Observable(pX + pZ),
            shots=100,
            optimize_measurement=True,
            commuting_type=CommutingTypes.FULL,
        ),
    ]
    binding = CircuitBinding(QCircuit(1), measurements=measures)
    job = generate_job(binding, QUANTINUUMDevice.TKET_AER_SIMULATOR)
    with pytest.raises(DeviceJobIncompatibleError, match="qubit-wise"):
        check_job_compatibility(job)


@pytest.mark.parametrize(
    "device",
    [
        QUANTINUUMDevice.TKET_AER_SIMULATOR,
        QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
        QUANTINUUMDevice.TKET_QULACS_SIMULATOR,
    ],
)
def test_vqa_reuses_symbolic_template_before_tket_conversion(
    monkeypatch: pytest.MonkeyPatch, device: QUANTINUUMDevice
):
    from typing import Any

    from mpqp import VQAModule

    theta, phi = Symbol("\u03b8"), Symbol("\u03c6")
    circuit = QCircuit(
        [
            Ry(2 * theta + phi, 0),
            ExpectationMeasure(Observable(pZ)),
        ]
    )
    translations = []
    original = QCircuit.to_other_device

    def translate(self: QCircuit, *args: Any, **kwargs: Any):
        translations.append(args[0])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(QCircuit, "to_other_device", translate)
    vqa = VQAModule(circuit, device, parameters=[theta, phi])
    for first, second in [(0.1, 0.3), (0.5, -0.2), (0.1, 0.3)]:
        assert vqa.cost([first, second]) == pytest.approx(np.cos(2 * first + second))
    assert translations == [IBMDevice.AER_SIMULATOR]
    assert circuit.transpiled_circuit == {}
    assert circuit.variables() == {theta, phi}
