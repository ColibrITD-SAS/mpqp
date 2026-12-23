import sys
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from sympy import Symbol

import mpqp.execution.runner as runner
from mpqp import (
    CNOT,
    AWSDevice,
    BasisMeasure,
    ExpectationMeasure,
    H,
    Observable,
    QCircuit,
    Result,
    Ry,
    X,
    run,
)
from mpqp.core.binding import CircuitBinding
from mpqp.execution.job import Job, JobType
from mpqp.execution.providers.aws import (
    _ordered_measurement_probabilities,  # pyright: ignore[reportPrivateUsage]
)
from mpqp.execution.providers.aws import (
    estimate_cost_single_job,
    get_result_from_aws_task_arn,
    optional_reservation_arn,
    run_braket,
    submit_job_braket,
)
from mpqp.execution.providers.providers_params import BraketParams
from mpqp.execution.remote_handler import get_remote_result
from mpqp.execution.result import BatchResult, Sample
from mpqp.execution.runner import generate_job
from mpqp.measures import pI, pX, pZ
from mpqp.noise import BitFlip
from mpqp.tools.errors import (
    AWSBraketRemoteExecutionError,
    DeviceJobIncompatibleError,
)

if TYPE_CHECKING:
    from braket.circuits import Circuit
    from braket.ir.openqasm import Program
    from braket.program_sets import ProgramSet


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "observables", [[Observable(pZ)], [Observable(pZ), Observable(pX)]]
)
def test_grouped_sampling_preserves_unknown_variance(observables: list[Observable]):
    result = run(
        QCircuit([H(0), ExpectationMeasure(observables, shots=100)]),
        AWSDevice.BRAKET_LOCAL_SIMULATOR,
    )

    assert result.error is not None
    if len(observables) == 1:
        assert isinstance(result.error, float | int)
    else:
        assert isinstance(result.error, dict)
        assert all(error is not None for error in result.error.values())


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "circuit",
    [
        QCircuit([H(2)]),
        QCircuit([H(0), H(2)]),
        QCircuit([H(0), CNOT(1, 3), H(2)]),
        QCircuit([H(2)], nb_qubits=5),
    ],
)
def test_braket_non_contiguous_qubits(circuit: QCircuit):
    run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)


@pytest.fixture
def local_braket_remote(monkeypatch: pytest.MonkeyPatch) -> Mock:
    from braket.circuits import Circuit
    from braket.device_schema import GateModelParameters
    from braket.device_schema.simulators import GateModelSimulatorDeviceParameters
    from braket.devices import LocalSimulator
    from braket.tasks import GateModelQuantumTaskResult
    from braket.tasks.program_set_quantum_task_result import ProgramSetQuantumTaskResult

    simulator = LocalSimulator()
    boto3_session = Mock()
    braket_session = Mock()
    remote_task = Mock()
    remote_task.id = "arn:aws:braket:us-east-1:123456789012:quantum-task/test"
    remote_task.state.return_value = "COMPLETED"

    def run_locally(
        circuit: "Circuit | Program | ProgramSet",
        shots: int,
        inputs: None,
    ) -> Mock:
        task = simulator.run(circuit, shots=shots, inputs=inputs)
        result = task.result()
        assert isinstance(
            result, (GateModelQuantumTaskResult, ProgramSetQuantumTaskResult)
        )
        if isinstance(circuit, Circuit):
            assert isinstance(result, GateModelQuantumTaskResult)
            result.task_metadata.deviceParameters = GateModelSimulatorDeviceParameters(
                paradigmParameters=GateModelParameters(
                    qubitCount=int(max(circuit.qubits)) + 1
                )
            )
        remote_task.result.return_value = result
        remote_task.metadata.return_value = {
            "deviceArn": AWSDevice.BRAKET_SV1_SIMULATOR.value,
        }
        return remote_task

    monkeypatch.setattr(
        "mpqp.execution.providers.aws.get_braket_device",
        Mock(return_value=Mock(run=run_locally)),
    )
    monkeypatch.setattr(
        "mpqp.execution.providers.aws.get_boto3_session",
        Mock(return_value=boto3_session),
    )
    monkeypatch.setattr(
        "braket.aws.AwsSession",
        Mock(return_value=braket_session),
    )
    monkeypatch.setattr("braket.aws.AwsQuantumTask", Mock(return_value=remote_task))
    return remote_task


@pytest.mark.provider("braket")
def test_direct_reservation_uses_submitting_device(monkeypatch: pytest.MonkeyPatch):
    """Forward the exact Braket device and ARN to ``DirectReservation``."""
    braket_device = Mock()
    direct_reservation = Mock()
    reservation_context = MagicMock()
    direct_reservation.return_value = reservation_context
    fake_aws_module = ModuleType("braket.aws")
    fake_aws_module.__dict__["DirectReservation"] = direct_reservation
    monkeypatch.setitem(sys.modules, "braket.aws", fake_aws_module)

    with optional_reservation_arn(braket_device, "reservation-arn"):
        pass

    direct_reservation.assert_called_once_with(
        braket_device, reservation_arn="reservation-arn"
    )
    reservation_context.__enter__.assert_called_once_with()
    reservation_context.__exit__.assert_called_once()


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "device",
    [
        AWSDevice.BRAKET_LOCAL_SIMULATOR,
        AWSDevice.BRAKET_SV1_SIMULATOR,
        AWSDevice.BRAKET_DM1_SIMULATOR,
        AWSDevice.BRAKET_TN1_SIMULATOR,
    ],
)
def test_direct_reservation_rejects_simulators(device: AWSDevice):
    """Prevent Braket Direct reservations from targeting simulators."""
    circuit = QCircuit([H(0), BasisMeasure([0], shots=10)])
    job = runner.generate_job(circuit, device)

    with patch("mpqp.execution.providers.aws.get_braket_device") as get_device:
        with pytest.raises(
            ValueError,
            match="Braket Direct reservations can only be used with QPUs",
        ):
            run_braket(job, BraketParams(reservation_arn="reservation-arn"))

    get_device.assert_not_called()


@pytest.mark.provider("braket")
def test_submit_job_uses_direct_reservation_context():
    """Run remote submission inside the requested reservation context."""
    import mpqp.execution.providers.aws as aws_provider

    circuit = QCircuit([H(0), BasisMeasure([0], shots=10)])
    job = runner.generate_job(circuit, AWSDevice.IQM_GARNET)
    assert isinstance(job.circuit, QCircuit)
    braket_device = Mock()
    task = Mock(id="task-id")
    braket_device.run.return_value = task
    entered_contexts = []

    @contextmanager
    def capture_reservation(device: object, reservation_arn: str | None):
        entered_contexts.append((device, reservation_arn))
        yield

    with (
        patch.object(aws_provider, "get_braket_device", return_value=braket_device),
        patch.object(
            aws_provider, "optional_reservation_arn", side_effect=capture_reservation
        ),
    ):
        job_id, submitted_task = submit_job_braket(
            job, BraketParams(reservation_arn="reservation-arn")
        )

    assert entered_contexts == [(braket_device, "reservation-arn")]
    assert job_id == "task-id"
    assert submitted_task is task


@pytest.mark.provider("braket")
def test_binding_forwards_braket_params():
    """Forward the original ``BraketParams`` through the binding runner."""
    params = BraketParams(reservation_arn="reservation-arn")
    circuit = QCircuit([BasisMeasure([0], shots=10)])
    binding = CircuitBinding(circuit)
    job = runner.generate_job(circuit, AWSDevice.IQM_GARNET)
    expected = BatchResult([Result(job, [Sample(1, index=0, count=10)], None, 10)])

    with patch("mpqp.execution.runner.run_braket", return_value=expected) as execute:
        result = runner._run_circuit_binding(  # pyright: ignore[reportPrivateUsage]
            binding,
            AWSDevice.IQM_GARNET,
            provider_params=params,
        )

    assert result is expected
    assert execute.call_args.args[1] is params


@pytest.mark.provider("braket")
def test_diagonal_observable_forwards_braket_params():
    """Preserve reservation parameters when reducing an observable to sampling."""
    params = BraketParams(reservation_arn="reservation-arn")
    circuit = QCircuit(
        [ExpectationMeasure(Observable(pZ), shots=100, optim_diagonal=True)]
    )

    def execute(job: Job, provider_params: BraketParams | None = None) -> Result:
        assert provider_params is params
        assert job.job_type == JobType.SAMPLE
        return Result(job, [Sample(1, index=0, count=100)], None, 100)

    with patch("mpqp.execution.runner.run_braket", side_effect=execute) as execute_job:
        result = run(circuit, AWSDevice.IQM_GARNET, provider_params=params)

    execute_job.assert_called_once()
    assert result.expectation_values == 1.0


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    ("observables", "targets", "optimize_measurement", "expected"),
    [
        ([Observable(pX.to_matrix())], [2], False, 1.0),
        (
            [Observable(2 * pX + 0.5 * pZ), Observable(-pX)],
            [2],
            True,
            {"observable_0": 2, "observable_1": -1},
        ),
        (
            [Observable(2 * pX), Observable(-pX)],
            [2],
            False,
            {"observable_0": 2, "observable_1": -1},
        ),
        (
            [Observable(pX.to_matrix()), Observable(2 * pX)],
            [2],
            True,
            {"observable_0": 1, "observable_1": 2},
        ),
        (
            [Observable(pX @ pI), Observable(pI @ pZ)],
            [2, 0],
            True,
            {"observable_0": 1, "observable_1": -1},
        ),
    ],
    ids=["matrix", "grouped-sum", "ungrouped-pauli", "mixed", "reordered-grouped"],
)
def test_retrieve_sampled_braket_observables(
    local_braket_remote: Mock,
    observables: list[Observable],
    targets: list[int],
    optimize_measurement: bool,
    expected: float | dict[str, float],
):
    job = generate_job(
        QCircuit(
            [
                X(0),
                H(2),
                ExpectationMeasure(
                    observables,
                    targets=targets,
                    shots=2048,
                    optimize_measurement=optimize_measurement,
                ),
            ]
        ),
        AWSDevice.BRAKET_SV1_SIMULATOR,
    )

    original = run_braket(job)
    retrieved = get_remote_result(job)

    assert isinstance(original, Result)
    assert isinstance(retrieved, Result)
    assert original.expectation_values == pytest.approx(expected, abs=0.1)
    assert retrieved.expectation_values == pytest.approx(original.expectation_values)
    assert retrieved.job is job
    assert retrieved.job.id == local_braket_remote.id
    assert retrieved.shots == 2048

    with pytest.raises(ValueError, match="original MPQP.*Job"):
        get_remote_result(local_braket_remote.id, job.device)


@pytest.mark.provider("braket")
@pytest.mark.parametrize("binding", [False, True], ids=["wrong-job-type", "binding"])
def test_retrieve_braket_program_set_rejects_incompatible_job(
    local_braket_remote: Mock,
    binding: bool,
):
    device = AWSDevice.BRAKET_SV1_SIMULATOR
    run_braket(
        generate_job(
            QCircuit([H(0), ExpectationMeasure(Observable(pX.to_matrix()), shots=10)]),
            device,
        )
    )
    circuit = QCircuit([H(0), BasisMeasure([0], shots=10)])
    job = generate_job(CircuitBinding(circuit) if binding else circuit, device)
    job.id = local_braket_remote.id

    with pytest.raises(
        NotImplementedError if binding else ValueError,
        match="circuit-binding" if binding else "original MPQP.*Job",
    ):
        get_remote_result(job)


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    ("observables", "targets", "expected"),
    [
        ([Observable(2 * pX)], [2], 2.0),
        (
            [
                Observable(2 * pX + 3 * pZ),
                Observable(-pX),
                Observable(0 * pX),
                Observable(pX.to_matrix()),
            ],
            [2],
            {
                "observable_0": 2,
                "observable_1": -1,
                "observable_2": 0,
                "observable_3": 1,
            },
        ),
        ([Observable(2 * (pX @ pZ))], [2, 0], -2.0),
    ],
    ids=["weighted", "multiple-with-shared-terms", "reordered-targets"],
)
def test_retrieve_exact_braket_observables(
    local_braket_remote: Mock,
    observables: list[Observable],
    targets: list[int],
    expected: float | dict[str, float],
):
    circuit = QCircuit(
        [X(0), H(2), ExpectationMeasure(observables, targets=targets, shots=0)]
    )
    job = generate_job(circuit, AWSDevice.BRAKET_SV1_SIMULATOR)

    original = run_braket(job)
    retrieved = get_remote_result(job)

    assert isinstance(original, Result)
    assert isinstance(retrieved, Result)
    assert original.expectation_values == pytest.approx(expected)
    assert retrieved.expectation_values == pytest.approx(expected)
    assert retrieved.job is job
    assert retrieved.job.id == local_braket_remote.id

    with pytest.raises(ValueError, match="original MPQP.*Job"):
        get_remote_result(local_braket_remote.id, job.device)


@pytest.mark.provider("braket")
def test_retrieve_exact_braket_observables_with_cached_result_types(
    local_braket_remote: Mock,  # passing the fixture is needed for the monkeypatch to work
):
    from braket.circuits.observables import Z as BraketZ
    from braket.circuits.result_types import Expectation

    circuit = QCircuit(
        [X(0), H(2), ExpectationMeasure(Observable(2 * pX), targets=[2])]
    )
    job = generate_job(circuit, AWSDevice.BRAKET_SV1_SIMULATOR)
    cached = circuit.without_measurements().to_other_device(
        AWSDevice.BRAKET_LOCAL_SIMULATOR
    )
    cached.add_result_type(Expectation(observable=BraketZ(), target=[0]))
    assert isinstance(job.circuit, QCircuit)
    job.circuit.transpiled_circuit[job.device] = cached
    original_result_types = list(cached.result_types)

    run_braket(job)
    retrieved = get_remote_result(job)

    assert isinstance(retrieved, Result)
    assert retrieved.expectation_values == pytest.approx(2)
    assert cached.result_types == original_result_types


@pytest.mark.provider("braket")
def test_retrieve_unmarked_braket_observable_by_arn(local_braket_remote: Mock):
    circuit = QCircuit(
        [H(0), ExpectationMeasure(Observable(2 * pX.to_matrix()), shots=0)]
    )
    job = generate_job(circuit, AWSDevice.BRAKET_SV1_SIMULATOR)
    submit_job_braket(job)

    retrieved = get_remote_result(local_braket_remote.id, job.device)

    assert isinstance(retrieved, Result)
    assert retrieved.expectation_values == pytest.approx(2)


@pytest.mark.provider("braket")
def test_retrieve_braket_samples_by_arn(local_braket_remote: Mock):
    job = generate_job(
        QCircuit([X(0), BasisMeasure([0], shots=10)]),
        AWSDevice.BRAKET_SV1_SIMULATOR,
    )
    run_braket(job)

    retrieved = get_remote_result(local_braket_remote.id, job.device)

    assert isinstance(retrieved, Result)
    assert retrieved.counts == [0, 10]
    assert retrieved.job.id == local_braket_remote.id


@pytest.mark.provider("braket")
@pytest.mark.parametrize("cached", [False, True], ids=["uncached", "cached"])
@pytest.mark.parametrize(
    ("targets", "expected_probabilities"),
    [
        (None, [0.25, 0.25, 0.25, 0.25]),
        ([0], [0, 0.5, 0, 0.5]),
    ],
    ids=["dynamic", "subset"],
)
def test_braket_binding_noise_targets(
    cached: bool,
    targets: list[int] | None,
    expected_probabilities: list[float],
):
    circuit = QCircuit([X(0), X(1)])
    device = AWSDevice.BRAKET_LOCAL_SIMULATOR
    if cached:
        circuit.transpiled_circuit[device] = circuit.to_other_device(device)
    binding = CircuitBinding(
        circuit,
        measurements=BasisMeasure([0, 1], shots=2048),
        noises=[BitFlip(0.5, targets=targets)],
    )

    result = run(binding, device)

    assert isinstance(result, BatchResult)
    np.testing.assert_allclose(
        result.results[0].probabilities, expected_probabilities, atol=0.06, rtol=0
    )


@pytest.mark.provider("braket")
@pytest.mark.parametrize("cached", [False, True], ids=["uncached", "cached"])
def test_braket_binding_empty_noise_targets(cached: bool):
    circuit = QCircuit([X(0)])
    device = AWSDevice.BRAKET_LOCAL_SIMULATOR
    if cached:
        circuit.transpiled_circuit[device] = circuit.to_other_device(device)
    binding = CircuitBinding(
        circuit,
        measurements=BasisMeasure([0], shots=100),
        noises=[BitFlip(0.5, targets=[])],
    )

    result = run(binding, device)

    assert isinstance(result, BatchResult)
    np.testing.assert_array_equal(result.results[0].probabilities, [0, 1])


def test_ordered_measurement_probabilities_follows_observable_targets():
    probabilities = _ordered_measurement_probabilities(
        {"10": 0.75, "01": 0.25},
        measured_qubits=[0, 2],
        targets=[2, 0],
    )

    np.testing.assert_array_equal(probabilities, [0, 0.75, 0.25, 0])

    with pytest.raises(ValueError, match="did not measure observable target 1"):
        _ordered_measurement_probabilities(
            {"10": 1}, measured_qubits=[0, 2], targets=[2, 1]
        )


def test_generate_braket_job_preserves_matrix_observable_representation():
    matrix = np.kron(
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.eye(2, dtype=np.complex128),
    )
    circuit = QCircuit(
        [
            H(2),
            ExpectationMeasure(
                Observable(matrix),
                targets=[2, 0],
                shots=100,
                optimize_measurement=True,
            ),
        ]
    )

    job = generate_job(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    measure = job.measure
    assert isinstance(measure, ExpectationMeasure)
    assert measure.targets == [0, 2]
    assert (
        measure.observables[0]._pauli_string  # pyright: ignore[reportPrivateUsage]
        is None
    )
    np.testing.assert_array_equal(
        measure.observables[0].matrix,
        np.kron(
            np.eye(2, dtype=np.complex128),
            np.array([[0, 1], [1, 0]], dtype=np.complex128),
        ),
    )


@pytest.mark.provider("braket")
def test_retrieve_braket_result_uses_task_region():
    task_region = "us-west-1"
    task_arn = f"arn:aws:braket:{task_region}:123456789012:quantum-task/test-task"
    boto_session = Mock()
    aws_session = Mock()
    task = Mock()
    task.state.return_value = "FAILED"
    with (
        patch(
            "mpqp.execution.providers.aws.get_boto3_session",
            return_value=boto_session,
        ) as get_session,
        patch("braket.aws.AwsSession", return_value=aws_session) as create_aws_session,
        patch("braket.aws.AwsQuantumTask", return_value=task) as create_task,
        pytest.raises(AWSBraketRemoteExecutionError, match="Job status: FAILED"),
    ):
        get_result_from_aws_task_arn(task_arn)

    get_session.assert_called_once_with(region_name=task_region)
    create_aws_session.assert_called_once_with(boto_session=boto_session)
    create_task.assert_called_once_with(
        task_arn,
        aws_session=aws_session,
    )


@pytest.mark.provider("braket")
def test_submit_job_braket_binds_task_id():
    job = generate_job(QCircuit([H(0)]), AWSDevice.BRAKET_LOCAL_SIMULATOR)

    job_id, task = submit_job_braket(job)

    assert job_id == task.id
    assert job.id == task.id


@pytest.mark.provider("braket")
def test_run_braket_preserves_task_id_in_result():
    job = generate_job(QCircuit([H(0)]), AWSDevice.BRAKET_LOCAL_SIMULATOR)

    result = run_braket(job)

    assert isinstance(result, Result)
    assert result.job is job
    assert isinstance(result.job.id, str)
    assert result.job.id


@pytest.mark.provider("braket")
def test_braket_circuit_binding_binds_task_ids():
    theta = Symbol("theta")
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        values=[{theta: 0.0}, {theta: np.pi}],
    )
    job = generate_job(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    result = run_braket(job)

    assert isinstance(result, BatchResult)
    assert isinstance(job.id, list)
    assert len(result.results) == 2
    assert [execution.job.id for execution in result.results] == job.id


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "observables, optimize_measurement, shots",
    [
        (
            [
                Observable(np.array([[1, 0.2], [0.2, -1]], dtype=np.complex128)),
                Observable(np.array([[0.5, 0.3j], [-0.3j, -0.5]], dtype=np.complex128)),
            ],
            False,
            0,
        ),
        ([Observable(pX), Observable(pZ)], True, 0),
        ([Observable(pX), Observable(pZ)], False, 0),
        (
            [
                Observable(np.array([[1, 0.2], [0.2, -1]], dtype=np.complex128)),
                Observable(np.array([[0.5, 0.3j], [-0.3j, -0.5]], dtype=np.complex128)),
            ],
            False,
            100,
        ),
        ([Observable(pX), Observable(pZ)], True, 100),
        ([Observable(pX), Observable(pZ)], False, 100),
    ],
    ids=[
        "exact-hermitian",
        "exact-pauli-grouping",
        "exact-pauli",
        "sampled-hermitian",
        "sampled-pauli-grouping",
        "sampled-pauli",
    ],
)
def test_run_braket_observables_bind_single_task_id(
    observables: list[Observable],
    optimize_measurement: bool,
    shots: int,
):
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                observables,
                shots=shots,
                optimize_measurement=optimize_measurement,
            ),
        ]
    )

    result = run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert isinstance(result.job.id, str)


@pytest.mark.provider("braket")
@pytest.mark.parametrize("shots", [0, 100], ids=["exact", "sampled"])
def test_run_braket_preserves_pauli_coefficient(shots: int):
    observable = Observable(2 * pX)
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                observable,
                shots=shots,
                optimize_measurement=False,
            ),
        ]
    )

    result = run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert result.expectation_values == pytest.approx(2)
    measure = result.job.measure
    assert isinstance(measure, ExpectationMeasure)
    assert measure.observables[0]._matrix is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.provider("braket")
def test_run_braket_exact_pauli_sums_do_not_materialize_matrices():
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                [Observable(2 * pX + pZ), Observable(-pX)],
                shots=0,
                optimize_measurement=False,
            ),
        ]
    )

    result = run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert isinstance(result.job.id, str)
    assert result.expectation_values == pytest.approx(
        {"observable_0": 2, "observable_1": -1}
    )
    measure = result.job.measure
    assert isinstance(measure, ExpectationMeasure)
    assert all(
        observable._matrix is None  # pyright: ignore[reportPrivateUsage]
        for observable in measure.observables
    )


@pytest.mark.provider("braket")
@pytest.mark.parametrize("shots", [0, 100], ids=["exact", "sampled"])
def test_run_braket_matrix_does_not_materialize_pauli(shots: int):
    matrix = np.kron(
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.eye(2, dtype=np.complex128),
    )
    circuit = QCircuit(
        [
            X(0),
            H(2),
            ExpectationMeasure(
                Observable(matrix),
                targets=[2, 0],
                shots=shots,
                optimize_measurement=True,
            ),
        ]
    )

    result = run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert isinstance(result.job.id, str)
    assert result.expectation_values == pytest.approx(1)
    measure = result.job.measure
    assert isinstance(measure, ExpectationMeasure)
    assert measure.targets == [0, 2]
    assert (
        measure.observables[0]._pauli_string  # pyright: ignore[reportPrivateUsage]
        is None
    )


@pytest.mark.provider("braket")
def test_run_braket_mixed_observables_preserve_representations():
    matrix = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                [Observable(matrix), Observable(2 * pX)],
                shots=100,
                optimize_measurement=True,
            ),
        ]
    )

    result = run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert isinstance(result.job.id, str)
    assert result.expectation_values == pytest.approx(
        {"observable_0": 1, "observable_1": 2}
    )
    measure = result.job.measure
    assert isinstance(measure, ExpectationMeasure)
    assert (
        measure.observables[0]._pauli_string  # pyright: ignore[reportPrivateUsage]
        is None
    )
    assert measure.observables[1]._matrix is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.provider("braket")
def test_run_braket_optimized_pre_measure_preserves_target_order():
    circuit = QCircuit(
        [
            X(0),
            H(2),
            ExpectationMeasure(
                [Observable(pX @ pI), Observable(pI @ pZ)],
                targets=[2, 0],
                shots=100,
                optimize_measurement=True,
            ),
        ]
    )

    result = run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert isinstance(result.job.id, str)
    assert result.expectation_values == pytest.approx(
        {"observable_0": 1, "observable_1": -1}
    )


@pytest.mark.provider("braket")
def test_run_braket_hermitian_pre_measures_preserve_results():
    pauli_x_matrix = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                [Observable(pauli_x_matrix), Observable(2 * pauli_x_matrix)],
                targets=[0],
                shots=100,
                optimize_measurement=False,
            ),
        ]
    )

    result = run(circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert isinstance(result.job.id, str)
    assert result.expectation_values == pytest.approx(
        {"observable_0": 1, "observable_1": 2}
    )


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    ("device", "expected_cost"),
    [
        (AWSDevice.AQT_IBEX_Q1, 2.65),
        (AWSDevice.IONQ_FORTE_1, 8.3),
        (AWSDevice.IONQ_FORTE_ENTERPRISE_1, 8.3),
        (AWSDevice.IQM_GARNET, 0.445),
        (AWSDevice.IQM_EMERALD, 0.46),
        (AWSDevice.RIGETTI_ANKAA_3, 0.39),
        (AWSDevice.RIGETTI_CEPHEUS_1_108Q, 0.3425),
    ],
    ids=[
        "ibex-q1",
        "forte-1",
        "forte-enterprise-1",
        "iqm-garnet",
        "iqm-emerald",
        "ankaa-3",
        "cepheus-1",
    ],
)
def test_estimate_cost_for_supported_qpus(
    device: AWSDevice,
    expected_cost: float,
    monkeypatch: pytest.MonkeyPatch,
):
    device_name = device.value.split("/")[-1]
    if device == AWSDevice.AQT_IBEX_Q1:
        device_name = "IBEX-Q1"
    expected_filters = {
        "Region Code": device.get_region(),
        "DeviceName": device_name,
    }
    prices = {
        ("IBEX-Q1", "Quantum Task-Shot"): "0.0235",
        ("Forte-1", "Quantum Task-Shot"): "0.08",
        ("Forte-Enterprise-1", "Quantum Task-Shot"): "0.08",
        ("Garnet", "Quantum Task-Shot"): "0.00145",
        ("Emerald", "Quantum Task-Shot"): "0.00160",
        ("Ankaa-3", "Quantum Task-Shot"): "0.0009",
        ("Cepheus-1-108Q", "Quantum Task-Shot"): "0.000425",
    }
    calls: list[dict[str, str]] = []

    def price_search(**filters: str) -> list[dict[str, str]]:
        calls.append(filters)
        product_family = filters["Product Family"]
        price = (
            "0.30"
            if product_family == "Quantum Task"
            else prices[(filters["DeviceName"], product_family)]
        )
        return [{"Currency": "USD", "PricePerUnit": price}]

    monkeypatch.setattr("braket.tracking.pricing.price_search", price_search)
    circuit = QCircuit([H(0), BasisMeasure(shots=100)])
    job = generate_job(circuit, device)

    assert estimate_cost_single_job(job) == pytest.approx(expected_cost)
    assert calls == [
        {**expected_filters, "Product Family": "Quantum Task"},
        {**expected_filters, "Product Family": "Quantum Task-Shot"},
    ]


@pytest.mark.provider("braket")
def test_estimate_cost_fails_when_price_list_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    def price_search(**filters: str) -> list[dict[str, str]]:
        raise OSError("price list unavailable")

    monkeypatch.setattr("braket.tracking.pricing.price_search", price_search)
    circuit = QCircuit([H(0), BasisMeasure(shots=100)])
    job = generate_job(circuit, AWSDevice.IQM_GARNET)

    with pytest.raises(
        AWSBraketRemoteExecutionError,
        match="Unable to retrieve the current Amazon Braket prices",
    ):
        estimate_cost_single_job(job)


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "device",
    [
        AWSDevice.BRAKET_TN1_SIMULATOR,
        AWSDevice.IONQ_ARIA_1,
        AWSDevice.IONQ_ARIA_2,
    ],
    ids=["tn1", "aria-1", "aria-2"],
)
def test_estimate_cost_rejects_retired_device(device: AWSDevice):
    circuit = QCircuit([H(0), BasisMeasure(shots=100)])
    job = generate_job(circuit, device)

    with pytest.raises(DeviceJobIncompatibleError, match="retired device"):
        estimate_cost_single_job(job)


@pytest.mark.provider("braket")
def test_estimate_cost_rejects_analog_device():
    circuit = QCircuit([H(0), BasisMeasure(shots=100)])
    job = generate_job(circuit, AWSDevice.QUERA_AQUILA)

    with pytest.raises(DeviceJobIncompatibleError, match="MPQP gate-based jobs"):
        estimate_cost_single_job(job)


@pytest.mark.provider("braket")
def remote_braket_execution_binds_task_arn():
    circuit = QCircuit([H(0), BasisMeasure([0], shots=1)])

    result = run(circuit, AWSDevice.BRAKET_SV1_SIMULATOR)

    assert isinstance(result.job.id, str)
    assert result.job.id.startswith("arn:aws:braket:")


if "--long-costly" in sys.argv:
    test_remote_braket_execution_binds_task_arn = remote_braket_execution_binds_task_arn


@pytest.mark.provider("braket")
def test_braket_binding_preserves_global_phase():
    theta = Symbol("theta")
    circuit = QCircuit([Ry(theta, 0)])
    circuit.input_g_phase = 0.43
    binding = CircuitBinding(circuit, values=[{theta: 0.0}, {theta: 0.7}])

    results = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert isinstance(results, BatchResult)
    assert len(results.results) == 2
    for result, angle in zip(results.results, [0.0, 0.7]):
        expected = np.exp(0.43j) * np.array([np.cos(angle / 2), np.sin(angle / 2)])
        np.testing.assert_allclose(result.state_vector.vector, expected, atol=1e-10)
