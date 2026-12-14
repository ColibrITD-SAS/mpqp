"""IBM execution checks, including offline Runtime submission regressions.

Runtime factories and backend lookups are patched in submission tests so no
credentials or remote jobs are used. Real transpilation and PUB validation are
retained to check layouts, parameter values, and the selected hardware target.
"""

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import (
    PrimitiveResult,
    PubResult,
    SamplerPubResult,
    StatevectorEstimator,
)
from qiskit.primitives.containers import BitArray, DataBin
from qiskit.primitives.containers.estimator_pub import EstimatorPub
from qiskit.primitives.containers.sampler_pub import SamplerPub
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from sympy import Symbol

from mpqp import (
    BatchResult,
    CircuitBinding,
    IBMDevice,
    Job,
    JobType,
    QCircuit,
    Result,
    get_remote_result,
    run,
)
from mpqp.execution._execution_context import ExecutionContext
from mpqp.execution.job import JobStatus
from mpqp.execution.providers import ibm as ibm_provider
from mpqp.execution.providers.ibm import extract_result, run_ibm, submit_remote_ibm
from mpqp.execution.providers.providers_params import QiskitParams
from mpqp.execution.runner import generate_job
from mpqp.gates import *
from mpqp.measures import *
from mpqp.noise import AmplitudeDamping
from mpqp.tools.errors import DeviceJobIncompatibleError, IBMRemoteExecutionError


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("mode", ["sample", "finite", "exact"])
def test_noisy_aer_reuses_one_backend_for_preparation_and_execution(
    monkeypatch: pytest.MonkeyPatch, batched: bool, mode: str
) -> None:
    created: list[AerSimulator] = []
    prepared: list[AerSimulator] = []
    executed: list[AerSimulator] = []
    original_init = AerSimulator.__init__
    original_prepare = QCircuit.to_other_device
    original_run = AerSimulator.run
    device = IBMDevice.AER_SIMULATOR_DENSITY_MATRIX

    def track_init(backend: AerSimulator, *args: Any, **kwargs: Any) -> None:
        original_init(backend, *args, **kwargs)
        created.append(backend)

    def track_prepare(circuit: QCircuit, *args: Any, **kwargs: Any):
        backend = kwargs.get("backend_sim")
        assert isinstance(backend, AerSimulator)
        assert backend.options.method == device.value
        assert backend.options.noise_model.noise_instructions == ["ry"]
        assert backend.options.noise_model.noise_qubits == [noisy_target]
        prepared.append(backend)
        return original_prepare(circuit, *args, **kwargs)

    def track_run(backend: AerSimulator, *args: Any, **kwargs: Any):
        assert backend.options.method == device.value
        assert backend.options.noise_model.noise_instructions == ["ry"]
        assert backend.options.noise_model.noise_qubits == [noisy_target]
        executed.append(backend)
        return original_run(backend, *args, **kwargs)

    theta = Symbol("theta")
    measurement = (
        BasisMeasure([0, 1], shots=64)
        if mode == "sample"
        else ExpectationMeasure(
            Observable(np.diag([1, 1, -1, -1])),
            shots=0 if mode == "exact" else 64,
        )
    )
    noise = AmplitudeDamping(1.0, targets=[0], gates=[Ry])
    circuit = QCircuit([Ry(theta if batched else np.pi, 0), Ry(np.pi, 1)])
    executable: QCircuit | CircuitBinding
    if batched:
        executable = CircuitBinding(
            circuit,
            values=[{theta: np.pi}, {theta: -np.pi}],
            measurements=measurement,
            noises=[noise],
        )
    else:
        circuit.add([measurement, noise])
        executable = circuit
    assert (executable.noises or [])[0] is noise

    monkeypatch.setattr(AerSimulator, "__init__", track_init)
    monkeypatch.setattr(QCircuit, "to_other_device", track_prepare)
    monkeypatch.setattr(AerSimulator, "run", track_run)

    for noisy_target in (0, 1, 0):
        noise.targets[:] = [noisy_target]
        batch = run(executable, device)
        results = batch.results if isinstance(batch, BatchResult) else [batch]
        assert len(results) == (2 if batched else 1)
        for result in results:
            if mode == "sample":
                assert result.counts == (
                    [0, 0, 64, 0] if noisy_target else [0, 64, 0, 0]
                )
            else:
                assert result.expectation_values == pytest.approx(1 - 2 * noisy_target)
        assert len(created) == 1
        assert prepared == created
        assert executed
        if mode != "finite":
            assert all(backend is created[0] for backend in executed)
        created.clear()
        prepared.clear()
        executed.clear()


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("observable", [False, True])
def test_noisy_aer_binding_keeps_circuit_specific_noise_models_in_order(
    observable: bool,
) -> None:
    ry = QCircuit([Ry(np.pi, 0), X(1)])
    x = QCircuit([X(0), X(1)])
    measurement = (
        ExpectationMeasure(Observable(np.diag([1, 1, -1, -1])), shots=0)
        if observable
        else BasisMeasure([0, 1], shots=64)
    )
    binding = CircuitBinding(
        [ry, x, ry],
        measurements=measurement,
        noises=[AmplitudeDamping(1.0, targets=[0])],
    )

    results = run(binding, IBMDevice.AER_SIMULATOR_DENSITY_MATRIX)

    assert [result.input_circuit for result in results] == [ry, x, ry]
    if observable:
        assert [result.expectation_values for result in results] == pytest.approx(
            [1] * 3
        )
    else:
        assert [result.counts for result in results] == [[0, 64, 0, 0]] * 3


@pytest.mark.provider("qiskit")
def remote_ibm_execution_binds_job_id():
    circuit = QCircuit([H(0), BasisMeasure([0], shots=1)])
    job = generate_job(circuit, IBMDevice.IBM_LEAST_BUSY)

    job_id, ibm_job = submit_remote_ibm(job)

    assert job_id == ibm_job.job_id()
    assert job.id == job_id

    assert isinstance(job.device, IBMDevice)
    result = extract_result(ibm_job.result(), job, job.device)

    assert isinstance(result, Result)
    assert result.job.id == job_id


if "--long-costly" in sys.argv:
    test_remote_ibm_execution_binds_job_id = remote_ibm_execution_binds_job_id


@pytest.mark.provider("qiskit")
def test_ibm_circuit_binding_binds_job_id():
    theta = Symbol("theta")
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        values=[{theta: 0.0}, {theta: np.pi}],
    )
    job = generate_job(binding, IBMDevice.AER_SIMULATOR)

    result = run_ibm(job)

    assert isinstance(result, BatchResult)
    assert isinstance(job.id, str)
    assert len(result.results) == 2
    assert all(execution.job.id == job.id for execution in result.results)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("submit_only", [False, True], ids=["run", "submit"])
@pytest.mark.parametrize("observable", [False, True], ids=["sampler", "estimator"])
def test_ibm_session_preserves_instance_and_options(
    monkeypatch: pytest.MonkeyPatch, submit_only: bool, observable: bool
):
    import qiskit_ibm_runtime

    from mpqp import submit
    from mpqp.execution import ExecutionMode
    from mpqp.execution.connection import ibm_connection

    shots = 32
    measurement = (
        ExpectationMeasure(Observable(pZ), shots=shots)
        if observable
        else BasisMeasure([0], shots=shots)
    )
    circuit = QCircuit([measurement], nb_qubits=1)
    device = IBMDevice.IBM_LEAST_BUSY
    options = {
        "environment": {"private": True, "job_tags": ["session-test"]},
        "execution": {"init_qubits": False},
    }
    params = QiskitParams(instance="requested-instance", options=options)
    backend = GenericBackendV2(2, seed=235)
    backend_lookup = Mock(side_effect=[backend, GenericBackendV2(3, seed=236)])
    session = object()
    session_lookup = Mock(return_value=session)

    data = (
        PubResult(
            DataBin(evs=np.array([1.0]), stds=np.array([0.0])),
            metadata={"shots": shots},
        )
        if observable
        else SamplerPubResult(DataBin(c=BitArray.from_counts({"0": shots})))
    )
    remote_job = Mock()
    remote_job.job_id.return_value = "session-job"
    remote_job.backend.return_value = SimpleNamespace(name="ibm_fez")
    remote_job.result.return_value = PrimitiveResult([data])
    primitive = Mock()
    primitive.options = SimpleNamespace()
    primitive.run.return_value = remote_job
    primitive_factory = Mock(return_value=primitive)

    monkeypatch.setattr(ibm_provider, "get_backend", backend_lookup)
    monkeypatch.setattr(ibm_connection, "get_backend", backend_lookup)
    monkeypatch.setattr(ibm_connection, "get_or_create_ibm_session", session_lookup)
    monkeypatch.setattr(qiskit_ibm_runtime, "EstimatorV2", primitive_factory)
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", primitive_factory)

    if submit_only:
        job_id, job = submit(
            circuit, device, provider_params=params, mode=ExecutionMode.SESSION
        )
        assert job_id == "session-job"
        remote_job.result.assert_not_called()
        service = Mock()
        service.job.return_value = remote_job
        monkeypatch.setattr(ibm_provider, "get_QiskitRuntimeService", lambda: service)
        recovered = get_remote_result(job)
        service.job.assert_called_once_with(job_id)
        service.jobs.assert_not_called()
        assert isinstance(recovered, Result)
        assert recovered.shots == shots
        assert recovered.job.id == job_id
        assert recovered.job.status == JobStatus.DONE
        if observable:
            assert recovered.expectation_values == pytest.approx(1.0)
        else:
            assert recovered.counts == [shots, 0]
    else:
        result = run(
            circuit, device, provider_params=params, mode=ExecutionMode.SESSION
        )
        assert result.shots == shots
        if observable:
            assert result.expectation_values == pytest.approx(1.0)
        else:
            assert result.counts == [shots, 0]
        job = result.job
        assert job.status == JobStatus.DONE
    assert job.id == "session-job"
    assert job.mode == ExecutionMode.SESSION
    backend_lookup.assert_called_once_with(device, "requested-instance")
    session_lookup.assert_called_once_with(backend)
    primitive_factory.assert_called_once_with(mode=session, options=options)
    assert params.options == options
    payload = primitive.run.call_args.args[0][0]
    prepared = EstimatorPub.coerce(payload).circuit if observable else payload
    assert isinstance(prepared, QuantumCircuit)
    assert prepared.num_qubits == backend.num_qubits


@pytest.mark.provider("qiskit")
def test_ibm_recovers_ordinary_batch_by_parent_id(monkeypatch: pytest.MonkeyPatch):
    service = Mock()
    remote_job = service.job.return_value
    remote_job.status.return_value = "DONE"
    remote_job.backend.return_value = SimpleNamespace(name="ibm_fez")
    remote_job.result.return_value = PrimitiveResult(
        [
            PubResult(DataBin(evs=np.array([value])), metadata={"shots": shots})
            for value, shots in [(-1.0, 32), (1.0, 128)]
        ]
    )
    monkeypatch.setattr(ibm_provider, "get_QiskitRuntimeService", lambda: service)

    batch = get_remote_result("parent-job", IBMDevice.IBM_FEZ)

    service.job.assert_called_once_with("parent-job")
    service.jobs.assert_not_called()
    assert isinstance(batch, BatchResult)
    assert [item.expectation_values for item in batch] == pytest.approx([-1, 1])
    assert [item.shots for item in batch] == [32, 128]
    assert all(item.job.id == "parent-job" for item in batch)
    assert all(item.job.status == JobStatus.DONE for item in batch)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("observable", [False, True], ids=["sampler", "estimator"])
def test_ibm_vectorized_recovery_requires_context(
    monkeypatch: pytest.MonkeyPatch, observable: bool
):
    service = Mock()
    data = (
        PubResult(DataBin(evs=np.array([[1.0], [-1.0]]), shape=(2, 1)))
        if observable
        else SamplerPubResult(
            DataBin(c=BitArray.from_samples(["0", "1"]).reshape(2, 1), shape=(2,))
        )
    )
    service.job.return_value.result.return_value = PrimitiveResult([data])
    monkeypatch.setattr(ibm_provider, "get_QiskitRuntimeService", lambda: service)

    with pytest.raises(NotImplementedError, match="original execution context"):
        get_remote_result("binding-job", IBMDevice.IBM_FEZ)


@pytest.mark.provider("qiskit")
@pytest.mark.filterwarnings(
    "ignore:Options .* have no effect in local testing mode.:UserWarning"
)
@pytest.mark.parametrize("shots", [(1,), (100, 100), (100, 1000, 1571, 100)])
def test_ibm_batch_preserves_each_shot_count(
    monkeypatch: pytest.MonkeyPatch, shots: tuple[int, ...]
):
    import qiskit_ibm_runtime
    from qiskit_ibm_runtime import EstimatorV2

    from mpqp.execution import ExecutionMode
    from mpqp.execution.connection import ibm_connection

    backend = AerSimulator(max_parallel_threads=1)
    estimators: list[EstimatorV2] = []

    def local_estimator(mode: object, options: dict[str, Any]) -> EstimatorV2:
        assert mode is backend
        estimator = EstimatorV2(mode=backend, options=options)
        estimators.append(estimator)
        return estimator

    monkeypatch.setattr(ibm_provider, "get_backend", lambda *_args: backend)
    monkeypatch.setattr(ibm_connection, "get_backend", lambda *_args: backend)
    monkeypatch.setattr(qiskit_ibm_runtime, "EstimatorV2", local_estimator)
    options = {
        "default_shots": 17,
        "default_precision": 0.25,
        "twirling": {
            "enable_gates": True,
            "enable_measure": True,
            "num_randomizations": 8,
            "shots_per_randomization": 13,
        },
        "environment": {"job_tags": ["batch-shots"]},
    }
    params = QiskitParams(options=options)
    circuits = [
        QCircuit(
            [
                X(0) if index % 2 == 0 else Id(0),
                ExpectationMeasure(Observable(pZ), shots=count),
            ]
        )
        for index, count in enumerate(shots)
    ]

    batch = run(
        circuits,
        IBMDevice.IBM_BRISBANE,
        provider_params=params,
        mode=ExecutionMode.BATCH,
    )

    assert [result.shots for result in batch] == list(shots)
    assert [result.expectation_values for result in batch] == pytest.approx(
        [-1.0 if index % 2 == 0 else 1.0 for index in range(len(shots))]
    )
    assert batch[0].job.id is not None
    assert all(result.job.id == batch[0].job.id for result in batch)
    assert all(result.job.status == JobStatus.DONE for result in batch)
    assert len(estimators) == 1
    twirling = getattr(estimators[0].options, "twirling")
    assert twirling.enable_gates is False
    assert twirling.enable_measure is False
    assert twirling.num_randomizations == 1
    assert twirling.shots_per_randomization == "auto"
    assert params.options == options


@pytest.mark.provider("qiskit")
def test_ibm_batch_rejects_zero_shots_without_submission(
    monkeypatch: pytest.MonkeyPatch,
):
    import qiskit_ibm_runtime

    from mpqp.execution import ExecutionMode

    primitive_factory = Mock()
    monkeypatch.setattr(ibm_provider, "get_backend", lambda *_args: SimpleNamespace())
    monkeypatch.setattr(qiskit_ibm_runtime, "EstimatorV2", primitive_factory)
    circuit = QCircuit([ExpectationMeasure(Observable(pZ), shots=0)], nb_qubits=1)
    with pytest.raises(DeviceJobIncompatibleError, match="cannot be computed exactly"):
        run([circuit], IBMDevice.IBM_BRISBANE, mode=ExecutionMode.BATCH)
    primitive_factory.return_value.run.assert_not_called()


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("noisy_index", [0, 1])
def test_ibm_batch_rejects_noise_before_backend_lookup(
    monkeypatch: pytest.MonkeyPatch, noisy_index: int
):
    from mpqp import Depolarizing
    from mpqp.execution import ExecutionMode

    backend_lookup = Mock(side_effect=AssertionError("Unexpected backend lookup"))
    primitive_factory = Mock()
    monkeypatch.setattr(ibm_provider, "get_backend", backend_lookup)
    monkeypatch.setattr("qiskit_ibm_runtime.EstimatorV2", primitive_factory)
    circuits = [
        QCircuit([X(0), ExpectationMeasure(Observable(pZ), shots=100)])
        for _ in range(2)
    ]
    circuits[noisy_index].add(Depolarizing(1))
    with pytest.raises(DeviceJobIncompatibleError, match="NoiseModels"):
        run(circuits, IBMDevice.IBM_BRISBANE, mode=ExecutionMode.BATCH)
    backend_lookup.assert_not_called()
    primitive_factory.assert_not_called()


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("cached", [False, True])
def test_ibm_batch_uses_selected_backend_for_parameter_sweep(
    monkeypatch: pytest.MonkeyPatch, cached: bool
):
    from mpqp.execution import ExecutionMode
    from mpqp.execution.connection import ibm_connection

    device = IBMDevice.IBM_LEAST_BUSY
    backend = GenericBackendV2(2, seed=235)
    backend_lookup = Mock(side_effect=[backend, GenericBackendV2(3, seed=236)])
    monkeypatch.setattr(ibm_provider, "get_backend", backend_lookup)
    monkeypatch.setattr(ibm_connection, "get_backend", backend_lookup)
    theta = Symbol("theta", real=True)
    circuit = QCircuit([Ry(theta, 0), ExpectationMeasure(Observable(pZ), shots=100)])
    if cached:
        circuit.transpiled_circuit[device] = circuit.to_other_device(
            device, backend_sim=backend
        )
        circuit.bind_parameters(device, {theta: np.pi / 2})
        monkeypatch.setattr(
            QCircuit,
            "to_other_device",
            Mock(side_effect=AssertionError("Unexpected retranspilation")),
        )
    remote_job = Mock()
    remote_job.job_id.return_value = "batch-job"
    remote_job.result.return_value = PrimitiveResult(
        [
            PubResult(
                DataBin(evs=np.array([value]), stds=np.array([0.0])),
                metadata={"shots": 100},
            )
            for value in (1.0, -1.0)
        ]
    )
    primitive = Mock(options=SimpleNamespace())
    primitive.run.return_value = remote_job
    factory = Mock(return_value=primitive)
    monkeypatch.setattr("qiskit_ibm_runtime.EstimatorV2", factory)
    batch = run(
        circuit,
        device,
        values=[{theta: 0.0}, {theta: np.pi}],
        mode=ExecutionMode.BATCH,
        provider_params=QiskitParams(instance="selected-instance"),
    )
    backend_lookup.assert_called_once_with(device, "selected-instance")
    assert factory.call_args.kwargs["mode"] is backend
    primitive.run.assert_called_once()
    pubs = [EstimatorPub.coerce(pub) for pub in primitive.run.call_args.args[0]]
    assert len(pubs) == 2
    assert all(pub.circuit.num_qubits == 2 for pub in pubs)
    exact = (
        StatevectorEstimator()
        .run([(pub.circuit, pub.observables) for pub in pubs])
        .result()
    )
    assert [
        float(exact[index].data["evs"][0]) for index in range(len(exact))
    ] == pytest.approx([1.0, -1.0])
    assert isinstance(batch, BatchResult)
    assert [result.expectation_values for result in batch.results] == pytest.approx(
        [1.0, -1.0]
    )
    assert circuit.variables() == {theta}


@pytest.mark.provider("qiskit")
def test_ibm_batch_rejects_cache_for_incompatible_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    from qiskit_ibm_runtime.exceptions import IBMInputValueError

    from mpqp.execution import ExecutionMode

    device = IBMDevice.IBM_LEAST_BUSY
    circuit = QCircuit([X(0), ExpectationMeasure(Observable(pZ), shots=100)])
    circuit.transpiled_circuit[device] = circuit.to_other_device(
        device, backend_sim=GenericBackendV2(3, seed=235)
    )
    monkeypatch.setattr(
        ibm_provider, "get_backend", Mock(return_value=GenericBackendV2(2, seed=236))
    )
    factory = Mock()
    monkeypatch.setattr("qiskit_ibm_runtime.EstimatorV2", factory)
    with pytest.raises(IBMInputValueError):
        run(circuit, device, mode=ExecutionMode.BATCH)
    factory.return_value.run.assert_not_called()


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("session", [False, True])
def test_failed_ibm_result_does_not_mark_jobs_done(
    monkeypatch: pytest.MonkeyPatch, session: bool
):
    from mpqp.execution.connection import ibm_connection

    jobs = [generate_job(QCircuit(1), IBMDevice.IBM_BRISBANE) for _ in range(2)]
    remote_job = Mock()
    remote_job.result.side_effect = RuntimeError("Result unavailable")
    submission = Mock(return_value=("job-id", remote_job))
    monkeypatch.setattr(ibm_provider, "submit_remote_ibm_session", submission)
    monkeypatch.setattr(ibm_provider, "submit_remote_ibm_batch", submission)
    monkeypatch.setattr(ibm_provider, "get_backend", Mock())
    monkeypatch.setattr(ibm_connection, "get_or_create_ibm_session", Mock())

    with pytest.raises(RuntimeError, match="Result unavailable"):
        if session:
            ibm_provider.run_remote_ibm_session(jobs[0])
        else:
            ibm_provider.run_remote_ibm_batch(jobs)

    assert all(job.status == JobStatus.INIT for job in jobs)


class _FakeQctrlRun:
    def __init__(self, result: Any, status: str = "DONE"):
        self.job_id = "qctrl-job-id"
        self._result = result
        self._status = status

    def result(self):
        return self._result

    def status(self):
        return self._status


class _FakeQctrlFunction:
    provider = "q-ctrl"

    def __init__(self, run: _FakeQctrlRun):
        self._run = run
        self.run_kwargs: dict[str, Any] | None = None

    def run(self, **kwargs: Any):
        self.run_kwargs = kwargs
        return self._run


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("public_run", [False, True])
def test_ibm_batch_rejects_qctrl_before_backend_lookup(
    monkeypatch: pytest.MonkeyPatch, public_run: bool
):
    from mpqp.execution.job import ExecutionMode

    function = Mock()
    params = QiskitParams(qctrl_function=function)
    circuit = QCircuit([ExpectationMeasure(Observable(pZ), shots=100)])
    backend_lookup = Mock(side_effect=AssertionError("Unexpected backend lookup"))
    monkeypatch.setattr(ibm_provider, "get_backend", backend_lookup)

    with pytest.raises(ValueError, match="batch execution does not support Q-CTRL"):
        if public_run:
            run(
                circuit,
                IBMDevice.IBM_BRISBANE,
                provider_params=params,
                mode=ExecutionMode.BATCH,
            )
        else:
            job = generate_job(circuit, IBMDevice.IBM_BRISBANE)
            ibm_provider.submit_remote_ibm_batch([job], params)

    backend_lookup.assert_not_called()
    function.run.assert_not_called()


class _FakeRemoteDevice:
    value = "ibm_fake"

    def is_simulator(self):
        return False


class _FakeBinding:
    shots = 256

    def __init__(self, pubs_with_context: list[tuple[Any, list[Any]]]):
        self._pubs_with_context = pubs_with_context


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("physical_qubits", [2, 3])
def test_remote_observables_apply_layout_to_cached_logical_translation(
    monkeypatch: pytest.MonkeyPatch, batched: bool, physical_qubits: int
):
    import qiskit_ibm_runtime

    device = IBMDevice.IBM_BRISBANE
    measure = ExpectationMeasure(Observable(pZ @ pI), shots=100)
    measure.pre_transpile_observables(device)
    cached = measure.observables[0].pre_transpiled[device]
    assert isinstance(cached, SparsePauliOp)

    logical = QuantumCircuit(2)
    logical.x(0)
    coupling_map = [[0, 1], [1, 0]]
    if physical_qubits == 3:
        coupling_map += [[1, 2], [2, 1]]
    physical = transpile(
        logical,
        coupling_map=coupling_map,
        initial_layout=[1, 0],
        basis_gates=["x", "sx", "rz", "cx"],
        optimization_level=0,
    )
    job = generate_job(QCircuit([X(0), measure], nb_qubits=2), device)
    assert isinstance(job.circuit, QCircuit)
    job.circuit.transpiled_circuit[device] = physical
    submitted = []

    class FakeEstimator:
        def __init__(self, **_kwargs: Any):
            self.options = SimpleNamespace()

        def run(self, pubs: list[Any]):
            pub = EstimatorPub.coerce(pubs[0])
            submitted.append(pub)
            assert pub.circuit.num_qubits == physical_qubits
            exact = StatevectorEstimator().run([(pub.circuit, pub.observables)])
            assert exact.result()[0].data["evs"][0] == pytest.approx(-1)
            return SimpleNamespace(job_id=lambda: "mock-ibm-job")

    monkeypatch.setattr(qiskit_ibm_runtime, "EstimatorV2", FakeEstimator)
    monkeypatch.setattr(qiskit_ibm_runtime, "Session", lambda **_kwargs: object())
    monkeypatch.setattr(
        ibm_provider,
        "get_backend",
        lambda *_args: GenericBackendV2(physical_qubits, seed=235),
    )

    if batched:
        ibm_provider.submit_remote_ibm_batch([job])
    else:
        ibm_provider.submit_remote_ibm(job)

    assert len(submitted) == 1
    assert cached.to_list() == [("IZ", 1 + 0j)]


def test_qiskit_params_copy_options():
    assert QiskitParams().get_options() == {}

    options: dict[str, Any] = {
        "environment": {"job_tags": ["experiment"], "private": True}
    }
    params = QiskitParams(options=options)
    options["environment"]["job_tags"].append("mutated")

    assert params.options == {
        "environment": {"job_tags": ["experiment"], "private": True}
    }

    returned = params.get_options()
    returned["environment"]["job_tags"].append("sdk-mutation")
    assert params.options == {
        "environment": {"job_tags": ["experiment"], "private": True}
    }


def test_adapt_qctrl_options():
    function: Any = _FakeQctrlFunction(_FakeQctrlRun(object()))

    assert QiskitParams(
        qctrl_function=function,
        options={
            "environment": {
                "job_tags": ["experiment"],
                "private": False,
                "log_level": "INFO",
            },
            "session_id": "session-id",
        },
    ).get_options() == {
        "job_tags": ["experiment"],
        "private": False,
        "log_level": "INFO",
        "session_id": "session-id",
    }

    with pytest.raises(ValueError, match="Conflicting option 'job_tags'"):
        QiskitParams(
            qctrl_function=function,
            options={
                "job_tags": ["top-level"],
                "environment": {"job_tags": ["environment"]},
            },
        ).get_options()


def test_extract_estimator_pubs_result_uses_execution_context():
    job = Job(
        JobType.OBSERVABLE,
        QCircuit([X(0), ExpectationMeasure(Observable(pZ), shots=1000)]),
        IBMDevice.AER_SIMULATOR,
    )
    pub_result = PubResult(
        DataBin(
            evs=np.array([-1.0]),
            stds=np.array([0.1]),
            shape=(1,),
        ),
        metadata={"shots": 1000},
    )

    extract_pubs = ibm_provider._extract_estimator_pubs_result  # pyright: ignore
    result = extract_pubs([pub_result], job, [[ExecutionContext(job, 0)]])

    assert isinstance(result, Result)
    assert result.expectation_values == pytest.approx(-1.0)
    assert result.error == pytest.approx(0.1)


def test_qctrl_observable_uses_function_result(monkeypatch: pytest.MonkeyPatch):
    contexts = [object()]
    qiskit_circuit = QuantumCircuit(1)
    observable = SparsePauliOp("Z")
    circuit = _FakeBinding([((qiskit_circuit, [[observable]]), contexts)])
    qctrl_result = PrimitiveResult([])
    expected = object()
    function: Any = _FakeQctrlFunction(_FakeQctrlRun(qctrl_result))
    params = QiskitParams(
        qctrl_function=function,
        options={"environment": {"job_tags": ["experiment"]}},
    )
    job: Any = type(
        "FakeJob",
        (),
        {
            "circuit": circuit,
            "device": _FakeRemoteDevice(),
            "job_type": JobType.OBSERVABLE,
            "status": JobStatus.INIT,
            "id": None,
        },
    )()

    monkeypatch.setattr(ibm_provider, "check_job_compatibility", lambda _job: None)
    monkeypatch.setattr(
        "mpqp.translation.qiskit.circuitbinding_to_pubs",
        lambda binding, device, *, transpile: binding._pubs_with_context,
    )

    def extract(result: Any, root_job: Any, pubs_contexts: Any, *, fallback_shots: int):
        assert result is qctrl_result
        assert root_job is job
        assert pubs_contexts == [contexts]
        assert fallback_shots == 256
        return expected

    monkeypatch.setattr(ibm_provider, "_extract_estimator_pubs_result", extract)

    assert ibm_provider.run_qctrl_function(job, params) is expected
    assert function.run_kwargs == {
        "primitive": "estimator",
        "pubs": [(qiskit_circuit, [observable])],
        "backend_name": "ibm_fake",
        "options": {"default_shots": 256, "job_tags": ["experiment"]},
    }
    assert job.id == "qctrl-job-id"
    assert job.status == JobStatus.DONE


def test_qctrl_error_status_is_not_reported_as_done(
    monkeypatch: pytest.MonkeyPatch,
):
    function: Any = _FakeQctrlFunction(_FakeQctrlRun("provider error", status="ERROR"))
    params = QiskitParams(qctrl_function=function)
    circuit = type(
        "FakeCircuit", (), {"to_other_language": lambda self, language: object()}
    )()
    measure = type("FakeMeasure", (), {"shots": 32})()
    job: Any = type(
        "FakeJob",
        (),
        {
            "circuit": circuit,
            "measure": measure,
            "device": _FakeRemoteDevice(),
            "job_type": JobType.SAMPLE,
            "status": JobStatus.INIT,
            "id": None,
        },
    )()

    monkeypatch.setattr(ibm_provider, "check_job_compatibility", lambda _job: None)

    with pytest.raises(IBMRemoteExecutionError, match="failed"):
        ibm_provider.run_qctrl_function(job, params)

    assert job.status == JobStatus.ERROR


def test_qctrl_runs_sampling_binding_pubs_in_unroll_order(
    monkeypatch: pytest.MonkeyPatch,
):
    def execute(**kwargs: Any):
        assert kwargs["primitive"] == "sampler"
        assert len(kwargs["pubs"]) == 2
        coerced_pubs = [SamplerPub.coerce(pub) for pub in kwargs["pubs"]]
        assert [pub.shots for pub in coerced_pubs] == [32, 32]
        assert [pub.parameter_values.as_array().tolist() for pub in coerced_pubs] == [
            [0.0],
            [np.pi],
        ]
        result = PrimitiveResult(
            [
                SamplerPubResult(DataBin(c=BitArray.from_counts({"0": 32}))),
                SamplerPubResult(DataBin(c=BitArray.from_counts({"1": 32}))),
            ]
        )
        return _FakeQctrlRun(result)

    function: Any = _FakeQctrlFunction(_FakeQctrlRun(object()))
    monkeypatch.setattr(function, "run", execute)
    params = QiskitParams(qctrl_function=function)
    theta = Symbol("theta")
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        values=[{theta: 0.0}, {theta: np.pi}],
        measurements=BasisMeasure([0], shots=32),
    )

    job = Job(JobType.SAMPLE, binding, IBMDevice.IBM_FEZ)
    result = ibm_provider.run_qctrl_function(job, params)

    assert isinstance(result, BatchResult)
    assert [item.counts for item in result.results] == [[32, 0], [0, 32]]


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("job_type", [JobType.SAMPLE, JobType.OBSERVABLE])
@pytest.mark.parametrize("payload", ["unexpected response", {"message": "unexpected"}])
def test_qctrl_unsupported_result_preserves_done_status(
    monkeypatch: pytest.MonkeyPatch, job_type: JobType, payload: Any
):
    function: Any = _FakeQctrlFunction(_FakeQctrlRun(payload))
    params = QiskitParams(qctrl_function=function)
    measure = (
        BasisMeasure([0], shots=100)
        if job_type == JobType.SAMPLE
        else ExpectationMeasure(Observable(pZ), shots=100)
    )
    job = Job(job_type, QCircuit([X(0), measure]), IBMDevice.IBM_FEZ)

    def unexpected_backend(*args: Any, **kwargs: Any):
        pytest.fail("This test must not access a remote backend.")

    monkeypatch.setattr(
        "mpqp.execution.connection.ibm_connection.get_backend", unexpected_backend
    )
    with pytest.raises(
        TypeError, match="unsupported result type.*expected PrimitiveResult"
    ):
        ibm_provider.run_ibm(job, params)

    assert job.status == JobStatus.DONE
    assert job.id == "qctrl-job-id"


@pytest.mark.provider("qiskit")
def test_qctrl_sampler_accepts_primitive_result(monkeypatch: pytest.MonkeyPatch):
    payload = PrimitiveResult(
        [SamplerPubResult(DataBin(c=BitArray.from_counts({"1": 100})))]
    )
    function: Any = _FakeQctrlFunction(_FakeQctrlRun(payload))
    params = QiskitParams(qctrl_function=function)

    def unexpected_backend(*args: Any, **kwargs: Any):
        pytest.fail("This test must not access a remote backend.")

    monkeypatch.setattr(
        "mpqp.execution.connection.ibm_connection.get_backend", unexpected_backend
    )
    result = run(
        QCircuit([X(0), BasisMeasure([0], shots=100)]),
        IBMDevice.IBM_FEZ,
        provider_params=params,
    )

    assert isinstance(result, Result)
    assert result.counts == [0, 100]
    assert result.job.status == JobStatus.DONE


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("execution", ["sampler", "estimator", "binding"])
def test_qctrl_submits_logical_circuits(
    monkeypatch: pytest.MonkeyPatch, execution: str
):
    class SubmissionCaptured(Exception):
        pass

    def capture_submission(**kwargs: Any):
        pub = kwargs["pubs"][0]
        circuit = pub[0]
        assert circuit.num_qubits == 2
        assert circuit.layout is None
        state = Statevector.from_instruction(circuit.remove_final_measurements(False))
        if execution == "sampler":
            assert circuit.count_ops()["measure"] == 2
            assert state.probabilities_dict() == {"01": 1.0}
        else:
            observable = pub[1][0]
            assert observable.num_qubits == 2
            assert state.expectation_value(observable) == pytest.approx(-1.0)
        raise SubmissionCaptured

    def unexpected_backend(*args: Any, **kwargs: Any):
        pytest.fail("Q-CTRL submission must not fetch a hardware backend.")

    monkeypatch.setattr(
        "mpqp.execution.connection.ibm_connection.get_backend", unexpected_backend
    )
    function: Any = _FakeQctrlFunction(_FakeQctrlRun(object()))
    monkeypatch.setattr(function, "run", capture_submission)
    params = QiskitParams(qctrl_function=function)
    measurement = (
        BasisMeasure([0, 1], shots=100)
        if execution == "sampler"
        else ExpectationMeasure(Observable(pZ @ pI), shots=100)
    )
    circuit = QCircuit([X(0), measurement], nb_qubits=2)
    if execution == "binding":
        # A cached hardware observable must not replace its logical counterpart.
        assert isinstance(measurement, ExpectationMeasure)
        monkeypatch.setattr(
            measurement.observables[0],
            "pre_transpiled",
            {IBMDevice.IBM_FEZ: SparsePauliOp("III")},
        )
        execution_input = CircuitBinding(circuit)
    else:
        execution_input = circuit

    with pytest.raises(SubmissionCaptured):
        run(execution_input, IBMDevice.IBM_FEZ, provider_params=params)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "execution", ["multiple_observables", "sweep", "multi_observable_sweep", "ragged"]
)
def test_qctrl_preserves_parameter_observable_pairs(
    monkeypatch: pytest.MonkeyPatch, execution: str
):
    def execute(**kwargs: Any):
        result = StatevectorEstimator().run(kwargs["pubs"]).result()
        for index in range(len(result)):
            # Isolate PUB pairing from Q-CTRL's separate metadata contract.
            result[index].metadata["shots"] = 100
        return _FakeQctrlRun(result)

    def unexpected_backend(*args: Any, **kwargs: Any):
        pytest.fail("This test must not access a remote backend.")

    monkeypatch.setattr(
        "mpqp.execution.connection.ibm_connection.get_backend", unexpected_backend
    )
    function: Any = _FakeQctrlFunction(_FakeQctrlRun(object()))
    monkeypatch.setattr(function, "run", execute)
    params = QiskitParams(qctrl_function=function)
    z = Observable(pZ, label="z")
    x = Observable(pX, label="x")
    theta = Symbol("theta")
    execution_input: QCircuit | CircuitBinding
    if execution == "multiple_observables":
        execution_input = QCircuit([X(0), ExpectationMeasure([z, x], shots=100)])
        expected = [{"z": -1.0, "x": 0.0}]
    elif execution == "ragged":
        execution_input = CircuitBinding(
            QCircuit([X(0)]),
            measurements=[
                ExpectationMeasure(z, shots=100),
                ExpectationMeasure([z, x], shots=100),
            ],
        )
        expected = [-1.0, {"z": -1.0, "x": 0.0}]
    else:
        observables = [z, x] if execution == "multi_observable_sweep" else [z]
        execution_input = CircuitBinding(
            QCircuit([Ry(theta, 0), ExpectationMeasure(observables, shots=100)]),
            values=[{theta: 0.0}, {theta: np.pi}],
        )
        expected = (
            [{"z": 1.0, "x": 0.0}, {"z": -1.0, "x": 0.0}]
            if execution == "multi_observable_sweep"
            else [1.0, -1.0]
        )

    result = run(execution_input, IBMDevice.IBM_FEZ, provider_params=params)
    results = result.results if isinstance(result, BatchResult) else [result]
    assert len(results) == len(expected)
    for item, expected_value in zip(results, expected):
        assert item.expectation_values == pytest.approx(expected_value)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("reported_shots", [None, 73])
@pytest.mark.parametrize("binding", [False, True])
def test_qctrl_estimator_shot_metadata(
    monkeypatch: pytest.MonkeyPatch, reported_shots: int | None, binding: bool
):
    metadata: dict[str, int | None] = {"precision": None}
    if reported_shots is not None:
        metadata["shots"] = reported_shots
    pub_result = PubResult(
        DataBin(evs=np.array([-1.0]), stds=np.array([0.1]), shape=(1,)),
        metadata=metadata.copy(),
    )
    function: Any = _FakeQctrlFunction(_FakeQctrlRun(PrimitiveResult([pub_result])))
    params = QiskitParams(qctrl_function=function)
    measure = ExpectationMeasure(Observable(pZ), shots=100)
    execution_input = (
        CircuitBinding(QCircuit([X(0)]), measurements=measure)
        if binding
        else QCircuit([X(0), measure])
    )

    def unexpected_backend(*args: Any, **kwargs: Any):
        pytest.fail("This test must not access a remote backend.")

    monkeypatch.setattr(
        "mpqp.execution.connection.ibm_connection.get_backend", unexpected_backend
    )
    result = run(execution_input, IBMDevice.IBM_FEZ, provider_params=params)
    item = result.results[0] if isinstance(result, BatchResult) else result

    assert item.expectation_values == pytest.approx(-1.0)
    assert item.shots == (reported_shots if reported_shots is not None else 100)
    assert function.run_kwargs["options"]["default_shots"] == 100
    assert pub_result.metadata == metadata


@pytest.mark.provider("qiskit")
def test_extract_result_accepts_estimator_primitive_result():
    """Remote jobs (``RuntimeJobV2.result()``) return a ``PrimitiveResult``,
    with or without an MPQP job attached.
    This test produces locally a PrimitiveResult and pass to extract result
    to test that the extraction is happening correctly."""

    from qiskit_ibm_runtime import EstimatorV2

    qc = QuantumCircuit(1)
    qc.x(0)
    backend = AerSimulator()
    primitive_result = (
        EstimatorV2(mode=backend)
        .run([(transpile(qc, backend), [SparsePauliOp("Z")])])
        .result()
    )
    job = Job(
        JobType.OBSERVABLE,
        QCircuit([X(0), ExpectationMeasure(Observable(pZ), shots=1000)]),
        IBMDevice.AER_SIMULATOR,
    )

    for attached_job in (job, None):  # None: path of get_result_from_ibm_job_id
        result = extract_result(primitive_result, attached_job, IBMDevice.AER_SIMULATOR)
        assert isinstance(result, Result)
        assert result.expectation_values == pytest.approx(-1.0)


@pytest.mark.provider("qiskit")
def test_extract_result_accepts_sampler_primitive_result():

    from qiskit_ibm_runtime import SamplerV2

    qc = QuantumCircuit(1, 1)  # classical register named "c", as produced by MPQP
    qc.x(0)
    qc.measure(0, 0)
    backend = AerSimulator()
    primitive_result = (
        SamplerV2(mode=backend).run([transpile(qc, backend)], shots=100).result()
    )
    job = Job(
        JobType.SAMPLE,
        QCircuit([X(0), BasisMeasure([0], shots=100)]),
        IBMDevice.AER_SIMULATOR,
    )
    result = extract_result(primitive_result, job, IBMDevice.AER_SIMULATOR)
    assert isinstance(result, Result)
    assert result.counts == [0, 100]


@pytest.mark.provider("qiskit")
def test_extract_result_accepts_1d_pub_result_with_multiple_measurements():
    job = Job(
        JobType.OBSERVABLE,
        QCircuit(
            [
                X(0),
                ExpectationMeasure(Observable(pZ), shots=1000),
                ExpectationMeasure(Observable(pZ), shots=1000),
            ]
        ),
        IBMDevice.AER_SIMULATOR,
    )
    pub_result = PubResult(
        DataBin(
            evs=np.array([-1.0, -1.0]),
            stds=np.array([0.1, 0.2]),
            shape=(2,),
        ),
        metadata={"shots": 1000},
    )

    result = extract_result(pub_result, job, IBMDevice.AER_SIMULATOR)

    assert isinstance(result, BatchResult)
    assert [item.error for item in result.results] == [0.1, 0.2]
