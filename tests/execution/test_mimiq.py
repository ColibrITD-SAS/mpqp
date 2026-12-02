"""MIMIQ cloud execution with real SDK objects and mocked transport."""

import shutil
from copy import deepcopy
from numbers import Complex
from pathlib import Path
from typing import Any, Callable, Optional, cast
from unittest.mock import Mock, create_autospec
import numpy as np
import pytest
from sympy import Symbol, symbols
from mpqp import (
    CNOT,
    BasisMeasure,
    BatchResult,
    CircuitBinding,
    CustomControlledGate,
    CustomGate,
    ExpectationMeasure,
    Gate,
    H,
    JobStatus,
    MIMIQDevice,
    Observable,
    QCircuit,
    Ry,
    X,
    get_remote_result,
    run,
    submit,
)
from mpqp.execution.providers import mimiq
from mpqp.execution.providers.providers_params import MimiqParams, QiskitParams
from mpqp.tools.errors import DeviceJobIncompatibleError, RemoteExecutionError
from mpqp.translation.mimiq import mpqp_to_mimiq

mc = pytest.importorskip('mimiqcircuits')
remote = pytest.importorskip('mimiqcircuits.remote')
link = pytest.importorskip('mimiqlink')
link_infos = pytest.importorskip('mimiqlink.infos')
pytestmark = pytest.mark.provider('mimiq')


@pytest.mark.parametrize(
    'targets,c_targets,expected',
    [
        ([2, 0], None, '01'),
        ([2, 0], [3, 1], '01'),
        ([0, 2], [3, 1], '10'),
        ([2], [4], '0'),
    ],
)
def test_partial_and_reordered_sampling(
    cloud: Mock, targets: list[int], c_targets: Optional[list[int]], expected: str
):
    circuit = QCircuit(
        [X(0), BasisMeasure(targets, c_targets=c_targets, shots=32)], nb_qubits=3
    )
    original = deepcopy(circuit)
    raw = mc.QCSResults()
    measurement = circuit.measurements[0]
    assert isinstance(measurement, BasisMeasure) and measurement.c_targets is not None
    bits = [0] * (max(measurement.c_targets) + 1)
    for target, bit in zip(targets, measurement.c_targets):
        bits[bit] = int(target == 0)
    raw.cstates = [mc.BitString(bits) for _ in range(32)]
    raw.fidelities = [1.0]
    cloud.get_result.return_value = raw
    result = run(circuit, MIMIQDevice.CLOUD_STATEVECTOR)
    assert [(s.bin_str, s.count) for s in result.samples] == [(expected, 32)]
    assert sum(result.counts) == 32
    assert circuit == original


def test_symbolic_binding_and_unbound_rejection(cloud: Mock):
    theta = symbols('theta')
    circuit = QCircuit([Ry(theta, 2), BasisMeasure(shots=8)], nb_qubits=3)
    raw = mc.QCSResults()
    raw.cstates = [mc.BitString([0, 0, 1]) for _ in range(8)]
    raw.fidelities = [1.0]
    cloud.get_result.return_value = raw
    result = run(
        circuit, MIMIQDevice.CLOUD_STATEVECTOR, values={theta: cast(Complex, np.pi)}
    )
    assert result.counts[1] == 8
    assert not cloud.submit.call_args.args[0].is_symbolic()
    assert theta in circuit.variables()
    with pytest.raises(ValueError, match='Bind all circuit parameters'):
        run(circuit, MIMIQDevice.CLOUD_STATEVECTOR)


@pytest.mark.parametrize('device', [d for d in MIMIQDevice if d.is_remote()])
def test_capabilities_and_unsupported_observables(device: MIMIQDevice):
    assert device.is_remote()
    assert device.supports_samples()
    assert not device.supports_state_vector()
    circuit = QCircuit([ExpectationMeasure(Observable(np.diag([1, -1])))])
    with pytest.raises(DeviceJobIncompatibleError):
        run(circuit, device)


@pytest.mark.parametrize(
    'option,error',
    [
        ({'seed': True}, TypeError),
        ({'seed': -1}, ValueError),
        ({'bonddim': 0}, ValueError),
        ({'entdim': 65}, ValueError),
        ({'timelimit': 0}, ValueError),
    ],
)
def test_parameter_validation(option: dict[str, Any], error: type[Exception]):
    with pytest.raises(error):
        MimiqParams(**option)


def test_no_noise_is_silently_dropped(cloud: Mock):
    from mpqp import Depolarizing

    circuit = QCircuit([H(0), Depolarizing(0.1), BasisMeasure(shots=4)])
    with pytest.raises(DeviceJobIncompatibleError):
        run(circuit, MIMIQDevice.CLOUD_STATEVECTOR)
    with pytest.raises(NotImplementedError, match='noise translation'):
        mpqp_to_mimiq(circuit)


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch) -> Mock:
    transport = create_autospec(link.MimiqConnection, instance=True)
    connection = Mock(wraps=remote.RemoteConnection(transport))
    connection.submit.return_value = 'mimiq-job-id'
    connection.requestInfo.return_value = link_infos.RequestInfo(
        {'_id': 'mimiq-job-id', 'status': 'NEW'}
    )
    monkeypatch.setattr(mimiq, 'get_mimiq_connection', lambda: connection)
    return connection


def cloud_circuit() -> QCircuit:
    return QCircuit(
        [X(0), CNOT(0, 2), BasisMeasure([2, 1, 0], c_targets=[4, 0, 2], shots=8)],
        nb_qubits=4,
    )


def raw_samples() -> Any:
    raw = mc.QCSResults()
    # q0=q2=1 and q1=0, measured into c2=c4=1 and c0=0.
    raw.cstates = [mc.BitString([0, 0, 1, 0, 1]) for _ in range(8)]
    raw.fidelities = [1.0]
    return raw


def test_cloud_submission_status_and_result(cloud: Mock):
    circuit = cloud_circuit()
    cloud.get_result.return_value = raw_samples()
    job_id, job = submit(
        circuit, MIMIQDevice.CLOUD_MPS, provider_params=MimiqParams(seed=0, bonddim=32)
    )
    assert job_id == job.id == 'mimiq-job-id'
    assert job.status == JobStatus.QUEUED
    options = cloud.submit.call_args.kwargs
    assert (
        options['algorithm'] == 'mps'
        and options['seed'] == 0
        and options['bonddim'] == 32
    )
    cloud.requestInfo.return_value.data['status'] = 'RUNNING'
    assert job.status == JobStatus.RUNNING
    result = get_remote_result(job)
    assert [(s.bin_str, s.count) for s in result.samples] == [('101', 8)]
    assert job.status == JobStatus.DONE


def test_cloud_retrieval_after_restart(cloud: Mock):
    circuit = cloud_circuit()
    cloud.get_inputs.return_value = ([mpqp_to_mimiq(circuit)], {'samples': 8})
    cloud.get_result.return_value = raw_samples()
    result = get_remote_result('mimiq-job-id', MIMIQDevice.CLOUD_STATEVECTOR)
    assert [(s.bin_str, s.count) for s in result.samples] == [('101', 8)]
    assert result.job.id == 'mimiq-job-id'


def test_blocking_cloud_run(cloud: Mock):
    circuit = cloud_circuit()
    cloud.get_result.return_value = raw_samples()
    result = run(circuit, MIMIQDevice.CLOUD_STATEVECTOR)
    assert result.job.id == 'mimiq-job-id'
    assert cloud.submit.call_args.kwargs['algorithm'] == 'statevector'
    assert 'bonddim' not in cloud.submit.call_args.kwargs


@pytest.mark.parametrize(
    'status,expected',
    [
        ('NEW', JobStatus.QUEUED),
        ('RUNNING', JobStatus.RUNNING),
        ('DONE', JobStatus.DONE),
        ('ERROR', JobStatus.ERROR),
        ('CANCELED', JobStatus.CANCELLED),
    ],
)
def test_cloud_status_mapping(cloud: Mock, status: str, expected: JobStatus):
    cloud.requestInfo.return_value.data['status'] = status
    assert mimiq.get_mimiq_job_status('job-id') == expected


def test_unknown_cloud_status_is_rejected(cloud: Mock):
    cloud.requestInfo.return_value.data['status'] = 'UNKNOWN'
    with pytest.raises(RemoteExecutionError, match='Unrecognized'):
        mimiq.get_mimiq_job_status('job-id')


def test_unsupported_jobs_fail_before_cloud_submission(cloud: Mock):
    with pytest.raises(DeviceJobIncompatibleError):
        submit(QCircuit([X(0)]), MIMIQDevice.CLOUD_STATEVECTOR)
    circuit = QCircuit([BasisMeasure(shots=65537)], nb_qubits=1)
    with pytest.raises(ValueError, match='65536'):
        submit(circuit, MIMIQDevice.CLOUD_MPS)
    cloud.submit.assert_not_called()


@pytest.mark.parametrize('runner', [run, submit])
def test_other_provider_parameters_are_rejected(
    cloud: Mock, runner: Callable[..., Any]
):
    with pytest.raises(TypeError, match='MimiqParams'):
        runner(cloud_circuit(), MIMIQDevice.CLOUD_MPS, provider_params=QiskitParams())
    cloud.submit.assert_not_called()


def test_account_setup_is_never_implicit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from mpqp.execution.connection import mimiq_connection

    mimiq_connection.get_mimiq_connection.cache_clear()
    monkeypatch.setattr(
        mimiq_connection, '_token_path', lambda: tmp_path / 'missing-token.json'
    )
    with pytest.raises(RuntimeError, match='No MIMIQ account configured'):
        mimiq_connection.get_mimiq_connection()


def test_truncated_results_warn(cloud: Mock):
    circuit = cloud_circuit()
    raw = raw_samples()
    raw.fidelities = [0.9]
    cloud.get_result.return_value = raw
    with pytest.warns(RuntimeWarning, match='truncation'):
        run(circuit, MIMIQDevice.CLOUD_MPS)


@pytest.mark.parametrize(
    'status,expected', [('ERROR', JobStatus.ERROR), ('CANCELED', JobStatus.CANCELLED)]
)
def test_remote_failure_preserves_status(cloud: Mock, status: str, expected: JobStatus):
    _, job = submit(cloud_circuit(), MIMIQDevice.CLOUD_MPS)
    cloud.requestInfo.return_value.data['status'] = status
    cloud.get_result.side_effect = RuntimeError('Remote job failed or was cancelled.')
    with pytest.raises(RuntimeError):
        get_remote_result(job)
    assert job.status == expected


def test_session_can_retry_result_download(cloud: Mock):
    _, job = submit(cloud_circuit(), MIMIQDevice.CLOUD_MPS)
    cloud.requestInfo.return_value.data['status'] = 'DONE'
    cloud.get_result.side_effect = [
        ConnectionError('Connection interrupted.'),
        raw_samples(),
    ]
    with pytest.raises(ConnectionError):
        get_remote_result(job)
    assert get_remote_result(job).counts[5] == 8


def test_incomplete_cloud_samples_are_rejected(cloud: Mock):
    raw = raw_samples()
    raw.cstates.pop()
    cloud.get_result.return_value = raw
    with pytest.raises(RuntimeError, match='different number of samples'):
        run(cloud_circuit(), MIMIQDevice.CLOUD_STATEVECTOR)


def test_shared_account_configuration_without_sdk(monkeypatch: pytest.MonkeyPatch):
    from mpqp.execution.connection import mimiq_connection

    connection = Mock()
    monkeypatch.setattr(mimiq_connection, 'get_env_variable', lambda _: 'True')
    monkeypatch.setattr(mimiq_connection, 'find_spec', lambda _: None)
    monkeypatch.setattr(mimiq_connection, 'get_mimiq_connection', connection)
    assert mimiq_connection.get_all_job_ids() == []
    connection.assert_not_called()


def test_job_listing_uses_sdk_request_objects(monkeypatch: pytest.MonkeyPatch):
    from mpqp.execution.connection import mimiq_connection

    transport = create_autospec(link.MimiqConnection, instance=True)
    connection = Mock(wraps=remote.RemoteConnection(transport))
    connection.requests.return_value = link_infos.RequestInfoList(
        [
            {'_id': 'first-job', 'status': 'DONE'},
            {'_id': 'second-job', 'status': 'RUNNING'},
        ]
    )
    monkeypatch.setattr(mimiq_connection, 'get_env_variable', lambda _: 'True')
    monkeypatch.setattr(mimiq_connection, 'get_mimiq_connection', lambda: connection)
    assert mimiq_connection.get_all_job_ids() == ['first-job', 'second-job']


@pytest.mark.parametrize('controlled', [False, True])
def test_cloud_recovery_preserves_custom_gate_matrix(cloud: Mock, controlled: bool):
    gate = CustomGate(np.array([[0, 1j], [1j, 0]]), [2])
    operation = CustomControlledGate([0], gate) if controlled else gate
    circuit = QCircuit([H(0), operation, BasisMeasure(shots=8)], nb_qubits=3)
    cloud.get_inputs.return_value = ([mpqp_to_mimiq(circuit)], {'samples': 8})
    raw = mc.QCSResults()
    raw.cstates = [mc.BitString([0, 0, 0]) for _ in range(8)]
    raw.fidelities = [1.0]
    cloud.get_result.return_value = raw
    result = get_remote_result('custom-job', MIMIQDevice.CLOUD_STATEVECTOR)
    assert isinstance(result.job.circuit, QCircuit)
    recovered = next(
        i for i in reversed(result.job.circuit.instructions) if isinstance(i, Gate)
    )
    assert recovered.targets == [2]
    if controlled:
        assert isinstance(recovered, CustomControlledGate)
        assert recovered.controls == [0]
        recovered = recovered.non_controlled_gate
    assert isinstance(recovered, CustomGate)
    np.testing.assert_array_equal(
        recovered.to_canonical_matrix(), np.array([[0, 1j], [1j, 0]])
    )


def test_mimiq_devices():
    assert {device.value for device in MIMIQDevice} == {
        'cloud-statevector',
        'cloud-mps',
        'local-statevector',
    }


def test_cloud_retrieval_uses_serialized_sdk_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    transport = create_autospec(link.MimiqConnection, instance=True)
    transport.user_limits = {}
    connection = remote.RemoteConnection(transport)

    def upload(
        _kind: str, _name: str, _label: str, _timeout: int, uploads: list[str]
    ) -> str:
        for filename in uploads:
            shutil.copy2(filename, tmp_path)
        return 'serialized-job'

    def download(_job_id: str, destdir: str) -> list[str]:
        return [shutil.copy2(filename, destdir) for filename in tmp_path.iterdir()]

    transport.request.side_effect = upload
    transport.downloadJobFiles.side_effect = download
    monkeypatch.setattr(mimiq, 'get_mimiq_connection', lambda: connection)
    monkeypatch.setattr(connection, 'get_result', lambda _: raw_samples())

    circuit = cloud_circuit()
    job_id, _ = submit(circuit, MIMIQDevice.CLOUD_STATEVECTOR)
    assert isinstance(job_id, str)
    result = get_remote_result(job_id, MIMIQDevice.CLOUD_STATEVECTOR)

    assert result.shots == 8
    assert [(sample.bin_str, sample.count) for sample in result.samples] == [('101', 8)]
    assert isinstance(result.job.circuit, QCircuit)
    assert result.job.circuit.nb_qubits == 4
    assert isinstance(result.job.measure, BasisMeasure)
    assert result.job.measure.targets == [2, 1, 0]
    assert result.job.measure.c_targets == [4, 0, 2]


def test_cloud_submission_uses_direct_parameter_binding(cloud: Mock):
    theta = symbols('theta')
    device = MIMIQDevice.CLOUD_MPS
    circuit = QCircuit([Ry(theta, 1), BasisMeasure([1], shots=8)], nb_qubits=3)
    original = deepcopy(circuit)
    circuit.bind_parameters(device, {theta: cast(Complex, np.pi)})

    submit(circuit, device)

    translated = cloud.submit.call_args.args[0]
    assert isinstance(translated, mc.Circuit)
    assert not translated.is_symbolic()
    rotation = next(
        instruction.operation
        for instruction in translated
        if isinstance(instruction.operation, mc.GateRY)
    )
    np.testing.assert_allclose(
        np.asarray(rotation.matrix().tolist(), dtype=np.complex128),
        np.array([[0, -1], [1, 0]]),
        atol=1e-12,
    )
    assert circuit == original


@pytest.mark.parametrize(
    'device', [MIMIQDevice.CLOUD_MPS, MIMIQDevice.CLOUD_STATEVECTOR]
)
def test_mimiq_cloud_binding_preserves_jobs_and_options(
    cloud: Mock, device: MIMIQDevice
):
    theta = Symbol('theta')
    circuit = QCircuit([Ry(theta, 0)])
    binding = CircuitBinding(
        circuit,
        values=[{theta: cast(Complex, 0.0)}, {theta: cast(Complex, np.pi)}],
        measurements=BasisMeasure([0], shots=8),
    )
    raw_results = []
    for bit in [0, 1]:
        raw = mc.QCSResults()
        raw.cstates = [mc.BitString([bit]) for _ in range(8)]
        raw.fidelities = [1.0]
        raw_results.append(raw)
    cloud.submit.side_effect = ['binding-zero', 'binding-one']
    cloud.get_result.side_effect = raw_results
    result = run(
        binding,
        device,
        provider_params=MimiqParams(seed=3, bonddim=4, entdim=4, timelimit=1),
    )
    assert isinstance(result, BatchResult)
    assert [item.counts for item in result] == [[8, 0], [0, 8]]
    assert [item.job.id for item in result] == ['binding-zero', 'binding-one']
    assert all(item.input_circuit is circuit for item in result)
    assert cloud.submit.call_count == 2
    for call in cloud.submit.call_args_list:
        assert call.kwargs['nsamples'] == 8
        assert call.kwargs['seed'] == 3
        assert call.kwargs['timelimit'] == 1
        assert call.kwargs['algorithm'] == (
            'mps' if device == MIMIQDevice.CLOUD_MPS else 'statevector'
        )


def test_mimiq_binding_rejects_other_provider_settings_before_cloud(cloud: Mock):
    binding = CircuitBinding(QCircuit([H(0)]), measurements=BasisMeasure([0], shots=8))
    with pytest.raises(TypeError, match='MimiqParams'):
        run(binding, MIMIQDevice.CLOUD_MPS, provider_params=QiskitParams())
    cloud.submit.assert_not_called()
