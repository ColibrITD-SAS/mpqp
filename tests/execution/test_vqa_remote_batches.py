from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from sympy import Symbol

from mpqp import (
    AWSDevice,
    BasisMeasure,
    ExpectationMeasure,
    IBMDevice,
    JobStatus,
    Observable,
    QCircuit,
    QUANTINUUMDevice,
    RemoteVQABatchError,
    VQAModule,
)
from mpqp.execution import ExecutionMode
from mpqp.execution.providers.providers_params import QiskitParams
from mpqp.gates import Ry
from mpqp.measures import pI, pX, pZ
from mpqp.tools.errors import RemoteExecutionError


@pytest.mark.provider("qiskit")
def test_remote_vqa_rejects_an_unsupported_group_before_submitting(monkeypatch):
    from mpqp.execution.providers import ibm

    theta = Symbol("theta")
    backend_lookup = Mock()
    monkeypatch.setattr(ibm, "get_backend", backend_lookup)
    circuits = [
        QCircuit([Ry(theta, 0), BasisMeasure(shots=8)]),
        QCircuit([Ry(theta, 0)]),
    ]
    with pytest.raises(NotImplementedError, match="observable and sample"):
        VQAModule(circuits, IBMDevice.IBM_LEAST_BUSY).evaluate_batch([[0], [np.pi]])
    backend_lookup.assert_not_called()


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    ("mode", "runtime_version", "lost_acknowledgement"),
    [
        (ExecutionMode.BATCH, "0.43.1", False),
        (ExecutionMode.SESSION, "0.51.0", False),
        (ExecutionMode.BATCH, "0.51.0", True),
    ],
)
def test_ibm_vqa_resumes_an_accepted_sampler_job(
    monkeypatch, mode, runtime_version, lost_acknowledgement
):
    import qiskit_ibm_runtime
    from qiskit.primitives import StatevectorSampler
    from qiskit.primitives.containers.sampler_pub import SamplerPub
    from qiskit.providers.fake_provider import GenericBackendV2

    from mpqp.execution.connection import ibm_connection
    from mpqp.execution.providers import ibm
    from mpqp.execution.vqa import vqa as vqa_module

    theta = Symbol("theta")
    circuits = [
        QCircuit([Ry(theta, 0), BasisMeasure([0], shots=8)], label="eight"),
        QCircuit([Ry(theta, 0), BasisMeasure([0], shots=4)], label="four"),
    ]
    backend = GenericBackendV2(2, seed=42, noise_info=False)
    backend_lookup = Mock(return_value=backend)
    session = object()
    submitted = {}
    traced = []
    attempts = []

    def submit(pubs, shots):
        assert sum(SamplerPub.coerce(pub).shape[0] * shots for pub in pubs) <= 16
        identifier = f"ibm-{len(attempts)}"
        attempts.append(identifier)
        if lost_acknowledgement and identifier == "ibm-2":
            raise TimeoutError("No submission response")
        raw = StatevectorSampler(seed=1).run(pubs, shots=shots).result()
        remote_job = Mock()
        remote_job.job_id.return_value = identifier
        remote_job.status.return_value = "DONE"
        remote_job.backend.return_value = backend
        waiting = iter([KeyboardInterrupt(), raw] if identifier == "ibm-1" else [raw])

        def result():
            assert traced[-1][0] == identifier
            item = next(waiting)
            if isinstance(item, KeyboardInterrupt):
                raise item
            return item

        remote_job.result.side_effect = result
        submitted[identifier] = remote_job
        return remote_job

    def sampler(mode, options):
        assert mode is (session if execution_mode == ExecutionMode.SESSION else backend)
        assert options["environment"]["job_tags"] == ["vqa"]
        return SimpleNamespace(run=submit)

    execution_mode = mode
    service = SimpleNamespace(job=Mock(side_effect=submitted.__getitem__))
    service_lookup = Mock(return_value=service)
    monkeypatch.setattr(ibm, "get_backend", backend_lookup)
    monkeypatch.setattr(ibm, "get_QiskitRuntimeService", service_lookup)
    monkeypatch.setattr(ibm, "_IBM_LEGACY_MAX_SAMPLER_SHOTS", 16)
    monkeypatch.setattr(ibm, "_IBM_MAX_OUTPUT_BITS", 16)
    monkeypatch.setattr(ibm_connection, "get_or_create_ibm_session", lambda _: session)
    monkeypatch.setattr(qiskit_ibm_runtime, "__version__", runtime_version)
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", sampler)
    monkeypatch.setattr(vqa_module, "_LOCAL_BATCH_EXECUTIONS", 1)
    vqa = VQAModule(circuits, IBMDevice.IBM_LEAST_BUSY)

    with pytest.raises(RemoteVQABatchError) as caught:
        vqa.evaluate_batch(
            [[0], [np.pi], [0], [np.pi], [0]],
            mode=mode,
            provider_params=QiskitParams(
                instance="instance", options={"environment": {"job_tags": ["vqa"]}}
            ),
            on_submission=lambda job, positions: traced.append((job.id, positions)),
        )

    assert [(job.id, locations) for job, locations in caught.value.submissions] == [
        ("ibm-0", ((0, 0), (1, 0))),
        ("ibm-1", ((2, 0), (3, 0))),
    ]
    if lost_acknowledgement:
        with pytest.raises(RemoteVQABatchError) as failed_submission:
            caught.value.resume()
        assert failed_submission.value.failed_job.id is None
        for error in (failed_submission.value, caught.value):
            with pytest.raises(
                RemoteExecutionError, match="no confirmed provider job ID"
            ):
                error.resume()
        assert attempts == ["ibm-0", "ibm-1", "ibm-2"]
        assert list(submitted) == ["ibm-0", "ibm-1"]
        return

    rows = caught.value.resume()
    assert [identifier for identifier, _ in traced] == list(submitted)
    assert len(submitted) == 5
    service.job.assert_called_once_with("ibm-1")
    service_lookup.assert_called_once_with("instance")
    backend_lookup.assert_called_once_with(IBMDevice.IBM_LEAST_BUSY, "instance")
    assert [[result.job.id for result in row] for row in rows] == [
        ["ibm-0", "ibm-3"],
        ["ibm-0", "ibm-3"],
        ["ibm-1", "ibm-3"],
        ["ibm-1", "ibm-3"],
        ["ibm-2", "ibm-4"],
    ]
    for index, row in enumerate(rows):
        for result, shots, source in zip(row, (8, 4), circuits):
            assert result.counts == ([shots, 0] if index % 2 == 0 else [0, shots])
            assert result.shots == shots
            assert result.job.status == JobStatus.DONE
            assert result.job.mode == mode
            assert result.input_circuit.label == source.label


@pytest.mark.provider("braket")
def test_braket_vqa_splits_expanded_observables_and_recovers_arn(monkeypatch):
    from braket import aws as braket_sdk
    from braket.device_schema import OpenQASMProgramSetDeviceActionProperties
    from braket.devices import LocalSimulator

    from mpqp.execution.providers import aws

    device = AWSDevice.IQM_GARNET
    arn = "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"
    action = "braket.ir.openqasm.program_set"
    capabilities = OpenQASMProgramSetDeviceActionProperties(
        version=["1"],
        actionType=action,
        maximumExecutables=100,
        maximumTotalShots=40,
    )
    simulator = LocalSimulator()
    tasks = {}
    submitted_program_sets = {}
    payloads = []

    def run_on_local_simulator(_, __, program_set, shots, params):
        assert shots is None
        assert params is None
        payloads.append((program_set.total_executables, program_set.total_shots))
        identifier = f"arn:aws:braket:eu-north-1:123456789012:quantum-task/{len(tasks)}"
        raw = simulator.run(program_set, shots=program_set.total_shots).result()
        task = Mock()
        task.id = identifier
        task.state.return_value = "COMPLETED"
        task.metadata.return_value = {"deviceArn": arn}
        task.result.side_effect = [TimeoutError(), raw] if len(tasks) == 1 else [raw]
        tasks[identifier] = task
        submitted_program_sets[identifier] = program_set
        return task

    def retrieve(identifier, task_specification):
        assert task_specification.to_ir() == submitted_program_sets[identifier].to_ir()
        return tasks[identifier]

    monkeypatch.setattr(
        aws,
        "get_braket_device",
        lambda *_, **__: SimpleNamespace(
            properties=SimpleNamespace(action={action: capabilities})
        ),
    )
    monkeypatch.setattr(aws, "_run_braket_device", run_on_local_simulator)
    monkeypatch.setattr(braket_sdk, "AwsQuantumTask", Mock(side_effect=retrieve))

    theta = Symbol("theta")
    circuit = QCircuit(
        [Ry(theta, 0), ExpectationMeasure(Observable(2 * pZ + pI), shots=10)]
    )
    with pytest.raises(RemoteVQABatchError) as caught:
        VQAModule(circuit, device).evaluate_batch([[0], [np.pi], [0], [np.pi], [0]])

    rows = caught.value.resume()
    assert payloads == [(4, 40), (4, 40), (2, 20)]
    assert [row[0].job.id for row in rows] == [
        identifier for identifier, size in zip(tasks, (2, 2, 1)) for _ in range(size)
    ]
    assert [row[0].expectation_values for row in rows] == [
        2 * sign + 1 for sign in (1, -1, 1, -1, 1)
    ]
    assert all(
        row[0].shots == 10 and row[0].job.status == JobStatus.DONE for row in rows
    )


@pytest.mark.provider("quantinuum")
def test_nexus_vqa_splits_on_pauli_groups_and_recovers_execute_id(monkeypatch):
    import qnexus

    from mpqp.execution.providers import quantinuum

    theta = Symbol("theta")
    measure = ExpectationMeasure(
        [Observable(pZ, label="Z"), Observable(pX, label="X")], shots=10
    )
    circuit = QCircuit([Ry(theta, 0), measure])
    requests = {}
    references = {}
    lookup = Mock(side_effect=lambda id: references[id])

    def submit(job, circuits, n_shots, description, parameter_bindings, **_):
        assert len(circuits) == 2
        assert all(circuit.free_symbols() for circuit in circuits)
        assert n_shots == [10] * len(parameter_bindings)
        identifier = f"nexus-{len(requests)}"
        job._accept_remote_id(identifier)
        ref = SimpleNamespace(
            id=identifier, annotations=SimpleNamespace(description=description)
        )
        references[identifier] = ref
        results = []
        for circuit_index, values in parameter_bindings:
            operations = [
                cmd.op.type.name for cmd in circuits[circuit_index].get_commands()
            ]
            if "H" in operations:
                counts = Counter({(0,): 5, (1,): 5})
            else:
                angle = next(iter(values.values()))
                counts = Counter({(int(angle != 0),): 10})
            results.append(SimpleNamespace(get_counts=lambda counts=counts: counts))
        requests[identifier] = iter(
            [TimeoutError(), results] if identifier == "nexus-1" else [results]
        )
        return ref

    def fetch(ref):
        result = next(requests[ref.id])
        if isinstance(result, TimeoutError):
            raise result
        return result

    monkeypatch.setattr(quantinuum, "_NEXUS_MAX_PROGRAMS_PER_JOB", 5)
    monkeypatch.setattr(quantinuum, "submit_tket_circuits_to_nexus", submit)
    monkeypatch.setattr(quantinuum, "fetch_nexus_results", fetch)
    monkeypatch.setattr(qnexus.jobs, "get", lookup)

    with pytest.warns(UserWarning, match="one sample circuit per Pauli group"):
        with pytest.raises(RemoteVQABatchError) as caught:
            VQAModule(circuit, QUANTINUUMDevice.NEXUS_AER_SIMULATOR).evaluate_batch(
                [[0], [np.pi], [0], [np.pi], [0]]
            )
        get_grouping = ExpectationMeasure.get_pauli_grouping
        monkeypatch.setattr(
            ExpectationMeasure,
            "get_pauli_grouping",
            lambda self: get_grouping(self)[::-1],
        )
        rows = caught.value.resume()

    assert len(requests) == 3
    lookup.assert_called_once_with(id="nexus-1")
    assert [row[0].job.id for row in rows] == [
        "nexus-0",
        "nexus-0",
        "nexus-1",
        "nexus-1",
        "nexus-2",
    ]
    assert [row[0].expectation_values for row in rows] == [
        {"Z": sign, "X": 0} for sign in (1, -1, 1, -1, 1)
    ]
    assert all(
        row[0].shots == 10 and row[0].job.status == JobStatus.DONE for row in rows
    )
