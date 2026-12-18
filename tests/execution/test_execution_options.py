"""Execution options shared by ordinary runs and VQA clients."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from sympy import symbols

from mpqp import (
    AWSDevice,
    BindingMode,
    CircuitBinding,
    ExpectationMeasure,
    IBMDevice,
    Observable,
    QCircuit,
    pZ,
)
from mpqp.execution.providers.providers_params import BraketParams, QiskitParams
from mpqp.execution.result import Result
from mpqp.gates import Ry

if TYPE_CHECKING:
    from typing_extensions import assert_type

DEVICE = IBMDevice.AER_SIMULATOR
theta = symbols("theta")


def circuit():
    return QCircuit([Ry(theta, 0), ExpectationMeasure(Observable(pZ))])


def test_runner_forwards_execution_options(monkeypatch: pytest.MonkeyPatch) -> None:
    import mpqp.execution.runner as runner
    from mpqp.execution.job import ExecutionMode

    seen = {}
    sentinel = object()

    def fake_run(*args: object, **kwargs: object) -> object:
        seen.update(kwargs)
        return sentinel

    monkeypatch.setattr(runner, "_run_single", fake_run)
    provider_options = QiskitParams()
    assert (
        runner.run(
            circuit(),
            DEVICE,
            mode=ExecutionMode.JOB,
            provider_params=provider_options,
        )
        is sentinel
    )
    assert seen == {
        "mode": ExecutionMode.JOB,
        "provider_params": provider_options,
    }


def test_aws_reservation_is_forwarded_through_provider_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mpqp.execution.runner as runner

    expected = object.__new__(Result)
    seen: dict[str, Any] = {}

    def fake_run_braket(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return expected

    monkeypatch.setattr(runner, "run_braket", fake_run_braket)
    monkeypatch.setattr(
        runner, "generate_job", lambda *args, **kwargs: SimpleNamespace()
    )
    params = BraketParams(reservation_arn="reservation")
    result = runner.run(
        circuit(),
        AWSDevice.BRAKET_LOCAL_SIMULATOR,
        provider_params=params,
    )
    assert result is expected
    assert seen == {"provider_params": params}


def test_public_binding_api() -> None:
    import mpqp

    assert mpqp.CircuitBinding is CircuitBinding
    assert mpqp.BindingMode is BindingMode


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(IBMDevice.AER_SIMULATOR, marks=pytest.mark.provider("qiskit")),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ],
)
@pytest.mark.parametrize("cached", [False, True])
def test_batch_parameter_sweep_preserves_template(
    device: IBMDevice | AWSDevice, cached: bool
):
    from copy import deepcopy
    from math import pi

    from mpqp import BatchResult, run
    from mpqp.execution.job import ExecutionMode

    template = circuit()
    original = deepcopy(template)
    if cached:
        template.transpiled_for_device(device)

    batch = run(
        template,
        device,
        values=[{theta: 0.0}, {theta: pi}],
        mode=ExecutionMode.BATCH,
    )

    if TYPE_CHECKING:
        assert_type(batch, Result | BatchResult)

    assert isinstance(batch, BatchResult)
    assert [result.expectation_values for result in batch] == pytest.approx([1.0, -1.0])
    assert all(result.job.mode == ExecutionMode.BATCH for result in batch)
    assert template == original
    assert template.label is None
    assert run(
        template, device, values={theta: 0.0}
    ).expectation_values == pytest.approx(1.0)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("mode_name", ["JOB", "BATCH"])
def test_single_circuit_result_type(mode_name: str):
    from mpqp import BatchResult, run
    from mpqp.execution.job import ExecutionMode

    mode = ExecutionMode[mode_name]
    template = circuit()
    result = run(template, DEVICE, values={theta: 0.0}, mode=mode)

    if TYPE_CHECKING:
        assert_type(result, Result | BatchResult)
        assert_type(run(template, DEVICE), Result)
        assert_type(run(template, DEVICE, mode=ExecutionMode.JOB), Result)
        assert_type(run(template, DEVICE, mode=ExecutionMode.SESSION), Result)
        assert_type(run([template], DEVICE), BatchResult)

    if mode == ExecutionMode.BATCH:
        assert isinstance(result, BatchResult)
        assert len(result.results) == 1
        assert result.results[0].expectation_values == pytest.approx(1.0)
    else:
        assert isinstance(result, Result)
        assert result.job.mode is ExecutionMode.JOB
        assert result.expectation_values == pytest.approx(1.0)


@pytest.mark.parametrize("mode", [None, "BATCH", "SESSION", "", False, 0])
@pytest.mark.parametrize("entry_point", ["run", "submit", "generate_job", "Job"])
def test_invalid_execution_mode_is_rejected(
    monkeypatch: pytest.MonkeyPatch, mode: Any, entry_point: str
):
    from mpqp import Job, JobType
    from mpqp.execution import runner

    execute = Mock(side_effect=AssertionError("Unexpected provider execution"))
    monkeypatch.setattr(runner, "run_ibm", execute)
    monkeypatch.setattr(runner, "submit_remote_ibm", execute)
    template = QCircuit(1)
    with pytest.raises(TypeError, match="mode must be an ExecutionMode"):
        if entry_point == "Job":
            Job(JobType.STATE_VECTOR, template, IBMDevice.IBM_BRISBANE, mode=mode)
        elif entry_point == "generate_job":
            runner.generate_job(template, IBMDevice.IBM_BRISBANE, exec_mode=mode)
        else:
            getattr(runner, entry_point)(template, IBMDevice.IBM_BRISBANE, mode=mode)
    execute.assert_not_called()


def test_submit_defaults_to_job_mode(monkeypatch: pytest.MonkeyPatch):
    from mpqp.execution import runner
    from mpqp.execution.job import ExecutionMode

    submit_provider = Mock(return_value=("mock-job", object()))
    monkeypatch.setattr(runner, "submit_remote_ibm", submit_provider)
    template = QCircuit(1)
    job_id, job = runner.submit(template, IBMDevice.IBM_BRISBANE)

    assert job_id == "mock-job"
    assert job.mode is ExecutionMode.JOB
    assert "mode=ExecutionMode.JOB" in repr(job)
    assert submit_provider.call_count == 1


def test_generate_job_defaults_to_job_mode():
    from mpqp.execution.job import ExecutionMode
    from mpqp.execution.runner import generate_job

    job = generate_job(QCircuit(1), DEVICE)
    assert job.mode is ExecutionMode.JOB
    assert "mode=ExecutionMode.JOB" in repr(job)


@pytest.mark.parametrize(
    "device", [IBMDevice.AER_SIMULATOR, AWSDevice.BRAKET_SV1_SIMULATOR]
)
@pytest.mark.parametrize("binding", [False, True])
def test_session_rejects_unsupported_devices_before_execution(
    monkeypatch: pytest.MonkeyPatch, device: IBMDevice | AWSDevice, binding: bool
):
    from mpqp.execution import runner
    from mpqp.execution.job import ExecutionMode

    execute = Mock(side_effect=AssertionError("Unexpected execution"))
    monkeypatch.setattr(runner, "_run_single", execute)
    monkeypatch.setattr(runner, "_run_circuit_binding", execute)
    template = QCircuit(1)
    computation = CircuitBinding(template) if binding else template
    with pytest.raises(ValueError, match="SESSION mode requires a remote IBM backend"):
        runner.run(
            computation,
            [IBMDevice.IBM_BRISBANE, device],
            mode=ExecutionMode.SESSION,
        )
    execute.assert_not_called()
