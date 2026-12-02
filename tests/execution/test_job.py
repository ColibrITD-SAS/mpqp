import pytest

from mpqp import AWSDevice, IBMDevice, Job, JobStatus, JobType, QCircuit
from mpqp.execution import ExecutionMode

JOB_STATUSES = tuple(JobStatus)
STATUS_PRIORITY = (
    JobStatus.ERROR,
    JobStatus.CANCELLED,
    JobStatus.RUNNING,
    JobStatus.QUEUED,
    JobStatus.INIT,
    JobStatus.DONE,
)


@pytest.mark.parametrize("job_ids", [None, []], ids=["none", "empty-list"])
def test_status_without_remote_job_ids(job_ids: None | list[str]):
    job = Job(
        JobType.STATE_VECTOR,
        QCircuit(1),
        AWSDevice.BRAKET_SV1_SIMULATOR,
    )
    job.id = job_ids

    assert job.status == JobStatus.INIT


@pytest.mark.parametrize(
    ("first_status", "second_status", "expected_status"),
    [
        pytest.param(
            first_status,
            second_status,
            min(
                (first_status, second_status),
                key=STATUS_PRIORITY.index,
            ),
            id=f"{first_status.name.lower()}-{second_status.name.lower()}",
        )
        for first_status in JOB_STATUSES
        for second_status in JOB_STATUSES
    ],
)
def test_status_with_multiple_remote_job_ids(
    monkeypatch: pytest.MonkeyPatch,
    first_status: JobStatus,
    second_status: JobStatus,
    expected_status: JobStatus,
):
    status_by_id = {
        "task_id_1": first_status,
        "task_id_2": second_status,
    }
    monkeypatch.setattr(
        "mpqp.execution.job.get_aws_job_status",
        lambda job_id: status_by_id[job_id],
    )
    job = Job(
        JobType.STATE_VECTOR,
        QCircuit(1),
        AWSDevice.BRAKET_SV1_SIMULATOR,
    )
    job.id = list(status_by_id)

    assert job.status == expected_status


@pytest.mark.parametrize("mode", list(ExecutionMode))
def test_job_repr_round_trip_preserves_mode(mode: ExecutionMode):
    job = Job(JobType.STATE_VECTOR, QCircuit(1), IBMDevice.IBM_BRISBANE, mode=mode)
    restored = eval(
        repr(job),
        {
            "Job": Job,
            "JobType": JobType,
            "QCircuit": QCircuit,
            "IBMDevice": IBMDevice,
            "ExecutionMode": ExecutionMode,
        },
    )
    assert restored == job
    assert restored.mode is mode


@pytest.mark.parametrize(
    "device", [IBMDevice.AER_SIMULATOR, AWSDevice.BRAKET_SV1_SIMULATOR]
)
def test_job_rejects_session_for_unsupported_device(device: IBMDevice | AWSDevice):
    with pytest.raises(ValueError, match="SESSION mode requires a remote IBM backend"):
        Job(JobType.STATE_VECTOR, QCircuit(1), device, mode=ExecutionMode.SESSION)
