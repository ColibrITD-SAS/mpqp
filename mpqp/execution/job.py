"""When you call :func:`~mpqp.execution.runner.run` or
:func:`~mpqp.execution.runner.submit`, a :class:`Job` is created by
:func:`~mpqp.execution.runner.generate_job`. This job contains all
the needed information to configure the execution, and eventually retrieve
remote results.

A :class:`Job` can be of three types, given by the :class:`JobType` enum. In
addition, it has a status, given by the :class:`JobStatus` enum.

As described above, a :class:`Job` is generated on circuit submission so you
would in principle never need to instantiate one yourself.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Callable, Optional

from aenum import Enum, NoAlias, auto

from mpqp.tools.generics import MessageEnum

# This is needed because for some reason pyright does not understand that Enum
# is a class (probably because Enum does weird things to the Enum class)
if TYPE_CHECKING:
    from enum import Enum

    from mpqp.core.binding import BindingExecution, CircuitBinding
    from mpqp.core.circuit import QCircuit
    from mpqp.core.instruction.measurement.pauli_string import PauliStringMonomial

from mpqp.core._types import BindingParameters
from mpqp.core.instruction.measurement import BasisMeasure, ExpectationMeasure, Measure

from ..tools.errors import IBMRemoteExecutionError, QLMRemoteExecutionError
from .connection.azure_connection import get_jobs_by_id
from .connection.ibm_connection import get_QiskitRuntimeService
from .connection.qlm_connection import get_QLMaaSConnection
from .devices import (
    ATOSDevice,
    AvailableDevice,
    AWSDevice,
    AZUREDevice,
    IBMDevice,
    QUANTINUUMDevice,
)


class JobStatus(MessageEnum):
    """Possible states of a Job."""

    INIT = auto()
    """Initializing the job."""
    QUEUED = auto()
    """The job is in the queue."""
    RUNNING = auto()
    """The job is currently running."""
    CANCELLED = auto()
    """The job is cancelled."""
    ERROR = auto()
    """An error occurred with the job."""
    DONE = auto()
    """The job is successfully done."""


class JobType(Enum):
    """Possible types of Job to execute.

    Each type of job is restricted to some measures (and to some backends, but
    this is tackled by the backends themselves).
    """

    _settings_ = NoAlias
    STATE_VECTOR = {BasisMeasure, type(None)}
    """Retrieves the vector representing the quantum state, this type is *ideal*."""
    SAMPLE = {BasisMeasure}
    """Measures several times the quantum state in the basis, and retrieve the 
    counts. Contrarily to the ``STATE_VECTOR`` job type, this one is *realistic*."""
    OBSERVABLE = {ExpectationMeasure}
    """Computes the *expectation value* of an observable, using the state_vector 
    or the samples. This type is ideal too: it requires some trickery to 
    retrieve the expectation value in an optimal manner."""


class ExecutionMode(Enum):
    """Execution mode for remote backends.
    It controls how jobs are submitted (single job, batch and session).
    """

    JOB = "JOB"
    BATCH = "BATCH"
    SESSION = "SESSION"

    def __str__(self):
        return self.value


class Job:
    """Representation of a job, an object regrouping all the information about
    the submission of a computation/measure of a quantum circuit on a
    specific hardware.

    A job has a type, and a status, and is attached to a specific device.
    Moreover, the job contains also the quantum circuit and the measure to be
    performed on the circuit.

    Args:
        job_type: Type of the job (sample, observable, ...).
        circuit: Circuit to execute. In addition of what the user input, this
            circuit may contain additional parts such as measure adjustment
            sections.
        device: Device (simulator, quantum computer) on which we want to execute
            the job.
        measure: Object representing the measure to perform.
        mode: Execution mode, defaulting to JOB. SESSION requires a remote IBM backend.

    Raises:
        TypeError: If mode is not an ExecutionMode.
        ValueError: If SESSION is requested for an unsupported device.

    Examples:
        >>> circuit = QCircuit(3)
        >>> job = Job(JobType.STATE_VECTOR, circuit, IBMDevice.AER_SIMULATOR)

        >>> circuit.add(BasisMeasure([0, 1], shots=1000))
        >>> job2 = Job(
        ...     JobType.STATE_VECTOR,
        ...     circuit,
        ...     IBMDevice.AER_SIMULATOR
        ... )

    """

    # 3M-TODO: decide, when there are several measurements, if we define a
    #  multi-measure job, or if we need several jobs. For the moment, a Job can
    #  handle only one measurement

    _binding_executions: Optional[list[BindingExecution]] = None
    _ibm_instance: Optional[str] = None
    _nexus_pauli_groups: Optional[list[list[list[PauliStringMonomial]]]] = None
    _on_remote_accept: Optional[Callable[[Job], None]] = None
    _shared_circuit: QCircuit | CircuitBinding | None = None
    _circuit_copy_memo: dict[int, object] | None = None

    def __init__(
        self,
        job_type: JobType,
        circuit: QCircuit | CircuitBinding,
        device: AvailableDevice,
        measurement: Optional[Measure] = None,
        values: Optional[BindingParameters] = None,
        mode: ExecutionMode = ExecutionMode.JOB,
    ):
        self._status = JobStatus.INIT

        self.job_type = job_type
        """See parameter description."""
        self.circuit = circuit
        self.device = device
        """See parameter description."""
        self.mode = self.validate_mode(mode, device)
        """See parameter description."""
        self.id: Optional[str | list[str]] = None
        """Contains the job id or ids assigned by the execution provider. It can
        take a little while before it is set to the right value (for instance,
        a job submission can require handshake protocols to conclude before
        attributing an id to the job)."""
        self.values: Optional[BindingParameters] = None
        """Parameter bindings for circuits containing symbolic variables.

        For local execution, parameters are typically substituted directly into the
        circuit prior to execution. For remote execution, these bindings are stored in the
        ``Job`` so the provider can bind them on the transpiled circuit without
        re-transpiling the circuit each time."""
        self.status_message: Optional[str] = None
        """Optional message associated with the current job status, especially
        for execution errors."""

        self._measurement = measurement
        """Store the measurement of a circuit, used mostly for ``CircuitBinding`` execution."""

        self.values = values
        """Store parameters in case the original circuit was parametrized."""

    @property
    def circuit(self) -> QCircuit | CircuitBinding:
        """Circuit recorded for this job."""
        shared = self._shared_circuit
        if shared is not None:
            self.__dict__.setdefault(
                "circuit", deepcopy(shared, self._circuit_copy_memo)
            )
            self.__dict__.pop("_shared_circuit", None)
            self.__dict__.pop("_circuit_copy_memo", None)
        return self.__dict__["circuit"]

    @circuit.setter
    def circuit(self, circuit: QCircuit | CircuitBinding) -> None:
        self.__dict__["circuit"] = circuit
        self.__dict__.pop("_shared_circuit", None)
        self.__dict__.pop("_circuit_copy_memo", None)

    def __getstate__(self) -> dict[str, object]:
        circuit = self.circuit
        return {**self.__dict__, "circuit": circuit}

    def _copy_for_result(self, defer_circuit_copy: bool) -> Job:
        """Detach job metadata; defer the circuit only when its source is private."""
        memo: dict[int, object] = {id(self.device): self.device}
        circuit = self.circuit if defer_circuit_copy else None
        if circuit is not None:
            memo[id(circuit)] = circuit
        detached = deepcopy(self, memo)
        if circuit is not None:
            detached._shared_circuit = circuit
            del detached.__dict__["circuit"]
        return detached

    @staticmethod
    def validate_mode(mode: ExecutionMode, device: AvailableDevice) -> ExecutionMode:
        """Reject invalid modes and unsupported SESSION devices."""
        if type(mode) is not ExecutionMode:
            raise TypeError("mode must be an ExecutionMode.")
        if mode == ExecutionMode.SESSION and (
            not isinstance(device, IBMDevice) or not device.is_remote()
        ):
            raise ValueError("SESSION mode requires a remote IBM backend.")
        return mode

    def _get_binding_executions(self) -> list[BindingExecution]:
        """Use the plan prepared for this run, or resolve a directly supplied job."""
        from mpqp.core.binding import CircuitBinding

        if not isinstance(self.circuit, CircuitBinding):
            raise TypeError("Binding executions require a CircuitBinding job.")
        if self._binding_executions is None:
            self._binding_executions = self.circuit.unroll()
        return self._binding_executions

    def _accept_remote_id(self, job_id: str) -> str:
        """Record the provider ID before observing or waiting on the job."""
        self.id = job_id
        callback = self._on_remote_accept
        self._on_remote_accept = None
        if callback is not None:
            callback(self)
        return job_id

    @property
    def measure(self) -> Optional[Measure]:
        """Returns the first measurement from the circuit's measurements."""
        from ..core.binding import CircuitBinding

        shared = self._shared_circuit
        circuit = self.circuit if shared is None else shared
        if isinstance(circuit, CircuitBinding):
            return self._measurement

        measurements = circuit.measurements
        if not measurements:
            return self._measurement
        if shared is None:
            return measurements[0]

        # Reuse the detached measurement when the full circuit is copied.
        if self._circuit_copy_memo is None:
            self._circuit_copy_memo = {}
        return deepcopy(measurements[0], self._circuit_copy_memo)

    @property
    def status(self) -> JobStatus:
        """Update and return the current job status. Mainly relevant for remote jobs."""
        if self._status not in [
            JobStatus.DONE,
            JobStatus.ERROR,
            JobStatus.CANCELLED,
        ]:
            # in the remote case, we need to check the current status of the job.
            # in the local case, it is updated automatically after each step
            if self.device.is_remote():
                if self.id is None:
                    return self._status

                job_ids = self.id if isinstance(self.id, list) else [self.id]
                if len(job_ids) == 0:
                    return self._status

                statuses: list[JobStatus] = []
                for job_id in job_ids:
                    if TYPE_CHECKING:
                        assert isinstance(job_id, str)
                    status_getter: dict[
                        type[AvailableDevice], Callable[[str], JobStatus]
                    ] = {
                        ATOSDevice: get_qlm_job_status,
                        IBMDevice: get_ibm_job_status,
                        AWSDevice: get_aws_job_status,
                        AZUREDevice: get_azure_job_status,
                        QUANTINUUMDevice: get_quantinuum_job_status,
                    }
                    if type(self.device) in status_getter:
                        statuses.append(status_getter[type(self.device)](job_id))
                    else:
                        raise NotImplementedError(
                            f"Cannot update job status for the device {self.device} yet"
                        )

                if all(status == JobStatus.DONE for status in statuses):
                    self._status = JobStatus.DONE
                elif JobStatus.ERROR in statuses:
                    self._status = JobStatus.ERROR
                elif JobStatus.CANCELLED in statuses:
                    self._status = JobStatus.CANCELLED
                elif JobStatus.RUNNING in statuses:
                    self._status = JobStatus.RUNNING
                elif JobStatus.QUEUED in statuses:
                    self._status = JobStatus.QUEUED
                else:
                    self._status = JobStatus.INIT
        return self._status

    @status.setter
    def status(self, job_status: JobStatus):
        self._status = job_status

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.job_type}, {self.circuit!r}, "
            f"{self.device}, mode=ExecutionMode.{self.mode.name})"
        )

    def __eq__(self, other):  # pyright: ignore[reportMissingParameterType]
        if not isinstance(other, Job):
            return False
        return (
            self.job_type == other.job_type
            and self.circuit == other.circuit
            and self.device == other.device
            and self.measure == other.measure
        )

    def to_dict(self):
        return {
            "job_type": self.job_type,
            "circuit": self.circuit,
            "device": self.device,
            "mode": self.mode,
            "measure": self.measure,
            "id": self.id,
            "status": self.status,
            "status_message": self.status_message,
        }

    @staticmethod
    def load_all():
        """Get all locally stored jobs.

        Uses :func:`~mpqp.local_storage.load.get_all_jobs`.

        Example:
            >>> for job in Job.load_all(): # doctest: +ELLIPSIS
            ...     print(job)
            Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), ATOSDevice.MYQLM_CLINALG)
            Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), ATOSDevice.MYQLM_CLINALG)
            Job(JobType.STATE_VECTOR, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)
            Job(JobType.STATE_VECTOR, QCircuit(...), IBMDevice.AER_SIMULATOR)
            Job(JobType.STATE_VECTOR, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR)
            Job(JobType.STATE_VECTOR, QCircuit(...), ATOSDevice.MYQLM_CLINALG)
            Job(JobType.STATE_VECTOR, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)
            Job(JobType.STATE_VECTOR, QCircuit(...), IBMDevice.AER_SIMULATOR)
            Job(JobType.STATE_VECTOR, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR)
            Job(JobType.STATE_VECTOR, QCircuit(...), ATOSDevice.MYQLM_CLINALG)

        """
        from mpqp.local_storage.load import get_all_jobs

        return get_all_jobs()

    @staticmethod
    def load_by_local_id(job_id: int):
        """Get the locally stored job associated with a local job id.

        Uses :func:`~mpqp.local_storage.load.get_jobs_with_id`.

        Args:
            job_id: Local id of the job you need.

        Example:
            >>> Job.load_by_local_id(1) # doctest: +ELLIPSIS
            Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)
        """
        from mpqp.local_storage.load import get_jobs_with_id

        return get_jobs_with_id(job_id)[0]

    def load_similar(self):
        """Get the jobs similar to the target job.

        Uses :func:`~mpqp.local_storage.load.get_jobs_with_job`.

        Example:
            >>> job = Job(JobType.STATE_VECTOR, QCircuit([], nb_qubits=2), IBMDevice.AER_SIMULATOR)
            >>> print(job.load_similar()) # doctest: +ELLIPSIS
            [Job(JobType.STATE_VECTOR, QCircuit(...), IBMDevice.AER_SIMULATOR)]
        """
        from mpqp.local_storage.load import get_jobs_with_job

        return get_jobs_with_job(self)

    def save(self):
        """Saves a job and return the local id.

        Uses :func:`~mpqp.local_storage.save.insert_jobs`."""
        from mpqp.local_storage.save import insert_jobs

        return insert_jobs(self)[0]

    @staticmethod
    def delete_by_local_id(job_id: int):
        """Delete the locally stored job associated with a local job id.

        Uses :func:`~mpqp.local_storage.delete.remove_jobs_with_id`.

        Args:
            job_id: Local id of the job you want to delete.

        Example:
            >>> for job in Job.load_all(): # doctest: +ELLIPSIS
            ...     print(job)
            Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR)
            ...
            >>> Job.delete_by_local_id(1)
            >>> for job in Job.load_all(): # doctest: +ELLIPSIS
            ...     print(job)
            Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR)
            Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR)
            ...

        """
        from mpqp.local_storage.delete import remove_jobs_with_id

        remove_jobs_with_id(job_id)

    def delete_associated_results(self):
        """Delete the results associated with the target job.

        Uses :func:`~mpqp.local_storage.delete.remove_results_with_job`."""
        from mpqp.local_storage.delete import remove_results_with_job

        remove_results_with_job(self)


def get_qlm_job_status(job_id: str) -> JobStatus:
    """Retrieves the status of a QLM job from the id in parameter, and returns
    the corresponding JobStatus of this library.

    Args:
        job_id: Id of the job for which we want to retrieve the status.
    """
    from qat.comm.qlmaas.ttypes import JobStatus as QLM_JobStatus
    from qat.comm.qlmaas.ttypes import QLMServiceException

    try:
        qlm_status = get_QLMaaSConnection().get_status(job_id)
    except QLMServiceException as e:
        raise QLMRemoteExecutionError(
            f"Something went wrong when trying to get the state of job {job_id}."
            f" Please make sure the job_id is correct.\n Trace: " + str(e)
        )

    if qlm_status in [QLM_JobStatus.WAITING, QLM_JobStatus.STOPPED]:
        return JobStatus.QUEUED
    elif qlm_status == QLM_JobStatus.RUNNING:
        return JobStatus.RUNNING
    elif qlm_status == QLM_JobStatus.CANCELLED:
        return JobStatus.CANCELLED
    elif qlm_status in [
        QLM_JobStatus.FAILED,
        QLM_JobStatus.UNKNOWN_JOB,
        QLM_JobStatus.IN_BUCKET,
        QLM_JobStatus.DELETED,
    ]:
        return JobStatus.ERROR
    else:
        return JobStatus.DONE


def get_ibm_job_status(job_id: str) -> JobStatus:
    """Retrieves the status of an IBM job from the id in parameter, and returns
    the corresponding JobStatus of this library.

    Args:
        job_id: Id of the job for which we want to retrieve the status.
    """
    if job_id in [e.job_id() for e in get_QiskitRuntimeService().jobs()]:
        ibm_job = get_QiskitRuntimeService().job(job_id)
    else:
        raise IBMRemoteExecutionError(
            f"Could not find job with id {job_id} on QiskitRuntime service."
        )

    status = ibm_job.status()
    if status == "ERROR":
        return JobStatus.ERROR
    elif status == "CANCELLED":
        return JobStatus.CANCELLED
    elif status == "QUEUED":
        return JobStatus.QUEUED
    elif status == "INITIALIZING":
        return JobStatus.INIT
    elif status == "RUNNING":
        return JobStatus.RUNNING
    elif status == "DONE":
        return JobStatus.DONE
    else:
        raise ValueError(f"Unexpected IBM job status: {status}")


def get_aws_job_status(job_id: str) -> JobStatus:
    """Retrieves the status of a AWS Braket from the id in parameter, and
    returns the corresponding JobStatus of this library.

    Args:
        job_id: Id of the job for which we want to retrieve the status.
    """
    from braket.aws import AwsQuantumTask

    task = AwsQuantumTask(job_id)
    state = task.state()
    if state == "FAILED":
        return JobStatus.ERROR
    elif state == "CANCELLED":
        return JobStatus.CANCELLED
    elif state == "CREATED":
        return JobStatus.INIT
    elif state == "QUEUED":
        return JobStatus.QUEUED
    elif state == "RUNNING":
        return JobStatus.RUNNING
    else:
        return JobStatus.DONE


def get_azure_job_status(job_id: str) -> JobStatus:
    """Retrieves the status of a azure from the id in parameter, and
    returns the corresponding JobStatus of this library.

    Args:
        job_id: Id of the job for which we want to retrieve the status.
    """

    job = get_jobs_by_id(job_id)

    status = job.details.status
    if status is None:
        raise ValueError(f"Unexpected azure job status: {status}")
    if status == "failed":
        return JobStatus.ERROR
    elif status == "cancelled":
        return JobStatus.CANCELLED
    elif status == "succeeded":
        return JobStatus.DONE
    elif status == "waiting":
        return JobStatus.QUEUED
    elif status == "executing":
        return JobStatus.RUNNING
    else:
        raise ValueError(f"Unexpected azure job status: {status}")


def get_quantinuum_job_status(job_id: str) -> JobStatus:
    """Retrieve the status of a Quantinuum Nexus job from its ID and return the
    corresponding MPQP :class:`JobStatus`.

    Args:
        job_id: ID of the job for which the status should be retrieved.
    """
    import qnexus as qnx

    job_ref = qnx.jobs.get(id=job_id)
    status = qnx.jobs.status(job_ref).status.value

    if status in {"SUBMITTED", "QUEUED"}:
        return JobStatus.QUEUED
    elif status in {"RUNNING", "RETRYING", "CANCELLING"}:
        return JobStatus.RUNNING
    elif status == "COMPLETED":
        return JobStatus.DONE
    elif status in {"CANCELLED", "TERMINATED"}:
        return JobStatus.CANCELLED
    elif status in {"ERROR", "DEPLETED"}:
        return JobStatus.ERROR
    else:
        raise ValueError(f"Unexpected Quantinuum Nexus job status: {status}")
