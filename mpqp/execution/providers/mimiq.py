"""Execution on the local MIMIQ Exaqt simulator.

Install ``mpqp[mimiq]`` and use ``LOCAL_STATEVECTOR`` without an account. Both
samples and complete statevectors follow MPQP qubit order:

    >>> from mpqp import MIMIQDevice, QCircuit, X, run
    >>> result = run(QCircuit([X(0)], nb_qubits=2), MIMIQDevice.LOCAL_STATEVECTOR) # doctest: +MIMIQ
    >>> result.amplitudes # doctest: +MIMIQ
    array([0.+0.j, 0.+0.j, 1.+0.j, 0.+0.j])

General observable jobs and MPQP noise models are not supported.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Optional
from warnings import warn
import numpy as np
from mpqp.core.circuit import QCircuit
from mpqp.core.instruction.measurement import BasisMeasure
from mpqp.execution.devices import MIMIQDevice
from mpqp.execution.job import Job, JobStatus, JobType
from mpqp.execution.providers.providers_params import MimiqParams
from mpqp.execution.result import Result, Sample, StateVector
from mpqp.tools.errors import DeviceJobIncompatibleError

if TYPE_CHECKING:
    from mimiqcircuits import Circuit, QCSResults


def _prepare(job: Job) -> Circuit:
    if not isinstance(job.circuit, QCircuit) or not isinstance(job.device, MIMIQDevice):
        raise TypeError('MIMIQ execution requires a QCircuit and MIMIQDevice.')
    if job.circuit.noises:
        raise DeviceJobIncompatibleError(
            'MIMIQ does not support MPQP noise models yet.'
        )
    if job.job_type != JobType.SAMPLE and (
        job.device.is_remote() or job.job_type != JobType.STATE_VECTOR
    ):
        raise DeviceJobIncompatibleError(
            'MIMIQ supports sampling and local statevector jobs only.'
        )
    if job.job_type == JobType.SAMPLE and not isinstance(job.measure, BasisMeasure):
        raise ValueError('MIMIQ sampling requires a BasisMeasure.')
    translated = job.circuit.transpiled_for_device(job.device)
    if TYPE_CHECKING:
        assert isinstance(translated, Circuit)
    if translated.is_symbolic():
        raise ValueError('Bind all circuit parameters before MIMIQ execution.')
    return translated


def _extract_samples(raw: QCSResults, job: Job) -> Result:
    measure = job.measure
    if not isinstance(measure, BasisMeasure) or measure.c_targets is None:
        raise ValueError(
            'MIMIQ samples require resolved classical measurement targets.'
        )
    counts: Counter[str] = Counter()
    for bits, count in raw.histogram().items():
        # MPQP samples follow measurement target order, even when classical
        # targets are sparse or arranged in a different order.
        counts[''.join(str(int(bits[bit])) for bit in measure.c_targets)] += count
    if sum(counts.values()) != measure.shots:
        raise RuntimeError(
            'MIMIQ returned a different number of samples than requested.'
        )
    if any(fidelity < 1 - 1e-12 for fidelity in raw.fidelities):
        warn(
            'MIMIQ MPS sampling involved truncation; reported fidelity estimates: '
            f'{raw.fidelities}. Increase bonddim to improve accuracy.',
            RuntimeWarning,
        )
    result = Result(
        job,
        [
            Sample(len(measure.targets), bin_str=bits, count=count)
            for bits, count in counts.items()
        ],
        shots=measure.shots,
    )
    job.status = JobStatus.DONE
    return result


def _run_local(job: Job, params: MimiqParams) -> Result:
    translated = _prepare(job)
    try:
        from exaqt import ExaqtQCS
    except ModuleNotFoundError as error:
        if error.name != 'exaqt':
            raise
        raise ModuleNotFoundError(
            'Local MIMIQ execution requires Exaqt. Install "mpqp[mimiq]".',
            name='exaqt',
        ) from error

    from mimiqcircuits import QCSResults

    simulator = ExaqtQCS(seed=params.seed)
    job.status = JobStatus.RUNNING
    if job.job_type == JobType.SAMPLE:
        measure = job.measure
        assert isinstance(measure, BasisMeasure)
        raw = simulator.execute(translated, nsamples=measure.shots)
        if not isinstance(raw, QCSResults):
            raise RuntimeError('Exaqt did not return one result for the circuit.')
        return _extract_samples(raw, job)

    state, _ = simulator.evolvezerostate(translated)
    amplitudes = np.asarray(state.q.amplitudes(), dtype=np.complex128)
    # Exaqt numbers qubit 0 as the least significant bit; MPQP uses it first.
    vector = amplitudes.reshape((2,) * translated.num_qubits()).T.reshape(-1)
    # The translated circuit already carries the input global phase.
    result = Result(job, StateVector(vector), errors=0, shots=0, g_phase_handling=False)
    job.status = JobStatus.DONE
    return result


def run_mimiq(job: Job, params: Optional[MimiqParams] = None) -> Result:
    """Execute a MIMIQ job and return its MPQP result.

    Args:
        job: Sampling job, or a local statevector job, to execute.
        params: Simulator settings, or defaults.

    Returns:
        The result in MPQP qubit and measurement target order.

    Raises:
        DeviceJobIncompatibleError: If the requested job type is unsupported.
        ModuleNotFoundError: If Exaqt is unavailable for local execution.
    """
    return _run_local(job, params or MimiqParams())
