from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from threading import local
from typing import TYPE_CHECKING, Any, Optional, Sequence, cast
from uuid import uuid4
from weakref import WeakKeyDictionary

from mpqp import QCircuit
from mpqp.core._keys import ObjectKey, Snapshot
from mpqp.core.binding import BindingExecution, CircuitBinding
from mpqp.core.instruction.gates import ControlledGate, Gate, Id
from mpqp.core.instruction.gates.native_gates import NativeGate
from mpqp.core.instruction.measurement import BasisMeasure
from mpqp.core.instruction.measurement.basis import VariableSizeBasis
from mpqp.core.instruction.measurement.expectation_value import ExpectationMeasure
from mpqp.core.languages import Language
from mpqp.execution._execution_context import ExecutionContext
from mpqp.execution.connection.ibm_connection import (
    get_backend,
    get_QiskitRuntimeService,
)
from mpqp.execution.devices import AZUREDevice, IBMDevice
from mpqp.execution.job import ExecutionMode, Job, JobStatus, JobType
from mpqp.execution.providers.providers_params import QiskitParams
from mpqp.execution.result import BatchResult, Result, Sample, StateVector
from mpqp.noise import DimensionalNoiseModel, NoiseModel
from mpqp.tools.errors import (
    DeviceJobIncompatibleError,
    IBMRemoteExecutionError,
)

if TYPE_CHECKING:
    from qiskit import QuantumCircuit
    from qiskit._accelerate.circuit import Parameter
    from qiskit.primitives import (
        EstimatorResult,
        PrimitiveResult,
        PubResult,
        SamplerPubResult,
    )
    from qiskit.primitives.containers import EstimatorPubLike, SamplerPubLike
    from qiskit.providers.backend import BackendV2
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.result import Result as QiskitResult
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel as Qiskit_NoiseModel
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    from qiskit_ibm_runtime import RuntimeJobV2, Session

    from mpqp.execution.devices import AvailableDevice
    from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice


@dataclass(frozen=True)
class _IBMEstimatorBinding:
    """Normalized IBM Estimator payload and MPQP result contexts."""

    pubs: list["EstimatorPubLike"]
    contexts: list[list[ExecutionContext]]
    shots: int


@dataclass(frozen=True)
class _IBMSamplerBinding:
    """Sampler PUBs with one measured template and row indices per PUB."""

    pubs: list["SamplerPubLike"]
    contexts: list[tuple[Job, list[int]]]
    shots: int


# Cap the number of logical configurations kept in one Runtime request.
_IBM_MAX_BINDING_CONFIGURATIONS = 1024
_IBM_MAX_OUTPUT_BITS = 4_700_000_000
_IBM_LEGACY_MAX_SAMPLER_SHOTS = 10_000_000


def _remote_ibm_binding_shots(job_type: JobType, shots: Optional[int]) -> int:
    if job_type not in (JobType.OBSERVABLE, JobType.SAMPLE):
        raise NotImplementedError(
            "Remote IBM CircuitBinding supports observable and sample jobs only."
        )
    if shots is None or shots <= 0:
        raise DeviceJobIncompatibleError(
            "Remote IBM bindings require a positive shot count."
        )
    return shots


def ibm_binding_capacity(
    binding: CircuitBinding, executions: list[BindingExecution]
) -> int:
    """Bound Runtime binding configurations using the installed API's Sampler limit."""
    shots = _remote_ibm_binding_shots(binding.job_type, binding.shots)
    if binding.job_type == JobType.OBSERVABLE:
        return _IBM_MAX_BINDING_CONFIGURATIONS

    from packaging.version import Version
    from qiskit_ibm_runtime import __version__

    if Version(__version__) < Version("0.50.0"):
        return min(
            _IBM_MAX_BINDING_CONFIGURATIONS, _IBM_LEGACY_MAX_SAMPLER_SHOTS // shots
        )

    # The returned bit arrays can include unused bits in classical registers.
    # The measured qubits also bound the default register when one is inferred.
    width = 1
    for circuit, _, measurement in executions:
        if isinstance(measurement, BasisMeasure):
            width = max(
                width,
                circuit.nb_cbits,
                measurement.nb_qubits or circuit.nb_qubits,
                max(measurement.c_targets or [], default=-1) + 1,
            )
    return min(_IBM_MAX_BINDING_CONFIGURATIONS, _IBM_MAX_OUTPUT_BITS // (shots * width))


def _normalize_estimator_pubs(
    pubs: Sequence["EstimatorPubLike"],
) -> list["EstimatorPubLike"]:
    """Broadcast each parameter set over its observables, allowing grouping.

    Parameterized PUBs have shape (executions, observables). Ragged observable
    rows repeat their last observable; extraction discards these padding values.
    Repeating an observable introduces no additional measurement basis.
    """
    normalized: list["EstimatorPubLike"] = []
    for pub in pubs:
        fields = cast(tuple[Any, ...], pub)
        circuit = fields[0]
        observable_batches = fields[1] if len(fields) > 1 else None
        parameter_batches = fields[2] if len(fields) > 2 else None

        if not observable_batches or any(not row for row in observable_batches):
            raise ValueError("An IBM Estimator PUB must contain observables.")
        observable_batches = [
            [
                (
                    observable.apply_layout(circuit.layout)
                    if circuit.layout is not None
                    else observable
                )
                for observable in row
            ]
            for row in observable_batches
        ]

        if parameter_batches is not None:
            if len(parameter_batches) != len(observable_batches):
                raise ValueError("Observable and parameter batch lengths must match.")
            width = max(len(row) for row in observable_batches)
            observable_batches = [
                row + [row[-1]] * (width - len(row)) for row in observable_batches
            ]
            # (executions, 1) broadcasts across observables without creating a
            # distinct parameter index (and measurement circuit) for each one.
            parameter_batches = [[values] for values in parameter_batches]
            normalized.append(
                cast(
                    "EstimatorPubLike",
                    (circuit, observable_batches, parameter_batches),
                )
            )
        else:
            observable_batches = [obs for row in observable_batches for obs in row]
            normalized.append(cast("EstimatorPubLike", (circuit, observable_batches)))
    return normalized


def _prepare_ibm_binding(
    job: Job, backend: BackendV2 | None = None
) -> _IBMEstimatorBinding | _IBMSamplerBinding:
    """Prepare a binding for Estimator or Sampler, preserving execution order."""
    if not isinstance(job.circuit, CircuitBinding):
        raise TypeError("IBM binding preparation requires a CircuitBinding job.")
    shots = _remote_ibm_binding_shots(job.job_type, job.circuit.shots)
    if job.job_type == JobType.SAMPLE:
        from qiskit import QuantumCircuit
        from qiskit.primitives.containers.bindings_array import BindingsArray
        from qiskit.primitives.containers.sampler_pub import SamplerPub

        # Scope reuse to this submission and its selected backend.
        groups: dict[
            tuple[int, ObjectKey, bool, bool, bool],
            tuple[QuantumCircuit, list[list[float]], Job, list[int]],
        ] = {}
        snapshot = Snapshot()
        for index, (circuit, values, measure) in enumerate(
            job._get_binding_executions()  # pyright: ignore[reportPrivateUsage]
        ):
            if not isinstance(measure, BasisMeasure):
                raise TypeError("IBM sample bindings require a BasisMeasure.")
            key = (
                id(circuit),
                snapshot(measure),
                measure._dynamic,  # pyright: ignore[reportPrivateUsage]
                measure._user_set_c_targets,  # pyright: ignore[reportPrivateUsage]
                isinstance(measure.basis, VariableSizeBasis)
                and measure.basis._dynamic,  # pyright: ignore[reportPrivateUsage]
            )
            if key not in groups:
                executable = circuit.without_measurements()
                executable.add(deepcopy(measure))
                compiled = executable.transpiled_for_device(
                    job.device, backend_sim=backend
                )
                assert isinstance(compiled, QuantumCircuit)
                executable._invalidate_transpilation()  # pyright: ignore[reportPrivateUsage]
                context = Job(JobType.SAMPLE, executable, job.device, mode=job.mode)
                groups[key] = (compiled, [], context, [])
            compiled, rows, _, indices = groups[key]
            parameters = {str(key): value for key, value in (values or {}).items()}
            missing = {p.name for p in compiled.parameters} - parameters.keys()
            if missing:
                raise ValueError(f"Missing IBM sample parameters: {sorted(missing)}")
            row = []
            for parameter in compiled.parameters:
                value = parameters[parameter.name]
                if not isinstance(value, Real):
                    raise ValueError("IBM sample parameters must be real numbers.")
                row.append(float(value))
            rows.append(row)
            indices.append(index)

        sampler_pubs: list[SamplerPubLike] = []
        sampler_contexts: list[tuple[Job, list[int]]] = []
        for compiled, rows, context, indices in groups.values():
            parameters = tuple(compiled.parameters)
            bindings = BindingsArray(
                {parameters: rows} if parameters else None, shape=(len(rows),)
            )
            pub = SamplerPub(compiled, bindings, shots=shots)
            sampler_pubs.append(cast("SamplerPubLike", pub))
            sampler_contexts.append((context, indices))
        return _IBMSamplerBinding(sampler_pubs, sampler_contexts, shots)
    from mpqp.translation.qiskit import circuitbinding_to_pubs

    translated = circuitbinding_to_pubs(
        job.circuit,
        job.device,
        resolved=job._get_binding_executions(),  # pyright: ignore[reportPrivateUsage]
        backend=backend,
    )
    pubs = [pub for pub, _ in translated]
    contexts = [context for _, context in translated]
    for pub_contexts in contexts:
        for context in pub_contexts:
            context.job.mode = job.mode
    return _IBMEstimatorBinding(
        pubs=_normalize_estimator_pubs(pubs),
        contexts=contexts,
        shots=shots,
    )


def _extract_ibm_binding_results(
    primitive_result: Sequence[Any],
    binding: _IBMEstimatorBinding | _IBMSamplerBinding,
    device: IBMDevice,
    job_id: str,
) -> BatchResult:
    """Restore one MPQP result for every execution in a submitted binding."""
    from qiskit.primitives import PubResult, SamplerPubResult
    from qiskit.primitives.containers import DataBin

    indexed_results: list[tuple[int, Result]] = []
    if isinstance(binding, _IBMSamplerBinding):
        if len(primitive_result) != len(binding.contexts):
            raise ValueError("IBM Sampler result count does not match the binding.")
        for provider_result, (context, indices) in zip(
            primitive_result, binding.contexts
        ):
            data = provider_result.data
            if data.shape != (len(indices),):
                raise ValueError(
                    "IBM Sampler PUB result shape does not match the binding."
                )
            for row, index in enumerate(indices):
                sliced = SamplerPubResult(
                    DataBin(**{name: field[row] for name, field in data.items()}),
                    metadata=provider_result.metadata,
                )
                assert isinstance(context.circuit, QCircuit)
                executable = context.circuit._clone_without(  # pyright: ignore[reportPrivateUsage]
                    "transpiled_circuit"
                )
                row_job = Job(
                    JobType.SAMPLE, executable, context.device, mode=context.mode
                )
                row_job.id = job_id
                row_job.status = JobStatus.DONE
                extracted = extract_result(sliced, row_job, device)
                if not isinstance(extracted, Result):
                    raise TypeError("An IBM Sampler PUB row must return one Result.")
                indexed_results.append((index, extracted))
        return BatchResult(
            [result for _, result in sorted(indexed_results, key=lambda item: item[0])]
        )

    for pub_index, contexts in enumerate(binding.contexts):
        offset = 0
        provider_result = primitive_result[pub_index]
        parameterized = len(cast(tuple[Any, ...], binding.pubs[pub_index])) > 2
        for context_index, context in enumerate(contexts):
            context_job = context.job
            measure = context_job.measure
            if not isinstance(measure, ExpectationMeasure):
                raise TypeError("IBM observable context is missing its measurement.")
            count = len(measure.observables)
            data = provider_result.data
            evs = (
                data.evs[context_index, :count]
                if parameterized
                else data.evs[offset : offset + count]
            )
            stds = (
                data.stds[context_index, :count]
                if parameterized
                else data.stds[offset : offset + count]
            )
            sliced_result = PubResult(
                DataBin(
                    evs=evs,
                    stds=stds,
                    shape=(count,),
                ),
                metadata=provider_result.metadata,
            )
            offset += count
            context_job.id = job_id
            context_job.status = JobStatus.DONE
            extracted = extract_result(sliced_result, context_job, device)
            if isinstance(extracted, BatchResult):
                for result in extracted.results:
                    indexed_results.append((context.index, result))
            else:
                indexed_results.append((context.index, extracted))
    return BatchResult(
        [result for _, result in sorted(indexed_results, key=lambda item: item[0])]
    )


def run_ibm(
    job: Job, qiskit_params: Optional[QiskitParams] = None
) -> Result | BatchResult:
    """Executes the job on the right IBM Q device precised in the job in
    parameter.

    Args:
        job: Job to be executed.
        qiskit_params: IBM Quantum Cloud specific parameters, mainly for remote jobs.

    Returns:
        The result of the job.

    Note:
        This function is not meant to be used directly, please use
        :func:`~mpqp.execution.runner.run` instead.
    """
    seed = qiskit_params.seed_simulator if qiskit_params is not None else None
    if seed is not None and (
        job.device.is_remote()
        or job.job_type != JobType.SAMPLE
        or (qiskit_params is not None and qiskit_params.qctrl_function is not None)
    ):
        raise ValueError("seed_simulator requires local Aer basis sampling.")
    if qiskit_params is not None and qiskit_params.qctrl_function is not None:
        return run_qctrl_function(job, qiskit_params)

    if not job.device.is_remote():
        return run_aer(job, seed)

    if job.mode == ExecutionMode.SESSION:
        return run_remote_ibm_session(job, qiskit_params)

    return run_remote_ibm(job, qiskit_params)


def _prepare_estimator_pubs(
    pubs: list["EstimatorPubLike"],
) -> list["EstimatorPubLike"]:
    """Align each binding observable with its parameter values in a flat PUB."""
    pubs_to_run = []
    for pub in pubs:
        circ = pub[0]  # pyright: ignore[reportIndexIssue]
        obs_array = pub[1] if len(pub) > 1 else None  # pyright: ignore
        params = pub[2] if len(pub) > 2 else None  # pyright: ignore

        if obs_array is not None:
            if params is not None:
                params = [
                    values
                    for observables, values in zip(
                        obs_array, params  # pyright: ignore[reportArgumentType]
                    )
                    for _ in observables
                ]
            obs_array = [
                obs
                for observables in obs_array  # pyright: ignore[reportGeneralTypeIssues]
                for obs in observables
            ]

        if obs_array is not None and circ.layout is not None:
            obs_array = [obs.apply_layout(circ.layout) for obs in obs_array]

        if params is not None:
            pubs_to_run.append((circ, obs_array, params))
        elif obs_array is not None:
            pubs_to_run.append((circ, obs_array))
        else:
            pubs_to_run.append((circ,))

    return pubs_to_run


def _observables_for_circuit(
    measure: ExpectationMeasure,
    device: AvailableDevice,
    circuit: QuantumCircuit,
) -> list[SparsePauliOp]:
    """Translate logical observables, then apply the current circuit's layout."""
    from qiskit.quantum_info import SparsePauliOp

    observables: list[SparsePauliOp] = []
    for observable in measure.observables:
        translated = observable.pre_transpiled.get(device)
        if translated is None:
            translated = observable.to_other_language(Language.QISKIT)
        if TYPE_CHECKING:
            assert isinstance(translated, SparsePauliOp)
        if circuit.layout is not None:
            translated = translated.apply_layout(circuit.layout)
        observables.append(translated)
    return observables


@lru_cache(maxsize=8)
def _get_exact_aer_estimator(
    backend_options: tuple[tuple[str, object], ...],
) -> AerEstimator:
    from qiskit_aer.primitives import EstimatorV2

    return EstimatorV2(options={"backend_options": dict(backend_options)})


def _new_noisy_aer(
    device: IBMDevice, exact: bool, noise_model: Qiskit_NoiseModel | None = None
) -> tuple[AerSimulator, AerEstimator | None]:
    if exact:
        from qiskit_aer.primitives import EstimatorV2

        estimator = EstimatorV2(
            options={
                "backend_options": {
                    "method": device.value,
                    "noise_model": noise_model,
                    "shots": 0,
                }
            }
        )
        # Aer owns this backend. from_backend() would construct a second one.
        return estimator._backend, estimator  # pyright: ignore[reportPrivateUsage]

    from qiskit_aer import AerSimulator

    return AerSimulator(method=device.value, noise_model=noise_model), None


def compute_expectation_value(
    job: Job,
    simulator: Optional["AerSimulator"],
    ibm_circuit: Optional["QuantumCircuit"] = None,
    pubs: Optional[list["EstimatorPubLike"]] = None,
    pubs_contexts: Optional[list[list[ExecutionContext]]] = None,
    shots: Optional[int] = None,
    exact_estimator: Optional["AerEstimator"] = None,
) -> Result | BatchResult:
    """Configures observable job and run it locally, and returns the
    corresponding Result. Supports both single circuits and batched PUBs.

    Each batched PUB has an ordered list of execution contexts,
    one for each parameter/measurement pair resolved by the binding mode.
    Returned results follow binding unroll order, independently of PUB grouping.

    Args:
        job: Job containing the execution input data.
        simulator: AerSimulator to be used to set the EstimatorV2 options.
        ibm_circuit: QuantumCircuit (with its qubits already reversed) for which we want
                    to estimate the expectation value.
        pubs: Equivalent pubs of the inputted CircuitBinding to be ran.
        pubs_contexts: For each PUB, execution contexts containing jobs and
            their original unroll indices.
        shots: optional number of shots per executables.
        exact_estimator: Optional exact Aer estimator owning the prepared simulator.

    Returns:
        The Result or BatchResult containing the expectation values related to the job.

    Raises:
        ValueError: If a circuit and pubs (for which correct arguments
            are also required) are provided at the same time. If the
            job's device is not a
            :class:`~mpqp.execution.simulated_devices.IBMSimulatedDevice`
            and ``simulator`` is ``None``.


    Note:
        This function is not meant to be used directly, please use
        :func:`~mpqp.execution.runner.run` instead.
    """
    from mpqp.execution.simulated_devices import (
        StaticIBMSimulatedDevice,
        _fake_backend_cache,  # pyright: ignore[reportPrivateUsage]
    )

    pubs_to_run = []
    context_jobs_to_run: list[list[ExecutionContext]] = []

    if pubs is not None:
        if ibm_circuit is not None:
            raise ValueError(
                "Cannot provide both pubs and ibm_circuit. Please provide only one."
            )
        if shots is None:
            raise ValueError("Shots must be provided when using pubs.")
        if pubs_contexts is None or len(pubs) != len(pubs_contexts):
            raise ValueError("pubs_contexts must perfectly map 1:1 to pubs.")

        nb_shots = shots
        context_jobs_to_run = pubs_contexts

        pubs_to_run = _prepare_estimator_pubs(pubs)

    else:
        # Exécution classique 1:1 (sans CircuitBinding)
        if ibm_circuit is None:
            raise ValueError("Either pubs or ibm_circuit must be provided.")
        if not isinstance(job.measure, ExpectationMeasure):
            raise ValueError(
                "Cannot compute expectation value if measure used in job is not of "
                f"type ExpectationMeasure, {job.measure}"
            )
        if shots is not None:
            raise ValueError(
                "Shots is already specified in the job.measure. Please do not provide it separately."
            )

        nb_shots = job.measure.shots

        qiskit_observables = _observables_for_circuit(
            job.measure, job.device, ibm_circuit
        )

        pubs_to_run = [(ibm_circuit, qiskit_observables)]
        context_jobs_to_run = [[ExecutionContext(job=job, index=0)]]

    if exact_estimator is not None:
        estimator = exact_estimator
    elif isinstance(job.device, StaticIBMSimulatedDevice):
        from qiskit.primitives import BackendEstimatorV2

        # IBM Runtime's local service copies the backend before using this primitive.
        estimator = BackendEstimatorV2(
            backend=_fake_backend_cache.get(job.device),
            options=(
                {"default_precision": 1 / math.sqrt(nb_shots)} if nb_shots else None
            ),
        )
    elif nb_shots != 0:
        from qiskit_ibm_runtime import EstimatorV2 as Runtime_Estimator

        estimator = Runtime_Estimator(
            mode=simulator, options={"default_shots": nb_shots}
        )

    else:
        if simulator is None:
            raise ValueError("Simulator is required for noisy simulations.")

        simulator.set_options(shots=nb_shots)
        backend_options = dict(cast(Mapping[str, object], simulator.options))
        # Noise models and executors can change independently of the options.
        if all(
            type(value) in (str, int, float, bool, type(None))
            for value in backend_options.values()
        ):
            estimator = _get_exact_aer_estimator(tuple(sorted(backend_options.items())))
        else:
            from qiskit_aer.primitives import EstimatorV2

            estimator = EstimatorV2(options={"backend_options": backend_options})

    job.status = JobStatus.RUNNING
    job_expectation = estimator.run(pubs_to_run)
    job.id = job_expectation.job_id()
    estimator_result = job_expectation.result()

    if TYPE_CHECKING:
        assert isinstance(job.device, (IBMDevice, StaticIBMSimulatedDevice))
        assert isinstance(estimator_result, list)

    return _extract_estimator_pubs_result(
        estimator_result,
        job,
        context_jobs_to_run,
        split_contexts=pubs is not None,
    )


def _extract_estimator_pubs_result(
    estimator_result: Any,
    job: Job,
    pubs_contexts: list[list[ExecutionContext]],
    split_contexts: bool = True,
    fallback_shots: Optional[int] = None,
) -> Result | BatchResult:
    """Rebuild MPQP results from Estimator PUB results and their contexts.

    If shot metadata is absent, ``fallback_shots`` records the requested count.
    In some cases, this number may differ from the actual number of shots used
    by the provider, and in those cases, the actual number takes precedence.
    """
    from qiskit.primitives import PubResult
    from qiskit.primitives.containers import DataBin

    if TYPE_CHECKING:
        assert isinstance(job.device, (IBMDevice, StaticIBMSimulatedDevice))

    if len(estimator_result) != len(pubs_contexts):
        raise ValueError(
            "Estimator result count does not match the submitted PUB count: "
            f"{len(estimator_result)} != {len(pubs_contexts)}."
        )

    extracted_items: list[tuple[int, Result | BatchResult]] = []
    for i, contexts in enumerate(pubs_contexts):
        offset = 0
        for context in contexts:
            context_job = context.job
            context_job.id = job.id
            pub_result = estimator_result[i]
            if split_contexts:
                if not isinstance(context_job.measure, ExpectationMeasure):
                    raise ValueError(
                        "Estimator execution contexts must contain expectation "
                        "measurements."
                    )
                count = len(context_job.measure.observables)
                data = pub_result.data
                pub_result = PubResult(
                    DataBin(
                        evs=data.evs[offset : offset + count],
                        stds=data.stds[offset : offset + count],
                        shape=(count,),
                    ),
                    metadata=(
                        {"shots": fallback_shots, **pub_result.metadata}
                        if fallback_shots is not None
                        else pub_result.metadata
                    ),
                )
                offset += count
            extracted_items.append(
                (
                    context.index,
                    extract_result(
                        pub_result, context_job, job.device, experiment_index=0
                    ),
                )
            )

    final_flat_results: list[Result] = []
    for _, item in sorted(extracted_items, key=lambda indexed: indexed[0]):
        if isinstance(item, BatchResult):
            final_flat_results.extend(item.results)
        else:
            final_flat_results.append(item)

    if not final_flat_results:
        raise ValueError("Cannot extract an empty Estimator result.")
    if isinstance(job.circuit, QCircuit):
        return final_flat_results[0]
    return BatchResult(final_flat_results)


def _extract_sampler_pubs_result(
    sampler_result: Any,
    job: Job,
    pubs_contexts: list[list[ExecutionContext]],
) -> Result | BatchResult:
    """Rebuild MPQP sampling results in binding unroll order."""
    if TYPE_CHECKING:
        assert isinstance(job.device, IBMDevice)

    if len(sampler_result) != len(pubs_contexts):
        raise ValueError(
            "Sampler result count does not match the submitted PUB count: "
            f"{len(sampler_result)} != {len(pubs_contexts)}."
        )

    extracted_items: list[tuple[int, Result | BatchResult]] = []
    for index, contexts in enumerate(pubs_contexts):
        if len(contexts) != 1:
            raise ValueError("Each sampler PUB must map to one execution context.")
        context = contexts[0]
        extracted_items.append(
            (
                context.index,
                extract_result(sampler_result[index], context.job, job.device),
            )
        )

    final_results: list[Result] = []
    for _, item in sorted(extracted_items, key=lambda indexed: indexed[0]):
        if isinstance(item, BatchResult):
            final_results.extend(item.results)
        else:
            final_results.append(item)

    if not final_results:
        raise ValueError("Cannot extract an empty Sampler result.")
    if isinstance(job.circuit, QCircuit):
        return final_results[0]
    return BatchResult(final_results)


def check_job_compatibility(job: Job):
    """Checks whether the job in parameter has coherent and compatible
    attributes.

    Args:
        job: Job for which we want to check compatibility.

    Raises:
        DeviceJobIncompatibleError: If there is a mismatch between information
            contained in the job (measure and job_type, device and job_type,
            etc...).
    """
    from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice

    if TYPE_CHECKING:
        assert isinstance(job.device, (IBMDevice, StaticIBMSimulatedDevice))

    if job.device.is_remote() and job.circuit.is_noisy:
        raise DeviceJobIncompatibleError(
            f"Device {job.device} cannot simulate circuits containing NoiseModels."
        )

    if job.job_type == JobType.STATE_VECTOR and not job.device.supports_state_vector():
        raise DeviceJobIncompatibleError(
            "Cannot reconstruct state vector with this device. Please use "
            "a local device supporting state vector jobs instead (or change the job "
            "type, for example by giving a number of shots to a BasisMeasure)."
        )

    if job.job_type == JobType.OBSERVABLE and not (
        job.device.supports_observable_ideal() or job.device.supports_observable()
    ):
        raise DeviceJobIncompatibleError(
            f"Expectation values cannot be computed with {job.device.name} device"
        )

    if isinstance(job.circuit, CircuitBinding):
        return

    if type(job.measure) not in job.job_type.value:
        raise DeviceJobIncompatibleError(
            f"An {job.job_type.name} job is valid only if the corresponding circuit has an measure in "
            f"{list(map(lambda cls: cls.__name__, job.job_type.value))}. "
            f"{type(job.measure).__name__} was given instead."
        )

    if (
        job.job_type == JobType.OBSERVABLE
        and job.device.is_remote()
        and job.measure is not None
        and job.measure.shots == 0
    ):
        raise DeviceJobIncompatibleError(
            "Expectation values cannot be computed exactly using IBM remote"
            " simulators and devices. Please use a local simulator instead."
        )


def generate_qiskit_noise_model(
    circuit: QCircuit,
    multiple_noise_warning: bool = True,
    noises: list[NoiseModel] | None = None,
) -> tuple["Qiskit_NoiseModel", QCircuit]:
    """Generate a ``qiskit`` noise model packing all the
    :class:`~mpqp.noise.noise_model.NoiseModel` attached to the given QCircuit.

    In ``qiskit``, the noise cannot be applied to qubits unaffected by any
    operations. For this reason, this function also returns a copy of the
    circuit padded with identities on "naked" qubits.

    Args:
        circuit: Circuit containing the noise models to pack.
        multiple_noise_warning: Boolean to enable/disable warnings about
            multiple noise on the same gate. Default True, warnings will be raised.
        noises: Additional noise models to apply to the circuit copy.

    Returns:
        A ``qiskit`` noise model combining the provided noise models and the
        modified circuit, padded with identities on the "naked" qubits.

    """

    from qiskit_aer.noise import NoiseModel as Qiskit_NoiseModel

    noise_model = Qiskit_NoiseModel()

    modified_circuit = deepcopy(circuit)
    if noises:
        modified_circuit.add(deepcopy(noises))

    used_qubits = set().union(
        *(
            inst.connections()
            for inst in modified_circuit._instructions  # pyright: ignore[reportPrivateUsage]
            if isinstance(inst, Gate)
        )
    )
    modified_circuit.add(
        [
            Id(qubit)
            for qubit in range(modified_circuit.nb_qubits)
            if qubit not in used_qubits
        ]
    )

    gate_instructions = modified_circuit.gates

    noisy_identity_counter = 0

    for noise in modified_circuit.noises:
        qiskit_error = noise.to_other_language(Language.QISKIT)
        if TYPE_CHECKING:
            from qiskit_aer.noise.errors.quantum_error import QuantumError

            assert isinstance(qiskit_error, QuantumError)

        # If all qubits are affected
        if len(noise.targets) == modified_circuit.nb_qubits:
            if len(noise.gates) != 0:
                for gate in noise.gates:
                    size = gate.nb_qubits
                    if TYPE_CHECKING:
                        assert isinstance(size, int)

                    if isinstance(noise, DimensionalNoiseModel):
                        if size == noise.dimension:
                            noise_model.add_all_qubit_quantum_error(
                                qiskit_error, [gate.qiskit_string], warnings=False
                            )
                    else:
                        tensor_error = qiskit_error
                        for _ in range(1, size):
                            tensor_error = tensor_error.tensor(qiskit_error)
                        noise_model.add_all_qubit_quantum_error(
                            tensor_error, [gate.qiskit_string], warnings=False
                        )
            else:
                for gate in gate_instructions:

                    if not isinstance(gate, NativeGate):
                        warnings.warn(
                            f"Ignoring gate '{type(gate)}' as it's not a native gate. "
                            "Noise is only applied to native gates."
                        )
                        continue

                    connections = gate.connections()
                    size = len(connections)

                    qiskit_error_qubits = (
                        gate.controls + gate.targets
                        if isinstance(gate, ControlledGate)
                        else gate.targets
                    )

                    if (
                        isinstance(noise, DimensionalNoiseModel)
                        and noise.dimension > size
                    ):
                        continue
                    elif (
                        isinstance(noise, DimensionalNoiseModel)
                        and 1 < noise.dimension == size
                    ):
                        noise_model.add_quantum_error(
                            qiskit_error,
                            [gate.qiskit_string],
                            qiskit_error_qubits,
                            warnings=False,
                        )
                    else:
                        tensor_error = qiskit_error
                        for _ in range(1, size):
                            tensor_error = tensor_error.tensor(qiskit_error)
                        noise_model.add_quantum_error(
                            tensor_error,
                            [gate.qiskit_string],
                            qiskit_error_qubits,
                            warnings=False,
                        )

        else:
            gates_str = [gate.qiskit_string for gate in noise.gates]

            for gate in gate_instructions:

                if not isinstance(gate, NativeGate):
                    warnings.warn(
                        f"Ignoring gate '{type(gate)}' as it's not a native gate. "
                        "Noise is only applied to native gates."
                    )
                    continue

                # If gates are specified in the noise and the current gate is not in the list, we move to the next one
                if len(gates_str) != 0 and gate.qiskit_string not in gates_str:
                    continue

                connections = gate.connections()
                intersection = connections.intersection(set(noise.targets))

                # Gate targets are included in the noise targets
                if intersection == connections:
                    qiskit_error_qubits = (
                        gate.controls + gate.targets
                        if isinstance(gate, ControlledGate)
                        else gate.targets
                    )

                    # Noise model is multi-dimensional
                    if isinstance(
                        noise, DimensionalNoiseModel
                    ) and noise.dimension > len(connections):
                        continue
                    elif isinstance(
                        noise, DimensionalNoiseModel
                    ) and 1 < noise.dimension == len(connections):
                        noise_model.add_quantum_error(
                            qiskit_error,
                            [gate.qiskit_string],
                            qiskit_error_qubits,
                            warnings=False,
                        )
                    else:
                        tensor_error = qiskit_error
                        for _ in range(1, len(connections)):
                            tensor_error = tensor_error.tensor(qiskit_error)
                        noise_model.add_quantum_error(
                            tensor_error,
                            [gate.qiskit_string],
                            qiskit_error_qubits,
                            warnings=False,
                        )

                # Only some targets of the gate are included in the noise targets
                elif len(intersection) != 0:
                    if (not isinstance(noise, DimensionalNoiseModel)) or (
                        noise.dimension == 1
                    ):
                        for qubit in intersection:
                            # We add a custom identity gate on the relevant
                            # qubits to apply noise after the gate
                            labeled_identity = Id(
                                target=qubit,
                                label=f"noisy_identity_{noisy_identity_counter}",
                            )
                            noise_model.add_quantum_error(
                                qiskit_error,
                                [labeled_identity.label],
                                [qubit],
                                warnings=False,
                            )
                            gate_index = modified_circuit._instructions.index(  # pyright: ignore[reportPrivateUsage]
                                gate
                            )
                            modified_circuit._insert_instruction(  # pyright: ignore[reportPrivateUsage]
                                gate_index + 1, labeled_identity
                            )
                            noisy_identity_counter += 1

    return noise_model, modified_circuit


@dataclass
class _AerAssembly:
    sources: tuple[QuantumCircuit, ...]
    circuits: list[QuantumCircuit]
    native: list[Any]
    indices: list[Any]


class _AerAssemblies(local):
    def __init__(self) -> None:
        self.by_owner: WeakKeyDictionary[object, _AerAssembly] = WeakKeyDictionary()


_assemblies = _AerAssemblies()


def _run_prepared_statevectors(
    backend: AerSimulator,
    owner: object,
    sources: tuple[QuantumCircuit, ...],
    templates: list[QuantumCircuit],
    binds: list[dict[Parameter, list[float]]],
) -> QiskitResult | None:
    """Reuse one native assembly per private VQA module and calling thread."""
    import qiskit_aer

    # AerSimulator.run reassembles even with parameter_binds. Only use the
    # private synchronous pipeline on the version with a tested native ABI.
    if qiskit_aer.__version__ != "0.17.2":
        return None
    from qiskit_aer.backends.aer_compiler import assemble_circuits, generate_aer_config

    cache = _assemblies.by_owner
    try:
        plan = cache.get(owner)
    except TypeError:
        return None
    if (
        plan is None
        or len(plan.sources) != len(sources)
        or any(a is not b for a, b in zip(plan.sources, sources))
    ):
        circuits, noise = backend._compile(
            templates, shots=0
        )  # pyright: ignore[reportPrivateUsage]
        if noise is not None:
            return None
        if backend._target is None:  # pyright: ignore[reportPrivateUsage]
            native, indices = assemble_circuits(circuits)
        else:
            native, indices = assemble_circuits(
                circuits, backend.configuration().basis_gates
            )
        for i, circuit in enumerate(native):
            circuit.circ_id = i
        plan = _AerAssembly(sources, circuits, native, indices)
    parameters = backend._convert_binds(  # pyright: ignore[reportPrivateUsage]
        plan.circuits, binds, plan.indices
    )
    config = generate_aer_config(
        plan.circuits,
        backend.options,
        shots=0,
        parameterizations=parameters,  # pyright: ignore[reportArgumentType]
    )
    output = backend._execute_circuits(  # pyright: ignore[reportPrivateUsage]
        plan.native, None, config
    )
    if not isinstance(output, dict) or not output.get("success"):
        cache.pop(owner, None)
        return None
    output["job_id"] = str(uuid4())
    cache[owner] = plan
    return backend._format_results(output)  # pyright: ignore[reportPrivateUsage]


def _run_aer_binding(
    job: Job,
    binding: CircuitBinding,
    backend: AerSimulator,
    resolved: list[BindingExecution],
    translated: dict[int, QuantumCircuit] | None = None,
) -> BatchResult:
    """Run one Aer template per circuit and measurement configuration."""
    from qiskit import ClassicalRegister, QuantumCircuit

    from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice
    from mpqp.tools.binding_utils import (
        create_binding_execution_circuit,
        translate_binding_circuits,
    )

    device = job.device
    assert isinstance(device, (IBMDevice, StaticIBMSimulatedDevice))
    groups: dict[tuple[int, int], list[ExecutionContext]] = {}
    for index, (circuit, values, measurement) in enumerate(resolved):
        contexts = groups.setdefault((id(circuit), id(measurement)), [])
        if contexts:
            measurement = contexts[0].job.measure
        context = create_binding_execution_circuit(circuit, measurement)
        contexts.append(
            ExecutionContext(Job(job.job_type, context, device, values=values), index)
        )

    if translated is None and isinstance(device, IBMDevice):
        translated = translate_binding_circuits(binding, device, backend_sim=backend)

    templates: list[QuantumCircuit] = []
    sources: list[QuantumCircuit] = []
    parameter_binds: list[dict[Parameter, list[float]]] = []
    experiment_contexts: list[ExecutionContext] = []
    for (circuit_id, _), contexts in groups.items():
        context_job = contexts[0].job
        assert isinstance(context_job.circuit, QCircuit)
        if isinstance(device, StaticIBMSimulatedDevice):
            template = context_job.circuit.to_other_device(device, backend_sim=backend)
            assert isinstance(template, QuantumCircuit)
        else:
            assert translated is not None
            unmeasured = translated[circuit_id]
            assert isinstance(unmeasured, QuantumCircuit)
            template = unmeasured.copy()
            if job.job_type == JobType.STATE_VECTOR:
                sources.append(unmeasured)
                template.save_statevector()  # pyright: ignore[reportAttributeAccessIssue]
            else:
                measure = context_job.measure
                assert isinstance(measure, BasisMeasure)
                assert measure.c_targets is not None
                extra_bits = context_job.circuit.nb_cbits - template.num_clbits
                if extra_bits > 0:
                    template.add_register(ClassicalRegister(extra_bits))
                for pre_measure in measure.pre_measure:
                    template.append(
                        pre_measure.to_other_language(Language.QISKIT),
                        list(reversed(pre_measure.targets)),
                    )
                template.append(
                    measure.to_other_language(Language.QISKIT),
                    [measure.targets],
                    [measure.c_targets],
                )

        parameters = list(template.parameters)
        if not parameters:
            templates.extend([template] * len(contexts))
            parameter_binds.extend({} for _ in contexts)
        else:
            binds: dict[Parameter, list[float]] = {p: [] for p in parameters}
            for execution in contexts:
                values = {str(k): v for k, v in (execution.job.values or {}).items()}
                for parameter, column in binds.items():
                    if parameter.name not in values:
                        raise ValueError(f"Missing Aer parameter: {parameter.name}")
                    value = values[parameter.name]
                    if not isinstance(value, Real):
                        raise ValueError("Aer parameters must be real numbers.")
                    column.append(float(value))
            templates.append(template)
            parameter_binds.append(binds)
        experiment_contexts.extend(contexts)

    shots = 0 if job.job_type == JobType.STATE_VECTOR else binding.shots
    job.status = JobStatus.RUNNING
    owner = binding._template_owner  # pyright: ignore[reportPrivateUsage]
    raw_result = None
    if (
        owner is not None
        and device is IBMDevice.AER_SIMULATOR
        and sources
        and all(parameter_binds)
        and not binding.is_noisy
    ):
        raw_result = _run_prepared_statevectors(
            backend, owner, tuple(sources), templates, parameter_binds
        )
    if raw_result is None:
        simulation = backend.run(
            templates,
            shots=1024 if shots is None else shots,
            parameter_binds=parameter_binds if any(parameter_binds) else None,
        )
        job.id = simulation.job_id()
        raw_result = simulation.result()
    else:
        job.id = raw_result.job_id
    ordered: dict[int, Result] = {}
    for index, context in enumerate(experiment_contexts):
        context.job.id = job.id
        result = extract_result(raw_result, context.job, device, experiment_index=index)
        if not isinstance(result, Result):
            raise TypeError("A single IBM experiment must return a Result.")
        ordered[context.index] = result
    job.status = JobStatus.DONE
    return BatchResult([ordered[index] for index in range(len(resolved))])


def _run_aer_observable_binding(
    job: Job,
    binding: CircuitBinding,
    backend: AerSimulator | None,
    resolved: list[BindingExecution],
    translated: dict[int, QuantumCircuit] | None = None,
    exact_estimator: AerEstimator | None = None,
) -> Result | BatchResult:
    from mpqp.translation.qiskit import circuitbinding_to_pubs

    pubs_with_context = circuitbinding_to_pubs(
        binding, job.device, resolved=resolved, translated=translated
    )
    return compute_expectation_value(
        job,
        backend,
        pubs=[pub for pub, _ in pubs_with_context],
        pubs_contexts=[contexts for _, contexts in pubs_with_context],
        shots=binding.shots,
        exact_estimator=exact_estimator,
    )


@dataclass
class _NoisyAerGroup:
    noise_model: Qiskit_NoiseModel
    circuits: dict[int, QCircuit]
    indices: list[int]


def _run_noisy_aer_binding(
    job: Job,
    binding: CircuitBinding,
    device: IBMDevice,
    resolved: list[BindingExecution],
    seed_simulator: int | None,
) -> BatchResult:
    groups: list[_NoisyAerGroup] = []
    groups_by_circuit: dict[int, _NoisyAerGroup] = {}
    for index, (circuit, _, _) in enumerate(resolved):
        circuit_id = id(circuit)
        group = groups_by_circuit.get(circuit_id)
        if group is None:
            model, modified = generate_qiskit_noise_model(
                circuit, noises=binding.noises
            )
            group = next(
                (group for group in groups if group.noise_model == model), None
            )
            if group is None:
                group = _NoisyAerGroup(model, {}, [])
                groups.append(group)
            group.circuits[circuit_id] = modified
            groups_by_circuit[circuit_id] = group
        group.indices.append(index)

    observable = job.job_type == JobType.OBSERVABLE
    ordered: dict[int, Result] = {}
    for group in groups:
        backend, estimator = _new_noisy_aer(
            device, observable and binding.shots == 0, group.noise_model
        )
        translated = {
            circuit_id: circuit.to_other_device(device, backend_sim=backend)
            for circuit_id, circuit in group.circuits.items()
        }
        executions = [resolved[index] for index in group.indices]
        if observable:
            results = _run_aer_observable_binding(
                job, binding, backend, executions, translated, estimator
            )
        else:
            if seed_simulator is not None:
                assert backend is not None
                backend.set_options(
                    seed_simulator=(seed_simulator + len(ordered)) % 2**32
                )
            results = _run_aer_binding(job, binding, backend, executions, translated)
        assert isinstance(results, BatchResult)
        ordered.update(zip(group.indices, results))
    return BatchResult([ordered[index] for index in range(len(resolved))])


def run_aer(job: Job, seed_simulator: int | None = None) -> Result | BatchResult:
    """Executes the job on the right AER local simulator precised in the job in
    parameter.

    Args:
        job: Job to be executed.
        seed_simulator: Optional seed for basis sampling.

    Returns:
        the result of the job.

    Note:
        This function is not meant to be used directly, please use
        :func:`~mpqp.execution.runner.run` instead.
    """
    check_job_compatibility(job)

    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice

    if TYPE_CHECKING:
        assert isinstance(job.device, (IBMDevice, StaticIBMSimulatedDevice))

    backend_sim: AerSimulator | None
    if isinstance(job.circuit, CircuitBinding):
        binding = job.circuit
        resolved = job._get_binding_executions()  # pyright: ignore[reportPrivateUsage]
        if isinstance(job.device, IBMDevice) and binding.is_noisy:
            return _run_noisy_aer_binding(
                job, binding, job.device, resolved, seed_simulator
            )

        if isinstance(job.device, StaticIBMSimulatedDevice):
            if binding.is_noisy:
                warnings.warn(
                    "NoiseModel are ignored when running the circuit on a SimulatedDevice"
                )
            backend_sim = (
                None
                if job.job_type == JobType.OBSERVABLE
                else job.device.to_noisy_simulator()
            )
        else:
            backend_sim = AerSimulator(method=job.device.value)

        if job.job_type == JobType.OBSERVABLE:
            return _run_aer_observable_binding(job, binding, backend_sim, resolved)
        elif job.job_type in (JobType.SAMPLE, JobType.STATE_VECTOR):
            assert backend_sim is not None
            if seed_simulator is not None:
                backend_sim.set_options(seed_simulator=seed_simulator)
            return _run_aer_binding(job, binding, backend_sim, resolved)

        raise ValueError(f"Job type {job.job_type} not handled in CircuitBinding.")

    exact_estimator = None
    if isinstance(job.device, StaticIBMSimulatedDevice):
        if job.circuit.noises:
            warnings.warn(
                "NoiseModel are ignored when running the circuit on a SimulatedDevice"
            )
        backend_sim = (
            None
            if job.job_type == JobType.OBSERVABLE
            else job.device.to_noisy_simulator()
        )
        qiskit_circuit = job.circuit.transpiled_for_device(job.device)
    elif job.circuit.noises:
        exact_backend = None
        if isinstance(job.measure, ExpectationMeasure) and job.measure.shots == 0:
            exact_backend, exact_estimator = _new_noisy_aer(job.device, exact=True)
        qiskit_circuit, backend_sim = (
            job.circuit._transpile_noisy_aer(  # pyright: ignore[reportPrivateUsage]
                job.device, exact_backend
            )
        )
    else:
        backend_sim = AerSimulator(method=job.device.value)
        qiskit_circuit = job.circuit.transpiled_for_device(job.device)

    if TYPE_CHECKING:
        assert isinstance(qiskit_circuit, QuantumCircuit)

    if job.job_type == JobType.STATE_VECTOR:
        assert backend_sim is not None
        qiskit_circuit = qiskit_circuit.copy()
        qiskit_circuit.save_statevector()  # pyright: ignore[reportAttributeAccessIssue]
        job.status = JobStatus.RUNNING
        job_sim = backend_sim.run(qiskit_circuit, shots=0)
        job.id = job_sim.job_id()
        result_sim = job_sim.result()
        result = extract_result(result_sim, job, job.device)
    elif job.job_type == JobType.SAMPLE:
        assert backend_sim is not None
        if TYPE_CHECKING:
            assert job.measure is not None
        job.status = JobStatus.RUNNING
        if seed_simulator is not None:
            backend_sim.set_options(seed_simulator=seed_simulator)
        job_sim = backend_sim.run(qiskit_circuit, shots=job.measure.shots)
        job.id = job_sim.job_id()
        result_sim = job_sim.result()
        result = extract_result(result_sim, job, job.device)
    elif job.job_type == JobType.OBSERVABLE:
        result = compute_expectation_value(
            job, backend_sim, qiskit_circuit, exact_estimator=exact_estimator
        )
    else:
        raise ValueError(f"Job type {job.job_type} not handled.")

    job.status = JobStatus.DONE
    return result


def _prepare_remote_ibm_circuit(job: Job, backend: BackendV2) -> QuantumCircuit:
    """Prepare against the submitting backend, preserving compatible bound caches.

    A cached ISA circuit retains its layout and parameter values. It must be
    compatible with the selected target, including when IBM_LEAST_BUSY selects
    a different device from the one used to populate the cache.
    """
    from qiskit import QuantumCircuit
    from qiskit.transpiler import Target
    from qiskit_ibm_runtime.utils.validations import validate_isa_circuits

    if not isinstance(job.circuit, QCircuit):
        raise TypeError("IBM circuit preparation requires a QCircuit.")
    circuit = job.circuit
    prepared = circuit.transpiled_for_device(
        job.device, backend_sim=backend, values=job.values
    )
    assert isinstance(prepared, QuantumCircuit)
    target = getattr(backend, "target", None)
    if not isinstance(target, Target):
        raise TypeError("The selected IBM backend must provide a Qiskit Target.")
    validate_isa_circuits([prepared], target)
    return prepared


def _submit_remote_ibm(
    job: Job,
    backend: BackendV2,
    qiskit_params: Optional[QiskitParams] = None,
    session: Optional[Session] = None,
    _binding: _IBMEstimatorBinding | _IBMSamplerBinding | None = None,
) -> tuple[str, "RuntimeJobV2"]:
    """Submits the job on the remote IBM device (quantum computer or simulator).

    Args:
        job: Job to be executed.
        backend: Selected backend used for circuit preparation and direct submission.
        qiskit_params: IBM Quantum Cloud specific parameters, mainly for remote submissions.
        session: Optional session used instead of direct backend submission.

    Returns:
        IBM's job id and the ``qiskit`` job itself.

    Note:
        This function is not meant to be used directly, please use
        :func:`~mpqp.execution.runner.run` instead.
    """
    from qiskit import QuantumCircuit
    from qiskit_ibm_runtime import EstimatorV2 as Runtime_Estimator
    from qiskit_ibm_runtime import SamplerV2 as Runtime_Sampler

    check_job_compatibility(job)
    runtime_target = session if session is not None else backend
    if qiskit_params is not None:
        job._ibm_instance = (
            qiskit_params.instance
        )  # pyright: ignore[reportPrivateUsage]
    runtime_options = qiskit_params.get_options() if qiskit_params is not None else {}

    if TYPE_CHECKING:
        assert isinstance(job.device, IBMDevice)

    if isinstance(job.circuit, CircuitBinding):
        binding = (
            _binding if _binding is not None else _prepare_ibm_binding(job, backend)
        )
        if isinstance(binding, _IBMSamplerBinding):
            sampler = Runtime_Sampler(mode=runtime_target, options=runtime_options)
            ibm_job = sampler.run(binding.pubs, shots=binding.shots)
            return (
                job._accept_remote_id(
                    ibm_job.job_id()
                ),  # pyright: ignore[reportPrivateUsage]
                ibm_job,
            )
        estimator = Runtime_Estimator(mode=runtime_target, options=runtime_options)
        twirling = getattr(estimator.options, "twirling", None)
        if twirling is not None:
            twirling.enable_gates = False
            twirling.enable_measure = False
            twirling.num_randomizations = 1
            twirling.shots_per_randomization = binding.shots
        setattr(estimator.options, "default_shots", binding.shots)
        ibm_job = estimator.run(binding.pubs)
        return (
            job._accept_remote_id(
                ibm_job.job_id()
            ),  # pyright: ignore[reportPrivateUsage]
            ibm_job,
        )

    meas = job.measure
    if TYPE_CHECKING:
        assert isinstance(job.circuit, QCircuit)
    qiskit_circ = _prepare_remote_ibm_circuit(job, backend)

    if TYPE_CHECKING:
        assert isinstance(qiskit_circ, QuantumCircuit)

    if job.job_type == JobType.OBSERVABLE:
        if TYPE_CHECKING:
            assert isinstance(meas, ExpectationMeasure)
        estimator = Runtime_Estimator(mode=runtime_target, options=runtime_options)
        qiskit_observables = _observables_for_circuit(meas, job.device, qiskit_circ)

        # We have to disable all the twirling options and set manually the number of circuits and shots per circuits
        twirling = getattr(estimator.options, "twirling", None)
        if twirling is not None:
            twirling.enable_gates = False
            twirling.enable_measure = False
            twirling.num_randomizations = 1
            twirling.shots_per_randomization = meas.shots

        setattr(estimator.options, "default_shots", meas.shots)
        ibm_job = estimator.run([(qiskit_circ, qiskit_observables)])

    elif job.job_type == JobType.SAMPLE:
        if TYPE_CHECKING:
            assert isinstance(meas, BasisMeasure)
        sampler = Runtime_Sampler(mode=runtime_target, options=runtime_options)
        ibm_job = sampler.run([qiskit_circ], shots=meas.shots)

    else:
        raise NotImplementedError(
            f"{job.job_type} not handled by remote remote IBM devices."
        )

    job_id = ibm_job.job_id()
    job.id = job_id

    return job_id, ibm_job


def _resolve_remote_ibm_backend(
    job: Job, qiskit_params: QiskitParams | None
) -> BackendV2:
    if TYPE_CHECKING:
        assert isinstance(job.device, IBMDevice)
    instance = qiskit_params.instance if qiskit_params is not None else None
    backend = get_backend(job.device, instance)

    try:
        job.device = IBMDevice(backend.name)
    except Exception:
        pass

    return backend


def submit_remote_ibm(
    job: Job,
    qiskit_params: Optional[QiskitParams] = None,
) -> tuple[str, "RuntimeJobV2"]:
    """Resolve the requested IBM backend and submit a Runtime job to it."""
    backend = _resolve_remote_ibm_backend(job, qiskit_params)
    return _submit_remote_ibm(job, backend, qiskit_params)


def submit_remote_ibm_batch(
    jobs: list[Job], qiskit_params: Optional[QiskitParams] = None
) -> tuple[list[str], "RuntimeJobV2"]:
    """Submit observable jobs together with their individual sampling budgets.

    Args:
        jobs: Observable jobs targeting the same IBM backend.
        qiskit_params: IBM instance and Runtime primitive options.

    Returns:
        One identifier per input job and the shared submitted Runtime job.

    Raises:
        ValueError: If the job list is empty or a Q-CTRL function is supplied.
        DeviceJobIncompatibleError: If a job is incompatible with its device.

    Note:
        Each computation carries a target precision derived from its positive
        shot count. Shots are a per-configuration budget, as in IBM Runtime's
        ``default_shots`` option. Twirling is disabled, consistently with
        ordinary MPQP IBM execution.
    """
    if len(jobs) == 0:
        raise ValueError(
            "Can't submit an IBM batch: job list is empty. "
            "Batch execution requires at leat one Job object"
        )

    if qiskit_params is not None and qiskit_params.qctrl_function is not None:
        raise ValueError("IBM batch execution does not support Q-CTRL functions.")

    for job in jobs:
        check_job_compatibility(job)

    reference_job = jobs[0]
    if TYPE_CHECKING:
        assert isinstance(reference_job.device, IBMDevice)
    if qiskit_params is None:
        qiskit_params = QiskitParams()
    backend = get_backend(reference_job.device, qiskit_params.instance)

    from qiskit.primitives.containers.estimator_pub import EstimatorPub
    from qiskit_ibm_runtime import EstimatorV2 as Runtime_Estimator

    from mpqp.execution.connection.ibm_connection import get_or_create_ibm_session

    execution_target = (
        get_or_create_ibm_session(backend)
        if reference_job.mode == ExecutionMode.SESSION
        else backend
    )
    estimator = Runtime_Estimator(
        mode=execution_target, options=qiskit_params.get_options()
    )

    twirling = getattr(estimator.options, "twirling", None)
    if twirling is not None:
        twirling.enable_gates = False
        twirling.enable_measure = False
        twirling.num_randomizations = 1
        twirling.shots_per_randomization = "auto"

    estimator_input: list[EstimatorPub] = []

    for job in jobs:
        meas = job.measure
        qc = _prepare_remote_ibm_circuit(job, backend)
        if TYPE_CHECKING:
            assert isinstance(qc, QuantumCircuit)

        if TYPE_CHECKING:
            assert isinstance(meas, ExpectationMeasure)
        obs_list = _observables_for_circuit(meas, job.device, qc)
        precision = math.sqrt(1.0 / meas.shots)
        # Runtime rounds 1 / precision**2 upward to determine the shot count.
        if math.ceil(1.0 / precision**2) > meas.shots:
            precision = math.nextafter(precision, math.inf)
        estimator_input.append(EstimatorPub.coerce((qc, obs_list), precision=precision))

    ibm_job = estimator.run(estimator_input)

    job_ids = [ibm_job.job_id()] * len(jobs)
    for job, job_id in zip(jobs, job_ids):
        job.id = job_id

    return job_ids, ibm_job


def submit_remote_ibm_session(
    job: Job,
    session: "Session",
    backend: BackendV2,
    qiskit_params: Optional[QiskitParams] = None,
    _binding: _IBMEstimatorBinding | _IBMSamplerBinding | None = None,
) -> tuple[str, "RuntimeJobV2"]:
    """Submit a job in an existing IBM Runtime session.

    Args:
        job: Job to submit.
        session: Session in which the job is submitted.
        backend: The backend selected when creating or reusing the session.
        qiskit_params: IBM Runtime primitive options. The session determines
            the backend and instance.

    Returns:
        The job identifier and the submitted Runtime job.
    """
    return _submit_remote_ibm(job, backend, qiskit_params, session, _binding)


def run_remote_ibm(
    job: Job, qiskit_params: Optional[QiskitParams] = None
) -> Result | BatchResult:
    """Submits the job on the right IBM remote device, precised in the job in
    parameter, and waits until the job is completed.

    Args:
        job: Job to be executed.
        qiskit_params: IBM Quantum Cloud specific parameters, mainly for remote jobs.


    Returns:
        A Result after submission and execution of the job.

    Note:
        This function is not meant to be used directly, please use
        :func:`~mpqp.execution.runner.run` instead.
    """
    return _run_remote_ibm_on_backend(
        job, _resolve_remote_ibm_backend(job, qiskit_params), qiskit_params
    )


def run_remote_ibm_session(
    job: Job, qiskit_params: Optional[QiskitParams] = None
) -> Result | BatchResult:
    """Run a job in an IBM Runtime session and wait for its result."""
    return _run_remote_ibm_on_backend(
        job, _resolve_remote_ibm_backend(job, qiskit_params), qiskit_params, True
    )


def _run_remote_ibm_on_backend(
    job: Job,
    backend: BackendV2,
    qiskit_params: Optional[QiskitParams],
    use_session: bool = False,
) -> Result | BatchResult:
    binding = (
        _prepare_ibm_binding(job, backend)
        if isinstance(job.circuit, CircuitBinding)
        else None
    )
    if use_session:
        from mpqp.execution.connection.ibm_connection import get_or_create_ibm_session

        session = get_or_create_ibm_session(backend)
        job_id, remote_job = submit_remote_ibm_session(
            job, session, backend, qiskit_params, _binding=binding
        )
    else:
        job_id, remote_job = _submit_remote_ibm(
            job, backend, qiskit_params, _binding=binding
        )
    ibm_result = remote_job.result()
    job.status = JobStatus.DONE
    if TYPE_CHECKING:
        assert isinstance(job.device, IBMDevice)
    if binding is not None:
        return _extract_ibm_binding_results(ibm_result, binding, job.device, job_id)
    result = extract_result(ibm_result, job, job.device)
    if not isinstance(result, Result):
        raise TypeError("A single IBM job must return a Result.")
    return result


def remote_ibm_binding_executor(
    qiskit_params: Optional[QiskitParams],
) -> Callable[[Job], BatchResult]:
    """Select one backend for all chunks of the current VQA batch."""
    backend: Optional[BackendV2] = None
    selected_device: Optional[IBMDevice] = None

    def execute(job: Job) -> BatchResult:
        nonlocal backend, selected_device
        assert isinstance(job.device, IBMDevice)
        if backend is None:
            backend = _resolve_remote_ibm_backend(job, qiskit_params)
            assert isinstance(job.device, IBMDevice)
            selected_device = job.device
        else:
            assert selected_device is not None
            job.device = selected_device
        result = _run_remote_ibm_on_backend(
            job, backend, qiskit_params, use_session=job.mode == ExecutionMode.SESSION
        )
        if not isinstance(result, BatchResult):
            raise TypeError("An IBM binding job must return a BatchResult.")
        return result

    return execute


def run_remote_ibm_batch(
    jobs: list[Job], qiskit_params: Optional[QiskitParams] = None
) -> BatchResult:
    _, remote_job = submit_remote_ibm_batch(jobs, qiskit_params)
    ibm_batch_results = remote_job.result()
    for job in jobs:
        job.status = JobStatus.DONE

    mpqp_batch_results = []
    for job, res in zip(jobs, ibm_batch_results):
        if TYPE_CHECKING:
            assert isinstance(job.device, IBMDevice)
        mpqp_batch_results.append(extract_result(res, job, job.device))

    return BatchResult(mpqp_batch_results)


def run_qctrl_function(job: Job, qiskit_params: QiskitParams) -> Result | BatchResult:
    """Run a circuit or circuit binding through a Q-CTRL Qiskit Function.

    For expectation results without shot metadata, ``Result.shots`` reports
    the submitted shot count, which may differ from the count actually used.
    Provider-reported shot counts take precedence when available.

    Raises:
        TypeError: If a completed function returns an unsupported result type.
            The job retains its successful execution status.
    """
    from qiskit.primitives import PrimitiveResult

    if TYPE_CHECKING:
        assert qiskit_params.qctrl_function
        assert isinstance(job.device, IBMDevice)

    if job.device.is_simulator():
        raise ValueError(
            "Cannot run QiskitFunctions on local simulator please pick a real hardware to run on."
        )

    if job.job_type == JobType.STATE_VECTOR:
        raise ValueError(
            "Cannot run a STATEVECTOR or an ideal Observable job with a QiskitFunction"
        )
    check_job_compatibility(job)

    func = qiskit_params.qctrl_function
    if func.provider != "q-ctrl":
        raise ValueError(
            "Only the q-ctrl QiskitFunctions are available through MPQP at the moment."
        )
    primitive = "estimator" if job.job_type == JobType.OBSERVABLE else "sampler"
    jobs: list[list[ExecutionContext]] = []
    qctrl_options = qiskit_params.get_options()

    if job.job_type == JobType.OBSERVABLE:
        from mpqp.translation.qiskit import circuitbinding_to_pubs

        if isinstance(job.circuit, QCircuit):
            circuit = CircuitBinding(job.circuit)
        else:
            circuit = job.circuit
        pubs_with_context = circuitbinding_to_pubs(circuit, job.device, transpile=False)
        pubs = _prepare_estimator_pubs([item[0] for item in pubs_with_context])
        jobs = [item[1] for item in pubs_with_context]

        options = deepcopy(qctrl_options)
        if circuit.shots is not None:
            nb_shots = circuit.shots
        else:
            measure = jobs[0][0].job.measure
            assert isinstance(measure, ExpectationMeasure)
            nb_shots = measure.shots
    else:
        options = deepcopy(qctrl_options)
        if isinstance(job.circuit, CircuitBinding):
            from mpqp.translation.qiskit import circuitbinding_to_sampler_pubs

            pubs_with_context = circuitbinding_to_sampler_pubs(job.circuit, job.device)
            pubs = [item[0] for item in pubs_with_context]
            jobs = [item[1] for item in pubs_with_context]
            if job.circuit.shots is not None:
                nb_shots = job.circuit.shots
            else:
                measure = jobs[0][0].job.measure
                assert isinstance(measure, BasisMeasure)
                nb_shots = measure.shots
        else:
            nb_shots = job.measure.shots if job.measure else 0
            pubs = [(job.circuit.to_other_language(Language.QISKIT),)]

    options["default_shots"] = nb_shots
    job.status = JobStatus.RUNNING
    run = func.run(
        primitive=primitive,
        options=options,
        pubs=pubs,
        backend_name=job.device.value,
    )

    job.id = run.job_id
    try:
        result = run.result()
    except Exception as err:
        job.status = JobStatus.ERROR
        raise IBMRemoteExecutionError(
            f"Q-CTRL function job {job.id} failed while retrieving its result."
        ) from err

    status = str(run.status()).upper()
    if status == "ERROR":
        job.status = JobStatus.ERROR
        raise IBMRemoteExecutionError(f"Q-CTRL function job {job.id} failed.")
    if status in {"CANCELED", "CANCELLED"}:
        job.status = JobStatus.CANCELLED
        raise IBMRemoteExecutionError(f"Q-CTRL function job {job.id} was cancelled.")
    if status != "DONE":
        job.status = JobStatus.ERROR
        raise IBMRemoteExecutionError(
            f"Q-CTRL function job {job.id} returned a result in unexpected "
            f"status {status}."
        )
    job.status = JobStatus.DONE

    if not isinstance(result, PrimitiveResult):
        raise TypeError(
            f"Q-CTRL function job {job.id} completed successfully but returned "
            f"unsupported result type {type(result).__name__}; "
            "expected PrimitiveResult."
        )

    if job.job_type == JobType.OBSERVABLE:
        return _extract_estimator_pubs_result(
            result, job, jobs, fallback_shots=nb_shots
        )
    if isinstance(job.circuit, CircuitBinding):
        return _extract_sampler_pubs_result(result, job, jobs)
    return extract_result(result, job, job.device)


def extract_result(
    result: "QiskitResult | EstimatorResult | PrimitiveResult[PubResult] | PubResult | SamplerPubResult",
    job: Optional[Job],
    device: "IBMDevice | StaticIBMSimulatedDevice | AZUREDevice",
    experiment_index: int = 0,
) -> Result | BatchResult:
    """Parses a result from ``IBM`` execution (remote or local) in a ``MPQP``
    :class:`~mpqp.execution.result.Result`.

    Args:
        result: Result returned by IBM after running of the job.
        job: ``MPQP`` job used to generate the run. Enables a more complete
            result.
        device: IBMDevice on which the job was submitted. Used to know if the
            run was remote or local

    Returns:
        The ``qiskit`` result converted to our format.
    """
    import numpy as np
    from qiskit.primitives import (
        EstimatorResult,
        PrimitiveResult,
        PubResult,
        SamplerPubResult,
    )
    from qiskit.result import Result as QiskitResult

    if isinstance(result, PrimitiveResult):
        extracted_results: list[Result] = []
        for i in range(len(result)):
            pub_result = result[i]  # dumb fix because qiskit fucked up their __iter__
            extracted = extract_result(pub_result, job, device, experiment_index)
            if isinstance(extracted, BatchResult):
                extracted_results.extend(extracted.results)
            else:
                extracted_results.append(extracted)

        if len(extracted_results) == 0:
            raise ValueError("Cannot extract an empty PrimitiveResult.")
        if len(extracted_results) == 1:
            return extracted_results[0]
        return BatchResult(extracted_results)

    # If this is a PubResult from primitives V2
    if isinstance(result, (PubResult | SamplerPubResult)):
        res_data = result.data
        if hasattr(res_data, "evs"):
            if job is None:
                job = Job(JobType.OBSERVABLE, QCircuit(0), device)

            exp_values = np.array(res_data.evs)  # type: ignore
            stds = (
                np.array(res_data.stds)  # type: ignore
                if hasattr(res_data, "stds")
                else np.zeros_like(exp_values)
            )

            shots = (
                job.measure.shots
                if job.device.is_simulator() and job.measure is not None
                else result.metadata["shots"]
            )

            measures: list[ExpectationMeasure] = (
                job.circuit.measurements if job.circuit.measurements else []
            )  # pyright: ignore[reportAssignmentType]

            if exp_values.ndim == 0:
                val = float(exp_values)
                std = float(stds) if stds.size > 0 else 0.0
                return Result(job, val, std, shots)
            elif exp_values.ndim == 2:
                N_obs, M_params = exp_values.shape
                batch_results = []
                for j in range(M_params):
                    exp_dict, err_dict = {}, {}
                    obs_flat_idx = 0
                    for m in measures:
                        for obs in m.observables:
                            label = obs.label
                            if obs_flat_idx < N_obs:
                                exp_dict[label] = float(exp_values[obs_flat_idx, j])
                                err_dict[label] = float(stds[obs_flat_idx, j])
                            obs_flat_idx += 1
                    batch_results.append(Result(job, exp_dict, err_dict, shots))
                return BatchResult(batch_results)

            elif exp_values.ndim == 1:
                total_obs = sum(len(m.observables) for m in measures)

                if len(exp_values) == 1 and len(measures) == 0:
                    return Result(job, float(exp_values[0]), float(stds[0]), shots)
                elif len(exp_values) == total_obs and len(measures) == 1:
                    exp_dict, err_dict = {}, {}
                    if len(measures[0].observables) == 1:
                        return Result(job, exp_values[0], stds[0], shots)
                    for idx, obs in enumerate(measures[0].observables):
                        label = obs.label
                        exp_dict[label] = float(exp_values[idx])
                        err_dict[label] = float(stds[idx])
                    return Result(job, exp_dict, err_dict, shots)

                else:
                    batch_results = []
                    for idx, val in enumerate(exp_values):
                        std_val = float(stds[idx]) if stds.size > idx else 0.0
                        m_idx = idx % len(measures) if len(measures) > 0 else 0
                        m = measures[m_idx] if m_idx < len(measures) else measures[0]
                        obs = m.observables[0] if m.observables else None
                        label = obs.label if obs else f"ibm_obs_{idx}"
                        batch_results.append(Result(job, float(val), std_val, shots))
                    return BatchResult(batch_results)
            else:
                batch_results = []
                observables = measures[0].observables
                nb_observables = len(observables)
                for idx, val in np.ndenumerate(exp_values):
                    std_val = float(stds[idx]) if stds.size > 0 else 0.0
                    obs_idx = (
                        idx[-1] % nb_observables
                        if len(idx) > 0 and nb_observables > 0
                        else 0
                    )

                    if nb_observables <= 1:
                        batch_results.append(Result(job, float(val), std_val, shots))
                    else:
                        label = (
                            observables[obs_idx].label
                            if obs_idx < len(observables)
                            else f"ibm_obs_{obs_idx}"
                        )
                        if TYPE_CHECKING:
                            assert label
                        batch_results.append(
                            Result(job, {label: float(val)}, {label: std_val}, shots)
                        )

                return BatchResult(batch_results)

        else:
            if job is None:
                shots = (
                    res_data.c.num_shots  # pyright: ignore[reportAttributeAccessIssue]
                )
                nb_qubits = (
                    res_data.c.num_bits  # pyright: ignore[reportAttributeAccessIssue]
                )
                job = Job(
                    JobType.SAMPLE,
                    QCircuit(
                        [BasisMeasure(list(range(nb_qubits)), shots=shots)],
                        nb_qubits=nb_qubits,
                    ),
                    device,
                )
            if TYPE_CHECKING:
                assert job.measure is not None

            bit_array = None
            for key in dir(res_data):
                if not key.startswith("_"):
                    val = getattr(res_data, key)
                    if hasattr(val, "get_counts"):
                        bit_array = val
                        break

            if bit_array is None:
                raise ValueError("No valid BitArray found in SamplerPubResult data.")

            counts_data = bit_array.get_counts()
            shots = bit_array.num_shots

            counts_array = np.atleast_1d(counts_data)
            batch_results = []

            for count_dict in counts_array:
                data = [
                    Sample(bin_str=k[::-1], count=v, nb_qubits=bit_array.num_bits)
                    for k, v in count_dict.items()
                ]
                batch_results.append(Result(job, data, None, shots))

            if len(batch_results) == 1:
                return batch_results[0]
            return BatchResult(batch_results)

    else:

        if job is not None and (
            isinstance(result, EstimatorResult) != (job.job_type == JobType.OBSERVABLE)
        ):
            raise ValueError(
                "Mismatch between job type and result type: if the result is an"
                " `EstimatorResult` the job must be of type `OBSERVABLE` but here was not."
                f" The result is a {type(result).__name__} and the job type is {job.job_type}."
            )

        if isinstance(result, EstimatorResult):
            if job is None:
                job = Job(JobType.OBSERVABLE, QCircuit(0), device)

            if len(result.values) == 1:
                return Result(
                    job,
                    result.values[0],
                    (
                        result.metadata[0]["variance"]
                        if "variance" in result.metadata[0]
                        else None
                    ),
                    result.metadata[0]["shots"] if "shots" in result.metadata[0] else 0,
                )

            exp_values_dict = dict()
            errors_dict = dict()

            shots = result.metadata[0]["shots"] if "shots" in result.metadata[0] else 0

            for i in range(len(result.values)):
                qiskit_order = len(result.values) - i - 1
                label = (
                    job.measure.observables[i].label
                    if isinstance(job.measure, ExpectationMeasure)
                    else f"ibm_obs_{i}"
                )
                variance = (
                    result.metadata[qiskit_order]["variance"]
                    if "variance" in result.metadata[qiskit_order]
                    else None
                )
                exp_values_dict[label] = result.values[qiskit_order]
                errors_dict[label] = variance
            return Result(job, exp_values_dict, errors_dict, shots)

        elif isinstance(
            result, QiskitResult
        ):  # pyright: ignore[reportUnnecessaryIsInstance]
            if job is None:
                job_data = result.data()
                if "statevector" in job_data:
                    job_type = JobType.STATE_VECTOR
                    nb_qubits = int(math.log(len(result.get_statevector()), 2))
                    job = Job(job_type, QCircuit(nb_qubits), device)
                elif "counts" in job_data:
                    job_type = JobType.SAMPLE
                    nb_qubits = len(list(result.get_counts())[0])
                    assert result.results is not None
                    shots = result.results[0].shots
                    job = Job(
                        job_type,
                        QCircuit(
                            [BasisMeasure(list(range(nb_qubits)), shots=shots)],
                            nb_qubits=nb_qubits,
                        ),
                        device,
                    )
                else:
                    if len(result.data()) == 0:
                        raise ValueError(
                            "Result data is empty, cannot extract anything. Check "
                            "if the associated job was successfully completed."
                        )
                    else:
                        raise ValueError(
                            f"Data with keys {result.data().keys()} in result not handled."
                        )

            if job.job_type == JobType.STATE_VECTOR:
                vector = np.array(result.get_statevector(experiment_index).reverse_qargs())  # type: ignore[reportUnnecessaryIsInstance]
                state_vector = StateVector(
                    vector,
                    job.circuit.nb_qubits,
                )
                return Result(job, state_vector, 0, 0, False)
            elif job.job_type == JobType.SAMPLE:
                if TYPE_CHECKING:
                    assert job.measure is not None
                if isinstance(device, AZUREDevice):
                    from mpqp.execution.providers.azure import (
                        extract_samples as extract_samples_azure,
                    )

                    data = extract_samples_azure(job, result)
                else:
                    data = extract_samples(job, result, experiment_index)
                return Result(job, data, None, job.measure.shots)
            else:
                raise NotImplementedError(f"{job.job_type} not handled.")

        else:
            raise NotImplementedError(f"Result type {type(result)} not handled")


def get_result_from_ibm_job_id(
    job_id: str, job: Optional[Job] = None
) -> Result | BatchResult:
    """Retrieve IBM Runtime results. Bindings require the original job."""
    from qiskit.primitives import PrimitiveResult
    from qiskit_ibm_runtime.exceptions import RuntimeJobNotFound

    instance = None
    if job is not None:
        instance = job._ibm_instance  # pyright: ignore[reportPrivateUsage]
    connector = (
        get_QiskitRuntimeService()
        if instance is None
        else get_QiskitRuntimeService(instance)
    )
    try:
        ibm_job = connector.job(job_id)
    except RuntimeJobNotFound as exc:
        raise IBMRemoteExecutionError(
            f"Job with id {job_id} was not found on this account."
        ) from exc

    status = ibm_job.status()
    if status in ["CANCELLED", "ERROR"]:
        raise IBMRemoteExecutionError(
            f"Trying to retrieve an IBM result for a job in status {status}"
        )

    raw_result = ibm_job.result()
    if job is not None and isinstance(job.circuit, CircuitBinding):
        assert isinstance(job.device, IBMDevice)
        backend = ibm_job.backend()
        if backend is None:
            raise IBMRemoteExecutionError(f"IBM returned no backend for job {job_id}.")
        if TYPE_CHECKING:
            assert isinstance(backend, BackendV2)
        binding = _prepare_ibm_binding(job, backend)
        result = _extract_ibm_binding_results(raw_result, binding, job.device, job_id)
        job.status = JobStatus.DONE
        return result

    if isinstance(raw_result, PrimitiveResult):
        for index in range(len(raw_result)):
            data = raw_result[index].data
            evs = getattr(data, "evs", None)
            if (evs is not None and evs.ndim > 1) or (evs is None and data.shape):
                raise NotImplementedError(
                    "IBM vectorized binding results require the original "
                    "execution context for retrieval."
                )
    backend = ibm_job.backend()
    if TYPE_CHECKING:
        assert isinstance(backend, BackendV2)
    ibm_device = IBMDevice(backend.name)

    result = extract_result(raw_result, None, ibm_device)
    for item in result.results if isinstance(result, BatchResult) else [result]:
        item.job.id = job_id
        item.job.status = JobStatus.DONE
    return result


def extract_samples(
    job: Job, result: QiskitResult, experiment_index: int = 0
) -> list[Sample]:
    """Extracts measurement samples from the execution results.

    Args:
        job: ``MPQP`` job used to generate the run. Enables a more complete result.
        result: Result returned by IBM after running of the job.
        experiment_index: Index of the experiment/circuit in the batch.

    Returns:
        A list of sample objects representing measurement outcomes.

    """
    counts = result.get_counts(experiment_index)
    job_data = result.data(experiment_index)
    return [
        Sample(
            bin_str=item[::-1],
            count=counts[item],
            nb_qubits=job.circuit.nb_qubits,
            probability=(
                job_data.get("probabilities").get(item)
                if "probabilities" in job_data
                else None
            ),
        )
        for item in counts
    ]
