"""Sequential VQA execution with reusable parametric circuit templates."""

from __future__ import annotations

from collections import deque
from copy import copy, deepcopy
from dataclasses import dataclass, field
from functools import partial
from itertools import islice
from numbers import Complex, Real
from operator import itemgetter
from threading import Lock
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, cast

import numpy as np
import numpy.typing as npt
from scipy.optimize import Bounds, OptimizeResult
from scipy.optimize import least_squares as scipy_least_squares
from scipy.optimize import minimize as scipy_minimize
from sympy import Basic, default_sort_key

from mpqp.core import QCircuit
from mpqp.core.binding import (
    BindingExecution,
    BindingMode,
    CircuitBinding,
)
from mpqp.core.instruction import ExpectationMeasure, Measure
from mpqp.core.instruction.measurement.basis_measure import BasisMeasure
from mpqp.execution.devices import (
    ATOSDevice,
    AvailableDevice,
    AWSDevice,
    IBMDevice,
    QUANTINUUMDevice,
)
from mpqp.execution.job import ExecutionMode, Job, JobType
from mpqp.execution.providers.providers_params import ProviderParams, QiskitParams
from mpqp.execution.remote_handler import get_remote_result
from mpqp.execution.result import BatchResult, Result
from mpqp.execution.runner import plan_remote_bindings, run
from mpqp.execution.vqa.optimizer import (
    OptimizableFunc,
    Optimizer,
    OptimizerInput,
    OptimizerOptions,
    run_optimizer,
    run_optimizer_result,
)
from mpqp.noise import NoiseModel
from mpqp.tools.errors import RemoteExecutionError

OptimizerCallable = Callable[
    [OptimizableFunc, OptimizerInput, dict[str, object]], tuple[float, OptimizerInput]
]
OptimizerCallback = Callable[[OptimizerInput], None]
OptimizerBounds = Bounds | Sequence[tuple[Optional[float], Optional[float]]]
CostFunction = Callable[[npt.NDArray[np.float64], Sequence[Result]], float]
BatchCostFunction = Callable[
    [npt.NDArray[np.float64], Sequence[Sequence[Result]]],
    Sequence[float] | npt.NDArray[np.floating[Any] | np.integer[Any]],
]
ResidualFunction = Callable[
    [npt.NDArray[np.float64], Sequence[Result]], npt.NDArray[np.float64]
]

_LOCAL_BATCH_EXECUTIONS = 128
_ResultLocations = tuple[tuple[int, int], ...]
_SubmissionCallback = Callable[[Job, _ResultLocations], None]


class RemoteVQABatchError(RemoteExecutionError):
    """A remote VQA batch stopped after at least one submission was accepted.

    ``submissions`` contains the confirmed jobs and their zero-based
    (parameter vector, circuit) positions. Keep the original jobs to retrieve
    vectorized results with :func:`~mpqp.execution.remote_handler.get_remote_result`.
    """

    def __init__(
        self,
        failed_job: Job,
        submissions: tuple[tuple[Job, _ResultLocations], ...],
        resume: Optional[Callable[[], tuple[tuple[Result, ...], ...]]],
    ):
        self.failed_job = failed_job
        self.submissions = submissions
        self._resume = resume
        super().__init__(
            f"Remote VQA batch interrupted on {failed_job.device} "
            f"(job ID: {failed_job.id})."
        )

    def resume(self) -> tuple[tuple[Result, ...], ...]:
        """Fetch the interrupted job and continue with the remaining chunks.

        Raises:
            RemoteExecutionError: If the provider did not confirm acceptance.
        """
        if self._resume is None:
            raise RemoteExecutionError(
                "The interrupted submission has no confirmed provider job ID."
            )
        return self._resume()


def _real_parameter_value(value: Complex | float) -> float:
    """Normalize a binding value while rejecting complex VQA parameters."""
    if not isinstance(value, Real):
        raise ValueError("VQA binding values must be real numbers.")
    return float(value)


@dataclass(frozen=True)
class _PreparedCircuit:
    """Provider-ready circuit and its immutable VQA execution metadata."""

    circuit: QCircuit
    base_values: dict[str, float]
    measurement: Optional[Measure]
    noises: list[NoiseModel] | None


@dataclass
class OptimizerData:
    """Configure one optimization stage.

    Args:
        method: Optimizer selection or callable receiving the objective, initial
            parameters and options, and returning the loss and parameters.
        init_params: Initial vector in the module's parameter order. Defaults
            to zeros when omitted.
        maxiter: Maximum iterations, overriding the corresponding option.
        optimizer_options: Options forwarded to the selected optimizer.
        callback: Function called with the current parameters after an iteration.
            CMA-ES passes the best parameters seen so far. Custom optimizers
            do not support callbacks.
        jac: Derivative of the complete objective for SciPy optimizers.
        bounds: SciPy parameter bounds. For CMA-ES, use optimizer options.
    """

    method: Optimizer | OptimizerCallable
    init_params: Optional[OptimizerInput] = None
    maxiter: Optional[int] = None
    optimizer_options: Optional[OptimizerOptions] = None
    callback: Optional[OptimizerCallback] = None
    jac: Optional[Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]] = None
    bounds: Optional[OptimizerBounds] = None


@dataclass
class VQAResult:
    """Objective history, final parameters and optimizer output for one stage."""

    loss_total: list[float] = field(default_factory=list)
    """Loss at each objective evaluation, in evaluation order."""
    angles: dict[Basic, float] = field(default_factory=dict)
    """Final parameter values, including classical parameters."""
    loss: float = 0.0
    """Final loss reported by the optimizer."""
    optimizer_results: Optional[OptimizeResult] = None
    """Optimizer output; unavailable until optimization completes."""
    generation_best: list[tuple[float, tuple[float, ...]]] = field(default_factory=list)
    """Each CMA-ES generation's lowest cost and its parameters in module order.

    Entries are available before the corresponding callback. Empty for other
    optimizers.
    """

    def __str__(self) -> str:
        return f"Loss: {self.loss} \nAngles: {self.angles}"


class VQAModule:
    """Prepare parametric circuits once and execute ZIP bindings.

    Args:
        circuits: Circuits or binding providing the measurements and noise models.
        device: Device used to prepare and execute the circuits.
        parameters: Vector order, including any classical parameters. Defaults
            to circuit symbols sorted with SymPy's deterministic ordering.
        cost_function: Function receiving the parameter vector and raw results
            in circuit order. Defaults to the sum of all expectation values.
        residual_function: Optional function receiving the parameter vector and
            raw results, and returning the residual vector used by
            :attr:`Optimizer.TRF`.
        provider_params: Provider-specific execution configuration used by
            default for every evaluation.
        batch_cost_function: Optional post-processing for :meth:`cost_batch`,
            including CMA-ES populations. Receives the full parameter matrix
            and corresponding results in circuit order, once per population.
            Returns one finite real cost per row, in input order.
        block_cost_function: Optional alternative to ``batch_cost_function``
            with the same signature. Processes each execution block as it
            arrives. If neither callback is provided, uses the scalar cost.
        max_result_bytes: Optional numeric result payload limit for blocks
            passed to ``block_cost_function``. Defaults to the circuit-count
            limit alone. An explicit budget requires local IBM Aer statevectors
            or samples and the built-in ``evaluate_batch``. See
            :meth:`iter_evaluate_batches` for payload accounting.

    Raises:
        ValueError: If circuits are empty or parameters contain duplicates,
            omit circuit symbols, are not symbols, or have ambiguous names,
            if both batch and block cost callbacks are provided, or if a result
            budget is invalid or supplied without a block cost function.

    Note:
        The module owns copies of its circuits. Recreate it when changing the
        circuit structure or device. Provider circuits are prepared once when
        symbolic translation is supported. Otherwise, translation follows
        numeric substitution at each evaluation.
    """

    def __init__(
        self,
        circuits: QCircuit | Sequence[QCircuit] | CircuitBinding,
        device: AvailableDevice,
        parameters: Optional[Sequence[Basic]] = None,
        cost_function: Optional[CostFunction] = None,
        residual_function: Optional[ResidualFunction] = None,
        provider_params: Optional[ProviderParams] = None,
        batch_cost_function: Optional[BatchCostFunction] = None,
        block_cost_function: Optional[BatchCostFunction] = None,
        max_result_bytes: Optional[int] = None,
    ) -> None:
        if batch_cost_function is not None and block_cost_function is not None:
            raise ValueError(
                "Choose either batch_cost_function or block_cost_function."
            )
        if max_result_bytes is not None:
            if block_cost_function is None:
                raise ValueError("max_result_bytes requires block_cost_function.")
            if type(max_result_bytes) is not int or max_result_bytes <= 0:
                raise ValueError("max_result_bytes must be a positive integer.")
        binding_execution: list[BindingExecution] = []
        shared_noises = None
        if isinstance(circuits, CircuitBinding):
            owned_binding = deepcopy(circuits)
            binding_execution = owned_binding.unroll()
            shared_noises = owned_binding.noises
        else:
            source = [circuits] if isinstance(circuits, QCircuit) else list(circuits)
            stripped: dict[int, QCircuit] = {}
            for owned in deepcopy(source):
                measurements = owned.measurements
                if len(measurements) > 1:
                    raise ValueError(
                        "VQA circuits must contain at most one measurement."
                    )
                if id(owned) not in stripped:
                    stripped[id(owned)] = owned.without_measurements(deep_copy=False)
                binding_execution.append(
                    (
                        stripped[id(owned)],
                        None,
                        measurements[0] if measurements else None,
                    )
                )
        if len(binding_execution) == 0:
            raise ValueError("At least one circuit is required.")
        bare_circuits: dict[int, QCircuit] = {}
        for circuit, _, _ in binding_execution:
            if id(circuit) not in bare_circuits:
                bare_circuits[id(circuit)] = (
                    circuit.without_noises(deep_copy=False)
                    if circuit.noises
                    else circuit
                )
        self._prepared = tuple(
            _PreparedCircuit(
                circuit=bare_circuits[id(circuit)],
                base_values={
                    str(key): _real_parameter_value(value)
                    for key, value in (values or {}).items()
                },
                measurement=measurement,
                noises=shared_noises or circuit.noises or None,
            )
            for circuit, values, measurement in binding_execution
        )
        owned_circuits = {
            id(item.circuit): item.circuit for item in self._prepared
        }.values()
        symbols: set[Basic] = set().union(
            *(circuit.variables() for circuit in owned_circuits)
        )
        self.variables: tuple[Basic, ...] = tuple(
            sorted(symbols, key=default_sort_key) if parameters is None else parameters
        )
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("Parameter order contains duplicates.")
        if not symbols.issubset(self.variables):
            raise ValueError("Parameter order must include every circuit symbol.")
        if any(not getattr(var, "is_Symbol", False) for var in self.variables):
            raise ValueError("Parameters must be SymPy symbols.")
        if len({str(var) for var in self.variables}) != len(self.variables):
            raise ValueError("Distinct parameters must have distinct names.")

        self.backend = device
        self.cost_function = cost_function
        self.batch_cost_function = batch_cost_function
        self.block_cost_function = block_cost_function
        self._max_result_bytes = max_result_bytes
        self.residual_function = residual_function
        self.provider_params = provider_params
        self.result = VQAResult()
        if not (
            isinstance(device, ATOSDevice)
            or (isinstance(device, IBMDevice) and device.is_remote())
        ):
            for circuit in owned_circuits:
                circuit.transpiled_for_device(device)

    def _parameters(self, values: OptimizerInput) -> npt.NDArray[np.float64]:
        """Validate and copy a finite real parameter vector."""
        raw = np.asarray(values)
        if np.iscomplexobj(raw):
            raise ValueError("Parameters must be real.")
        array = np.array(raw, dtype=float, copy=True)
        if array.shape != (len(self.variables),) or not np.all(np.isfinite(array)):
            raise ValueError(
                f"Expected {len(self.variables)} finite parameters in a vector."
            )
        return array

    def evaluate(
        self,
        current_params: OptimizerInput,
        shots: Optional[int] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.JOB,
        provider_params: Optional[ProviderParams] = None,
    ) -> tuple[Result, ...]:
        """Evaluate one parameter vector through ZIP circuit bindings.

        Args:
            current_params: Values in the module's parameter order.
            shots: Shot override. Its priority is: this argument, the source
                ``CircuitBinding.shots``, then the measurement's own value.
            mode: Provider execution mode. ``None`` selects ``JOB``.
            provider_params: Provider-specific execution configuration. Defaults
                to the configuration supplied when creating the module.

        Returns:
            Raw measurement results in circuit order.

        Raises:
            ValueError: If parameters, shots or gate expressions are invalid.

        Note:
            The cached templates are never bound or passed to a provider.
        """
        return self.evaluate_batch(
            [current_params],
            shots=shots,
            mode=mode,
            provider_params=provider_params,
        )[0]

    def evaluate_batch(
        self,
        parameter_batch: Sequence[OptimizerInput],
        shots: Optional[int] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.BATCH,
        provider_params: Optional[ProviderParams] = None,
        on_submission: Optional[_SubmissionCallback] = None,
    ) -> tuple[tuple[Result, ...], ...]:
        """Evaluate several parameter vectors using compatible provider batches.

        Executions are ordered first by parameter vector, then by the original
        circuit order. Local batches are bounded and validate vectors as each
        batch is prepared. Remote submissions group executions by job type and
        shot count. The returned tuple holds all results.

        Args:
            on_submission: Called when IBM Runtime, Braket ProgramSets or
                Nexus accept a chunk, before waiting for its results. Receives
                the job and its zero-based (parameter vector, circuit) positions.

        Raises:
            RemoteVQABatchError: If a grouped remote batch fails after a provider
                job ID has been confirmed. Call its ``resume()`` to continue after
                an interruption while fetching an accepted job.
        """
        return tuple(
            results
            for _, results in self._evaluate_batches(
                (self._parameters(parameters) for parameters in parameter_batch),
                shots,
                mode,
                provider_params,
                on_submission,
            )
        )

    def _evaluate_batches(
        self,
        parameter_vectors: Iterable[npt.NDArray[np.float64]],
        shots: Optional[int],
        mode: Optional[ExecutionMode],
        provider_params: Optional[ProviderParams],
        on_submission: Optional[_SubmissionCallback] = None,
    ) -> Iterator[tuple[npt.NDArray[np.float64], tuple[Result, ...]]]:
        for points, rows in self._evaluate_blocks(
            parameter_vectors, shots, mode, provider_params, on_submission=on_submission
        ):
            yield from zip(points, rows)
            del rows

    def iter_evaluate_batches(
        self,
        parameter_batch: Iterable[OptimizerInput],
        max_result_bytes: int,
        shots: Optional[int] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.BATCH,
        provider_params: Optional[ProviderParams] = None,
    ) -> Iterator[tuple[tuple[Result, ...], ...]]:
        """Yield byte-budgeted result blocks for local IBM Aer statevectors or samples.

        Each row is one parameter vector in input order, with results in circuit
        order. Consume and release the block before requesting the next one.
        The usual shot and provider defaults from :meth:`evaluate_batch` apply.

        The budget covers the numeric result payload. It reserves 24 bytes per
        statevector entry for amplitudes and probabilities, or up to one record
        per possible observed outcome for samples (packed outcome, 8-byte count
        and 8-byte probability). Circuit metadata, Python objects, dense sample
        arrays requested by consumers and Aer working memory are outside the budget.

        Raises:
            ValueError: If the budget is invalid or cannot fit one complete row,
                the input is empty or invalid, or the device or job is unsupported.
        """
        if type(max_result_bytes) is not int or max_result_bytes <= 0:
            raise ValueError("max_result_bytes must be a positive integer.")
        blocks = self._evaluate_blocks(
            (self._parameters(params) for params in parameter_batch),
            shots,
            mode,
            provider_params,
            max_result_bytes,
        )
        return map(itemgetter(1), blocks)

    def _result_row_bytes(self, shots: Optional[int]) -> int:
        size = 0
        for prepared in self._prepared:
            circuit, measurement = prepared.circuit, prepared.measurement
            if measurement is None:
                size += 24 * (1 << circuit.nb_qubits)
                continue
            if not isinstance(measurement, BasisMeasure):
                raise ValueError("Result byte budgets require statevectors or samples.")
            effective_shots = measurement.shots if shots is None else shots
            if effective_shots == 0:
                size += 24 * (1 << circuit.nb_qubits)
            else:
                measured = measurement.nb_qubits or circuit.nb_qubits
                classical_bits = max(
                    measured,
                    circuit.nb_cbits,
                    max(measurement.c_targets or [], default=-1) + 1,
                )
                outcome_bytes = (classical_bits + 7) // 8
                size += min(effective_shots, 1 << measured) * (16 + outcome_bytes)
        return size

    def _evaluate_blocks(
        self,
        parameter_vectors: Iterable[npt.NDArray[np.float64]],
        shots: Optional[int],
        mode: Optional[ExecutionMode],
        provider_params: Optional[ProviderParams],
        max_result_bytes: Optional[int] = None,
        on_submission: Optional[_SubmissionCallback] = None,
    ) -> Iterator[tuple[list[npt.NDArray[np.float64]], tuple[tuple[Result, ...], ...]]]:
        if shots is not None and (type(shots) is not int or shots < 0):
            raise ValueError("shots must be a non-negative integer or None.")
        if provider_params is None:
            provider_params = self.provider_params
        remote = self.backend.is_remote() or (
            isinstance(provider_params, QiskitParams)
            and provider_params.qctrl_function is not None
        )
        vectors = iter(parameter_vectors)
        point_limit = (
            None if remote else max(1, _LOCAL_BATCH_EXECUTIONS // len(self._prepared))
        )
        if max_result_bytes is not None:
            if remote or not isinstance(self.backend, IBMDevice):
                raise ValueError("Result byte budgets require a local IBM Aer device.")
            row_bytes = self._result_row_bytes(shots)
            if max_result_bytes < row_bytes:
                raise ValueError(
                    f"max_result_bytes must fit one result row ({row_bytes} bytes)."
                )
            assert point_limit is not None
            point_limit = min(point_limit, max_result_bytes // row_bytes)
        points = list(islice(vectors, point_limit))
        if not points:
            raise ValueError("parameter_batch must contain at least one vector.")

        while points:
            circuit_limit = None if remote else _LOCAL_BATCH_EXECUTIONS // len(points)
            yield points, self._evaluate_chunk(
                points,
                shots,
                mode or ExecutionMode.JOB,
                provider_params,
                circuit_limit,
                on_submission,
                defer_circuit_copy=max_result_bytes is not None,
            )
            points = list(islice(vectors, point_limit))

    def _evaluate_chunk(
        self,
        parameter_vectors: Sequence[npt.NDArray[np.float64]],
        shots: Optional[int],
        mode: ExecutionMode,
        provider_params: Optional[ProviderParams],
        circuit_limit: Optional[int],
        on_submission: Optional[_SubmissionCallback] = None,
        defer_circuit_copy: bool = False,
    ) -> tuple[tuple[Result, ...], ...]:
        local_aer = circuit_limit is not None and isinstance(self.backend, IBMDevice)
        bindings = self._batch_bindings(
            parameter_vectors, shots, circuit_limit, local_aer
        )
        width = len(self._prepared)
        size = len(parameter_vectors)
        isolate_results = size * width > 1
        ordered: list[Optional[Result]] = [None] * (size * width)

        def store(batch: BatchResult, positions: _ResultLocations) -> None:
            if len(batch) != len(positions):
                raise RuntimeError("Provider returned an unexpected result count.")
            for (point_index, circuit_index), result in zip(positions, batch):
                lazy = local_aer and result.job.job_type == JobType.STATE_VECTOR
                if isolate_results or lazy:
                    result._isolate_binding_context(  # pyright: ignore[reportPrivateUsage]
                        defer_circuit_copy or lazy
                    )
                ordered[point_index * width + circuit_index] = result

        def rows() -> tuple[tuple[Result, ...], ...]:
            complete = cast(list[Result], ordered)
            return tuple(
                tuple(complete[offset : offset + width])
                for offset in range(0, len(complete), width)
            )

        if circuit_limit is None:
            bindings = iter(tuple(bindings))
            if isinstance(self.backend, (IBMDevice, AWSDevice, QUANTINUUMDevice)) and (
                self.backend.is_remote()
                and not (
                    isinstance(provider_params, QiskitParams)
                    and provider_params.qctrl_function is not None
                )
            ):
                return self._evaluate_remote_chunk(
                    bindings,
                    self.backend,
                    size,
                    mode,
                    provider_params,
                    store,
                    rows,
                    on_submission,
                )

        for subset, binding in bindings:
            batch = run(
                binding, self.backend, mode=mode, provider_params=provider_params
            )
            store(
                batch,
                tuple((point, circuit) for circuit in subset for point in range(size)),
            )
        return rows()

    def _evaluate_remote_chunk(
        self,
        bindings: Iterable[tuple[list[int], CircuitBinding]],
        device: IBMDevice | AWSDevice | QUANTINUUMDevice,
        size: int,
        mode: ExecutionMode,
        provider_params: Optional[ProviderParams],
        store: Callable[[BatchResult, _ResultLocations], None],
        rows: Callable[[], tuple[tuple[Result, ...], ...]],
        on_submission: Optional[_SubmissionCallback],
    ) -> tuple[tuple[Result, ...], ...]:
        pending = deque(
            (
                chunk,
                tuple((index % size, subset[index // size]) for index in chunk.indices),
            )
            for subset, chunk in plan_remote_bindings(
                bindings, device, mode, provider_params
            )
        )
        submissions: list[tuple[Job, _ResultLocations]] = []
        lock = Lock()
        blocked = False

        def record(positions: _ResultLocations, job: Job) -> None:
            submissions.append((job, positions))
            if on_submission is not None:
                on_submission(job, positions)

        def finish() -> tuple[tuple[Result, ...], ...]:
            if not lock.acquire(blocking=False):
                raise RemoteExecutionError("This VQA batch is already being collected.")
            try:
                return collect()
            finally:
                lock.release()

        def collect() -> tuple[tuple[Result, ...], ...]:
            nonlocal blocked
            if blocked:
                raise RemoteExecutionError(
                    "The interrupted submission has no confirmed provider job ID."
                )
            while pending:
                chunk, positions = pending[0]
                job = chunk.job
                try:
                    if isinstance(job.id, str):
                        batch = get_remote_result(job)
                        if not isinstance(batch, BatchResult):
                            raise TypeError(
                                "A VQA binding job must return a BatchResult."
                            )
                    else:
                        notify = partial(record, positions)
                        job._on_remote_accept = (
                            notify  # pyright: ignore[reportPrivateUsage]
                        )
                        try:
                            batch = chunk.execute()
                        finally:
                            job._on_remote_accept = (
                                None  # pyright: ignore[reportPrivateUsage]
                            )
                    for item, source in zip(batch, chunk.source_circuits):
                        item.input_circuit = source
                    store(batch, positions)
                except (Exception, KeyboardInterrupt) as error:
                    blocked = not isinstance(job.id, str)
                    if not submissions:
                        raise
                    raise RemoteVQABatchError(
                        job, tuple(submissions), None if blocked else finish
                    ) from error
                pending.popleft()
            return rows()

        return finish()

    def _batch_bindings(
        self,
        parameter_vectors: Sequence[npt.NDArray[np.float64]],
        shots: Optional[int],
        circuit_limit: Optional[int],
        local_aer: bool,
    ) -> Iterator[tuple[list[int], CircuitBinding]]:
        """Prepare ZIP bindings with compatible jobs, shots and noise models."""
        names = tuple(map(str, self.variables))
        optimized_names = set(names)
        values = [dict(zip(names, map(float, point))) for point in parameter_vectors]
        grouped: dict[tuple[JobType, Optional[int], int | None], list[int]] = {}
        for circuit_index, prepared in enumerate(self._prepared):
            measurement = prepared.measurement
            effective_shots = (
                None
                if measurement is None
                else (measurement.shots if shots is None else shots)
            )
            if measurement is None or (
                isinstance(measurement, BasisMeasure) and effective_shots == 0
            ):
                job_type = JobType.STATE_VECTOR
                effective_shots = None
            elif isinstance(measurement, ExpectationMeasure):
                job_type = JobType.OBSERVABLE
            elif isinstance(measurement, BasisMeasure):
                job_type = JobType.SAMPLE
            else:
                raise TypeError(
                    f"Unsupported VQA measurement: {type(measurement).__name__}."
                )
            noisy_circuit = id(prepared.circuit) if prepared.noises else None
            grouped.setdefault((job_type, effective_shots, noisy_circuit), []).append(
                circuit_index
            )

        for (job_type, effective_shots, noisy), group in grouped.items():
            reuse = local_aer and job_type == JobType.STATE_VECTOR and noisy is None
            indices = iter(group)
            while subset := list(islice(indices, circuit_limit)):
                memo: dict[int, Any] = {}
                shared: dict[int, QCircuit] = {}
                sweeps: list[CircuitBinding] = []
                noises = deepcopy(self._prepared[subset[0]].noises)
                for circuit_index in subset:
                    prepared = self._prepared[circuit_index]
                    measurement = (
                        None
                        if effective_shots is None
                        else deepcopy(prepared.measurement, memo)
                    )
                    if measurement is not None and effective_shots is not None:
                        measurement.shots = effective_shots
                    fixed_values = {
                        name: value
                        for name, value in prepared.base_values.items()
                        if name not in optimized_names
                    }
                    circuit = prepared.circuit
                    if reuse:
                        if id(circuit) not in shared:
                            shared[id(circuit)] = (
                                circuit._clone_without(  # pyright: ignore[reportPrivateUsage]
                                    deep_copy=False
                                )
                            )
                        circuit = shared[id(circuit)]
                    else:
                        circuit = deepcopy(circuit, memo)
                    sweeps.append(
                        CircuitBinding(
                            circuit,
                            values=[fixed_values | point for point in values],
                            measurements=measurement,
                            mode=BindingMode.ZIP,
                            noises=noises if len(subset) == 1 else None,
                        )
                    )
                binding = (
                    sweeps[0]
                    if len(sweeps) == 1
                    else CircuitBinding(sweeps, mode=BindingMode.ZIP, noises=noises)
                )
                if reuse:
                    binding._template_owner = (
                        self  # pyright: ignore[reportPrivateUsage]
                    )
                yield subset, binding

    def cost(
        self,
        current_params: OptimizerInput,
        shots: Optional[int] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.JOB,
        provider_params: Optional[ProviderParams] = None,
    ) -> float:
        """Evaluate quantum results and the classical cost at one vector.

        Args:
            current_params: Values in the module's parameter order.
            shots: Shot count override. Defaults to each circuit's configuration.
            mode: Provider execution mode. ``None`` selects ``JOB``.
            provider_params: Provider-specific execution configuration. Defaults
                to the configuration supplied when creating the module.

        Returns:
            Custom cost, or the sum of expectation values when no cost is set.

        Raises:
            ValueError: If evaluation inputs are invalid or the cost is not finite.

        Note:
            Sampling and statevector results require a custom cost function.
            This method does not append to optimization history.
        """
        values = self._parameters(current_params)
        results = self.evaluate(
            values, shots=shots, mode=mode, provider_params=provider_params
        )
        return self._cost_from_results(values, results)

    def cost_batch(
        self,
        parameter_batch: Sequence[OptimizerInput],
        shots: Optional[int] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.BATCH,
        provider_params: Optional[ProviderParams] = None,
    ) -> tuple[float, ...]:
        """Evaluate several parameter vectors and post-process their costs.

        Args:
            parameter_batch: Parameter vectors in the module's parameter order.
            shots: Shot override shared by every vector in this batch.
            mode: Provider execution mode. None selects JOB.
            provider_params: Provider-specific execution configuration. Defaults
                to the configuration supplied when creating the module.

        Returns:
            One validated cost per parameter vector, in input order.

        Raises:
            ValueError: If inputs are invalid or the batch or block callback does
                not return one finite real cost per vector. A result budget
                must fit one complete candidate at the effective shot count.
            RuntimeError: If batch evaluation returns the wrong number of results.

        Note:
            A batch cost function receives the full population once.
            A block cost function receives one result block at a time during
            local execution. It may run before a later block fails. Release
            result references when the callback returns to bound retention.
            Without a result budget, remote execution and overrides of
            ``evaluate_batch`` supply one full-population block.
            This method does not append to optimization history.
        """
        parameter_vectors = (self._parameters(params) for params in parameter_batch)
        evaluate_batch = self.evaluate_batch
        batch_cost = self.batch_cost_function
        block_cost = self.block_cost_function
        if getattr(evaluate_batch, "__func__", None) is VQAModule.evaluate_batch:
            if batch_cost is None and block_cost is not None:
                block_losses: list[float] = []
                for block_vectors, block_results in self._evaluate_blocks(
                    parameter_vectors,
                    shots,
                    mode,
                    provider_params,
                    self._max_result_bytes,
                ):
                    block_losses.extend(
                        self._validated_costs(block_cost, block_vectors, block_results)
                    )
                    del block_results
                return tuple(block_losses)
            evaluated = self._evaluate_batches(
                parameter_vectors, shots, mode, provider_params
            )
        else:
            if self._max_result_bytes is not None:
                raise ValueError(
                    "max_result_bytes requires the built-in evaluate_batch."
                )
            batch_vectors = list(parameter_vectors)
            if not batch_vectors:
                raise ValueError("parameter_batch must contain at least one vector.")
            batch_results = evaluate_batch(
                batch_vectors, shots=shots, mode=mode, provider_params=provider_params
            )
            if len(batch_results) != len(batch_vectors):
                raise RuntimeError(
                    f"evaluate_batch returned {len(batch_results)} result rows for "
                    f"{len(batch_vectors)} parameter vectors."
                )
            evaluated = zip(batch_vectors, batch_results)
        callback = batch_cost if batch_cost is not None else block_cost
        if callback is not None:
            vectors, results = zip(*evaluated)
            return self._validated_costs(callback, vectors, results)
        if self.cost_function is not None:
            evaluated = iter(tuple(evaluated))
        return tuple(
            self._cost_from_results(vector, point_results)
            for vector, point_results in evaluated
        )

    @staticmethod
    def _validated_costs(
        callback: BatchCostFunction,
        vectors: Sequence[npt.NDArray[np.float64]],
        results: Sequence[Sequence[Result]],
    ) -> tuple[float, ...]:
        costs = np.asarray(callback(np.stack(vectors), results))
        if costs.shape != (len(vectors),):
            raise ValueError(
                "Batch cost function must return a 1D array with one cost per vector."
            )
        if costs.dtype.kind not in "iuf":
            raise ValueError("Batch cost function must return finite real costs.")
        losses = tuple(map(float, costs))
        if not np.all(np.isfinite(losses)):
            raise ValueError("Batch cost function must return finite real costs.")
        return losses

    def residuals(
        self,
        current_params: OptimizerInput,
        shots: Optional[int] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.JOB,
        provider_params: Optional[ProviderParams] = None,
    ) -> npt.NDArray[np.float64]:
        """Evaluate the user-defined residual vector for one parameter set."""
        if self.residual_function is None:
            raise ValueError("TRF requires a residual_function.")
        values = self._parameters(current_params)
        results = self.evaluate(
            values, shots=shots, mode=mode, provider_params=provider_params
        )
        raw_residuals = np.asarray(self.residual_function(values, results))
        if np.iscomplexobj(raw_residuals):
            raise ValueError("Residuals must be real.")
        residuals = np.array(raw_residuals, dtype=float, copy=True)
        if (
            residuals.ndim != 1
            or residuals.size == 0
            or not np.all(np.isfinite(residuals))
        ):
            raise ValueError("Residual function must return a finite 1D vector.")
        return residuals

    def _cost_from_results(
        self,
        parameters: npt.NDArray[np.float64],
        results: Sequence[Result],
    ) -> float:
        """Compute and validate a cost from already executed quantum results."""
        if self.cost_function is not None:
            loss = self.cost_function(parameters, results)
        else:
            loss = 0.0
            for result in results:
                expectations = result.expectation_values
                loss += (
                    sum(expectations.values())
                    if isinstance(expectations, dict)
                    else expectations
                )
        loss = float(loss)
        if not np.isfinite(loss):
            raise ValueError("Cost function returned a non-finite value.")
        return loss

    def minimize(
        self,
        optimizer_data: OptimizerData,
        eval_func: Optional[OptimizableFunc] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.JOB,
        shots: Optional[int] = None,
        provider_params: Optional[ProviderParams] = None,
    ) -> VQAResult:
        """Optimize without mutating options or initial parameters.

        Args:
            optimizer_data: Configuration for this optimization stage.
            eval_func: Full objective override, bypassing quantum execution.
                Prefer ``cost_function`` for quantum post-processing.
            mode: Provider execution mode. ``None`` selects ``JOB``.
            shots: Shot count override. Defaults to each circuit's configuration.
            provider_params: Provider-specific execution configuration. Defaults
                to the configuration supplied when creating the module.

        Returns:
            Final loss, parameters, evaluation history and optimizer output.

        Raises:
            ValueError: If parameters or costs are invalid, or the selected
                optimizer does not support the supplied configuration.

        Note:
            The Jacobian differentiates the complete objective. Otherwise SciPy
            uses numerical differentiation. No universal parameter-shift rule
            is assumed for nonlinear costs or shared gate parameters.
            ``loss_total`` records evaluations, not optimizer iterations.
        """
        initial = self._parameters(
            np.zeros(len(self.variables))
            if optimizer_data.init_params is None
            else optimizer_data.init_params
        )
        self.result = VQAResult()

        def objective(params: OptimizerInput) -> float:
            value = float(
                eval_func(self._parameters(params))
                if eval_func is not None
                else self.cost(
                    params,
                    shots=shots,
                    mode=mode,
                    provider_params=provider_params,
                )
            )
            self.result.loss = value
            self.result.loss_total.append(value)
            return value

        def residual_objective(
            params: OptimizerInput,
        ) -> npt.NDArray[np.float64]:
            residuals = self.residuals(
                params,
                shots=shots,
                mode=mode,
                provider_params=provider_params,
            )
            value = float(np.dot(residuals, residuals))
            self.result.loss = value
            self.result.loss_total.append(value)
            return residuals

        def batch_objective(
            candidates: Sequence[npt.NDArray[np.float64]],
        ) -> list[float]:
            losses = list(
                self.cost_batch(
                    candidates,
                    shots=shots,
                    mode=ExecutionMode.BATCH,
                    provider_params=provider_params,
                )
            )
            self.result.loss_total.extend(losses)
            if losses:
                self.result.loss = losses[-1]
            return losses

        options = deepcopy(dict(optimizer_data.optimizer_options or {}))
        if (
            optimizer_data.method != Optimizer.TRF
            and optimizer_data.maxiter is not None
        ):
            options["maxiter"] = optimizer_data.maxiter
        if optimizer_data.method == Optimizer.TRF:
            if eval_func is not None:
                raise ValueError(
                    "TRF uses residual_function; eval_func is a scalar objective."
                )
            if "maxiter" in options and "max_nfev" in options:
                raise ValueError("TRF options cannot contain maxiter and max_nfev.")
            if "maxiter" in options:
                options["max_nfev"] = options.pop("maxiter")
            if optimizer_data.maxiter is not None:
                options["max_nfev"] = optimizer_data.maxiter

            bounds = optimizer_data.bounds
            if bounds is None:
                least_squares_bounds = (-np.inf, np.inf)
            elif isinstance(bounds, Bounds):
                least_squares_bounds = (bounds.lb, bounds.ub)
            else:
                bound_pairs = list(bounds)
                if len(bound_pairs) != len(self.variables):
                    raise ValueError("TRF bounds must match the parameter count.")
                least_squares_bounds = (
                    np.array(
                        [
                            -np.inf if lower is None else lower
                            for lower, _ in bound_pairs
                        ],
                        dtype=float,
                    ),
                    np.array(
                        [
                            np.inf if upper is None else upper
                            for _, upper in bound_pairs
                        ],
                        dtype=float,
                    ),
                )
            res = scipy_least_squares(
                residual_objective,
                x0=initial,
                jac=cast(Any, optimizer_data.jac or "2-point"),
                bounds=least_squares_bounds,
                method=Optimizer.TRF.value,
                callback=optimizer_data.callback,
                **cast(dict[str, Any], options),
            )
        elif optimizer_data.method == Optimizer.CMAES:
            if optimizer_data.jac is not None or optimizer_data.bounds is not None:
                raise ValueError(
                    "CMAES does not accept jac; configure its bounds in optimizer_options."
                )
            res = run_optimizer_result(
                objective,
                Optimizer.CMAES,
                initial,
                options,
                callback=optimizer_data.callback,
                batch_eval=batch_objective if eval_func is None else None,
                generation_best=self.result.generation_best,
            )
        elif isinstance(optimizer_data.method, Optimizer):
            res = scipy_minimize(
                objective,
                x0=initial,
                method=optimizer_data.method.value,
                options=options,
                callback=optimizer_data.callback,
                jac=optimizer_data.jac,
                bounds=optimizer_data.bounds,
            )
        else:
            if any(
                value is not None
                for value in (
                    optimizer_data.jac,
                    optimizer_data.bounds,
                    optimizer_data.callback,
                )
            ):
                raise ValueError(
                    "Custom optimizers accept only objective, initial parameters and options."
                )
            loss, params = optimizer_data.method(objective, initial, options)
            res = OptimizeResult(fun=float(loss), x=self._parameters(params))
        final_params = self._parameters(res.x)
        final_loss = (
            2 * float(res.cost)
            if optimizer_data.method == Optimizer.TRF
            else float(res.fun)
        )
        if not np.isfinite(final_loss):
            raise ValueError("Optimizer returned a non-finite cost.")
        self.result.loss = final_loss
        self.result.angles = dict(zip(self.variables, map(float, final_params)))
        self.result.optimizer_results = res
        return self.result

    def minimize_stages(
        self,
        optimizer_stages: Sequence[OptimizerData],
        eval_func: Optional[OptimizableFunc] = None,
        shots: Optional[Sequence[Optional[int]]] = None,
        mode: Optional[ExecutionMode] = ExecutionMode.JOB,
        provider_params: Optional[ProviderParams] = None,
    ) -> tuple[VQAResult, ...]:
        """Run successive optimizers, carrying parameters between stages.

        Args:
            optimizer_stages: Ordered optimization configurations. When a stage
                omits init_params, it starts from the preceding stage's final
                parameters. An explicit vector always takes precedence.
            eval_func: Optional full objective override forwarded to each stage.
            shots: Optional shot count for each stage. If omitted, measurements
                keep their configured shot counts.
            mode: Provider execution mode forwarded to every stage.
            provider_params: Provider-specific execution configuration. Defaults
                to the configuration supplied when creating the module.

        Returns:
            One independent result per stage, in execution order.

        Raises:
            ValueError: If no stage is supplied or shots has another length.

        Note:
            Stage configurations and their initial parameter vectors are never
            mutated. This makes coarse-to-fine workflows reusable.
        """
        stages = list(optimizer_stages)
        if not stages:
            raise ValueError("optimizer_stages must contain at least one stage.")
        stage_shots = [None] * len(stages) if shots is None else list(shots)
        if len(stage_shots) != len(stages):
            raise ValueError("shots must contain one value per optimizer stage.")

        current_params: Optional[npt.NDArray[np.float64]] = None
        stage_results: list[VQAResult] = []
        for optimizer_data, shot_count in zip(stages, stage_shots):
            stage = copy(optimizer_data)
            if stage.init_params is None and current_params is not None:
                stage.init_params = current_params.copy()
            result = self.minimize(
                stage,
                eval_func=eval_func,
                shots=shot_count,
                mode=mode,
                provider_params=provider_params,
            )
            stage_results.append(result)
            current_params = np.array(
                [result.angles[variable] for variable in self.variables], dtype=float
            )
        return tuple(stage_results)


def minimize(
    optimizable: QCircuit | OptimizableFunc,
    method: Optimizer | OptimizerCallable,
    device: Optional[AvailableDevice] = None,
    init_params: Optional[OptimizerInput] = None,
    nb_params: Optional[int] = None,
    optimizer_options: Optional[OptimizerOptions] = None,
    callback: Optional[OptimizerCallback] = None,
) -> tuple[float, npt.NDArray[np.float64]]:
    """Compatibility wrapper around :class:`VQAModule` and ``run_optimizer``.

    New code should instantiate :class:`VQAModule` directly when optimizing a
    quantum circuit. Callable objectives keep the historical ``minimize`` API.
    """
    if isinstance(optimizable, QCircuit):
        if device is None:
            raise ValueError("A device is needed to optimize a circuit.")
        module = VQAModule(optimizable, device)
        if nb_params is not None and nb_params != len(module.variables):
            raise ValueError(
                f"Expected {len(module.variables)} circuit parameters, got {nb_params}."
            )
        result = module.minimize(
            OptimizerData(
                method=method,
                init_params=init_params,
                optimizer_options=optimizer_options,
                callback=callback,
            )
        )
        return result.loss, np.array(
            [result.angles[variable] for variable in module.variables], dtype=float
        )

    if init_params is None:
        if nb_params is None:
            raise ValueError(
                "Provide init_params or nb_params for a callable objective."
            )
        init_params = np.zeros(nb_params, dtype=float)
    initial = np.asarray(init_params, dtype=float)
    if isinstance(method, Optimizer):
        return run_optimizer(
            optimizable,
            method,
            initial,
            optimizer_options,
            callback=callback,
        )
    options = deepcopy(dict(optimizer_options or {}))
    loss, parameters = method(optimizable, initial, options)
    return float(loss), np.asarray(parameters, dtype=float)
