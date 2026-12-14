"""
Once the circuit is defined, you can execute it and retrieve the result using
the function :func:`run`. You can execute said circuit on one or several devices
(local or remote). The function will wait (blocking) until the job is completed
and will return a :class:`~mpqp.execution.result.Result` if only one
device was given or a :class:`~mpqp.execution.result.BatchResult`
otherwise (see the section :ref:`Results` for more details).

Alternatively, when running jobs on a remote device, you might prefer to
retrieve the result asynchronously, without having to wait and block the
application until the computation is completed. In that case, you can use the
:func:`submit` instead. This will submit the job and
return the corresponding job id and :class:`~mpqp.execution.job.Job` object.

.. note::
    Unlike :func:`run`, we can only submit on one device at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import deepcopy
from functools import partial
from itertools import pairwise
from math import isfinite
from numbers import Real
from textwrap import indent
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Union,
    overload,
)

import numpy as np

from mpqp.core._types import BindingParameters
from mpqp.core.binding import BindingExecution, CircuitBinding
from mpqp.core.circuit import QCircuit
from mpqp.core.instruction.breakpoint import Breakpoint
from mpqp.core.instruction.measurement.basis_measure import BasisMeasure
from mpqp.core.instruction.measurement.expectation_value import (
    ExpectationMeasure,
    Observable,
)
from mpqp.core.instruction.measurement.measure import Measure
from mpqp.execution.devices import (
    ATOSDevice,
    AvailableDevice,
    AWSDevice,
    AZUREDevice,
    GOOGLEDevice,
    IBMDevice,
    QUANTINUUMDevice,
)
from mpqp.execution.job import ExecutionMode, Job, JobStatus, JobType
from mpqp.execution.providers.atos import run_atos, submit_QLM
from mpqp.execution.providers.aws import (
    run_braket,
    run_local_exact_braket_binding,
    submit_job_braket,
)
from mpqp.execution.providers.azure import run_azure, submit_job_azure
from mpqp.execution.providers.google import (
    run_google,
    run_local_exact_cirq_binding,
)
from mpqp.execution.providers.ibm import run_ibm, submit_remote_ibm
from mpqp.execution.providers.providers_params import (
    BraketParams,
    ProviderParams,
    QiskitParams,
    QuantinuumParams,
)
from mpqp.execution.providers.quantinuum import (
    run_quantinuum,
    submit_job_nexus,
)
from mpqp.execution.result import BatchResult, Result
from mpqp.tools.display import state_vector_ket_shape
from mpqp.tools.errors import DeviceJobIncompatibleError, RemoteExecutionError
from mpqp.tools.generics import OneOrMany, find_index, flatten

BatchValuesInput = Optional[Union[BindingParameters, Sequence[BindingParameters]]]


def prepare_run_batch_inputs(
    circuits: list[QCircuit],
    values: BatchValuesInput,
) -> tuple[list[QCircuit], list[Optional[BindingParameters]]]:
    """Pair circuits with parameter mappings, broadcasting singleton inputs.

    Args:
        circuits: Circuits to execute in input order.
        values: One mapping shared by all circuits, a sequence of mappings,
            or ``None`` to use the circuits' current parameters.

    Returns:
        Equally sized lists of circuits and their parameter mappings. A single
        circuit or a single mapping is repeated to match the other input.

    Raises:
        ValueError: If the input lengths cannot be broadcast.
    """

    if values is None:
        return circuits, [None] * len(circuits)

    if isinstance(values, Mapping):
        return circuits, [values] * len(circuits)
    values_list: list[Optional[BindingParameters]] = list(values)

    if len(circuits) == 1 and len(values_list) > 1:
        return [circuits[0] for _ in range(len(values_list))], values_list

    if len(values_list) == 1 and len(circuits) > 1:
        return circuits, [values_list[0]] * len(circuits)

    if len(values_list) == len(circuits):
        return circuits, values_list

    raise ValueError(
        "In BATCH mode, number of circuits must match number of values dicts "
        f"Got {len(circuits)} circuits and {len(values_list)} values sets."
    )


def adjust_measure(
    measure: ExpectationMeasure,
    circuit: QCircuit,
    expand_to_full_register: bool = True,
) -> ExpectationMeasure:
    """A measure can be incomplete and not span the entire circuit, but providers
    usually do not support this behavior. The function therefore adjusts each
    observable to span the circuit's full qubit register.

    In order to do this, we place identity operators on the qubits not targeted
    by the measure. If the targets are not ordered, each observable is first
    reordered so that its local qubit order matches the sorted target order.
    When ``expand_to_full_register`` is enabled, Pauli observables are directly
    embedded on their target qubits, while matrix observables are padded with
    identity matrices when the targets are ordered and contiguous, and are
    otherwise embedded through their pauli decomposition.

    Args:
        measure: The expectation measure, potentially incomplete.
        circuit: The circuit from which the measure is derived.
        expand_to_full_register: Whether observables must span the complete
            circuit register. Providers supporting local observable targets can
            disable this while still benefiting from target reordering.

    Returns:
        The reordered measure. Its observables target the complete circuit
        register when ``expand_to_full_register`` is enabled.

    Raises:
        ValueError: If the number of target qubits does not match the number
            of qubits represented by an observable.

    """
    # TODO: use this only for specific provider

    nb_qubits = circuit.nb_qubits
    targets = list(measure.targets)

    observables = measure.observables

    if any(observable.nb_qubits != len(targets) for observable in observables):
        raise ValueError(
            f"Each observable must act on {len(targets)} qubits to match the "
            "measurement targets."
        )

    if targets == list(range(nb_qubits)):
        return measure

    targets_are_ordered = all(
        first_target < second_target
        for first_target, second_target in pairwise(targets)
    )

    if not targets_are_ordered:
        ordered_targets = sorted(targets)

        pauli_permutation = [ordered_targets.index(target) for target in targets]
        # Reorder observables to match the sorted target order
        reordered_observables: list[Observable] = []

        for observable in observables:
            if observable._matrix is None or (  # pyright: ignore[reportPrivateUsage]
                measure.optimize_measurement and expand_to_full_register
            ):
                reordered_observables.append(
                    Observable(
                        observable.pauli_string.rearrange(pauli_permutation),
                        label=observable.label,
                    )
                )
            else:
                from mpqp.tools.maths import rearrange_matrix

                reordered_observables.append(
                    Observable(
                        rearrange_matrix(observable.matrix, targets),
                        label=observable.label,
                    )
                )

        targets = ordered_targets
        observables = reordered_observables

    adjusted_observables = observables
    adjusted_targets = targets
    if expand_to_full_register:
        targets_are_contiguous = bool(targets) and targets == list(
            range(targets[0], targets[-1] + 1)
        )
        adjusted_observables = []

        from mpqp.core.instruction.measurement.pauli_string import (
            PauliString,
            PauliStringMonomial,
            pI,
        )

        for observable in observables:
            if (
                observable._pauli_string is None  # pyright: ignore[reportPrivateUsage]
                and targets_are_contiguous
            ):
                nb_qubits_before = targets[0]
                nb_qubits_after = nb_qubits - targets[-1] - 1

                full_matrix = observable.matrix

                if nb_qubits_before > 0:
                    identity_before = np.eye(2**nb_qubits_before)
                    full_matrix = np.kron(identity_before, full_matrix)

                if nb_qubits_after > 0:
                    identity_after = np.eye(2**nb_qubits_after)
                    full_matrix = np.kron(full_matrix, identity_after)

                adjusted_observables.append(
                    Observable(
                        full_matrix,  # pyright: ignore[reportArgumentType]
                        label=observable.label,
                    )
                )
            else:
                embedded_pauli_string = PauliString()

                for monomial in observable.pauli_string.monomials:
                    embedded_atoms = [pI] * nb_qubits

                    for local_idx, target in enumerate(targets):
                        embedded_atoms[target] = monomial.atoms[local_idx]

                    embedded_pauli_string += PauliStringMonomial(
                        monomial.coef,
                        embedded_atoms,
                    )

                adjusted_observables.append(
                    Observable(
                        embedded_pauli_string.simplify(),
                        label=observable.label,
                    )
                )
        adjusted_targets = list(range(nb_qubits))

    adjusted_measure = ExpectationMeasure(
        adjusted_observables,
        adjusted_targets,
        measure.shots,
        measure.commuting_type,
        measure.grouping_method,
        label=measure.label,
        optimize_measurement=measure.optimize_measurement,
        optim_diagonal=measure.optim_diagonal,
    )
    return adjusted_measure


def generate_job(
    circuit: QCircuit | CircuitBinding,
    device: AvailableDevice,
    values: Optional[BindingParameters] = None,
    exec_mode: ExecutionMode = ExecutionMode.JOB,
) -> Job:
    """Creates the Job of appropriate type and containing the information needed
    for the execution of the circuit.

    If the circuit contains symbolic variables (see section :ref:`VQA` for more
    information), the ``values`` parameter is used to perform the necessary
    substitutions.

    Args:
        circuit: Circuit to be run.
        device: Device on which the circuit will be run.
        values: Set of values to substitute for symbolic variables.
        exec_mode: Execution mode, defaulting to JOB.

    Returns:
        The Job containing information about the execution of the circuit.
    """
    exec_mode = Job.validate_mode(exec_mode, device)
    from ..core.binding import CircuitBinding

    if isinstance(circuit, QCircuit):
        circuit._validate_transpilation()  # pyright: ignore[reportPrivateUsage]

    if values is not None:
        if isinstance(circuit, CircuitBinding):
            raise ValueError("values must be specified in CircuitBinding")
        template = circuit
        circuit = circuit.subs(values)
        if device in template.transpiled_circuit:
            circuit.transpiled_circuit[device] = template.transpiled_for_device(
                device, values=values
            )
            circuit.transpiled_noise_model = deepcopy(template.transpiled_noise_model)

    if isinstance(circuit, CircuitBinding):
        job = Job(circuit.job_type, circuit, device, mode=exec_mode)
        return job

    m_list = circuit.measurements
    nb_meas = len(m_list)

    if nb_meas == 0:
        job = Job(JobType.STATE_VECTOR, circuit, device, mode=exec_mode)

    elif nb_meas == 1:
        measurement = m_list[0]
        if isinstance(measurement, BasisMeasure):
            job = (
                Job(JobType.STATE_VECTOR, circuit, device, mode=exec_mode)
                if measurement.shots <= 0
                else Job(JobType.SAMPLE, circuit, device, mode=exec_mode)
            )

        elif isinstance(measurement, ExpectationMeasure):
            prepared_circuit = circuit
            m = adjust_measure(
                measurement,
                circuit,
                expand_to_full_register=not isinstance(device, AWSDevice),
            )
            circuit = circuit.without_measurements(deep_copy=False)
            circuit.add(m)
            # Provider caches already use this observable target convention.
            # Adjusting metadata must not discard an existing native binding.
            if device in prepared_circuit.transpiled_circuit:
                circuit.transpiled_circuit[device] = (
                    prepared_circuit.transpiled_circuit[device]
                )
                circuit.transpiled_noise_model = prepared_circuit.transpiled_noise_model
                templates = (
                    prepared_circuit._transpilation_templates  # pyright: ignore[reportPrivateUsage]
                )
                if device in templates:
                    circuit._transpilation_templates.update(  # pyright: ignore[reportPrivateUsage]
                        {device: templates[device]}
                    )
            job = Job(
                JobType.OBSERVABLE,
                circuit,
                device,
                mode=exec_mode,
            )

        else:
            raise NotImplementedError(
                f"Measurement type {type(measurement)} not handled"
            )
    else:
        raise NotImplementedError(
            "The current version of MPQP does not support multiple measurements in a "
            "circuit."
        )

    if values is not None and device.is_remote():
        job.values = values

    return job


def _run_diagonal_observables(
    circuit: QCircuit,
    exp_measure: ExpectationMeasure,
    device: AvailableDevice,
    observable_job: Job,
    values: Optional[BindingParameters] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
    provider_params: Optional[ProviderParams] = None,
) -> Result:
    adapted_circuit = circuit.without_measurements(deep_copy=False)
    adapted_circuit.add(BasisMeasure(exp_measure.targets, shots=exp_measure.shots))

    result = _run_single(
        adapted_circuit,
        device,
        values,
        False,
        mode=mode,
        provider_params=provider_params,
    )
    return _compute_result_diagonal_observables(result, exp_measure, observable_job)


def _compute_result_diagonal_observables(
    result: Result,
    exp_measure: ExpectationMeasure,
    observable_job: Job,
) -> Result:
    """Compute diagonal-observable expectation values from sample probabilities.

    Args:
        result: Sampling result containing the computational-basis
            probabilities.
        exp_measure: Diagonal expectation measurement to evaluate.
        observable_job: Original observable job attached to the returned result.

    Returns:
        A result containing either one expectation value or a mapping from
        observable labels to expectation values.
    """

    probas = result.probabilities
    observable_job.id = result.job.id
    observable_job.status = JobStatus.DONE

    error = 0 if exp_measure.shots == 0 else None
    if exp_measure.nb_observables == 1:
        exp_value = float(probas.dot(exp_measure.observables[0].diagonal_elements))
        result = Result(
            observable_job,
            exp_value,
            error,
            exp_measure.shots,
        )
    else:
        exp_values = dict()
        errors = dict()
        for obs in exp_measure.observables:
            # 3M-TODO: replace this dot product with copy, apparently more optim
            exp_values[obs.label] = float(probas.dot(obs.diagonal_elements))
            errors[obs.label] = error
        result = Result(
            observable_job,
            exp_values,
            errors,
            exp_measure.shots,
        )
    return result


def _run_single(
    circuit: QCircuit,
    device: AvailableDevice,
    values: Optional[BindingParameters] = None,
    display_breakpoints: bool = True,
    mode: ExecutionMode = ExecutionMode.JOB,
    provider_params: Optional[ProviderParams] = None,
) -> Result:
    """Runs the circuit on the ``backend``. If the circuit depends on variables,
    the ``values`` given in parameters are used to do the substitution.

    Args:
        circuit: QCircuit to be run.
        device: Device, on which the circuit will be run.
        values: Set of values to substitute symbolic variables. Defaults to ``{}``.
        display_breakpoints: If ``False``, breakpoints will be disabled. Each
            breakpoint adds an execution of the circuit(s), so you may use this
            option for performance if need be.
        provider_params: Provider's specific parameters, mainly for remote runs.

    Returns:
        The Result containing information about the measurement required.

    Raises:
        DeviceJobIncompatibleError: if a non-noisy simulator is given in
            parameter and the circuit contains noise
        NotImplementedError: If the device is not handled for noisy simulation
            or other submissions.

    Example:
        >>> c = QCircuit([H(0), CNOT(0, 1), BasisMeasure([0, 1], shots=1000)], label="Bell pair")
        >>> result = run(c, IBMDevice.AER_SIMULATOR)
        >>> print(result) # doctest: +SKIP
        Result: IBMDevice, AER_SIMULATOR
         Probabilities: [0.523, 0, 0, 0.477]
         Counts: [523, 0, 0, 477]
         Samples:
          State: 00, Index: 0, Count: 523, Probability: 0.523
          State: 11, Index: 3, Count: 477, Probability: 0.477
         Error: None

    """

    from mpqp.execution.simulated_devices import (
        SimulatedDevice,
        StaticIBMSimulatedDevice,
    )

    if display_breakpoints:
        for k in range(len(circuit.breakpoints)):
            display_kth_breakpoint(circuit, k, device)

    job = generate_job(circuit, device, values, mode)
    job.status = JobStatus.INIT

    if len(circuit.measurements) == 1:
        measure = circuit.measurements[0]
        if isinstance(measure, ExpectationMeasure):
            if (
                measure.optim_diagonal
                and measure.only_diagonal_observables()
                and device not in circuit.transpiled_circuit
            ):
                if (measure.shots == 0 and not device.supports_state_vector()) or (
                    measure.shots != 0 and not device.supports_samples()
                ):
                    from warnings import warn

                    required_job_type = (
                        JobType.STATE_VECTOR if measure.shots == 0 else JobType.SAMPLE
                    )
                    warn(
                        f"Cannot optimize diagonal observables on {device}: "
                        f"a {required_job_type.name} job is required but not supported."
                    )
                else:
                    return _run_diagonal_observables(
                        circuit,
                        measure,
                        device,
                        job,
                        values,
                        mode,
                        provider_params,
                    )

    if len(circuit.noises) != 0:
        if not device.is_noisy_simulator():
            raise DeviceJobIncompatibleError(
                f"Device {device} cannot simulate circuits containing NoiseModels."
            )
        elif not isinstance(
            device, (ATOSDevice, AWSDevice, IBMDevice, GOOGLEDevice, SimulatedDevice)
        ):
            raise NotImplementedError(f"Noisy simulations not supported on {device}.")

    if isinstance(device, (IBMDevice, StaticIBMSimulatedDevice)):
        from mpqp.execution.providers.ibm import run_remote_ibm_batch

        if provider_params is not None and not isinstance(
            provider_params, QiskitParams
        ):
            raise ValueError(
                f"provider_params should be QiskitParam not {type(provider_params)}"
            )

        if job.mode == ExecutionMode.BATCH and device.is_remote():
            batch_results = run_remote_ibm_batch([job], provider_params)
            return batch_results[0]

        result = run_ibm(job, provider_params)
        if not isinstance(result, Result):
            raise TypeError("A single circuit execution must return a Result.")
        return result

    elif isinstance(device, ATOSDevice):
        return run_atos(job)
    elif isinstance(device, AWSDevice):
        if provider_params is not None and not isinstance(
            provider_params, BraketParams
        ):
            raise TypeError(
                "`provider_params` must be a `BraketParams` instance, "
                f"not `{type(provider_params).__name__}`."
            )
        result = run_braket(job, provider_params=provider_params)
        if not isinstance(result, Result):
            raise TypeError("A single circuit execution must return a Result.")
        return result
    elif isinstance(device, GOOGLEDevice):
        return run_google(job)
    elif isinstance(device, AZUREDevice):
        return run_azure(job)

    elif isinstance(device, QUANTINUUMDevice):
        if provider_params is not None and not isinstance(
            provider_params, QuantinuumParams
        ):
            raise TypeError(
                "`provider_params` must be a `QuantinuumParams` instance, "
                f"not `{type(provider_params).__name__}`."
            )
        result = run_quantinuum(job, provider_params)
        if not isinstance(result, Result):
            raise TypeError("A single circuit execution must return a Result.")
        return result
    else:
        raise NotImplementedError(f"Device {device} not handled")


def _run_local_exact_binding(
    executions: Sequence[BindingExecution],
    device: AvailableDevice,
    mode: ExecutionMode,
    display_breakpoints: bool,
) -> BatchResult | None:
    """Reuse native circuits and one simulator for clean, affine sweeps."""
    from sympy import Expr, Symbol

    from mpqp.core.instruction.gates.native_gates import NoParameterGate, Rx, Ry, Rz

    templates: dict[tuple[int, int], tuple[QCircuit, dict[Expr, Symbol]]] = {}
    prepared: list[tuple[QCircuit, BindingParameters | None, dict[str, float]]] = []
    for circuit, values, measurement in executions:
        if (
            not isinstance(measurement, ExpectationMeasure)
            or measurement.shots != 0
            or measurement.optim_diagonal
            or circuit.noises
            or (display_breakpoints and circuit.breakpoints)
        ):
            return None

        key = (id(circuit), id(measurement))
        if key not in templates:
            for gate in circuit.gates:
                if isinstance(gate, NoParameterGate):
                    continue
                if not isinstance(gate, (Rx, Ry, Rz)):
                    return None
                angle = gate.theta
                if isinstance(angle, Expr) and angle.free_symbols:
                    polynomial = angle.as_poly()
                    if polynomial is None or polynomial.total_degree() > 1:
                        return None
            executable = circuit.without_measurements()
            executable.add(deepcopy(measurement))
            variables = circuit.variables()
            prefix = "mpqp_parameter_"
            while any(str(symbol).startswith(prefix) for symbol in variables):
                prefix = "_" + prefix
            # Keep user parameter names out of provider-specific namespaces.
            names = {
                symbol: Symbol(f"{prefix}{index}")
                for index, symbol in enumerate(variables)
            }
            templates[key] = (executable, names)

        executable, names = templates[key]
        bindings: dict[str, float] = {}
        for parameter, value in (values or {}).items():
            symbol = Symbol(parameter) if isinstance(parameter, str) else parameter
            name = names.get(symbol)
            if (
                name is None
                or name.name in bindings
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                return None
            bindings[name.name] = float(value)
        if len(bindings) != len(names):
            return None
        prepared.append((executable, values, bindings))

    native_templates = {}
    for executable, names in templates.values():
        template = executable.subs(names) if names else executable
        try:
            native_templates[id(executable)] = template.transpiled_for_device(device)
        except (NotImplementedError, TypeError, ValueError):
            return None

    def jobs() -> Iterator[tuple[Job, Any, dict[str, float]]]:
        for executable, values, bindings in prepared:
            concrete = executable.subs(values) if values is not None else executable
            job = generate_job(concrete, device, exec_mode=mode)
            job.status = JobStatus.INIT
            yield job, native_templates[id(executable)], bindings

    if device == GOOGLEDevice.CIRQ_LOCAL_SIMULATOR:
        return run_local_exact_cirq_binding(jobs())
    return run_local_exact_braket_binding(jobs())


def _run_circuit_binding(
    circuit_binding: CircuitBinding,
    device: AvailableDevice,
    display_breakpoints: bool = True,
    mode: ExecutionMode = ExecutionMode.JOB,
    provider_params: Optional[ProviderParams] = None,
) -> BatchResult:
    """Execute every expansion of a circuit binding on one device.

    Args:
        circuit_binding: Lazy collection of circuits, parameter values and
            measurements to execute.
        device: Device on which all binding executions are run.
        display_breakpoints: Whether breakpoints should be displayed. Breakpoint
            display for bindings is currently not implemented.
        mode: Execution mode propagated to provider jobs and fallbacks.
        provider_params: Provider-specific execution configuration.

    Returns:
        A batch containing one result per resolved binding execution.

    Raises:
        DeviceJobIncompatibleError: If a noisy binding targets a device that
            cannot simulate noise.
        NotImplementedError: If circuit bindings are unsupported by the
            selected provider.
    """
    execution_mode = Job.validate_mode(mode, device)

    plan = circuit_binding._unroll_with_inputs()  # pyright: ignore[reportPrivateUsage]
    job = generate_job(circuit_binding, device, exec_mode=execution_mode)
    job._binding_executions = plan.executions  # pyright: ignore[reportPrivateUsage]

    batch = _execute_binding_job(job, display_breakpoints, provider_params)
    for item, input_circuit in zip(batch, plan.input_circuits):
        item.input_circuit = input_circuit
    return batch


def _execute_binding_job(
    job: Job, display_breakpoints: bool, provider_params: Optional[ProviderParams]
) -> BatchResult:
    from mpqp.execution.simulated_devices import (
        SimulatedDevice,
        StaticIBMSimulatedDevice,
    )

    circuit_binding, device, execution_mode = job.circuit, job.device, job.mode
    assert isinstance(circuit_binding, CircuitBinding)
    if circuit_binding.is_noisy:
        if not device.is_noisy_simulator():
            raise DeviceJobIncompatibleError(
                f"Device {device} cannot simulate circuits containing NoiseModels."
            )
        if not isinstance(
            device, (ATOSDevice, AWSDevice, IBMDevice, GOOGLEDevice, SimulatedDevice)
        ):
            raise NotImplementedError(f"Noisy simulations not supported on {device}.")
    executions = job._get_binding_executions()  # pyright: ignore[reportPrivateUsage]
    local_exact_result = None
    if (
        job.job_type == JobType.OBSERVABLE
        and circuit_binding.shots == 0
        and len(executions) > 1
        and not circuit_binding.noises
        and (
            device == GOOGLEDevice.CIRQ_LOCAL_SIMULATOR
            or (device == AWSDevice.BRAKET_LOCAL_SIMULATOR and provider_params is None)
        )
    ):
        local_exact_result = _run_local_exact_binding(
            executions, device, execution_mode, display_breakpoints
        )

    if local_exact_result is not None:
        result = local_exact_result
    elif isinstance(device, (IBMDevice, StaticIBMSimulatedDevice)):
        if provider_params is not None and not isinstance(
            provider_params, QiskitParams
        ):
            raise ValueError(
                f"provider_params should be QiskitParams, not {type(provider_params)}"
            )
        result = run_ibm(
            job,
            provider_params,
        )
    elif isinstance(device, AWSDevice) and not (
        job.job_type == JobType.OBSERVABLE and circuit_binding.shots == 0
    ):
        if provider_params is not None and not isinstance(
            provider_params, BraketParams
        ):
            raise TypeError(
                "`provider_params` must be a `BraketParams` instance, "
                f"not `{type(provider_params).__name__}`."
            )
        result = run_braket(job, provider_params)
    elif isinstance(device, (ATOSDevice, GOOGLEDevice, AZUREDevice, AWSDevice)):
        results: list[Result] = []
        for circuit, values, measurement in executions:
            executable = circuit.without_measurements()
            if isinstance(device, (AWSDevice, GOOGLEDevice)) and circuit_binding.noises:
                executable.add(deepcopy(circuit_binding.noises))
            if measurement is not None:
                executable.add(deepcopy(measurement))
            results.append(
                _run_single(
                    executable,
                    device,
                    values,
                    display_breakpoints,
                    mode=execution_mode,
                    provider_params=provider_params,
                )
            )
        result = BatchResult(results)
    elif isinstance(device, QUANTINUUMDevice):
        if provider_params is not None and not isinstance(
            provider_params, QuantinuumParams
        ):
            raise TypeError(
                "`provider_params` must be a `QuantinuumParams` instance, "
                f"not `{type(provider_params).__name__}`."
            )
        result = run_quantinuum(job, provider_params)
    else:
        raise NotImplementedError(f"Device {device} not handled")

    batch = result if isinstance(result, BatchResult) else BatchResult([result])
    if len(batch) != len(executions):
        raise ValueError(
            "Binding results must contain one result per resolved execution."
        )
    return batch


class _RemoteBindingChunk(NamedTuple):
    job: Job
    source_circuits: list[QCircuit]
    indices: range
    execute: Callable[[], BatchResult]


def plan_remote_bindings(
    bindings: Iterable[tuple[list[int], CircuitBinding]],
    device: IBMDevice | AWSDevice | QUANTINUUMDevice,
    mode: ExecutionMode,
    provider_params: Optional[ProviderParams],
) -> Iterator[tuple[list[int], _RemoteBindingChunk]]:
    """Plan ordered VQA submissions against the selected provider's limits."""
    from mpqp.execution.providers.ibm import remote_ibm_binding_executor

    ibm_executor = None
    if isinstance(device, IBMDevice):
        if provider_params is not None and not isinstance(
            provider_params, QiskitParams
        ):
            raise TypeError("IBM execution requires QiskitParams.")
        ibm_executor = remote_ibm_binding_executor(provider_params)
    for subset, binding in bindings:
        for chunk in _plan_remote_binding(
            binding, device, mode, provider_params, ibm_executor
        ):
            yield subset, chunk


def _plan_remote_binding(
    binding: CircuitBinding,
    device: IBMDevice | AWSDevice | QUANTINUUMDevice,
    mode: ExecutionMode,
    provider_params: Optional[ProviderParams],
    ibm_executor: Optional[Callable[[Job], BatchResult]],
) -> Iterator[_RemoteBindingChunk]:
    from mpqp.execution.providers import aws, ibm, quantinuum

    if binding.is_noisy and not device.is_noisy_simulator():
        raise DeviceJobIncompatibleError(
            f"Device {device} cannot simulate circuits containing NoiseModels."
        )
    plan = binding._unroll_with_inputs()  # pyright: ignore[reportPrivateUsage]
    braket_params = (
        provider_params if isinstance(provider_params, BraketParams) else None
    )
    braket_program_set = isinstance(device, AWSDevice) and bool(binding.shots)
    minimum_shots = 1
    if isinstance(device, IBMDevice):
        capacity = ibm.ibm_binding_capacity(binding, plan.executions)
    elif isinstance(device, QUANTINUUMDevice):
        capacity = (
            quantinuum._NEXUS_MAX_PROGRAMS_PER_JOB
        )  # pyright: ignore[reportPrivateUsage]
    elif braket_program_set:
        assert binding.shots is not None
        if provider_params is not None and braket_params is None:
            raise TypeError("Braket execution requires BraketParams.")
        capacity, minimum_shots = aws.braket_binding_limits(
            device, binding.shots, binding.is_noisy, braket_params
        )
    else:
        capacity = len(plan.executions)

    def make_chunks(start: int, stop: int) -> Iterator[_RemoteBindingChunk]:
        job = generate_job(binding, device, exec_mode=mode)
        executions = plan.executions[start:stop]
        job._binding_executions = executions  # pyright: ignore[reportPrivateUsage]
        if ibm_executor is not None:
            execute = partial(ibm_executor, job)
        elif braket_program_set:
            program_set, contexts = aws._prepare_braket_binding(
                job
            )  # pyright: ignore[reportPrivateUsage]
            if (
                program_set.total_executables > capacity
                or len(program_set.to_ir().json().encode("utf-8"))
                > aws._BRAKET_MAX_ACTION_BYTES  # pyright: ignore[reportPrivateUsage]
            ):
                if stop - start == 1:
                    raise ValueError(
                        "One VQA execution exceeds the Braket task size limit."
                    )
                midpoint = (start + stop) // 2
                yield from make_chunks(start, midpoint)
                yield from make_chunks(midpoint, stop)
                return
            if program_set.total_shots < minimum_shots:
                raise ValueError(
                    f"A Braket ProgramSet requires at least {minimum_shots} total shots."
                )
            execute = partial(
                aws._run_braket_binding,  # pyright: ignore[reportPrivateUsage]
                job,
                program_set,
                contexts,
                braket_params,
            )
        else:
            execute = partial(_execute_binding_job, job, False, provider_params)
        yield _RemoteBindingChunk(
            job, plan.input_circuits[start:stop], range(start, stop), execute
        )

    weights: dict[int, int] = {}
    start, used = 0, 0
    for index, (_, _, measure) in enumerate(plan.executions):
        weight = 1
        if isinstance(measure, ExpectationMeasure):
            key = id(measure)
            if key not in weights:
                if isinstance(device, QUANTINUUMDevice):
                    weight = quantinuum._nexus_binding_program_count(  # pyright: ignore[reportPrivateUsage]
                        binding.job_type, measure
                    )
                elif braket_program_set:
                    weight = sum(
                        len(obs.pauli_string.monomials) for obs in measure.observables
                    )
                weights[key] = weight
            weight = weights[key]
        if weight > capacity:
            raise ValueError(f"One VQA execution exceeds the {device} batch limit.")
        if used + weight > capacity:
            yield from make_chunks(start, index)
            start, used = index, 0
        used += weight
    if start < len(plan.executions):
        yield from make_chunks(start, len(plan.executions))


@overload
def run(
    circuit: CircuitBinding | OneOrMany[QCircuit],
    device: Sequence[AvailableDevice],
    values: BatchValuesInput = None,
    display_breakpoints: bool = True,
    provider_params: Optional[ProviderParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> BatchResult: ...


@overload
def run(
    circuit: CircuitBinding,
    device: OneOrMany[AvailableDevice],
    values: Optional[BindingParameters] = None,
    display_breakpoints: bool = True,
    provider_params: Optional[ProviderParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> BatchResult: ...


@overload
def run(
    circuit: Sequence[QCircuit],
    device: OneOrMany[AvailableDevice],
    values: BatchValuesInput = None,
    display_breakpoints: bool = True,
    provider_params: Optional[ProviderParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> BatchResult: ...


@overload
def run(
    circuit: QCircuit,
    device: AvailableDevice,
    values: BatchValuesInput = None,
    display_breakpoints: bool = True,
    provider_params: Optional[ProviderParams] = None,
    mode: Literal[ExecutionMode.JOB, ExecutionMode.SESSION] = ExecutionMode.JOB,
) -> Result: ...


@overload
def run(
    circuit: QCircuit,
    device: AvailableDevice,
    values: BatchValuesInput = None,
    display_breakpoints: bool = True,
    provider_params: Optional[ProviderParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> Result | BatchResult: ...


def run(
    circuit: OneOrMany[QCircuit] | CircuitBinding,
    device: OneOrMany[AvailableDevice],
    values: BatchValuesInput = None,
    display_breakpoints: bool = True,
    provider_params: Optional[ProviderParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> Result | BatchResult:
    """Run circuits on one or more devices and wait for their results.

    If the circuit contains symbolic variables (see section :ref:`VQA` for more
    information on them), the ``values`` parameter is used to perform the necessary
    substitutions.

    Args:
        circuit: Circuit, sequence of circuits, or :class:`~mpqp.core.binding.CircuitBinding`
            to execute.
        device: Device or sequence of devices. For ordinary circuits, BATCH mode
            requires exactly one device.
        values: Set of values to substitute symbolic variables to retain the circuit's current
            parameters. BATCH mode also accepts a sequence of mappings.
        display_breakpoints: If ``False``, breakpoints will be disabled. Each
            breakpoint adds an execution of the circuit(s), so you may use this
            option for performance if need be.
        provider_params: Provider's specific parameters, mainly for remote runs.
        mode: Execution mode from :class:`~mpqp.execution.job.ExecutionMode`.
            Defaults to JOB. SESSION requires a remote IBM backend.

    Returns:
        A Result for one circuit and device; a BatchResult for BATCH mode,
        sequences, or CircuitBinding, including a single execution.

    Raises:
        TypeError: If mode is not an ExecutionMode.
        ValueError: If inputs cannot be broadcast or violate the execution mode's
            restrictions. Remote IBM batches require observable jobs and do not
            support Q-CTRL functions.
        DeviceJobIncompatibleError: If the device does not support the computation.

    Examples:
        >>> c = QCircuit(
        ...     [X(0), CNOT(0, 1), BasisMeasure([0, 1], shots=1000)],
        ...     label="X CNOT circuit",
        ... )
        >>> result = run(c, IBMDevice.AER_SIMULATOR) # doctest: +QISKIT
        >>> print(result) # doctest: +QISKIT
        Result: X CNOT circuit, IBMDevice, AER_SIMULATOR
          Counts: [0, 0, 0, 1000]
          Probabilities: [0, 0, 0, 1]
          Samples:
            State: 11, Index: 3, Count: 1000, Probability: 1
          Error: None
        >>> batch_result = run(  # doctest: +MYQLM, +BRAKET
        ...     c,
        ...     [ATOSDevice.MYQLM_PYLINALG, AWSDevice.BRAKET_LOCAL_SIMULATOR]
        ... )
        >>> print(batch_result) # doctest: +MYQLM, +BRAKET
        BatchResult: 2 results
            Result: X CNOT circuit, ATOSDevice, MYQLM_PYLINALG
              Counts: [0, 0, 0, 1000]
              Probabilities: [0, 0, 0, 1]
              Samples:
                State: 11, Index: 3, Count: 1000, Probability: 1
              Error: 0.0
            Result: X CNOT circuit, AWSDevice, BRAKET_LOCAL_SIMULATOR
              Counts: [0, 0, 0, 1000]
              Probabilities: [0, 0, 0, 1]
              Samples:
                State: 11, Index: 3, Count: 1000, Probability: 1
              Error: None
        >>> c2 = QCircuit(
        ...     [X(0), X(1), BasisMeasure([0, 1], shots=1000)],
        ...     label="X circuit",
        ... )
        >>> result = run([c,c2], IBMDevice.AER_SIMULATOR) # doctest: +QISKIT
        >>> print(result) # doctest: +QISKIT
        BatchResult: 2 results
            Result: X CNOT circuit, IBMDevice, AER_SIMULATOR
              Counts: [0, 0, 0, 1000]
              Probabilities: [0, 0, 0, 1]
              Samples:
                State: 11, Index: 3, Count: 1000, Probability: 1
              Error: None
            Result: X circuit, IBMDevice, AER_SIMULATOR
              Counts: [0, 0, 0, 1000]
              Probabilities: [0, 0, 0, 1]
              Samples:
                State: 11, Index: 3, Count: 1000, Probability: 1
              Error: None
        >>> ibm_instance = "crn:v1:****:public:quantum-computing:us-east:a/****"
        >>> qp = QiskitParams(instance=ibm_instance) # doctest: +SKIP
        >>> run(c2, IBMDevice.IBM_FEZ, provider_params=qp) # doctest: +SKIP

        Sweep one circuit over two parameter mappings on a local simulator:

        >>> from sympy import symbols
        >>> from mpqp.execution import ExecutionMode
        >>> angle = symbols("angle")
        >>> template = QCircuit([Ry(angle, 0), ExpectationMeasure(Observable(pZ))])
        >>> sweep = run(  # doctest: +QISKIT
        ...     template, IBMDevice.AER_SIMULATOR,
        ...     values=({angle: 0.0}, {angle: np.pi}), mode=ExecutionMode.BATCH,
        ... )
        >>> np.allclose([r.expectation_values for r in sweep], [1.0, -1.0])  # doctest: +QISKIT
        True
    """

    devices = flatten(device)
    for target_device in devices:
        mode = Job.validate_mode(mode, target_device)

    if isinstance(circuit, CircuitBinding):
        if values is not None:
            raise ValueError("values must be specified inside CircuitBinding")
        results: list[Result] = []
        for target_device in devices:
            batch = _run_circuit_binding(
                circuit,
                target_device,
                display_breakpoints,
                mode=mode,
                provider_params=provider_params,
            )
            results.extend(batch.results)
        return BatchResult(results)

    circuits = flatten(circuit)

    if mode == ExecutionMode.BATCH:
        if len(devices) != 1:
            raise ValueError(
                "Batch mode is only defined for a single backend, but got "
                f"{len(devices)} devices."
            )

        per_run_circuits, per_run_values = prepare_run_batch_inputs(circuits, values)
        target_device = devices[0]
        jobs = [
            generate_job(circ, target_device, per_run_values[i], mode)
            for i, circ in enumerate(per_run_circuits)
        ]

        if isinstance(target_device, IBMDevice) and target_device.is_remote():
            from mpqp.execution.providers.ibm import run_remote_ibm_batch

            for job in jobs:
                if job.job_type != JobType.OBSERVABLE:
                    raise ValueError(
                        "IBM batch execution supports only observable jobs "
                        f"(found {job.job_type} in circuit "
                        f"'{getattr(job.circuit, 'label', None)}')."
                    )
            if provider_params is not None and not isinstance(
                provider_params, QiskitParams
            ):
                raise TypeError(
                    "`provider_params` must be a `QiskitParams` instance, "
                    f"not `{type(provider_params).__name__}`."
                )
            return run_remote_ibm_batch(jobs, provider_params)

        return BatchResult(
            [
                _run_single(
                    circ,
                    target_device,
                    per_run_values[i],
                    display_breakpoints,
                    mode=mode,
                    provider_params=provider_params,
                )
                for i, circ in enumerate(per_run_circuits)
            ]
        )

    if values is not None and not isinstance(values, Mapping):
        raise ValueError(
            "A sequence of parameter mappings requires ExecutionMode.BATCH."
        )
    results = [
        _run_single(
            circ,
            target_device,
            values,
            display_breakpoints,
            mode=mode,
            provider_params=provider_params,
        )
        for circ in circuits
        for target_device in devices
    ]
    if (
        len(results) == 1
        and isinstance(circuit, QCircuit)
        and isinstance(device, AvailableDevice)
    ):
        return results[0]
    for i, circ in enumerate(circuits):
        for result in results[i * len(devices) : (i + 1) * len(devices)]:
            if circ.label is None and result.label is None:
                result.label = f"circuit {i + 1}"
    return BatchResult(results)


@overload
def submit(
    circuit: QCircuit,
    device: AvailableDevice,
    values: Optional[BindingParameters] = None,
    provider_params: Optional[ProviderParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> tuple[str | list[str], Job]: ...


@overload
def submit(
    circuit: CircuitBinding,
    device: QUANTINUUMDevice,
    values: None = None,
    provider_params: Optional[QuantinuumParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> tuple[str, Job]: ...


def submit(
    circuit: QCircuit | CircuitBinding,
    device: AvailableDevice,
    values: Optional[BindingParameters] = None,
    provider_params: Optional[ProviderParams] = None,
    mode: ExecutionMode = ExecutionMode.JOB,
) -> tuple[str | list[str], Job]:
    """Submit the job related to the circuit on the remote backend provided in
    parameter. The submission returns the provider's ``job_id`` and the
    associated MPQP :class:`~mpqp.execution.job.Job`.

    For Quantinuum CircuitBinding and observable submissions, retrieve the
    result with the returned MPQP job: ``get_remote_result(job)``. The job ID
    alone does not contain enough information for MPQP to rebuild these results.
    Quantinuum circuit-binding submissions reject caller-supplied noise models.

    If the circuit contains symbolic variables (see section :ref:`VQA` for more
    information), the ``values`` parameter is used perform the necessary
    substitutions.

    Note that this function only supports single device submissions.

    Args:
        circuit: Circuit or circuit binding to be run. Circuit-binding
            submission is currently supported on Quantinuum Nexus.
        device: Remote device to which the circuit will be submitted.
        values: Values to substitute for symbolic variables. Defaults to ``{}``.
        provider_params: Provider's specific parameters for remote submissions
        mode: Execution mode from :class:`~mpqp.execution.job.ExecutionMode`.

    Returns:
        The job id or ids provided by the remote device after
        submission and the associated MPQP job. Keep the returned job when
        submitting a Quantinuum CircuitBinding or observable job.

    Raises:
        ValueError: If BATCH is requested. Use :func:`run` for batch execution.

    Example:
        >>> circuit = QCircuit([H(0), CNOT(0,1), BasisMeasure([0,1], shots=10)])
        >>> job_id, job = submit(circuit, ATOSDevice.QLM_LINALG) #doctest: +SKIP
        Logging as user <qlm_user>...
        Submitted a new batch: Job766
        >>> print(f"Status of {job_id}: {job.job_status}") #doctest: +SKIP
        Status of Job766: JobStatus.RUNNING

    Note:
        Unlike :func:`run`, you can only submit on one device at a time.
    """

    if mode == ExecutionMode.BATCH:
        raise ValueError(
            "submit() does not support BATCH mode. "
            "Use run(..., mode=ExecutionMode.BATCH) instead."
        )
    if not device.is_remote():
        raise RemoteExecutionError(
            "submit(...) function is only made for remote device."
        )

    if isinstance(circuit, CircuitBinding):
        if values is not None:
            raise ValueError("values must be specified in CircuitBinding")
        if not isinstance(device, QUANTINUUMDevice):
            raise NotImplementedError(
                "CircuitBinding submission is currently only supported on "
                "Quantinuum Nexus."
            )
    elif values is None:
        values = {}

    job = generate_job(circuit, device, values, mode)
    job.status = JobStatus.INIT

    if isinstance(device, IBMDevice):
        # TODO: we said that provider specific stuff should only go into the provider specific execution file ,
        #  here ibm.py, to keep the logic simple on runner.py
        if provider_params is not None and not isinstance(
            provider_params, QiskitParams
        ):
            raise ValueError(
                f"provider_params should be QiskitParam not {type(provider_params)}"
            )

        if mode == ExecutionMode.SESSION:
            from mpqp.execution.connection.ibm_connection import (
                get_backend,
                get_or_create_ibm_session,
            )
            from mpqp.execution.providers.ibm import submit_remote_ibm_session

            instance = provider_params.instance if provider_params is not None else None
            backend = get_backend(device, instance)
            session = get_or_create_ibm_session(backend)
            job_id, _ = submit_remote_ibm_session(
                job, session, backend, provider_params
            )
        else:
            job_id, _ = submit_remote_ibm(job, provider_params)

    elif isinstance(device, ATOSDevice):
        job_id, _ = submit_QLM(job)
    elif isinstance(device, AWSDevice):
        if provider_params is not None and not isinstance(
            provider_params, BraketParams
        ):
            raise TypeError(
                "`provider_params` must be a `BraketParams` instance, "
                f"not `{type(provider_params).__name__}`."
            )
        job_id, _ = submit_job_braket(job, provider_params)
    elif isinstance(device, AZUREDevice):
        job_id, _ = submit_job_azure(job)
    elif isinstance(device, QUANTINUUMDevice):
        if provider_params is not None and not isinstance(
            provider_params, QuantinuumParams
        ):
            raise TypeError(
                "`provider_params` must be a `QuantinuumParams` instance, "
                f"not `{type(provider_params).__name__}`."
            )
        job_id, _ = submit_job_nexus(job, provider_params)
    else:
        raise NotImplementedError(f"Device {device} not handled")

    return job_id, job


def display_kth_breakpoint(
    circuit: QCircuit, k: int, device: AvailableDevice = ATOSDevice.MYQLM_CLINALG
):
    """Prints to the standard output the state vector corresponding to the state
    of the system when it encounters the `k^{th}` breakpoint.

    See the documentation of
    :class:`~mpqp.core.instruction.breakpoint.Breakpoint` for examples of
    breakpoints.

    Args:
        circuit: The circuit to be examined.
        k: The state desired is met at the `k^{th}` breakpoint.
        device: The device to use for the simulation.
    """
    bp = circuit.breakpoints[k]
    if bp.enabled:
        name_part = "" if bp.label is None else f", at breakpoint `{bp.label}`"
        relevant_instructions = list(
            filter(
                lambda i: i is bp or not isinstance(i, (Breakpoint, Measure)),
                circuit._instructions,  # pyright: ignore[reportPrivateUsage]
            )
        )
        bp_instructions_index = find_index(relevant_instructions, lambda i: i is bp)
        copy = QCircuit(
            relevant_instructions[:bp_instructions_index],
            nb_qubits=circuit.nb_qubits,
            nb_cbits=circuit.nb_cbits,
            label=circuit.label,
        )
        res = _run_single(copy, device, None, False)
        if TYPE_CHECKING:
            assert isinstance(res, Result)
        print(f"DEBUG: After instruction {bp_instructions_index}{name_part}, state is")
        print("       " + state_vector_ket_shape(res.amplitudes))
        if bp.draw_circuit:
            print("       and circuit is")
            print(indent(str(copy), "       "))
