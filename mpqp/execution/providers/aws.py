from __future__ import annotations

import math
from collections.abc import Iterable
from contextlib import contextmanager
from numbers import Real
from typing import TYPE_CHECKING, Optional

import numpy as np
import numpy.typing as npt

from mpqp.core.binding import BindingParameters, CircuitBinding
from mpqp.core.circuit import QCircuit
from mpqp.core.instruction.gates import CRk
from mpqp.core.instruction.measurement import (
    BasisMeasure,
    ExpectationMeasure,
    Observable,
)
from mpqp.core.languages import Language
from mpqp.execution.connection.aws_connection import get_braket_device
from mpqp.execution.devices import AWSDevice
from mpqp.execution.job import Job, JobStatus, JobType
from mpqp.execution.providers.providers_params import BraketParams
from mpqp.execution.result import BatchResult, Result, Sample, StateVector
from mpqp.noise.noise_model import NoiseModel
from mpqp.tools.errors import (
    AWSBraketRemoteExecutionError,
    DeviceJobIncompatibleError,
    DeviceJobIncompatibleWarning,
)

if TYPE_CHECKING:
    from braket.circuits import Circuit
    from braket.circuits.observables import Hermitian
    from braket.devices.device import Device as BraketDevice
    from braket.ir.openqasm import Program
    from braket.program_sets import ProgramSet
    from braket.tasks import GateModelQuantumTaskResult, QuantumTask
    from braket.tasks.program_set_quantum_task_result import (
        CompositeEntry,
        ProgramSetQuantumTaskResult,
    )


_EXACT_OBSERVABLE_MARKER = "// mpqp:exact-observables\n"


def _ordered_measurement_probabilities(
    probabilities: dict[str, float],
    measured_qubits: list[int],
    targets: list[int],
) -> npt.NDArray[np.float64]:
    """Return probabilities with bits ordered like the observable targets."""
    measured_positions = {
        qubit: position for position, qubit in enumerate(measured_qubits)
    }
    try:
        target_positions = [measured_positions[target] for target in targets]
    except KeyError as error:
        raise ValueError(
            f"Braket did not measure observable target {error.args[0]}."
        ) from error

    ordered_probabilities = np.zeros(2 ** len(targets), dtype=np.float64)
    for measured_state, probability in probabilities.items():
        target_state = "".join(
            measured_state[position] for position in target_positions
        )
        ordered_probabilities[int(target_state, 2)] += probability
    return ordered_probabilities


def _embed_pauli_observable_for_braket(
    observable: Observable,
    targets: list[int],
    nb_qubits: int,
) -> Observable:
    """Embed a target-local Pauli observable in the complete circuit."""
    from mpqp.core.instruction.measurement.pauli_string import (
        PauliString,
        PauliStringMonomial,
        pI,
    )

    embedded_pauli_string = PauliString()
    for monomial in observable.pauli_string.monomials:
        embedded_atoms = [pI] * nb_qubits
        for local_index, target in enumerate(targets):
            embedded_atoms[target] = monomial.atoms[local_index]
        embedded_pauli_string += PauliStringMonomial(
            monomial.coef,
            embedded_atoms,
        )
    return Observable(embedded_pauli_string.simplify(), label=observable.label)


def _run_braket_program_set(
    job: Job,
    device: "BraketDevice",
    program_set: "ProgramSet",
    reservation_arn: Optional[str] = None,
) -> "ProgramSetQuantumTaskResult":
    """Run a program set and bind its single Braket task id to the job."""
    from braket.tasks.program_set_quantum_task_result import (
        ProgramSetQuantumTaskResult,
    )

    job.status = JobStatus.RUNNING
    with optional_reservation_arn(device, reservation_arn):
        task = device.run(
            program_set,
            shots=program_set.total_shots,
            inputs=None,
        )
    job.id = task.id
    result = task.result()
    assert isinstance(result, ProgramSetQuantumTaskResult)
    return result


def _run_braket_device(
    target: AWSDevice,
    device: "BraketDevice",
    circuit: "ProgramSet | Circuit",
    shots: Optional[int],
    provider_params: Optional[BraketParams],
    inputs: Optional[dict[str, float]] = None,
) -> "QuantumTask":
    """Run a Braket circuit, optionally inside a direct reservation."""
    reservation_arn = (
        provider_params.reservation_arn if provider_params is not None else None
    )
    with optional_reservation_arn(device, reservation_arn):
        return device.run(circuit, shots=shots, inputs=inputs)


def apply_noise_to_braket_circuit(
    braket_circuit: "Circuit",
    noises: list[NoiseModel],
    nb_qubits: int,
) -> "Circuit":
    """Apply noise models to a Braket circuit.

    This function applies noise models to a given Braket circuit based on the specified noise models and
    the number of qubits in the circuit. It modifies the original circuit by adding noise
    instructions and returns a new circuit with the noise applied.

    Args:
        braket_circuit: The Braket circuit to apply noise to.
        noises: A list of noise models to apply to the circuit.
        nb_qubits: The number of qubits in the circuit.

    Returns:
        A new circuit with the noise applied.
    """
    from braket.circuits import Circuit, Noise
    from braket.circuits.measure import Measure

    stored_measurements = []
    other_instructions = []

    for instr in braket_circuit.instructions:
        if isinstance(instr.operator, Measure):
            stored_measurements.append(instr)
        else:
            other_instructions.append(instr)

    noisy_circuit = Circuit(other_instructions)

    for noise in reversed(noises):
        braket_noise = noise.to_other_language(Language.BRAKET)
        if TYPE_CHECKING:
            assert isinstance(braket_noise, Noise)
        if CRk in noise.gates:
            raise NotImplementedError(
                "Cannot simulate noisy circuit with CRk gate due to an error on"
                " AWS Braket side."
            )

        noisy_circuit.apply_gate_noise(
            braket_noise,  # pyright: ignore[reportArgumentType]
            target_gates=(
                [
                    gate.braket_gate
                    for gate in noise.gates
                    if hasattr(gate, "braket_gate")
                ]
                if len(noise.gates) != 0
                else None
            ),
            target_qubits=(
                None
                if noise._dynamic  # pyright: ignore[reportPrivateUsage]
                or set(noise.targets) == set(range(nb_qubits))
                else noise.targets
            ),
        )

    return noisy_circuit


def run_braket(
    job: Job, provider_params: Optional[BraketParams] = None
) -> Result | BatchResult:
    """Executes the job on the right AWS Braket device (local or remote)
    precised in the job in parameter and waits until the task is completed, then
    returns the Result.

    Args:
        job: Job to be executed, it MUST be corresponding to a
            :class:`mpqp.execution.devices.AWSDevice`.
        provider_params: AWS-specific execution parameters.

    Returns:
        The result of the job.

    Raises:
        ValueError: If a Braket Direct reservation is requested for a simulator.

    Note:
        This function is not meant to be used directly, please use
        :func:`~mpqp.execution.runner.run` instead.
    """
    # TODO : [multi-obs] update this to take into account the case when we have list of Observables
    # TODO : [multi-obs] check if Braket allows for a list of several observables
    if not isinstance(job.device, AWSDevice):
        raise ValueError(
            "`job` must correspond to an `AWSDevice`, but corresponds to a "
            f"{job.device} instead"
        )

    reservation_arn = provider_params.reservation_arn if provider_params else None
    if reservation_arn and job.device.is_simulator():
        raise ValueError(
            "Braket Direct reservations can only be used with QPUs, not simulators."
        )

    import warnings

    from braket.tasks import GateModelQuantumTaskResult

    try:
        if isinstance(job.circuit, CircuitBinding):
            return run_circuit_binding(job, provider_params)
        if isinstance(job.measure, ExpectationMeasure):
            return run_braket_observable(job, provider_params)
        _, task = submit_job_braket(job, provider_params)
        res = task.result()
        if TYPE_CHECKING:
            assert isinstance(res, GateModelQuantumTaskResult)

        return extract_result(res, job, job.device)

    except DeviceJobIncompatibleError as e:
        warnings.warn(str(e), DeviceJobIncompatibleWarning, stacklevel=1)

        job.status = JobStatus.ERROR
        job.status_message = "Job execution failed. See warning for details."

        return Result(
            job,
            data=None,
            shots=0,
        )


def run_pseudo_circuit_binding(
    job: Job, provider_params: Optional[BraketParams] = None
) -> BatchResult:
    """Execute a pseudo circuit binding job through AWS Braket.
    This function is used if the requested job type is not supported by
    ``ProgramSet`` which is STATE_VECTOR and OBSERVABLE_ideal.

    So instead of running a ``ProgramSet`` it's going to unroll the
    CircuitBinding and execute iteratively the jobs.

    Args:
        job: Circuit-binding job to execute.
        provider_params: AWS-specific execution parameters.

    Returns:
        The results of all submitted jobs.
    """
    from braket.circuits import Circuit as braket_Circuit

    from mpqp.tools.binding_utils import (
        translate_binding_circuits,
        translate_binding_measurements,
    )

    if job.job_type == JobType.OBSERVABLE:
        raise NotImplementedError
    cb = job.circuit
    if TYPE_CHECKING:
        assert isinstance(cb, CircuitBinding)
        assert isinstance(job.device, AWSDevice)

    resolved = job._get_binding_executions()  # pyright: ignore[reportPrivateUsage]
    translated_circuit = translate_binding_circuits(cb, job.device)
    translated_measurement = translate_binding_measurements(
        cb, job.device, executions=resolved
    )
    device = get_braket_device(job.device, is_noisy=cb.is_noisy)
    results = []
    job_ids: list[str] = []

    job.status = JobStatus.RUNNING
    for c, v, m in resolved:
        transpiled_circuit = translated_circuit[id(c)]
        transpiled_measurement = (
            translated_measurement[(id(m), c.nb_qubits)] if m is not None else None
        )
        braket_inputs: Optional[dict[str, float]] = None
        if v is not None:
            braket_inputs = {}
            for key, value in v.items():
                if not isinstance(value, Real):
                    raise TypeError(
                        "Braket circuit parameters must be real numbers, "
                        f"but parameter {key} has value {value}."
                    )
                braket_inputs[str(key)] = float(value)

        if TYPE_CHECKING:
            assert isinstance(transpiled_circuit, braket_Circuit)
            assert isinstance(transpiled_measurement, braket_Circuit)

        executable_circuit = transpiled_circuit
        if (
            transpiled_measurement
            is not None  # pyright: ignore[reportUnnecessaryComparison]
        ):
            executable_circuit += transpiled_measurement

        if job.job_type == JobType.STATE_VECTOR:
            executable_circuit.state_vector()  # pyright: ignore[reportAttributeAccessIssue]

        task = _run_braket_device(
            job.device,
            device,
            executable_circuit,
            0,
            provider_params,
            inputs=braket_inputs,
        )

        job_ids.append(task.id)
        job.id = job_ids[0] if len(job_ids) == 1 else list(job_ids)

        local_job = Job(job.job_type, c, job.device, m, v, mode=job.mode)
        local_job.id = task.id
        local_job.status = JobStatus.DONE
        if job.job_type == JobType.STATE_VECTOR:
            vector = task.result().values[0]  # pyright: ignore
            if TYPE_CHECKING:
                assert isinstance(vector, (list, np.ndarray))
            state_vector = StateVector(vector, nb_qubits=local_job.circuit.nb_qubits)
            results.append(
                Result(local_job, state_vector, 0, 0, g_phase_handling=False)
            )

    job.status = JobStatus.DONE
    return BatchResult(results)


def run_circuit_binding(
    job: Job, provider_params: Optional[BraketParams] = None
) -> BatchResult:
    """Execute a circuit binding through an AWS Braket ``ProgramSet``.

    The binding is translated into a Braket program set, submitted as a single
    task, and its provider results are converted back into an ordered MPQP
    batch. The translation context preserves the original circuit,
    measurement and parameter values for each result.

    Args:
        job: Observable or sample job whose circuit is a
            :class:`~mpqp.core.circuit.CircuitBinding` and whose device is an
            :class:`~mpqp.execution.devices.AWSDevice`.
        provider_params: AWS-specific execution parameters.

    Returns:
        The individual execution results in binding order.

    Raises:
        ValueError: If the job does not target an AWS device.
    """

    circuitBinding = job.circuit
    assert isinstance(circuitBinding, CircuitBinding)
    if job.job_type == JobType.STATE_VECTOR:
        return run_pseudo_circuit_binding(job, provider_params)
    if not isinstance(job.device, AWSDevice):
        raise ValueError(
            "`job` must correspond to an `AWSDevice`, but corresponds to a "
            f"{job.device} instead"
        )
    device = get_braket_device(job.device, is_noisy=circuitBinding.is_noisy)
    from mpqp.translation.braket import circuitbinding_to_programset

    resolved = job._get_binding_executions()  # pyright: ignore[reportPrivateUsage]
    braket_circuit, jobs = circuitbinding_to_programset(
        circuitBinding, job.device, resolved=resolved
    )

    if TYPE_CHECKING:
        from braket.circuits import Circuit as braket_Circuit

        assert isinstance(braket_circuit, braket_Circuit)
    job.status = JobStatus.RUNNING
    task = _run_braket_device(job.device, device, braket_circuit, None, provider_params)
    job.id = task.id
    task_result = task.result()
    nbr_shots = circuitBinding.shots if circuitBinding.shots is not None else 0

    job.status = JobStatus.DONE

    if TYPE_CHECKING:
        from braket.tasks.program_set_quantum_task_result import (
            ProgramSetQuantumTaskResult,
        )

        assert isinstance(task_result, ProgramSetQuantumTaskResult)
    if len(task_result.entries) != len(jobs):
        raise ValueError(
            "Braket returned a different number of program entries than requested."
        )

    indexed_results = []
    if job.job_type == JobType.OBSERVABLE:
        if TYPE_CHECKING:
            assert circuitBinding.measurements
            assert isinstance(circuitBinding.measurements[0], ExpectationMeasure)
        # used when pauli grouping is done
        # TODO: clean this later
        """if circuitBinding.measurements[0].optimize_measurement:  # Compute Grouping
            print(circuitBinding.measurements[0].optimize_measurement)
            length = 2**job.circuit.nb_qubits
            sorted_values: list[float] = []
            for i in range(length):
                sorted_values.append(0)
            for context in jobs:
                # Jobs contains the whole context to both be able to compute the expectation value
                # and to create the individual jobs
                (
                    circuit,
                    observables,
                    values,
                    eigenvalues,
                    grouping,
                ) = context  # pyright: ignore[reportAssignmentType]

                if TYPE_CHECKING:
                    assert isinstance(circuit, QCircuit)
                    assert isinstance(observables, list)
                expectation_values = {}
                exp_value, errors = {}, {}
                for j in range(len(grouping)):
                    result = task[index][0]
                    for name, eigenvalue in eigenvalues.items():
                        for i in range(length):
                            binary_state = f"{bin(i)[2:].zfill(len(bin(length))- 3)}"
                            if binary_state in result.probabilities:
                                sorted_values[i] = result.probabilities[
                                    binary_state
                                ].real
                            else:
                                sorted_values[i] = 0
                        expectation_value: float = np.dot(
                            eigenvalue,
                            np.array(sorted_values, dtype=np.float64),
                        )
                        expectation_values[name] = expectation_value

                    if TYPE_CHECKING:
                        assert isinstance(observables, Measure)
                    local_job = Job(
                        job.job_type, circuit, job.device, observables, values
                    )
                    for i, obs in enumerate(observables):
                        string = obs.pauli_string
                        local: float = 0
                        for monoms in string.monomials:
                            if TYPE_CHECKING:
                                assert isinstance(monoms.coef, (int, float))
                            local += expectation_values[monoms.name] * monoms.coef
                        exp_value.update({f"observable_{i}": local})
                        errors.update({f"observable_{len(errors)}": None})
                    results.append(Result(local_job, exp_value, errors))
                index += 1
        else:  # 1 run per monomials"""
        observable_results: dict[
            int,
            tuple[
                QCircuit,
                ExpectationMeasure,
                BindingParameters | None,
                dict[int, tuple[float, float]],
            ],
        ] = {}
        for execution, contexts in zip(task_result.entries, jobs):
            if len(execution.entries) != sum(context[3] for context in contexts):
                raise ValueError(
                    "Braket returned a different number of observable executions "
                    "than requested."
                )
            executable_index = 0
            for (
                circuit,
                measurement,
                variables,
                span,
                result_index,
                observable_index,
            ) in contexts:
                if not isinstance(measurement, ExpectationMeasure):
                    raise TypeError(
                        "Observable execution context must contain an "
                        "ExpectationMeasure."
                    )
                if observable_index is None:
                    raise ValueError(
                        "Observable execution context is missing its observable index."
                    )
                exp_value = 0
                error = 0
                for result in execution.entries[
                    executable_index : executable_index + span
                ]:
                    expectation = result.expectation
                    if expectation is None:
                        raise ValueError("Braket returned no observable expectation.")
                    c = (
                        result.observable.coefficient  # pyright: ignore[reportOptionalMemberAccess]
                    )
                    var = (c**2 - expectation**2) / nbr_shots  # cannot be 0
                    exp_value += expectation
                    error += var
                executable_index += span
                result_data = observable_results.get(result_index)
                if result_data is None:
                    result_data = (circuit, measurement, variables, {})
                    observable_results[result_index] = result_data
                result_data[3][observable_index] = (exp_value, error)

        for result_index, (
            circuit,
            measurement,
            variables,
            results,
        ) in observable_results.items():
            if len(results) != measurement.nb_observables:
                raise ValueError(
                    "Braket did not return every observable from the "
                    "ExpectationMeasure."
                )
            if measurement.nb_observables == 1:
                result_value, error_value = results[0]
            else:
                result_value = {}
                error_value = {}
                for index in range(measurement.nb_observables):
                    exp_value, error = results[index]
                    result_value.update(
                        {
                            measurement.observables[index].label
                            or f"observable_{index}": exp_value
                        }
                    )
                    error_value.update(
                        {
                            measurement.observables[index].label
                            or f"observable_{index}": error
                        }
                    )
            local_job = Job(
                job.job_type,
                circuit,
                job.device,
                measurement=measurement,
                values=variables,
                mode=job.mode,
            )
            local_job.id = job.id
            local_job.status = job.status
            indexed_results.append(
                (
                    result_index,
                    Result(
                        local_job, result_value, errors=error_value, shots=nbr_shots
                    ),
                )
            )
    else:
        for res, contexts in zip(task_result.entries, jobs):
            if len(res.entries) != len(contexts):
                raise ValueError(
                    "Braket returned a different number of sample executions "
                    "than requested."
                )
            for execution, context in zip(res.entries, contexts):
                counts = execution.counts
                sample_info = []
                for state in counts.keys():
                    sample_info.append(
                        Sample(
                            job.circuit.nb_qubits,
                            count=counts[state],
                            bin_str=state,
                        )
                    )
                circuit, measure, values, _, result_index, _ = context
                local_job = Job(
                    job.job_type,
                    circuit,
                    job.device,
                    measurement=measure,
                    values=values,
                    mode=job.mode,
                )
                local_job.id = job.id
                local_job.status = JobStatus.DONE
                indexed_results.append(
                    (
                        result_index,
                        Result(
                            local_job,
                            sample_info,
                            shots=nbr_shots,
                        ),
                    )
                )

    indexed_results.sort(key=lambda indexed_result: indexed_result[0])
    return BatchResult([result for _, result in indexed_results])


def _prepare_exact_braket_observables(
    measure: ExpectationMeasure,
    circuit: "Circuit",
) -> list[list[tuple[int, float]]]:
    """Attach coefficient-free expectations and map them to MPQP observables."""
    from braket.circuits.observables import Hermitian
    from braket.circuits.observables import I as BraketIdentity
    from braket.circuits.result_types import Expectation

    braket_targets = measure.targets
    result_specs: list[list[tuple[Expectation, float]]] = []

    # Braket mishandles coefficients on Pauli strings. Evaluate unique,
    # coefficient-free monomials and recombine them locally instead.
    for observable in measure.observables:
        observable_specs: list[tuple[Expectation, float]] = []
        if observable._pauli_string is not None:  # pyright: ignore[reportPrivateUsage]
            for monomial in observable.pauli_string.monomials:
                if TYPE_CHECKING:
                    assert isinstance(monomial.coef, (int, float))
                coefficient = float(monomial.coef)
                if coefficient == 0:
                    continue
                braket_observable = (monomial / coefficient).to_other_language(
                    Language.BRAKET
                )
                result_type = Expectation(
                    observable=braket_observable,
                    target=braket_targets,
                )
                observable_specs.append((result_type, coefficient))

            if not observable_specs:
                result_type = Expectation(
                    observable=BraketIdentity(),
                    target=[braket_targets[0]],
                )
                observable_specs.append((result_type, 0.0))
        else:
            braket_observable = Hermitian(
                observable.matrix,
                display_name=(
                    observable.label if observable.label is not None else "Hermitian"
                ),
            )
            result_type = Expectation(
                observable=braket_observable,
                target=braket_targets,
            )
            observable_specs.append((result_type, 1.0))
        result_specs.append(observable_specs)

    for observable_specs in result_specs:
        for result_type, _ in observable_specs:
            if result_type not in circuit.result_types:
                circuit.add_result_type(result_type)
    return [
        [
            (circuit.result_types.index(result_type), coefficient)
            for result_type, coefficient in observable_specs
        ]
        for observable_specs in result_specs
    ]


def _extract_exact_braket_observables(
    exact_result: "GateModelQuantumTaskResult",
    job: Job,
    result_specs: list[list[tuple[int, float]]],
) -> Result:
    """Recombine provider expectations into the original MPQP observables."""
    assert isinstance(job.measure, ExpectationMeasure)
    results: dict[str, float] = {}
    errors: dict[str, None] = {}
    for index, observable_specs in enumerate(result_specs):
        results[f"observable_{index}"] = sum(
            coefficient * float(exact_result.values[result_index].real)
            for result_index, coefficient in observable_specs
        )
        errors[f"observable_{index}"] = None
    job.status = JobStatus.DONE
    if len(results) == 1:
        return Result(job, results["observable_0"], None, job.measure.shots)
    return Result(job, results, errors, job.measure.shots)


def _run_exact_braket_observables(
    job: Job,
    transpiled_circuit: "Circuit",
    device: "BraketDevice",
    reservation_arn: Optional[str] = None,
) -> Result:
    """Evaluate all exact observables as result types of one circuit."""
    from copy import deepcopy

    from braket.circuits.serialization import IRType
    from braket.ir.openqasm import Program

    assert isinstance(job.measure, ExpectationMeasure)
    exact_circuit = deepcopy(transpiled_circuit)
    result_specs = _prepare_exact_braket_observables(job.measure, exact_circuit)

    task_specification: Circuit | Program = exact_circuit
    if job.device.is_remote():
        program = exact_circuit.to_ir(IRType.OPENQASM)
        assert isinstance(program, Program)
        program.source = _EXACT_OBSERVABLE_MARKER + program.source
        task_specification = program
    return _execute_exact_braket_observables(
        job, task_specification, device, result_specs, reservation_arn=reservation_arn
    )


def _execute_exact_braket_observables(
    job: Job,
    task_specification: Circuit | Program,
    device: BraketDevice,
    result_specs: list[list[tuple[int, float]]],
    inputs: dict[str, float] | None = None,
    reservation_arn: str | None = None,
) -> Result:
    from braket.tasks import GateModelQuantumTaskResult

    job.status = JobStatus.RUNNING
    with optional_reservation_arn(device, reservation_arn):
        task = device.run(task_specification, shots=0, inputs=inputs)
    job.id = task.id
    exact_result = task.result()
    assert isinstance(exact_result, GateModelQuantumTaskResult)
    return _extract_exact_braket_observables(exact_result, job, result_specs)


def run_local_exact_braket_binding(
    executions: Iterable[tuple[Job, Circuit, dict[str, float]]],
) -> BatchResult:
    """Execute each exact binding using a reusable OpenQASM program."""
    from braket.circuits.circuit_helpers import validate_circuit_and_shots
    from braket.circuits.serialization import IRType
    from braket.ir.openqasm import Program

    device = get_braket_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)
    prepared: dict[int, tuple[Program, list[list[tuple[int, float]]]]] = {}
    results: list[Result] = []
    for job, native, inputs in executions:
        key = id(native)
        if key not in prepared:
            assert isinstance(job.measure, ExpectationMeasure)
            circuit = native.copy()
            result_specs = _prepare_exact_braket_observables(job.measure, circuit)
            validate_circuit_and_shots(circuit, shots=0)
            program = circuit.to_ir(IRType.OPENQASM)
            assert isinstance(program, Program)
            prepared[key] = (program, result_specs)
        program, result_specs = prepared[key]
        results.append(
            _execute_exact_braket_observables(
                job, program, device, result_specs, inputs
            )
        )
    return BatchResult(results)


def _uses_braket_pauli_grouping(measure: ExpectationMeasure) -> bool:
    """Whether every observable can use the grouped Pauli execution path."""
    return bool(measure.optimize_measurement) and all(
        observable._pauli_string is not None  # pyright: ignore[reportPrivateUsage]
        for observable in measure.observables
    )


def _run_optimized_braket_observables(
    job: Job,
    transpiled_circuit: "Circuit",
    device: "BraketDevice",
    reservation_arn: Optional[str] = None,
) -> Result:
    """Evaluate grouped Pauli observables in one Braket program set."""
    from braket.program_sets import ProgramSet

    assert isinstance(job.measure, ExpectationMeasure)
    job.measure.pre_transpile_observables(job.device)
    _, transpiled_pre_measures = job.measure.translated_pre_measures[job.device]

    programs = []
    for pre_measure in transpiled_pre_measures:
        circuit = transpiled_circuit + pre_measure
        programs.append(circuit)

    program_set = ProgramSet(programs, shots_per_executable=job.measure.shots)
    program_set_result = _run_braket_program_set(
        job, device, program_set, reservation_arn
    )
    return _extract_optimized_braket_observables(program_set_result, job)


def _extract_optimized_braket_observables(
    program_set_result: "ProgramSetQuantumTaskResult",
    job: Job,
) -> Result:
    """Reconstruct grouped observable values from an existing program-set result."""
    from mpqp.tools.pauli_grouping import pauli_monomial_eigenvalues

    assert isinstance(job.measure, ExpectationMeasure)
    if job.device not in job.measure.translated_pre_measures:
        eigenvalues = [
            {monomial.name: pauli_monomial_eigenvalues(monomial) for monomial in group}
            for group in job.measure.get_pauli_grouping()
        ]
    else:
        eigenvalues, _ = job.measure.translated_pre_measures[job.device]

    expectation_values: dict[str, float] = {}
    for eigenvalues_by_name, program_result in zip(
        eigenvalues, program_set_result.entries, strict=True
    ):
        if TYPE_CHECKING:
            assert isinstance(program_result, CompositeEntry)
        measured_entry = program_result.entries[0]
        probabilities = _ordered_measurement_probabilities(
            measured_entry.probabilities,
            measured_entry.measured_qubits,
            job.measure.targets,
        )
        for name, monomial_eigenvalues in eigenvalues_by_name.items():
            expectation_values[name] = float(
                np.dot(monomial_eigenvalues, probabilities)
            )

    results: dict[str, float] = {}
    errors: dict[str, None] = {}
    for index, observable in enumerate(job.measure.observables):
        expectation = 0.0
        for monomial in observable.pauli_string.monomials:
            if TYPE_CHECKING:
                assert isinstance(monomial.coef, (int, float))
            expectation += expectation_values[monomial.name] * monomial.coef
        results[f"observable_{index}"] = expectation
        errors[f"observable_{index}"] = None
    job.status = JobStatus.DONE
    if len(results) == 1:
        return Result(job, results["observable_0"], None, job.measure.shots)
    return Result(job, results, errors, job.measure.shots)


def _sampled_braket_observable_bases(
    measure: ExpectationMeasure,
) -> list["Hermitian | None"]:
    """Prepare matrix measurement bases while preserving Pauli representations."""
    from braket.circuits.observables import Hermitian

    return [
        (
            Hermitian(
                observable.matrix,
                display_name=(
                    observable.label if observable.label is not None else "Hermitian"
                ),
            )
            if observable._pauli_string is None  # pyright: ignore[reportPrivateUsage]
            else None
        )
        for observable in measure.observables
    ]


def _run_sampled_braket_observables(
    job: Job,
    transpiled_circuit: "Circuit",
    device: "BraketDevice",
    reservation_arn: Optional[str] = None,
) -> Result:
    """Evaluate ungrouped sampled observables in one Braket program set."""
    from copy import deepcopy

    from braket.circuits import Instruction
    from braket.circuits.observables import Sum
    from braket.program_sets import CircuitBinding, ProgramSet

    assert isinstance(job.measure, ExpectationMeasure)
    programs = []
    bases = _sampled_braket_observable_bases(job.measure)

    for observable, basis in zip(job.measure.observables, bases, strict=True):
        if basis is not None:
            circuit = deepcopy(transpiled_circuit)
            for gate in basis.basis_rotation_gates:
                circuit.add_instruction(Instruction(gate, target=job.measure.targets))
            circuit.measure(job.measure.targets)
            programs.append(circuit)
        else:
            embedded_observable = _embed_pauli_observable_for_braket(
                observable,
                job.measure.targets,
                job.circuit.nb_qubits,
            )
            braket_observable = embedded_observable.to_other_language(Language.BRAKET)
            assert isinstance(braket_observable, Sum)
            programs.append(
                CircuitBinding(
                    deepcopy(transpiled_circuit),
                    observables=braket_observable,
                )
            )

    program_set = ProgramSet(programs, shots_per_executable=job.measure.shots)
    program_set_result = _run_braket_program_set(
        job, device, program_set, reservation_arn
    )
    return _extract_sampled_braket_observables(program_set_result, job, bases)


def _extract_sampled_braket_observables(
    program_set_result: "ProgramSetQuantumTaskResult",
    job: Job,
    bases: list["Hermitian | None"],
) -> Result:
    """Reconstruct ungrouped observables from the submitted measurement bases."""
    assert isinstance(job.measure, ExpectationMeasure)

    results: dict[str, float] = {}
    errors: dict[str, None] = {}
    for observable_index, (basis, program_result) in enumerate(
        zip(bases, program_set_result.entries, strict=True)
    ):
        if TYPE_CHECKING:
            assert isinstance(program_result, CompositeEntry)
        if basis is None:
            expectation = program_result.expectation()
            if expectation is None:
                raise ValueError(
                    "Braket did not return an expectation value for "
                    f"observable_{observable_index}."
                )
        else:
            measured_entry = program_result.entries[0]
            probabilities = _ordered_measurement_probabilities(
                measured_entry.probabilities,
                measured_entry.measured_qubits,
                job.measure.targets,
            )
            expectation = np.dot(basis.eigenvalues, probabilities)

        results[f"observable_{observable_index}"] = float(expectation)
        errors[f"observable_{observable_index}"] = None
    job.status = JobStatus.DONE
    if len(results) == 1:
        return Result(job, results["observable_0"], None, job.measure.shots)
    return Result(job, results, errors, job.measure.shots)


def _extract_braket_program_set_observables(
    program_set_result: "ProgramSetQuantumTaskResult",
    job: Optional[Job],
) -> Result:
    """Select the observable reconstruction matching the original MPQP job."""
    if job is not None and isinstance(job.circuit, CircuitBinding):
        raise NotImplementedError(
            "Retrieving Braket circuit-binding results is not supported."
        )
    if (
        job is None
        or job.job_type != JobType.OBSERVABLE
        or not isinstance(job.measure, ExpectationMeasure)
        or job.measure.shots <= 0
    ):
        raise ValueError(
            "Retrieving a sampled Braket observable result requires the "
            "original MPQP `Job`."
        )
    if _uses_braket_pauli_grouping(job.measure):
        return _extract_optimized_braket_observables(program_set_result, job)
    return _extract_sampled_braket_observables(
        program_set_result, job, _sampled_braket_observable_bases(job.measure)
    )


def run_braket_observable(
    job: Job, provider_params: Optional[BraketParams] = None
) -> Result:
    """Run an ``OBSERVABLE`` job as one Braket task.

    If :attr:`~mpqp.execution.job.Job.measure.optimize_measurement`, this
    function will run based on the grouping of the pauli monomials (Read
    :ref:`Pauli Grouping <pauli-grouping>` for more information).

    Exact simulations attach all expectation result types to one circuit.
    Sampled simulations submit all required circuits in one program set. Both
    cases therefore create a single Braket task and bind its id to ``job.id``.

    Args:
        job: Job to be executed.
        provider_params: AWS-specific execution parameters.

    Returns:
        The result containing one expectation value when the measure contains
        one observable, or a dictionary indexed by observable when it contains
        several observables.

    Raises:
        NotImplementedError: If the job does not contain a measurement.

    Note:
        This function is not meant to be used directly. Use
        :func:`mpqp.execution.runner.run` instead.
    """
    from braket.circuits import Circuit

    assert isinstance(job.device, AWSDevice)
    assert isinstance(job.circuit, QCircuit)
    transpiled_circuit = job.circuit.transpiled_for_device(job.device)
    assert isinstance(transpiled_circuit, Circuit)

    if job.measure is None:
        raise NotImplementedError("job.measure is None")
    assert isinstance(job.measure, ExpectationMeasure)

    device = get_braket_device(job.device, is_noisy=bool(job.circuit.noises))
    reservation_arn = provider_params.reservation_arn if provider_params else None
    if job.measure.shots == 0:
        return _run_exact_braket_observables(
            job, transpiled_circuit, device, reservation_arn
        )

    if _uses_braket_pauli_grouping(job.measure):
        return _run_optimized_braket_observables(
            job, transpiled_circuit, device, reservation_arn
        )
    return _run_sampled_braket_observables(
        job, transpiled_circuit, device, reservation_arn
    )


def submit_job_braket(
    job: Job, provider_params: Optional[BraketParams] = None
) -> tuple[str, "QuantumTask"]:
    """Submits the job to the right local/remote device and returns the
    generated task.

    Args:
        job: Job to be executed, it MUST be corresponding to a
            :class:`mpqp.execution.devices.AWSDevice`.
        provider_params: AWS-specific execution parameters.

    Returns:
        The task's id and the Task itself.

    Raises:
        ValueError: If the job type is not supported for noisy simulations,
            or if it is of type ``OBSERVABLE`` but got no
            ``ExpectationMeasure``.
        NotImplementedError: If the job type is not ``STATE_VECTOR``, ``SAMPLE``
            or ``OBSERVABLE``.

    Note:
        This function is not meant to be used directly, please use
        :func:`~mpqp.execution.runner.run` instead.
    """
    if not isinstance(job.device, AWSDevice):
        raise ValueError(
            "`job` must correspond to an `AWSDevice`, but corresponds to a "
            f"{job.device} instead"
        )
    assert isinstance(job.circuit, QCircuit)

    if job.job_type == JobType.STATE_VECTOR and job.device.is_remote():
        raise DeviceJobIncompatibleError(
            "State vector cannot be computed using AWS Braket remote simulators"
            " and devices. Please use the LocalSimulator instead"
        )
    if job.job_type == JobType.SAMPLE and job.measure is None:
        raise ValueError("`SAMPLE` jobs must have a measure.")
    if job.job_type == JobType.OBSERVABLE and not isinstance(
        job.measure, ExpectationMeasure
    ):
        raise ValueError("`OBSERVABLE` jobs must have an `ExpectationMeasure`.")
    is_noisy = bool(job.circuit.noises)
    if is_noisy and job.job_type not in [JobType.SAMPLE, JobType.OBSERVABLE]:
        raise ValueError(
            f"Job of type {job.job_type} is not supported for noisy circuits."
        )

    from braket.circuits import Circuit

    device = get_braket_device(job.device, is_noisy=is_noisy)
    braket_circuit = job.circuit.transpiled_for_device(job.device)
    if TYPE_CHECKING:
        assert isinstance(braket_circuit, Circuit)
    if job.job_type == JobType.STATE_VECTOR:
        # rebind safe_retrieve_samples from braket to Normalize the probability
        # because the bracket does not do so and this causes a crash.
        from braket.default_simulator.state_vector_simulation import (
            StateVectorSimulation,
        )

        def safe_retrieve_samples(self):  # pyright: ignore[reportMissingParameterType]
            probs = self.probabilities
            probs = probs / np.sum(probs)
            return np.random.choice(len(self._state_vector), p=probs, size=self._shots)

        StateVectorSimulation.retrieve_samples = safe_retrieve_samples
        # ----

        braket_circuit.state_vector()  # pyright: ignore[reportAttributeAccessIssue]
        job.status = JobStatus.RUNNING

        task = _run_braket_device(
            job.device, device, braket_circuit, 0, provider_params
        )

    elif job.job_type == JobType.SAMPLE:
        if TYPE_CHECKING:
            assert job.measure is not None
        job.status = JobStatus.RUNNING
        task = _run_braket_device(
            job.device, device, braket_circuit, job.measure.shots, provider_params
        )

    elif job.job_type == JobType.OBSERVABLE:
        if TYPE_CHECKING:
            assert isinstance(job.measure, ExpectationMeasure)
        # TODO : [multi-obs] update this to take into account the case when we have list of Observables
        #  and in this case looping over the list of observables is not sufficient, we have to take into account the
        #  grouping and do it manually if job.measure.optimize_measurement is true otherwise do it sequentially
        cached_observable = job.measure.observables[0].pre_transpiled.get(job.device)
        if cached_observable is None:
            herm_op = job.measure.observables[0].to_other_language(Language.BRAKET)
        else:
            herm_op = cached_observable
        braket_circuit.expectation(  # pyright: ignore[reportAttributeAccessIssue]
            observable=herm_op, target=job.measure.targets
        )

        job.status = JobStatus.RUNNING

        task = _run_braket_device(
            job.device, device, braket_circuit, job.measure.shots, provider_params
        )
    else:
        raise NotImplementedError(f"Job of type {job.job_type} not handled.")

    job.id = task.id

    return (
        task.id,
        task,
    )  # TODO : [multi-obs] update this to take into account the case when we have list of Observables


def extract_result(
    braket_result: "GateModelQuantumTaskResult",
    job: Optional[Job] = None,
    device: AWSDevice = AWSDevice.BRAKET_LOCAL_SIMULATOR,
) -> Result:
    """
    Constructs a Result from the result given by the run with Braket.

    Args:
        braket_result: Result returned by myQLM/QLM after running of the job.
        job: Original mpqp job used to generate the run. Used to retrieve more
            easily info to instantiate the result.
        device: AWSDevice on which the job was submitted.

    Returns:
        The ``braket`` result converted to our format.
    """
    from braket.device_schema.ionq import IonqDeviceParameters
    from braket.device_schema.oqc import OqcDeviceParameters
    from braket.device_schema.rigetti import RigettiDeviceParameters
    from braket.device_schema.simulators import GateModelSimulatorDeviceParameters

    if job is None:
        if len(braket_result.values) == 0:
            job_type = JobType.SAMPLE
            nb_qubits = len(list(braket_result.measurement_counts.keys())[0])
            shots = braket_result.task_metadata.shots
            measure = BasisMeasure(list(range(nb_qubits)), shots=shots)
        elif isinstance(braket_result.values[0], float):
            job_type = JobType.OBSERVABLE
            device_params = braket_result.task_metadata.deviceParameters
            if TYPE_CHECKING:
                assert isinstance(
                    device_params,
                    (
                        IonqDeviceParameters,
                        OqcDeviceParameters,
                        RigettiDeviceParameters,
                        GateModelSimulatorDeviceParameters,
                    ),
                )
            nb_qubits = device_params.paradigmParameters.qubitCount
            shots = braket_result.task_metadata.shots
            measure = ExpectationMeasure(
                Observable(np.zeros((2**nb_qubits, 2**nb_qubits), dtype=np.complex128)),
                list(range(nb_qubits)),
                shots,
            )
        else:
            job_type = JobType.STATE_VECTOR
            nb_qubits = int(math.log2(len(braket_result.values[0])))
            measure = BasisMeasure(list(range(nb_qubits)), shots=0)
        job = Job(job_type, QCircuit([measure], nb_qubits=nb_qubits), device)
    job.status = JobStatus.DONE

    if job.job_type in (JobType.SAMPLE, JobType.OBSERVABLE) and job.measure is None:
        raise ValueError("`SAMPLE` or `OBSERVABLE` jobs must have a measure.")

    if job.job_type == JobType.STATE_VECTOR:
        vector = braket_result.values[0]
        if TYPE_CHECKING:
            assert isinstance(vector, (list, np.ndarray))
        state_vector = StateVector(vector, nb_qubits=job.circuit.nb_qubits)
        # The native Braket circuit already includes the global phase.
        return Result(job, state_vector, 0, 0, g_phase_handling=False)

    elif job.job_type == JobType.SAMPLE:
        if TYPE_CHECKING:
            assert job.measure is not None
        counts = braket_result.measurement_counts
        sample_info = []
        for state in counts.keys():
            sample_info.append(
                Sample(job.circuit.nb_qubits, count=counts[state], bin_str=state)
            )
        return Result(job, sample_info, None, job.measure.shots)

    elif job.job_type == JobType.OBSERVABLE:
        if TYPE_CHECKING:
            assert job.measure is not None
        exp_value = braket_result.values[0]
        return Result(job, exp_value, None, job.measure.shots)

    else:
        raise NotImplementedError(f"Job of type {job.job_type} not handled.")


def get_result_from_aws_task_arn(task_arn: str, job: Optional[Job] = None) -> Result:
    """Retrieve a remote Braket task and convert its result to MPQP.

    If the job is still running, we wait (blocking) until it is DONE.

    Args:
        task_arn: ARN of the remote AWS task.
        job: Original MPQP job. Required for observable tasks created by
            :func:`~mpqp.execution.runner.run`, to restore observable coefficients
            and combine their expectation values.

    Raises:
        AWSBraketRemoteExecutionError: When the status of the task is unknown.
        ValueError: If an observable task requires its original MPQP job.
        NotImplementedError: If retrieving results for a circuit binding.
    """
    from braket.aws import AwsQuantumTask
    from braket.ir.openqasm import Program
    from braket.tasks import GateModelQuantumTaskResult
    from braket.tasks.program_set_quantum_task_result import ProgramSetQuantumTaskResult

    task: QuantumTask = AwsQuantumTask(task_arn)
    # catch an error if the id is not correct (wrong ID, wrong region, ...) ?

    status = task.state()

    if status in ["FAILED", "CANCELLED"]:
        raise AWSBraketRemoteExecutionError(f"Job status: {status}")
    elif status in ["CREATED", "QUEUED", "RUNNING", "COMPLETED"]:  #
        result = task.result()
        if not isinstance(
            result, (GateModelQuantumTaskResult, ProgramSetQuantumTaskResult)
        ):
            raise AWSBraketRemoteExecutionError(
                "Braket did not return a gate-model or program-set result."
            )
    else:
        raise AWSBraketRemoteExecutionError(
            f"Unknown status {status} for the task {task_arn}"
        )

    metadata = task.metadata()
    device_arn = metadata["deviceArn"]
    device = AWSDevice.from_arn(device_arn)

    if isinstance(result, ProgramSetQuantumTaskResult):
        parsed_result = _extract_braket_program_set_observables(result, job)
    else:
        action = result.additional_metadata.action
        if isinstance(action, Program) and action.source.startswith(
            _EXACT_OBSERVABLE_MARKER
        ):
            if (
                job is None
                or job.job_type != JobType.OBSERVABLE
                or not isinstance(job.measure, ExpectationMeasure)
                or job.measure.shots != 0
            ):
                raise ValueError(
                    "Retrieving an exact Braket observable result requires the "
                    "original MPQP `Job`."
                )
            from copy import deepcopy

            from braket.circuits import Circuit

            assert isinstance(job.circuit, QCircuit)
            original_circuit = job.circuit.transpiled_circuit.get(job.device)
            result_circuit = (
                deepcopy(original_circuit)
                if isinstance(original_circuit, Circuit)
                else Circuit()
            )
            parsed_result = _extract_exact_braket_observables(
                result,
                job,
                _prepare_exact_braket_observables(job.measure, result_circuit),
            )
        else:
            parsed_result = extract_result(result, None, device)
    parsed_result.job.id = task_arn
    parsed_result.job.status = JobStatus.DONE
    return parsed_result


def estimate_cost_single_job(
    job: Job, hybrid_iterations: int = 1, estimated_time_seconds: int = 3
) -> float:
    """
    Estimates the cost of executing a :class:`~mpqp.execution.job.Job` on a remote AWS Braket device.

    Args:
        job: :class:`~mpqp.execution.job.Job` for which we want to estimate the cost. The job's device must be an :class:`~mpqp.execution.devices.AWSDevice`.
        hybrid_iterations: Number of iteration in a case of a hybrid (quantum-classical) job.
        estimated_time_seconds: Estimated runtime for simulator jobs (in seconds). The minimum duration billing is 3 seconds.

    Returns:
        The estimated price (in USD) for the execution of the job in parameter.

    Example:
        >>> circuit = QCircuit([H(0), CNOT(0, 1), CNOT(1, 2), BasisMeasure(shots=245)])
        >>> job = generate_job(circuit, AWSDevice.IONQ_ARIA_1)
        >>> estimate_cost_single_job(job, hybrid_iterations=150)
        1147.5

    """

    if not isinstance(job.device, AWSDevice):
        raise ValueError(
            f"This function was expecting a job with an AWSDevice but got a {type(job.device).__name__}."
        )

    if job.device.is_remote():
        if job.device.is_simulator():
            if "sv1" in job.device.value or "dm1" in job.device.value:
                minute_cost = 0.075
            elif "tn1" in job.device.value:
                minute_cost = 0.275
            else:
                raise ValueError
            return minute_cost * max(estimated_time_seconds / 60, 3 / 60)
        else:
            if job.measure is None:
                raise DeviceJobIncompatibleError(
                    "An AWS remote job on a quantum computer requires to have a measure."
                )

            if "ionq" in job.device.value:
                task_cost = 0.3
                shot_cost = 0.03

            elif "iqm" in job.device.value:
                task_cost = 0.3
                shot_cost = 0.00145

            elif "rigetti" in job.device.value:
                task_cost = 0.3
                shot_cost = 0.0009

            elif "quera" in job.device.value:
                task_cost = 0.3
                shot_cost = 0.01

            else:
                raise NotImplementedError(
                    f"Cost estimation not implemented yet for {job.device.name} device."
                )

            return (task_cost + job.measure.shots * shot_cost) * hybrid_iterations

    else:
        return 0


@contextmanager
def optional_reservation_arn(
    device: "BraketDevice", reservation_arn: Optional[str] = None
):
    if reservation_arn:
        from braket.aws import DirectReservation

        with DirectReservation(device, reservation_arn=reservation_arn):
            yield
    else:
        yield
