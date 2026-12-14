from typing import TYPE_CHECKING

from mpqp.environment.var_cache import (
    _INSTALLED_MPQP_PROVIDERS,  # pyright: ignore[reportPrivateUsage]
)
from mpqp.environment.var_cache import (
    InstalledProviders,
)

if InstalledProviders.QISKIT in _INSTALLED_MPQP_PROVIDERS:
    from mpqp.core.instruction.gates.gate import Gate
    from mpqp.core.instruction.gates.gate_decomposition import resolve_gate
    from mpqp.core.instruction.gates.native_gates import U
    from mpqp.execution._execution_context import ExecutionContext

    if TYPE_CHECKING:
        from qiskit import QuantumCircuit
        from qiskit.primitives.containers import EstimatorPubLike, SamplerPubLike
        from qiskit.providers import BackendV2

        from mpqp.core.binding import BindingExecution, CircuitBinding
        from mpqp.core.circuit import QCircuit
        from mpqp.execution.devices import AvailableDevice, IBMDevice

    def qiskit_to_mpqp(qcircuit: "QuantumCircuit"):
        """Translate a qiskit QuantumCircuit into a MPQP QCircuit.
        Note:
            This function make use of the qasm3 package from qiskit which means that some gates in the circuit
            could be replaced by equivalents.

        Args:
            qcircuit: Any Qiskit quantum circuit.
        """
        from qiskit import qasm3

        from mpqp.core.languages import Language
        from mpqp.translation.qasm import open_qasm_3_to_2
        from mpqp.translation.qasm.qasm_to_mpqp import qasm2_parse

        qasm3_code = qasm3.dumps(qcircuit)
        qasm2_code = open_qasm_3_to_2(str(qasm3_code), language=Language.QISKIT)

        qc = qasm2_parse(qasm2_code)
        return qc

    def get_qiskit_gate_set() -> set[type[Gate]]:
        from mpqp.gates import CNOT, PRX, Rx, Rxx, Ry, Ryy, Rz, Rzz

        return {Rx, Ry, Rz, PRX, Rxx, Ryy, Rzz, U, CNOT}

    def mpqp_to_qiskit(
        circuit: "QCircuit",
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> "QuantumCircuit":
        """Translate a MPQP circuit to a Qiskit equivalent.

        Note:
            If the circuit contains ComposedGate type instructions you need to include the gate in the authorize_gates set for it to avoid decomposition, otherwise, the translation will always
            try to use the gate's decomposition (see example).
        Args:
            circuit: The original MPQP circuit to be translated.
            skip_pre_measure: If set at True will translate the circuit without its pre-measurement circuit (see QCircuit.to_other_language for more information).
            skip_measurements: If set at True will translate the circuit without any measurement.

        Examples:
            >>> circuit = QCircuit([H(0), CNOT(0, 1), BasisMeasure()])
            >>> cirq_with = mpqp_to_qiskit(circuit)
            >>> cirq_without = mpqp_to_qiskit(circuit, skip_measurements=True)
            >>> print(cirq_with) # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐     ┌─┐
            q_0: ┤ H ├──■──┤M├───
                 └───┘┌─┴─┐└╥┘┌─┐
            q_1: ─────┤ X ├─╫─┤M├
                      └───┘ ║ └╥┘
            c: 2/═══════════╩══╩═
                        0  1
            >>> print(cirq_without) # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘
            c: 2/══════════
        """
        from qiskit.circuit import Operation, QuantumCircuit
        from qiskit.circuit.quantumcircuit import CircuitInstruction
        from qiskit.quantum_info import Operator

        from mpqp.core.instruction import (
            Barrier,
            BasisMeasure,
            Breakpoint,
            ControlledGate,
            CustomGate,
            ExpectationMeasure,
            Measure,
        )
        from mpqp.core.instruction.gates.custom_controlled_gate import (
            CustomControlledGate,
        )
        from mpqp.core.instruction.gates.gate import Gate
        from mpqp.core.languages import Language

        # to avoid defining twice the same parameter, we keep trace of the
        # added parameters, and we use those instead of new ones when they
        # are used more than once

        qiskit_parameters = set()
        if circuit.nb_cbits == 0:
            new_circ = QuantumCircuit(circuit.nb_qubits)
        else:
            new_circ = QuantumCircuit(circuit.nb_qubits, circuit.nb_cbits)

        if circuit.label is not None:
            new_circ.name = circuit.label

        for instruction in circuit._instructions:  # pyright: ignore[reportPrivateUsage]
            if isinstance(instruction, (Measure, Breakpoint)):
                continue
            options = (
                {"printing": printing}
                if isinstance(instruction, (CustomGate, CustomControlledGate))
                else {}
            )

            if (
                printing
                and isinstance(instruction, CustomControlledGate)
                and isinstance(instruction.non_controlled_gate, CustomGate)
            ):
                instr = [instruction]

            elif isinstance(instruction, Gate):
                qiskit_gate_set = get_qiskit_gate_set()
                instr = list(
                    resolve_gate(
                        instruction,
                        qiskit_gate_set,
                    )
                )
            else:
                instr = [instruction]

            for instruction in instr:
                qiskit_inst = instruction.to_other_language(
                    Language.QISKIT, qiskit_parameters, **options
                )
                if TYPE_CHECKING:
                    assert isinstance(
                        qiskit_inst, (CircuitInstruction, Operation, Operator)
                    )
                cargs = []

                if isinstance(instruction, CustomGate) and not isinstance(
                    instruction, CustomControlledGate
                ):
                    if TYPE_CHECKING:
                        assert isinstance(qiskit_inst, Operator)
                    if printing and len(instruction.free_symbols) > 0:
                        new_circ.append(
                            qiskit_inst, list(reversed(instruction.targets))
                        )
                    else:
                        new_circ.append(
                            qiskit_inst,
                            list(reversed(instruction.targets)),
                        )
                else:
                    qargs = []
                    if isinstance(instruction, ControlledGate):
                        qargs = list(reversed(instruction.controls)) + list(
                            reversed(instruction.targets)
                        )
                    elif isinstance(instruction, Gate):
                        qargs = list(reversed(instruction.targets))
                    elif isinstance(instruction, Barrier):
                        qargs = range(circuit.nb_qubits)
                    else:
                        raise ValueError(f"Instruction not handled: {instruction}")

                    if TYPE_CHECKING:
                        assert not isinstance(qiskit_inst, Operator)
                    new_circ.append(
                        qiskit_inst,
                        list(qargs),
                        cargs,
                    )
        for measurement in circuit.measurements:
            if not skip_pre_measure:

                for pre_measure in measurement.pre_measure:
                    cargs = []
                    qiskit_pre_measure = pre_measure.to_other_language(
                        Language.QISKIT, qiskit_parameters
                    )
                    new_circ.append(
                        qiskit_pre_measure,
                        list(reversed(pre_measure.targets)),
                        cargs=cargs,
                    )
            if not skip_measurements:
                if isinstance(measurement, ExpectationMeasure):
                    continue
                qiskit_inst = measurement.to_other_language(
                    Language.QISKIT, qiskit_parameters
                )
                if isinstance(measurement, BasisMeasure):
                    if TYPE_CHECKING:
                        assert measurement.c_targets is not None
                else:
                    raise ValueError(f"measurement not handled: {measurement}")

                if TYPE_CHECKING:
                    assert not isinstance(qiskit_inst, Operator)
                new_circ.append(
                    qiskit_inst,
                    [measurement.targets],
                    [measurement.c_targets],
                )

        new_circ.global_phase += (
            circuit.input_g_phase
            + circuit._generated_g_phase  # type: ignore[reportPrivateUsage]
        )
        return new_circ

    def circuitbinding_to_pubs(
        binding: "CircuitBinding",
        device: "AvailableDevice",
        *,
        transpile: bool = True,
        resolved: "list[BindingExecution] | None" = None,
        translated: "dict[int, QuantumCircuit] | None" = None,
        backend: "BackendV2 | None" = None,
    ) -> "list[tuple[EstimatorPubLike, list[ExecutionContext]]]":
        """Group binding executions into estimator inputs and result contexts.

        Args:
            binding: Circuits, measurements and values to translate.
            device: Device targeted by the translation.
            transpile: Whether to prepare circuits for the device. If False,
                translate logical circuits and observables for services that
                perform their own compilation.
            resolved: Executions already resolved for this run. When omitted,
                the binding is resolved during translation.
            translated: Circuits already prepared for these executions, by object ID.
            backend: Selected Runtime backend. Compile fresh circuits for its target.

        Returns:
            Estimator inputs paired with their ordered execution contexts.
        """
        from mpqp.core.circuit import QCircuit
        from mpqp.core.instruction import ExpectationMeasure
        from mpqp.core.languages import Language
        from mpqp.execution import Job, JobType
        from mpqp.execution.runner import generate_job
        from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice
        from mpqp.tools.binding_utils import create_binding_execution_circuit

        if binding.job_type != JobType.OBSERVABLE:
            raise ValueError(
                "to_other_device is only supported for circuits with expectation measurements."
            )

        unrolled = binding.unroll() if resolved is None else resolved

        from mpqp.tools.binding_utils import translate_binding_circuits

        is_fake_backend = isinstance(device, StaticIBMSimulatedDevice)
        if translated is None:
            translated = (
                translate_binding_circuits(binding, device)
                if transpile and not is_fake_backend and backend is None
                else {}
            )

        grouped = {}
        for index, (c, values, measure) in enumerate(unrolled):
            grouped.setdefault(id(c), []).append((index, c, values, measure))

        pubs_with_context = []
        for executions in grouped.values():
            _, circuit, _, _ = executions[0]
            contexts = []
            for index, c, values, measure in executions:
                context = create_binding_execution_circuit(c, measure)
                job = (
                    generate_job(context, device)
                    if is_fake_backend
                    else Job(binding.job_type, context, device)
                )
                job.values = values
                contexts.append(ExecutionContext(job=job, index=index))

            if not transpile:
                q_c = circuit.to_other_language(Language.QISKIT)
            elif is_fake_backend or backend is not None:
                executable = contexts[0].job.circuit
                assert isinstance(executable, QCircuit)
                q_c = executable.to_other_device(device, backend_sim=backend)
            else:
                q_c = translated.get(id(circuit))
            if q_c is None:
                raise ValueError(
                    f"Circuit with id {id(circuit)} wasn't found in the binding, please contact the maintainers of this library."
                )
            if TYPE_CHECKING:
                from qiskit.circuit import QuantumCircuit

                assert isinstance(q_c, QuantumCircuit)
            parameter_names = [p.name for p in q_c.parameters]
            params = []
            q_obs = []
            for (_, _, values, measure), context in zip(executions, contexts):
                normalized_values = {str(k): v for k, v in (values or {}).items()}
                missing = [
                    name for name in parameter_names if name not in normalized_values
                ]
                if missing:
                    raise ValueError(
                        f"Missing values for circuit parameters: {missing}"
                    )
                params.append([normalized_values[name] for name in parameter_names])
                if is_fake_backend:
                    measure = context.job.measure
                if not isinstance(measure, ExpectationMeasure):
                    raise ValueError(
                        "Observable bindings require expectation measures."
                    )
                q_obs.append(
                    [
                        (
                            obs.pre_transpiled[device]
                            if transpile and device in obs.pre_transpiled
                            else obs.to_other_language(Language.QISKIT)
                        )
                        for obs in measure.observables
                    ]
                )

            if all(len(p) == 0 for p in params):
                params = None
            if all(len(o) == 0 for o in q_obs):
                q_obs = None
            if q_obs and params:
                pub = (q_c, q_obs, params)
            elif q_obs:
                pub = (q_c, q_obs)
            elif params:
                pub = (q_c, None, params)
            else:
                pub = (q_c,)
            pubs_with_context.append((pub, contexts))

        return pubs_with_context

    def circuitbinding_to_sampler_pubs(
        binding: "CircuitBinding", device: "IBMDevice"
    ) -> "list[tuple[SamplerPubLike, list[ExecutionContext]]]":
        """Prepare logical sampler PUBs and their execution contexts.

        Qiskit Functions accept abstract circuits, so this translation does not
        transpile for a concrete backend. Each resolved binding execution is
        represented by one PUB to preserve its measurement and result ordering.

        Args:
            binding: Binding containing basis measurements.
            device: Device associated with the execution contexts.

        Returns:
            Sampler PUBs paired with their original binding execution context.

        Raises:
            ValueError: If the binding is not a sampling binding, contains a
                non-basis measurement, or omits a circuit parameter value.
        """
        from mpqp.core.instruction import BasisMeasure
        from mpqp.core.languages import Language
        from mpqp.execution import Job, JobType
        from mpqp.tools.binding_utils import create_binding_execution_circuit

        if binding.job_type != JobType.SAMPLE:
            raise ValueError(
                "Sampler PUB translation requires circuits with basis measurements."
            )

        pubs_with_context = []
        for index, (circuit, values, measure) in enumerate(binding.unroll()):
            if not isinstance(measure, BasisMeasure):
                raise ValueError("Sampling bindings require basis measurements.")

            context_circuit = create_binding_execution_circuit(circuit, measure)
            qiskit_circuit = context_circuit.to_other_language(Language.QISKIT)
            parameter_names = [
                parameter.name for parameter in qiskit_circuit.parameters
            ]
            normalized_values = {
                str(key): value for key, value in (values or {}).items()
            }
            missing = [
                name for name in parameter_names if name not in normalized_values
            ]
            if missing:
                raise ValueError(f"Missing values for circuit parameters: {missing}")

            parameter_values = [normalized_values[name] for name in parameter_names]
            pub = (
                qiskit_circuit,
                parameter_values if parameter_values else None,
                measure.shots,
            )
            context = ExecutionContext(
                job=Job(binding.job_type, context_circuit, device, values=values),
                index=index,
            )
            pubs_with_context.append((pub, [context]))

        return pubs_with_context
