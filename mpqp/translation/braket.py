from __future__ import annotations

from mpqp.environment.var_cache import (
    _INSTALLED_MPQP_PROVIDERS,  # pyright: ignore[reportPrivateUsage]
)
from mpqp.environment.var_cache import (
    InstalledProviders,
)

if InstalledProviders.BRAKET in _INSTALLED_MPQP_PROVIDERS:
    from dataclasses import dataclass
    from typing import (
        TYPE_CHECKING,
        Any,
        Optional,
    )
    from warnings import warn

    from dataclasses import dataclass, field

    from mpqp.core.binding import BindingParameters
    from mpqp.core.circuit import QCircuit
    from mpqp.core.instruction.measurement.expectation_value import ExpectationMeasure
    from mpqp.core.instruction.measurement.measure import Measure

    if TYPE_CHECKING:
        from collections.abc import Sequence

        import numpy as np
        import numpy.typing as npt
        from braket.circuits import Circuit as BraketCircuit
        from braket.program_sets import CircuitBinding as BraketBinding
        from braket.program_sets import ProgramSet

        from mpqp import Gate
        from mpqp.core.binding import CircuitBinding
        from mpqp.core.instruction.measurement.pauli_string import PauliStringMonomial
        from mpqp.execution.devices import AWSDevice
        from braket.circuits import Observable as BraketObservable

    @dataclass(frozen=True)
    class ProgramSetContext:
        """Metadata for one logical part of a Braket program-set entry.

        A grouped entry produces probabilities rather than a Braket expectation
        value. ``eigenvalues`` maps every Pauli monomial measured by the entry to
        the diagonal used to recover its expectation from those probabilities.
        These arrays are read-only and shared by contexts for the same
        measurement and Pauli group within a translation.
        For a non-grouped entry, ``observable_index`` identifies the provider
        expectation that belongs to the original MPQP measurement and
        ``executable_span`` records the number of Braket executables occupied by
        that observable.
        """

        """MPQP circuit to be executed"""
        circuit: QCircuit

        """Optional measurement with which the circuit will be executed."""
        measurement: Optional[Measure]

        """Parameters with which the circuit will be executed."""
        values: Optional[BindingParameters]

        """Index of the result in the original binding's unrolled executions."""
        result_index: list[tuple[int, int]] = field(default_factory=list)

        """True if the entry is part of a grouped Pauli measurement, False otherwise."""
        optimized: bool = False

        """Index of the Pauli group in the measurement's grouping, if optimized."""
        group_index: Optional[int] = None

        """If optimized, store the eigenvalues of the Pauli monomials used to compute the expectation value."""
        eigenvalues: Optional[list[dict[str, npt.NDArray[np.int8]]]] = field(
            default_factory=list
        )

        """If not optimized, store the number of monomials of all of the individual PauliStrings in the measure."""
        executable_spans: list[int] = field(default_factory=list)

    def braket_to_mpqp(qcircuit: "BraketCircuit") -> "QCircuit":

        from braket.circuits import Circuit as BraketCircuit
        from braket.circuits.serialization import IRType
        from braket.ir.openqasm.program_v1 import Program

        from mpqp.core.languages import Language
        from mpqp.translation.qasm.open_qasm_2_and_3 import open_qasm_3_to_2
        from mpqp.translation.qasm.qasm_to_braket import braket_noise_to_mpqp
        from mpqp.translation.qasm.qasm_to_mpqp import qasm2_parse

        assert isinstance(qcircuit, BraketCircuit)
        remove_measure = True
        for instr in qcircuit.instructions:
            if instr.operator.name == "Measure":
                remove_measure = False
                break

        qasm3_code = qcircuit.to_ir(IRType.OPENQASM)

        if TYPE_CHECKING:
            assert isinstance(qasm3_code, Program)
        noises, qasm3_code = braket_noise_to_mpqp(qasm3_code.source)

        qasm2_code = open_qasm_3_to_2(
            qasm3_code,
            language=Language.BRAKET,
            remove_measure=remove_measure,
        )

        qc = qasm2_parse(qasm2_code)
        if len(noises) != 0:
            qc.add(noises)
        return qc

    def get_braket_gate_set() -> set[type[Gate]]:
        """Return gates directly representable by Braket."""
        from mpqp.gates import CNOT, PRX, Rx, Rxx, Ry, Ryy, Rz, Rzz

        return {
            Rx,
            Ry,
            Rz,
            PRX,
            Rxx,
            Ryy,
            Rzz,
            CNOT,
        }

    def mpqp_to_braket(
        circuit: QCircuit,
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
    ) -> BraketCircuit:
        """Translate a MPQP circuit to a Braket equivalent.

        Note:
            If the circuit contains ComposedGate type instructions you need to include the gate in the authorize_gates set for it to avoid decomposition, otherwise, the translation will always
            try to use the gate's decomposition (see example).
        Args:
            circuit: The original MPQP circuit to be translated.
            skip_pre_measure: If set at True will translate the circuit without its pre-measurement circuit (see QCircuit.to_other_language for more information).
            skip_measurements: If set at True will translate the circuit without any measurement.

        Examples:
            >>> circuit = QCircuit([H(0), CNOT(0, 1), BasisMeasure()])
            >>> cirq_with = mpqp_to_braket(circuit)
            >>> cirq_without = mpqp_to_braket(circuit, skip_measurements=True)
            >>> print(cirq_with)  # doctest: +NORMALIZE_WHITESPACE
            T  : │  0  │  1  │  2  │
                  ┌───┐       ┌───┐
            q0 : ─┤ H ├───●───┤ M ├─
                  └───┘   │   └───┘
                        ┌─┴─┐ ┌───┐
            q1 : ───────┤ X ├─┤ M ├─
                        └───┘ └───┘
            T  : │  0  │  1  │  2  │
            >>> print(cirq_without)  # doctest: +NORMALIZE_WHITESPACE
            T  : │  0  │  1  │
                  ┌───┐
            q0 : ─┤ H ├───●───
                  └───┘   │
                        ┌─┴─┐
            q1 : ───────┤ X ├─
                        └───┘
            T  : │  0  │  1  │
        """
        from mpqp.core.circuit import QCircuit
        from mpqp.core.instruction import (
            Barrier,
            BasisMeasure,
            Breakpoint,
            ControlledGate,
            Measure,
        )
        from mpqp.core.instruction.gates.custom_controlled_gate import (
            CustomControlledGate,
        )
        from mpqp.core.instruction.gates.custom_gate import CustomGate
        from mpqp.core.instruction.gates.gate import Gate
        from mpqp.core.instruction.gates.native_gates import CRk
        from mpqp.core.languages import Language
        from mpqp.execution.providers.aws import apply_noise_to_braket_circuit

        instructions = circuit.with_measurement(deep_copy=False)
        from braket.circuits import Circuit as BraketCircuit

        from mpqp.core.instruction.gates.gate_decomposition import resolve_gate

        if len(circuit.noises) != 0:
            if any(isinstance(instr, CRk) for instr in instructions):
                raise NotImplementedError(
                    "Cannot simulate noisy circuit with CRk gate due to "
                    "an error on AWS Braket side."
                )

        braket_circuit = BraketCircuit()

        # If the number of qubits are defined by the user, we ensure that every qubits are used.
        # Otherwise the circuit can remain non continuous.
        if circuit._user_nb_qubits is not None:  # pyright: ignore[reportPrivateUsage]
            used_qubits = set().union(
                *(inst.connections() for inst in instructions if isinstance(inst, Gate))
            )
            if len(used_qubits) != circuit.nb_qubits:
                from copy import deepcopy

                from mpqp.gates import Id

                circuit = QCircuit(
                    [
                        Id(qubit)
                        for qubit in range(circuit.nb_qubits)
                        if qubit not in used_qubits
                    ],
                    nb_qubits=circuit.nb_qubits,
                ) + deepcopy(circuit)
                instructions = circuit.with_measurement(deep_copy=False)

        for instruction in instructions:
            targets = [target for target in instruction.targets]
            if isinstance(instruction, (Barrier, Breakpoint)):
                continue
            if isinstance(instruction, Measure):
                if not skip_pre_measure:
                    for pre_measure in instruction.pre_measure:
                        bracket_pre_measure = pre_measure.to_other_language(
                            Language.BRAKET
                        )
                        braket_circuit.add(bracket_pre_measure, targets)
                if not skip_measurements:
                    if isinstance(instruction, BasisMeasure) and instruction.shots != 0:
                        braket_circuit.measure(targets)
                continue
            if isinstance(instruction, Gate):
                instructions = resolve_gate(
                    instruction,
                    get_braket_gate_set(),
                )
            else:
                instructions = (instruction,)

            for instruction in instructions:
                braket_instr = instruction.to_other_language(Language.BRAKET)
                try:
                    targets = [target for target in instruction.targets]
                    if isinstance(instruction, CustomControlledGate):
                        if isinstance(instruction.non_controlled_gate, CustomGate):
                            targets = [
                                control for control in instruction.controls
                            ] + targets
                            targets.sort()
                    elif isinstance(instruction, ControlledGate):
                        targets = [
                            control for control in instruction.controls
                        ] + targets
                    braket_circuit.add_instruction(braket_instr, target=targets)
                except Exception as e:
                    raise ValueError(
                        f"{type(braket_instr)}{braket_instr} cannot be added to the braket circuit: {e}"
                    )
        if len(circuit.noises) != 0:
            braket_circuit = apply_noise_to_braket_circuit(
                braket_circuit,
                circuit.noises,
                circuit.nb_qubits,
            )
        return braket_circuit

    def _group_measurement_circuit(
        measurement: ExpectationMeasure,
        group: list[PauliStringMonomial],
        nb_qubits: int,
    ) -> BraketCircuit:
        """Helper function destined to CircuitBinding to ProgramSet translation in the case of Manual Pauli grouping.
        It builds the basis rotation and computational-basis measurement circuit to be stored later in the ProgramSetContext.
        """

        from mpqp.core.instruction.measurement import BasisMeasure
        from mpqp.core.instruction.measurement.pauli_string import CommutingTypes
        from mpqp.core.languages import Language
        from mpqp.tools.pauli_grouping import find_qubitwise_rotations

        if measurement.commuting_type != CommutingTypes.QUBITWISE:
            raise NotImplementedError(
                "Braket Pauli grouping currently supports only qubit-wise "
                "commuting groups."
            )

        pre_measure = QCircuit(
            find_qubitwise_rotations(group, measurement.targets)
            + [BasisMeasure(targets=measurement.targets, shots=measurement.shots)],
            nb_qubits=nb_qubits,
        ).to_other_language(Language.BRAKET)
        return pre_measure

    def _braket_values(values: BindingParameters) -> dict[str, float]:
        """Helper function destined to CircuitBinding to ProgramSet translation.
        Convert MPQP parameter values to a Braket input mapping.

        Args:
            values: Numeric values keyed by MPQP strings or symbolic
                expressions.

        Returns:
            A Braket-compatible mapping with string keys and real
            floating-point values.

        Raises:
            TypeError: If a value is not real, since Braket circuit inputs
                cannot represent complex values.
        """
        from numbers import Real

        converted: dict[str, float] = {}
        for key, value in values.items():
            if not isinstance(value, Real):
                raise TypeError(
                    "Braket circuit parameters must be real numbers, "
                    f"but parameter {key} has value {value}."
                )
            converted[str(key)] = float(value)
        return converted

    def observable_translation_info(
        measure: ExpectationMeasure,
    ) -> tuple[list["BraketObservable"], list[int]]:
        """Translate the observables of one expectation measurement.

        Each returned item contains the original measurement, translated
        Braket observable, executable span and observable index required
        to reconstruct the MPQP result. All items from the same
        :class:`ExpectationMeasure` are aggregated into one MPQP
        :class:`Result`. A Braket ``Sum`` occupies several physical
        executables but still produces one expectation value.

        Args:
            measure: Expectation measurement to translate.

        Returns:
            Ordered observable translation information suitable for a
            Braket ``CircuitBinding``. Repeated calls for the same
            measurement instance reuse the cached translation.

        Warns:
            UserWarning: If an observable matrix must first be converted
                to a Pauli string.
        """
        from mpqp.core.languages import Language
        from braket.circuits.observables import Sum

        if any(observable.is_matrix_set for observable in measure.observables):
            warn(
                "To translate observables from CircuitBindings to braket we "
                "need to translate the matrix to pauli string. This process "
                "might impact performances on big matrices."
            )
        flatten_translation: list[Any] = []
        lengths = []
        for observable in measure.observables:
            translated = observable.pauli_string.to_other_language(Language.BRAKET)
            if isinstance(translated, Sum):
                flatten_translation.extend(translated.summands)
            else:
                flatten_translation.append(translated)
            lengths.append(len(observable.pauli_string.monomials))

        translation_info = (flatten_translation, lengths)
        return translation_info

    def optimize_programset_executions(
        ps: list[BraketBinding | BraketCircuit], contexts: list[ProgramSetContext]
    ) -> list[BraketBinding | BraketCircuit]:
        from braket.program_sets import CircuitBinding as BraketBinding
        from mpqp import BasisMeasure, ExpectationMeasure

        programs: list[BraketBinding | BraketCircuit | None] = list(ps)
        grouped_executables: dict[int, list[ProgramSetContext]] = {}
        grouped_indexes: dict[int, int] = {}

        for index_1 in range(len(contexts)):
            if index_1 in grouped_indexes:
                continue
            context_1 = contexts[index_1]
            for index_2 in range(index_1, len(contexts)):
                if index_2 in grouped_indexes:
                    continue
                context_2 = contexts[index_2]
                if id(context_1.circuit) != id(context_2.circuit):
                    continue
                value_context: ProgramSetContext | None = None
                measurement_context: ProgramSetContext | None = None
                values = id(context_1.values) == id(context_2.values)
                measurement = id(context_1.measurement) == id(context_2.measurement)

                if index_1 not in grouped_executables:
                    if not (values ^ measurement):
                        continue
                    executable_group = [context_1, context_2]
                else:
                    executable_group = grouped_executables[grouped_indexes[index_1]]
                    value_context = next(
                        (
                            context
                            for context in executable_group
                            if id(context_2.values) == id(context.values)
                        ),
                        None,
                    )
                    measurement_context = next(
                        (
                            context
                            for context in executable_group
                            if id(context_2.measurement) == id(context.measurement)
                        ),
                        None,
                    )
                    duplicate = any(
                        id(context_2.values) == id(context.values)
                        and id(context_2.measurement) == id(context.measurement)
                        for context in executable_group
                    )
                    if duplicate or (
                        value_context is None and measurement_context is None
                    ):
                        continue
                    values = value_context is not None
                    measurement = measurement_context is not None

                if measurement:
                    if (
                        isinstance(context_1.measurement, ExpectationMeasure)
                        and context_1.measurement.optimize_measurement
                    ):
                        continue
                elif not (
                    isinstance(context_1.measurement, ExpectationMeasure)
                    and isinstance(context_2.measurement, ExpectationMeasure)
                    and not context_1.measurement.optimize_measurement
                    and not context_2.measurement.optimize_measurement
                ):
                    continue

                if values and measurement:
                    if TYPE_CHECKING:
                        assert value_context is not None
                        assert measurement_context is not None
                    execution_index, _ = context_1.result_index[0]
                    candidate_indexes = {i for i, _ in context_2.result_index}
                    executable = programs[execution_index]
                    if TYPE_CHECKING:
                        assert isinstance(executable, BraketBinding)
                        assert executable.observables is not None
                    total_observables = len(executable.observables)
                    value_index = value_context.result_index[0][1] // total_observables
                    measurement_offset = (
                        measurement_context.result_index[0][1] % total_observables
                    )
                    for result_index in range(len(context_2.result_index)):
                        context_2.result_index[result_index] = (
                            execution_index,
                            value_index * total_observables
                            + measurement_offset
                            + result_index,
                        )
                    for candidate_index in candidate_indexes:
                        programs[candidate_index] = None
                    executable_group.append(context_2)
                    grouped_indexes.update({index_2: grouped_indexes[index_1]})
                    continue

                if index_1 in grouped_executables:
                    executable_group.append(context_2)
                if (
                    measurement
                    and isinstance(context_1.measurement, ExpectationMeasure)
                    and not context_1.measurement.optimize_measurement
                ):
                    for context_index, context in enumerate(executable_group):
                        for result_index, (i, j) in enumerate(context.result_index):
                            context.result_index[result_index] = (
                                i,
                                context_index * len(context.result_index)
                                + result_index,
                            )
                elif measurement:
                    # Same measurements with BasisMeasure and PauliGrouping
                    # Meaning for each i we add one j.
                    nbr_execution = len(executable_group)
                    for result_index in range(len(context_2.result_index)):
                        i2, j2 = context_2.result_index[result_index]
                        j2 = (
                            nbr_execution - 1
                        )  # last element of the execution since it's the last set of parameters added.
                        context_2.result_index[result_index] = (i2, j2)
                else:

                    execution_index, _ = context_1.result_index[0]
                    executable = programs[execution_index]
                    if TYPE_CHECKING:
                        assert isinstance(context_1.measurement, ExpectationMeasure)
                        assert isinstance(executable, BraketBinding)
                        assert executable.observables is not None

                    nbr_obs = len(executable.observables)
                    for result_index, (i, j) in enumerate(context_1.result_index):
                        i2, j2 = context_2.result_index[result_index]
                        j2 += nbr_obs
                        context_2.result_index[result_index] = (i2, j2)

                for result_index, (i, j) in enumerate(context_1.result_index):
                    i2, j2 = context_2.result_index[result_index]
                    if measurement:
                        if (
                            isinstance(context_1.measurement, ExpectationMeasure)
                            and not context_1.measurement.optimize_measurement
                        ):
                            if result_index == 0:
                                executable = programs[i]
                                candidate = programs[i2]
                                if TYPE_CHECKING:
                                    assert isinstance(executable, BraketBinding)
                                    assert isinstance(candidate, BraketBinding)
                                    assert executable.input_sets is not None
                                    assert candidate.input_sets is not None
                                programs[i] = BraketBinding(
                                    executable.circuit,
                                    executable.input_sets + candidate.input_sets,
                                    executable.observables,
                                )
                                programs[i2] = None
                        else:
                            from braket.program_sets.parameter_sets import ParameterSets

                            executable = programs[i]
                            candidate = programs[i2]
                            if TYPE_CHECKING:
                                assert isinstance(executable, BraketBinding)
                                assert isinstance(candidate, BraketBinding)
                            input = executable.input_sets
                            if input is None:
                                input = ParameterSets()

                            input2 = candidate.input_sets
                            if input2 is None:
                                input2 = ParameterSets()
                            if isinstance(context_1.measurement, BasisMeasure):
                                programs[i] = BraketBinding(
                                    executable.circuit, input + input2
                                )
                            else:
                                programs[i] = BraketBinding(
                                    executable.circuit,
                                    input + input2,
                                    executable.observables,
                                )
                            programs[i2] = None
                    if values:
                        if TYPE_CHECKING:
                            assert isinstance(context_1.measurement, ExpectationMeasure)
                        if result_index == 0:
                            executable = programs[i]
                            candidate = programs[i2]
                            if TYPE_CHECKING:
                                assert isinstance(executable, BraketBinding)
                                assert isinstance(candidate, BraketBinding)
                                assert executable.observables is not None
                                assert candidate.observables is not None
                                assert isinstance(executable.observables, Sequence)
                                assert isinstance(candidate.observables, Sequence)
                            programs[i] = BraketBinding(
                                executable.circuit,
                                executable.input_sets,
                                [
                                    *executable.observables,
                                    *candidate.observables,
                                ],
                            )
                            programs[i2] = None
                    # update i the index of the execution block in the ProgramSet
                    context_2.result_index[result_index] = (i, j2)

                if index_1 not in grouped_executables:
                    grouped_executables[index_1] = executable_group
                    grouped_indexes.update({index_1: index_1})
                    grouped_indexes.update({index_2: index_1})
                else:
                    grouped_indexes.update({index_2: grouped_indexes[index_1]})

        optimized_ps: list[BraketBinding | BraketCircuit] = []
        optimized_indexes: dict[int, int] = {}
        for index, program in enumerate(programs):
            if program is not None:
                optimized_indexes[index] = len(optimized_ps)
                optimized_ps.append(program)

        for context in contexts:
            for result_index, (i, j) in enumerate(context.result_index):
                context.result_index[result_index] = (optimized_indexes[i], j)
        return optimized_ps

    def _cb_to_programset_pauli_grouping(
        binding: CircuitBinding,
        device: AWSDevice,
        flatten: bool = True,
    ) -> tuple[ProgramSet, list[ProgramSetContext]]:
        """Translate an MPQP binding to Braket and group compatible Pauli terms.

        Pauli grouping is applied independently to every
        :class:`~mpqp.core.instruction.measurement.expectation_value.ExpectationMeasure`
        whose ``optimize_measurement`` attribute is true and whose commutation
        type is qubit-wise. Compatible terms share a basis-rotation circuit, so
        one sampled execution supplies all their expectation values. Parameter
        rows using that same circuit and group are packed into one Braket
        ``CircuitBinding``.

        Measurements with ``optimize_measurement=False`` or full commutation
        retain Braket's native observable translation. If no measurement is
        eligible for grouping, this function delegates to the native translator.

        Args:
            binding: Binding containing circuits, parameter rows and measurements.
            device: AWS device targeted by the translation.
            flatten: If True, no executions in the programSet are going to be grouped together. If False, executions with the same circuit are going to be grouped.

        Returns:
            A Braket program set and one ordered context list for each program-set
            entry. Grouped contexts contain the monomials and eigenvalue diagonals
            needed to reconstruct the original expectation values from sampled
            probabilities.

        Raises:
            ValueError: If grouping is requested for a zero-shot binding or an
                execution has no expectation measurement.
            TypeError: If a circuit parameter is not real.

        Note:
            This function only prepares provider input. The current AWS result
            adapter does not yet reconstruct grouped probability contexts.
        """
        from braket.program_sets import ProgramSet
        from braket.program_sets import CircuitBinding as BraketBinding

        from mpqp.tools.pauli_grouping import pauli_monomial_eigenvalues
        from mpqp.tools.binding_utils import (
            translate_binding_circuits,
        )
        from mpqp.execution.devices import AWSDevice

        executions = binding.unroll()
        if binding.shots == 0:
            raise ValueError("Braket ProgramSets are not available with zero shots.")

        translated_circuits: dict[int, BraketCircuit] = translate_binding_circuits(
            binding, AWSDevice.BRAKET_LOCAL_SIMULATOR
        )
        eigenvalues_cache: dict[str, dict[str, npt.NDArray[np.int8]]] = {}
        # grouped_entries: "OrderedDict[tuple[Any, ...], dict[str, Any]]" = OrderedDict()
        entries: list[Any] = []
        entry_contexts: list[ProgramSetContext] = []
        for circuit, values, measurement in executions:
            if measurement is None:
                raise ValueError(
                    "Cannot have a STATEVECTOR job with braket's ProgramSets."
                )
            provider_circuit = translated_circuits[id(circuit)]
            braket_values = [_braket_values(values)] if values is not None else None
            if isinstance(measurement, ExpectationMeasure):
                if measurement.optimize_measurement:
                    grouping = measurement.get_pauli_grouping()
                    all_eigenvalues = []
                    result_index = []
                    for group in grouping:
                        eigenvalues = {}
                        for monom in group:
                            eigenvalue = eigenvalues_cache.get(str(monom))
                            if eigenvalue is None:
                                eigenvalue = {
                                    monom.name: pauli_monomial_eigenvalues(monom)
                                }
                                eigenvalues_cache[str(monom)] = eigenvalue
                            eigenvalues.update(eigenvalue)
                        all_eigenvalues.append(eigenvalues)

                        executable_circuit = (
                            provider_circuit
                            + _group_measurement_circuit(
                                measurement, group, circuit.nb_qubits
                            )
                        )
                        result_index.append((len(entries), 0))
                        entries.append(
                            BraketBinding(executable_circuit, input_sets=braket_values)
                            if braket_values
                            else executable_circuit
                        )
                    entry_contexts.append(
                        ProgramSetContext(
                            circuit=circuit,
                            measurement=measurement,
                            values=values,
                            result_index=result_index,
                            optimized=True,
                            eigenvalues=all_eigenvalues,
                        )
                    )
                else:
                    braket_obs, executable_spans = observable_translation_info(
                        measurement
                    )
                    result_index = [
                        ((len(entries), i)) for i in range(sum(executable_spans))
                    ]
                    entries.append(
                        BraketBinding(
                            provider_circuit,
                            input_sets=braket_values,
                            observables=braket_obs,
                        )
                    )
                    entry_contexts.append(
                        ProgramSetContext(
                            circuit=circuit,
                            measurement=measurement,
                            values=values,
                            result_index=result_index,
                            optimized=False,
                            executable_spans=executable_spans,
                        )
                    )
            else:
                targets = measurement.targets
                executable_circuit = provider_circuit.copy()
                executable_circuit.measure(targets)
                if braket_values is not None:
                    entries.append(BraketBinding(executable_circuit, braket_values))
                else:
                    entries.append(executable_circuit)
                entry_contexts.append(
                    ProgramSetContext(
                        circuit, measurement, values, [(len(entries) - 1, 0)], False
                    )
                )
        if flatten:
            return ProgramSet(entries, binding.shots), entry_contexts
        return (
            ProgramSet(
                optimize_programset_executions(entries, entry_contexts),
                binding.shots,
            ),
            entry_contexts,
        )

    def circuitbinding_to_programset(
        binding: "CircuitBinding", device: "AWSDevice", flatten: bool = False
    ) -> "tuple[ProgramSet, list[ProgramSetContext]]":
        """Convert an MPQP circuit binding to an AWS Braket ``ProgramSet``.

        Args:
            binding: Binding containing the circuits, values and measurements
                to translate.
            device: AWS device targeted by the program set.
            flatten: If True, no executions in the programSet are going to be grouped together. If False, executions with the same circuit are going to be grouped if able.

        Returns:
            The translated program set together with ordered contexts
            used by the AWS result adapter.
        """
        return _cb_to_programset_pauli_grouping(binding, device, flatten)
