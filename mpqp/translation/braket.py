"""
This module contains all of the translation functions to convert objects from mpqp to braket and braket to mpqp.
These functions include:
 - QCircuit to braket Circuit (:func:`~mpqp.translation.braket.mpqp_to_braket`)
 - braket Circuit to QCircuit (:func:`~mpqp.translation.braket.braket_to_mpqp`)
 - CircuitBinding to braket ProgramSet (:func:`~mpqp.translation.braket.circuitbinding_to_programset`)

.. note::
    For the translation to ProgramSet this module also creates an associated class :class:`~mpqp.translation.braket.ProgramSetContext`
    that is used to reconstruct results of a ProgramSet run to MPQP's :class:`~mpqp.execution.result.Result`.
"""

from __future__ import annotations

from mpqp.environment.var_cache import (
    _INSTALLED_MPQP_PROVIDERS,  # pyright: ignore[reportPrivateUsage]
)
from mpqp.environment.var_cache import (
    InstalledProviders,
)

if InstalledProviders.BRAKET in _INSTALLED_MPQP_PROVIDERS:
    from dataclasses import dataclass, field
    from typing import (
        TYPE_CHECKING,
        Any,
        Optional,
    )
    from warnings import warn

    from mpqp.core._types import BindingParameters
    from mpqp.core.binding import BindingExecution
    from mpqp.core.circuit import QCircuit
    from mpqp.core.instruction.measurement.expectation_value import ExpectationMeasure
    from mpqp.core.instruction.measurement.measure import Measure

    if TYPE_CHECKING:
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
        """Provider result locations for one logical binding execution.

        ``result_index`` contains pairs of program-entry and execution indices.
        Grouped measurements have one location and eigenvalue dictionary per
        Pauli group. Native measurements have one location per Pauli term;
        ``executable_spans`` partitions those terms into the original observables.

        Contexts retain binding order when provider entries are packed together.
        Eigenvalue arrays are shared within a translation.
        """

        """MPQP circuit to be executed"""
        circuit: QCircuit

        """Optional measurement with which the circuit will be executed."""
        measurement: Optional[Measure]

        """Parameters with which the circuit will be executed."""
        values: Optional[BindingParameters]

        """Provider entry and execution indices for the required measurement results."""
        result_index: list[tuple[int, int]] = field(default_factory=list)

        """True if the entry is part of a grouped Pauli measurement, False otherwise."""
        optimized: bool = False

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
                from mpqp.gates import Id

                for qubit in range(circuit.nb_qubits):
                    if qubit not in used_qubits:
                        braket_circuit.add(Id(qubit).to_other_language(Language.BRAKET))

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
                        braket_circuit.add(bracket_pre_measure)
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
        if circuit.input_g_phase != 0:
            from braket.circuits import Instruction
            from braket.circuits.gates import GPhase

            braket_circuit.add_instruction(Instruction(GPhase(circuit.input_g_phase)))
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
            Braket ``CircuitBinding``.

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

    def _cached_observable_translation_info(
        measure: ExpectationMeasure,
        cache: dict[int, tuple[list["BraketObservable"], list[int]]],
    ) -> tuple[list["BraketObservable"], list[int]]:
        """Translate one measurement at most once during a binding conversion."""
        translation_info = cache.get(id(measure))
        if translation_info is None:
            translation_info = observable_translation_info(measure)
            cache[id(measure)] = translation_info
        return translation_info

    def optimize_programset_executions(
        ps: list[BraketBinding | BraketCircuit], contexts: list[ProgramSetContext]
    ) -> list[BraketBinding | BraketCircuit]:
        """Pack compatible executions and update their contexts in place.

        Native observable rows share a provider binding only when they have
        the same ordered measurements and parameter names. Repeated logical
        executions retain separate provider results.
        """
        from collections.abc import Sequence

        from braket.program_sets import CircuitBinding as BraketBinding
        from braket.program_sets.parameter_sets import ParameterSets

        from mpqp import BasisMeasure, ExpectationMeasure

        programs: list[BraketBinding | BraketCircuit | None] = list(ps)
        native_groups: dict[int, list[ProgramSetContext]] = {}
        sample_groups: dict[
            tuple[int, int, tuple[str, ...]], list[ProgramSetContext]
        ] = {}

        def parameter_names(context: ProgramSetContext) -> tuple[str, ...] | None:
            if context.values is None:
                return None
            return tuple(sorted(str(key) for key in context.values))

        def provider_binding(context: ProgramSetContext) -> BraketBinding:
            program = ps[context.result_index[0][0]]
            assert isinstance(program, BraketBinding)
            return program

        def pack_rows(rows: list[list[ProgramSetContext]]) -> None:
            first = rows[0][0]
            target_index = first.result_index[0][0]
            first_binding = provider_binding(first)
            observables: list[BraketObservable] | None = None
            if isinstance(first.measurement, ExpectationMeasure):
                observables = []
                for context in rows[0]:
                    translated = provider_binding(context).observables
                    assert isinstance(translated, Sequence)
                    observables.extend(translated)
            width = sum(len(context.result_index) for context in rows[0])
            input_sets: ParameterSets | None = None
            for row_index, row in enumerate(rows):
                row_inputs = provider_binding(row[0]).input_sets
                if row_inputs is not None:
                    input_sets = (
                        row_inputs if input_sets is None else input_sets + row_inputs
                    )
                offset = 0
                for context in row:
                    original_index = context.result_index[0][0]
                    size = len(context.result_index)
                    context.result_index[:] = [
                        (target_index, row_index * width + offset + index)
                        for index in range(size)
                    ]
                    offset += size
                    if original_index != target_index:
                        programs[original_index] = None
            programs[target_index] = BraketBinding(
                first_binding.circuit, input_sets, observables
            )

        for context in contexts:
            if context.optimized:
                continue
            if isinstance(context.measurement, ExpectationMeasure):
                native_groups.setdefault(id(context.circuit), []).append(context)
            elif isinstance(context.measurement, BasisMeasure):
                names = parameter_names(context)
                if names is not None:
                    sample_groups.setdefault(
                        (id(context.circuit), id(context.measurement), names), []
                    ).append(context)

        for group in native_groups.values():
            rows: dict[tuple[int, int], list[ProgramSetContext]] = {}
            occurrences: dict[tuple[int, int], int] = {}
            for context in group:
                key = (id(context.values), id(context.measurement))
                occurrence = occurrences.get(key, 0)
                occurrences[key] = occurrence + 1
                rows.setdefault((key[0], occurrence), []).append(context)

            layouts: dict[
                tuple[tuple[int, ...], tuple[str, ...] | None],
                list[list[ProgramSetContext]],
            ] = {}
            for row in rows.values():
                layout = (
                    tuple(id(context.measurement) for context in row),
                    parameter_names(row[0]),
                )
                layouts.setdefault(layout, []).append(row)
            for layout_rows in layouts.values():
                if layout_rows[0][0].values is None:
                    # No parameter axis exists to retain repeated bare rows.
                    for row in layout_rows:
                        pack_rows([row])
                else:
                    pack_rows(layout_rows)

        for group in sample_groups.values():
            pack_rows([[context] for context in group])

        optimized_ps: list[BraketBinding | BraketCircuit] = []
        optimized_indexes: dict[int, int] = {}
        for index, program in enumerate(programs):
            if program is not None:
                optimized_indexes[index] = len(optimized_ps)
                optimized_ps.append(program)
        for context in contexts:
            context.result_index[:] = [
                (optimized_indexes[index], sub_index)
                for index, sub_index in context.result_index
            ]
        return optimized_ps

    def _cb_to_programset_pauli_grouping(
        binding: CircuitBinding,
        device: AWSDevice,
        flatten: bool = True,
        *,
        resolved: list[BindingExecution] | None = None,
    ) -> tuple[ProgramSet, list[ProgramSetContext]]:
        """Translate an MPQP binding to Braket and group compatible Pauli terms.

        Pauli grouping is applied independently to every
        :class:`~mpqp.core.instruction.measurement.expectation_value.ExpectationMeasure`
        whose ``optimize_measurement`` attribute is true and whose commutation
        type is qubit-wise. Compatible terms share a basis-rotation circuit, so
        one sampled execution supplies all their expectation values. Compatible
        native-observable and sample parameter rows can share a Braket
        ``CircuitBinding``.

        Measurements with ``optimize_measurement=False`` retain Braket's native
        observable translation. Grouping with full commutation is not yet supported
        and raises an error, to avoid any unintended remote submissions.

        Args:
            binding: Binding containing circuits, parameter rows and measurements.
            device: AWS device targeted by the translation.
            flatten: Whether to leave provider entries unpacked. Defaults to
                False, which combines compatible entries.

        Returns:
            A Braket program set and contexts in binding execution order. Each
            context identifies its provider results; grouped contexts also
            contain the eigenvalue diagonals used to recover expectations from
            sampled probabilities.

        Raises:
            ValueError: If the binding requests zero shots or an execution has
                no measurement.
            TypeError: If a circuit parameter is not real.
            NotImplementedError: If an expectation measurement requests Pauli
                grouping with a commutation type other than qubit-wise.
        """
        from braket.program_sets import ProgramSet
        from braket.program_sets import CircuitBinding as BraketBinding

        from mpqp.tools.pauli_grouping import pauli_monomial_eigenvalues
        from mpqp.core.instruction.measurement.pauli_string import CommutingTypes
        from mpqp.tools.binding_utils import (
            translate_binding_circuits,
        )

        executions = binding.unroll() if resolved is None else resolved
        if binding.shots == 0:
            raise ValueError("Braket ProgramSets are not available with zero shots.")

        translated_circuits: dict[int, BraketCircuit] = translate_binding_circuits(
            binding, device
        )
        eigenvalues_cache: dict[str, dict[str, npt.NDArray[np.int8]]] = {}
        observable_cache: dict[int, tuple[list[BraketObservable], list[int]]] = {}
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
                    if measurement.commuting_type != CommutingTypes.QUBITWISE:
                        raise NotImplementedError(
                            "Braket Pauli grouping only supports CommutingTypes.QUBITWISE. Use "
                            "commuting_type=CommutingTypes.QUBITWISE, or set optimize_measurement=False "
                            "to measure each term natively."
                        )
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
                    translation_info = _cached_observable_translation_info(
                        measurement, observable_cache
                    )
                    braket_obs, executable_spans = translation_info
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
                translation = mpqp_to_braket(
                    QCircuit([measurement], nb_qubits=circuit.nb_qubits)
                )
                executable_circuit = provider_circuit.copy() + translation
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
                [*optimize_programset_executions(entries, entry_contexts)],
                binding.shots,
            ),
            entry_contexts,
        )

    def circuitbinding_to_programset(
        binding: "CircuitBinding",
        device: "AWSDevice",
        flatten: bool = False,
        *,
        resolved: list[BindingExecution] | None = None,
    ) -> "tuple[ProgramSet, list[ProgramSetContext]]":
        """Convert an MPQP circuit binding to an AWS Braket ``ProgramSet``.

        Args:
            binding: Binding containing the circuits, values and measurements
                to translate.
            device: AWS device targeted by the program set.
            flatten: If True, no executions in the programSet are going to be grouped together. If False, executions with the same circuit are going to be grouped if able.
            resolved: Executions already resolved for this run. When omitted,
                the binding is resolved during translation.

        Returns:
            The translated program set together with ordered contexts
            used by the AWS result adapter.
        """
        return _cb_to_programset_pauli_grouping(
            binding, device, flatten, resolved=resolved
        )
