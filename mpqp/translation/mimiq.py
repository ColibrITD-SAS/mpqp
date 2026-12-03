"""Native circuit translation for MIMIQ's Python SDK."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mpqp.core.instruction import Barrier, BasisMeasure, Breakpoint, Measure
from mpqp.core.instruction.gates import ControlledGate, Gate
from mpqp.core.instruction.gates.gate_decomposition import resolve_gate
from mpqp.core.instruction.gates.native_gates import NATIVE_GATES, NativeGate
from mpqp.core.languages import Language

if TYPE_CHECKING:
    from mimiqcircuits import Circuit

    from mpqp.core.circuit import QCircuit


__all__ = ["mpqp_to_mimiq"]


def get_mimiq_gate_set() -> set[type[Gate]]:
    """Return native gate types with an explicit MIMIQ representation."""
    supported: set[type[Gate]] = set()
    for gate_type in NATIVE_GATES:
        if issubclass(gate_type, ControlledGate):
            supported.add(gate_type)
            continue
        try:
            gate_type.mimiq_gate
        except NotImplementedError:
            continue
        supported.add(gate_type)
    return supported


def _push_gate(circuit: Circuit, gate: Gate, gate_set: set[type[Gate]]) -> None:
    from mimiqcircuits import Gate as MimiqGate

    if isinstance(gate, NativeGate) and type(gate) not in gate_set:
        try:
            gate.mimiq_gate
        except NotImplementedError:
            pass
        else:
            gate_set = gate_set | {type(gate)}
    # Keep controls separate from targets and retain native controlled operations.
    instructions = (
        (gate,) if isinstance(gate, ControlledGate) else resolve_gate(gate, gate_set)
    )
    for instruction in instructions:
        targets = list(instruction.targets)
        if isinstance(instruction, ControlledGate):
            targets = list(instruction.controls) + targets
        operation = instruction.to_other_language(Language.MIMIQ)
        if not isinstance(operation, MimiqGate):
            raise TypeError('Expected gate translation to return a MIMIQ gate.')
        circuit.push(operation, *targets)


def mpqp_to_mimiq(
    circuit: QCircuit,
    skip_pre_measure: bool = False,
    skip_measurements: bool = False,
) -> Circuit:
    """Translate a circuit without modifying its instructions or measurements.

    Gates and measurement targets keep their MPQP qubit indices. Global phase
    and unused qubits are preserved. Classical measurements are written to
    the registers selected by ``c_targets``. The declared classical register
    width is preserved even when measurements are omitted.

    Args:
        circuit: Circuit to translate.
        skip_pre_measure: Omit basis changes preceding measurements.
        skip_measurements: Omit final measurement operations, including
            unsupported measurement types. Pre-measurement gates are retained
            unless ``skip_pre_measure`` is also true.

    Returns:
        A native MIMIQ circuit.

    Raises:
        ValueError: If the circuit has no qubits.
        NotImplementedError: If the circuit contains noise or an unsupported
            instruction or measurement.

    Example:
        >>> from mpqp import BasisMeasure, H, Language, QCircuit
        >>> circuit = QCircuit([H(0), BasisMeasure(shots=32)])
        >>> translated = circuit.to_other_language(Language.MIMIQ) # doctest: +MIMIQ
        >>> translated.num_qubits(), translated.num_bits() # doctest: +MIMIQ
        (1, 1)
    """
    import mimiqcircuits as mc

    if circuit.nb_qubits == 0:
        raise ValueError('MIMIQ requires at least one qubit.')
    if circuit.noises:
        raise NotImplementedError(
            'MPQP noise translation to MIMIQ is not supported yet.'
        )
    translated = mc.Circuit()
    gate_set = get_mimiq_gate_set()
    for instruction in circuit.instructions:
        if isinstance(instruction, (Measure, Breakpoint)):
            continue
        if isinstance(instruction, Gate):
            _push_gate(translated, instruction, gate_set)
        elif isinstance(instruction, Barrier):
            targets = instruction.targets or list(range(circuit.nb_qubits))
            translated.push(mc.Barrier(len(targets)), *targets)
        else:
            raise NotImplementedError(
                f'MIMIQ cannot translate {type(instruction).__name__}.'
            )

    if circuit.input_g_phase != 0:
        translated.push(mc.GateU(0, 0, 0, circuit.input_g_phase), 0)
    # Circuit size is inferred from its instructions in the native SDK.
    if translated.num_qubits() < circuit.nb_qubits:
        translated.push(mc.GateID(), circuit.nb_qubits - 1)

    for measurement in circuit.measurements:
        if not skip_pre_measure:
            for gate in measurement.pre_measure:
                _push_gate(translated, gate, gate_set)
        if not skip_measurements:
            if not isinstance(measurement, BasisMeasure):
                raise NotImplementedError('MIMIQ currently supports BasisMeasure only.')
            if measurement.c_targets is None:
                raise ValueError(
                    'Measurement classical targets have not been resolved.'
                )
            for qubit, bit in zip(measurement.targets, measurement.c_targets):
                translated.push(mc.Measure(), qubit, bit)
    if translated.num_bits() < circuit.nb_cbits:
        # Retain trailing unused bits without overwriting any measured value.
        translated.push(mc.SetBit0(), circuit.nb_cbits - 1)
    return translated
