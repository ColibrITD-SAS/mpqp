"""Shared translation cases and independent matrix references.

Provider imports stay inside the selected branch so collecting common tests
never requires unrelated optional SDKs. All matrices use MPQP's qubit order.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from mpqp import Language, QCircuit
from mpqp.gates import ControlledGate, Gate

NATIVE_LANGUAGES = [
    pytest.param(Language.QISKIT, id='qiskit', marks=pytest.mark.provider('qiskit')),
    pytest.param(Language.CIRQ, id='cirq', marks=pytest.mark.provider('cirq')),
    pytest.param(Language.BRAKET, id='braket', marks=pytest.mark.provider('braket')),
    pytest.param(Language.MIMIQ, id='mimiq', marks=pytest.mark.provider('mimiq')),
]


def reference_unitary(
    circuit: QCircuit, *, include_pre_measure: bool = True
) -> NDArray[np.complex128]:
    """Embed gate matrices by explicit basis indices, without any SDK conversion."""
    width = circuit.nb_qubits
    dimension = 2**width
    result = np.eye(dimension, dtype=np.complex128)
    gates = [
        instruction
        for instruction in circuit.instructions
        if isinstance(instruction, Gate)
    ]
    if include_pre_measure:
        gates += [
            gate
            for measurement in circuit.measurements
            for gate in measurement.pre_measure
        ]
    for gate in gates:
        targets = gate.targets
        controls = gate.controls if isinstance(gate, ControlledGate) else []
        operation = (
            gate.non_controlled_gate if isinstance(gate, ControlledGate) else gate
        )
        local = np.asarray(operation.to_canonical_matrix(), dtype=np.complex128)
        embedded = np.zeros((dimension, dimension), dtype=np.complex128)
        target_mask = sum(1 << (width - 1 - target) for target in targets)
        for column in range(dimension):
            if any(not column & (1 << (width - 1 - control)) for control in controls):
                embedded[column, column] = 1
                continue
            local_column = 0
            for target in targets:
                local_column = (local_column << 1) | (
                    (column >> (width - 1 - target)) & 1
                )
            for local_row in range(2 ** len(targets)):
                row = column & ~target_mask
                for offset, target in enumerate(targets):
                    row |= ((local_row >> (len(targets) - 1 - offset)) & 1) << (
                        width - 1 - target
                    )
                embedded[row, column] = local[local_row, local_column]
        result = embedded @ result
    return np.exp(1j * circuit.input_g_phase) * result


def mimiq_circuit_unitary(circuit: object, width: int) -> NDArray[np.complex128]:
    """Reconstruct a native MIMIQ unitary using tensor contraction."""
    from mimiqcircuits import Circuit
    from mimiqcircuits import Gate as MimiqGate

    assert isinstance(circuit, Circuit)
    dimension = 2**width
    result = np.eye(dimension, dtype=np.complex128)
    for instruction in circuit:
        if not isinstance(instruction.operation, MimiqGate):
            continue
        targets = tuple(instruction.qubits)
        axes = targets + tuple(q for q in range(width) if q not in targets) + (width,)
        tensor = result.reshape((2,) * width + (dimension,)).transpose(axes)
        local = np.asarray(instruction.operation.matrix().tolist(), dtype=np.complex128)
        tensor = (local @ tensor.reshape(2 ** len(targets), -1)).reshape(tensor.shape)
        result = tensor.transpose(np.argsort(axes)).reshape(dimension, dimension)
    return result


def translated_unitary(
    circuit: QCircuit, language: Language, *, skip_pre_measure: bool = False
) -> NDArray[np.complex128]:
    """Read a provider's forward conversion in one explicit qubit order."""
    if language == Language.QISKIT:
        from qiskit.quantum_info import Operator

        native = circuit.to_other_language(
            language, skip_pre_measure=skip_pre_measure, skip_measurements=True
        )
        return np.asarray(Operator(native.reverse_bits()).data, dtype=np.complex128)
    if language == Language.CIRQ:
        from cirq import NamedQubit

        native = circuit.to_other_language(
            language, skip_pre_measure=skip_pre_measure, skip_measurements=True
        )
        order = [NamedQubit(f'q_{q}') for q in range(circuit.nb_qubits)]
        return np.asarray(native.unitary(qubit_order=order), dtype=np.complex128)
    if language == Language.BRAKET:
        native = circuit.to_other_language(
            language, skip_pre_measure=skip_pre_measure, skip_measurements=True
        )
        return np.asarray(native.to_unitary(), dtype=np.complex128)
    if language == Language.MIMIQ:
        native = circuit.to_other_language(
            language, skip_pre_measure=skip_pre_measure, skip_measurements=True
        )
        return mimiq_circuit_unitary(native, circuit.nb_qubits)
    raise NotImplementedError(language)


def assert_mimiq_gate_matrix(gate: Gate) -> None:
    """Check direct gate conversion without relying on circuit assembly."""
    from mimiqcircuits import Gate as MimiqGate

    operation = gate.to_other_language(Language.MIMIQ)
    assert isinstance(operation, MimiqGate)
    np.testing.assert_allclose(
        np.asarray(operation.matrix().tolist(), dtype=np.complex128),
        np.asarray(gate.to_canonical_matrix(), dtype=np.complex128),
        atol=1e-12,
        rtol=1e-12,
    )


def assert_gate_translation(gate: Gate, language: Language) -> None:
    """Check the full unitary and source ownership in an asymmetric circuit."""
    from copy import deepcopy

    from mpqp.gates import H, Rx, Ry

    width = max(4, max(gate.connections()) + 1)
    circuit = QCircuit([H(0), Ry(0.43, 1), Rx(0.27, 2), gate], nb_qubits=width)
    original = deepcopy(circuit)
    expected = reference_unitary(circuit)
    actual = translated_unitary(circuit, language)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    assert circuit == original


def translation_measurement_flags(
    circuit: QCircuit, language: Language, *, skip_measurements: bool = False
) -> list[bool]:
    """Locate measurements without imposing one SDK's instruction model."""
    if language == Language.QISKIT:
        return [
            item.operation.name == 'measure'
            for item in circuit.to_other_language(
                language, skip_measurements=skip_measurements
            ).data
        ]
    if language == Language.CIRQ:
        from cirq import is_measurement

        return [
            is_measurement(item)
            for item in circuit.to_other_language(
                language, skip_measurements=skip_measurements
            ).all_operations()
        ]
    if language == Language.BRAKET:
        return [
            item.operator.name == 'Measure'
            for item in circuit.to_other_language(
                language, skip_measurements=skip_measurements
            ).instructions
        ]
    if language == Language.MIMIQ:
        from mimiqcircuits import Measure

        return [
            isinstance(item.operation, Measure)
            for item in circuit.to_other_language(
                language, skip_measurements=skip_measurements
            )
        ]
    raise NotImplementedError(language)


def assert_unitary_equivalent(
    actual: NDArray[np.complex128], expected: NDArray[np.complex128]
) -> None:
    """Check physical equivalence while allowing one scalar global phase."""
    assert actual.shape == expected.shape
    overlap = np.vdot(expected, actual)
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, atol=1e-8, rtol=1e-8)
