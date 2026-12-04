"""Qiskit implementation of the shared gate translation contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mpqp.core.instruction.gates import CustomControlledGate, CustomGate, Gate
from mpqp.core.instruction.gates.native_gates import ComposedGate
from mpqp.core.languages import Language

if TYPE_CHECKING:
    from qiskit._accelerate.circuit import CircuitInstruction, Parameter
    from qiskit.circuit.operation import Operation
    from qiskit.quantum_info import Operator

__all__ = ["QiskitGateAdapter"]


class QiskitGateAdapter:
    """Share symbolic parameters within one Qiskit circuit translation.

    Args:
        parameters: Existing parameter pool to reuse within this translation.
        printing: Preserve symbolic custom gates for circuit diagrams.
    """

    def __init__(
        self, parameters: set[Parameter] | None = None, printing: bool = False
    ):
        self._parameters: set[Parameter] = set() if parameters is None else parameters
        self._printing = printing

    @property
    def language(self) -> Language:
        return Language.QISKIT

    @property
    def gate_set(self) -> frozenset[type[Gate]]:
        from mpqp.translation.qiskit import get_qiskit_gate_set

        return frozenset(get_qiskit_gate_set())

    def supports_native(self, gate: Gate) -> bool:
        if isinstance(gate, CustomControlledGate) and isinstance(
            gate.non_controlled_gate, CustomGate
        ):
            return self._printing
        return not isinstance(gate, ComposedGate) or type(gate) in self.gate_set

    def translate_gate(self, gate: Gate) -> Operation | CircuitInstruction | Operator:
        from qiskit.circuit import CircuitInstruction, Operation
        from qiskit.quantum_info import Operator

        if isinstance(gate, (CustomGate, CustomControlledGate)):
            operation = gate.to_other_language(
                self.language, self._parameters, printing=self._printing
            )
        else:
            operation = gate.to_other_language(self.language, self._parameters)
        if not isinstance(operation, (Operation, CircuitInstruction, Operator)):
            raise TypeError('Expected gate translation to return a Qiskit operation.')
        return operation
