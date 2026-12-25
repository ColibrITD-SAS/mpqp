"""MIMIQ implementation of the shared gate translation contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mpqp.core.instruction.gates import ControlledGate, CustomGate, Gate
from mpqp.core.instruction.gates.native_gates import NATIVE_GATES, NativeGate
from mpqp.core.languages import Language

if TYPE_CHECKING:
    from mimiqcircuits import Gate as MimiqGate

__all__ = ["MimiqGateAdapter"]


class MimiqGateAdapter:
    """Use gate-owned MIMIQ equivalences and preserve native controls.

    Importing or constructing the adapter does not import the optional SDK.
    """

    @property
    def language(self) -> Language:
        return Language.MIMIQ

    @property
    def gate_set(self) -> frozenset[type[Gate]]:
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
        return frozenset(supported)

    def supports_native(self, gate: Gate) -> bool:
        if isinstance(gate, ControlledGate):
            return self.supports_native(gate.non_controlled_gate)
        if isinstance(gate, CustomGate):
            return True
        if isinstance(gate, NativeGate):
            try:
                gate.mimiq_gate
            except NotImplementedError:
                return False
            return True
        return False

    def translate_gate(self, gate: Gate) -> MimiqGate:
        from mimiqcircuits import Gate as MimiqGate

        operation = gate.to_other_language(self.language)
        if not isinstance(operation, MimiqGate):
            raise TypeError('Expected gate translation to return a MIMIQ gate.')
        return operation
