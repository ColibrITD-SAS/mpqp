"""Shared contracts for translating MPQP gates to an SDK."""

from __future__ import annotations

from typing import Protocol, TypeVar

from mpqp.core.instruction.gates import Gate
from mpqp.core.instruction.gates.gate_decomposition import resolve_gate
from mpqp.core.languages import Language

__all__ = ["GateTranslationAdapter", "resolve_adapter_gate"]

NativeOperationT_co = TypeVar('NativeOperationT_co', covariant=True)


class GateTranslationAdapter(Protocol[NativeOperationT_co]):
    """Translate gates while preserving the SDK's native result type.

    Implementations own language-specific parameter conversion and validation.
    An adapter belongs to one circuit translation: mutable parameter state must
    not be shared between independent circuits. Circuit assembly still owns
    qubit placement, measurements, and global circuit phase.
    """

    @property
    def language(self) -> Language:
        """Language handled by this adapter."""
        ...

    @property
    def gate_set(self) -> frozenset[type[Gate]]:
        """Native gate types usable by the shared decomposition resolver."""
        ...

    def supports_native(self, gate: Gate) -> bool:
        """Whether this gate can be translated without decomposition."""
        ...

    def translate_gate(self, gate: Gate) -> NativeOperationT_co:
        """Return the native operation without modifying the source gate."""
        ...


def resolve_adapter_gate(
    gate: Gate, adapter: GateTranslationAdapter[object]
) -> tuple[Gate, ...]:
    """Retain native operations or use MPQP's shared decomposition resolver."""
    if adapter.supports_native(gate):
        return (gate,)
    return resolve_gate(gate, set(adapter.gate_set))
