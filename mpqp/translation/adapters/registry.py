"""Create independent, lazily imported gate translation adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, overload

from mpqp.core.languages import Language
from mpqp.translation.adapters.base import GateTranslationAdapter

if TYPE_CHECKING:
    from mimiqcircuits import Gate as MimiqGate
    from qiskit._accelerate.circuit import CircuitInstruction
    from qiskit.circuit.operation import Operation
    from qiskit.quantum_info import Operator

__all__ = ["create_gate_adapter"]


def _mimiq_factory() -> GateTranslationAdapter[MimiqGate]:
    from .mimiq import MimiqGateAdapter

    return MimiqGateAdapter()


def _qiskit_factory() -> (
    GateTranslationAdapter[Operation | CircuitInstruction | Operator]
):
    from .qiskit import QiskitGateAdapter

    return QiskitGateAdapter()


_FACTORIES: dict[Language, Callable[[], GateTranslationAdapter[object]]] = {
    Language.MIMIQ: _mimiq_factory,
    Language.QISKIT: _qiskit_factory,
}


@overload
def create_gate_adapter(
    language: Literal[Language.MIMIQ],
) -> GateTranslationAdapter[MimiqGate]: ...


@overload
def create_gate_adapter(
    language: Literal[Language.QISKIT],
) -> GateTranslationAdapter[Operation | CircuitInstruction | Operator]: ...


@overload
def create_gate_adapter(language: Language) -> GateTranslationAdapter[object]: ...


def create_gate_adapter(language: Language) -> GateTranslationAdapter[object]:
    """Create a fresh adapter, preserving typed outputs for known languages.

    Only MIMIQ and Qiskit are migrated in this initial implementation.
    Factories avoid importing SDKs while loading this registry and avoid
    sharing mutable parameter pools between independent translations.

    Args:
        language: Target SDK language.

    Returns:
        A new adapter with its own translation state.

    Raises:
        NotImplementedError: If this language has no registered adapter.

    Example:
        >>> adapter = create_gate_adapter(Language.MIMIQ)
        >>> adapter.language is Language.MIMIQ
        True
        >>> from mpqp.gates import H
        >>> str(adapter.translate_gate(H(0)))  # doctest: +MIMIQ
        'H'
    """
    try:
        factory = _FACTORIES[language]
    except KeyError:
        raise NotImplementedError(
            f'No gate adapter is registered for {language.name}.'
        ) from None
    return factory()
