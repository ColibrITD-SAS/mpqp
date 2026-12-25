"""Contract tests for SDK adapters and per-translation parameter ownership."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
from sympy import symbols

from mpqp import Language, QCircuit
from mpqp.gates import *
from mpqp.tools.generics import classproperty
from mpqp.translation.adapters import (
    GateTranslationAdapter,
    create_gate_adapter,
    resolve_adapter_gate,
)

if TYPE_CHECKING:
    from mimiqcircuits import Gate as MimiqGate


class TextAdapter:
    """Structural implementation without inheriting an MPQP base class."""

    @property
    def language(self) -> Language:
        return Language.QASM2

    @property
    def gate_set(self) -> frozenset[type[Gate]]:
        return frozenset({Rx, Rz})

    def supports_native(self, gate: Gate) -> bool:
        return type(gate) in self.gate_set

    def translate_gate(self, gate: Gate) -> str:
        return type(gate).__name__


def test_structural_adapter_uses_existing_decomposition():
    adapter: GateTranslationAdapter[str] = TextAdapter()
    gate = PRX(0.3, 0.4, 0)
    resolved = resolve_adapter_gate(gate, adapter)
    assert [adapter.translate_gate(item) for item in resolved] == ['Rz', 'Rx', 'Rz']
    original = gate.to_matrix()
    np.testing.assert_allclose(
        QCircuit(list(resolved)).to_matrix(), original, atol=1e-12
    )


def test_unmigrated_language_has_explicit_error():
    with pytest.raises(NotImplementedError, match='CIRQ'):
        create_gate_adapter(Language.CIRQ)


def test_protocol_and_mimiq_factory_do_not_import_optional_sdk():
    script = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'mimiqcircuits', 'exaqt'}:
        raise RuntimeError('Unexpected SDK import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from mpqp import Language
from mpqp.translation.adapters import create_gate_adapter
adapter = create_gate_adapter(Language.MIMIQ)
assert adapter.language is Language.MIMIQ
"""
    subprocess.run(
        [sys.executable, '-c', script], check=True, capture_output=True, timeout=30
    )


@pytest.mark.provider('mimiq')
def test_mimiq_adapter_preserves_inherited_native_equivalence():
    mc = pytest.importorskip('mimiqcircuits')

    class DerivedXX(Rxx):
        pass

    adapter = create_gate_adapter(Language.MIMIQ)
    gate = DerivedXX(0.3, 2, 0)
    assert resolve_adapter_gate(gate, adapter) == (gate,)
    assert isinstance(adapter.translate_gate(gate), mc.GateRXX)


@pytest.mark.provider('mimiq')
def test_mimiq_adapter_decomposes_when_native_equivalence_is_unavailable():
    pytest.importorskip('mimiqcircuits')

    class DecomposedXX(Rxx):
        @classproperty
        def mimiq_gate(cls) -> type[MimiqGate]:
            raise NotImplementedError

    adapter = create_gate_adapter(Language.MIMIQ)
    gate = DecomposedXX(0.3, 2, 0)
    assert not adapter.supports_native(gate)
    resolved = resolve_adapter_gate(gate, adapter)
    assert len(resolved) > 1
    np.testing.assert_allclose(
        QCircuit(list(resolved)).to_matrix(), QCircuit([gate]).to_matrix(), atol=1e-12
    )


@pytest.mark.provider('qiskit')
def test_qiskit_parameters_are_shared_within_adapter_and_isolated_between_adapters():
    from qiskit.circuit import Gate as QiskitGate

    theta = symbols('theta')
    first = create_gate_adapter(Language.QISKIT)
    rx = first.translate_gate(Rx(theta, 0))
    ry = first.translate_gate(Ry(theta, 1))
    separate = create_gate_adapter(Language.QISKIT).translate_gate(Rx(theta, 0))
    assert isinstance(rx, QiskitGate)
    assert isinstance(ry, QiskitGate)
    assert isinstance(separate, QiskitGate)
    assert rx.params[0] == ry.params[0]
    assert rx.params[0] != separate.params[0]


@pytest.mark.provider('qiskit')
def test_qiskit_adapter_preserves_symbolic_custom_gate_printing():
    from qiskit.circuit import Gate as QiskitGate
    from sympy import I, exp

    from mpqp.translation.adapters.qiskit import QiskitGateAdapter

    theta = symbols('theta')
    gate = CustomControlledGate(
        1, CustomGate(np.diag(np.array([1, exp(I * theta)], dtype=object)), [0])
    )
    adapter = QiskitGateAdapter(printing=True)
    assert resolve_adapter_gate(gate, adapter) == (gate,)
    operation = adapter.translate_gate(gate)
    assert isinstance(operation, QiskitGate)
    assert operation.num_qubits == 2
    assert 'CustomGate(theta)' in str(QCircuit([gate]))


@pytest.mark.provider('qiskit')
def test_qiskit_adapter_preserves_custom_controlled_decomposition():
    from mpqp.translation.adapters.qiskit import QiskitGateAdapter

    gate = CustomControlledGate(1, CustomGate(np.diag([1, 1j]), [0]))
    resolved = resolve_adapter_gate(gate, QiskitGateAdapter())
    assert len(resolved) == 1
    assert isinstance(resolved[0], CustomGate)
    np.testing.assert_allclose(resolved[0].to_matrix(), gate.to_matrix(), atol=1e-12)
