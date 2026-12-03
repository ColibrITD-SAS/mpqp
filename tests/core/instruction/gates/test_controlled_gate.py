import numpy as np
import pytest

from mpqp.gates import *


@pytest.mark.parametrize(
    "gate, expected_repr",
    [
        (Id(0), "Id(0)"),
        (X(0), "X(0)"),
        (Y(0), "Y(0)"),
        (Z(0), "Z(0)"),
        (H(0), "H(0)"),
        (P(np.pi / 3, 1), f"P({np.pi / 3}, 1)"),
        (S(0), "S(0)"),
        (T(0), "T(0)"),
        (SWAP(0, 1), "SWAP(0, 1)"),
        (U(np.pi / 3, 0, np.pi / 4, 0), f"U({np.pi / 3}, 0, {np.pi / 4}, 0)"),
        (Rx(np.pi / 5, 1), f"Rx({np.pi / 5}, 1)"),
        (Ry(np.pi / 5, 1), f"Ry({np.pi / 5}, 1)"),
        (Rz(np.pi / 5, 1), f"Rz({np.pi / 5}, 1)"),
        (Rk(5, 0), "Rk(5, 0)"),
        (CNOT(0, 1), "CNOT(0, 1)"),
        (CZ(0, 1), "CZ(0, 1)"),
        (CRk(4, 0, 1), "CRk(4, 0, 1)"),
        (TOF([0, 1], 2), "TOF([0, 1], 2)"),
    ],
)
def test_gate_repr(gate: Gate, expected_repr: str) -> None:
    assert repr(gate) == expected_repr
    assert eval(repr(gate)) == gate


@pytest.mark.parametrize('control, targets', [(2, [0, 1]), (3, [1, 2])])
def test_controlled_matrix_preserves_cyclic_qubit_order(
    control: int, targets: list[int]
):
    gate = CustomControlledGate(control, CustomGate(np.diag([1, 1j, -1, -1j]), targets))
    original = (tuple(gate.controls), tuple(gate.targets))
    expected = np.diag([1, 1, 1, 1j, 1, -1, 1, -1j])
    np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12, rtol=1e-12)
    explicit = np.kron(
        np.eye(2 ** min(gate.connections())), np.kron(expected, np.eye(2))
    )
    np.testing.assert_allclose(
        gate.to_matrix(control + 2), explicit, atol=1e-12, rtol=1e-12
    )
    assert (tuple(gate.controls), tuple(gate.targets)) == original


@pytest.mark.parametrize('control', [2, 30])
def test_controlled_custom_gate_keeps_compact_matrix_and_wire_order(control: int):
    gate = CustomControlledGate(control, CustomGate(np.diag([1, 1j]), [0]))
    converted = gate.to_custom_gate()
    assert converted.targets == [control, 0]
    np.testing.assert_allclose(
        converted.to_canonical_matrix(), np.diag([1, 1, 1, 1j]), atol=1e-12, rtol=1e-12
    )


def test_controlled_canonical_matrix_uses_underlying_gate_local_matrix():
    gate = CustomControlledGate(1, Rxx(0.3, 0, 2))
    expected = np.eye(8, dtype=complex)
    expected[4:, 4:] = Rxx(0.3, 0, 1).to_canonical_matrix()
    np.testing.assert_allclose(
        gate.to_canonical_matrix(), expected, atol=1e-12, rtol=1e-12
    )
