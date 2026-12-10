from math import cos, sin

import numpy as np
import numpy.typing as npt
import pytest
from sympy import Symbol, exp, pi, symbols

from mpqp import QCircuit
from mpqp.gates import *
from mpqp.gates import UnitaryMatrix


@pytest.mark.parametrize(
    "matrix_1, matrix_2",
    [
        (np.array([[1, 0], [0, -1]]), np.array([[3, 0], [0, -3.0]]) / 3),
    ],
)
def test_unitary_matrix_is_equivalent(
    matrix_1: npt.NDArray[np.complex128], matrix_2: npt.NDArray[np.complex128]
):
    unitary_matrix_1 = UnitaryMatrix(matrix_1)
    unitary_matrix_2 = UnitaryMatrix(matrix_2)
    assert unitary_matrix_1.is_equivalent(unitary_matrix_2)


@pytest.mark.parametrize(
    "matrix",
    [np.array([[symbols("theta"), 0], [0, 1]])],
)
def test_unitary_matrix_inverse_failing(matrix: npt.NDArray[np.complex128]):
    unitary_matrix = UnitaryMatrix(matrix)
    with pytest.raises(
        ValueError,
        match="Cannot invert arbitrary gates using symbolic variables",
    ):
        unitary_matrix.inverse()


@pytest.mark.parametrize(
    "matrix",
    [np.array([[1, 0], [0, 1]])],
)
def test_unitary_matrix_inverse_(matrix: npt.NDArray[np.complex128]):
    unit = UnitaryMatrix(matrix)
    assert unit.is_equivalent(unit.inverse())


def test_symbolic_circuit_rename_preserves_matrices():
    angle = Symbol("angle")
    renamed = Symbol("renamed")
    template = QCircuit(
        [Rx(angle, 0), CustomGate(np.array([[1, 0], [0, exp(1j * angle)]]), [1])]
    )
    replacements: dict[Symbol, Symbol] = {angle: renamed}

    result = template.subs(replacements)
    assert template.variables() == {angle}
    assert result.variables() == {renamed}

    value = 0.7
    bound = result.subs({renamed: value})
    cosine, sine = cos(value / 2), sin(value / 2)
    expected_rx = np.array([[cosine, -1j * sine], [-1j * sine, cosine]])
    expected_phase = np.diag([1, np.exp(1j * value)])
    for gate, expected in zip(bound.gates, (expected_rx, expected_phase)):
        np.testing.assert_allclose(
            np.asarray(gate.to_canonical_matrix(), dtype=complex), expected
        )


def test_unitary_matrix_symbolic_rename_keeps_numeric_entries():
    angle, renamed = symbols("angle renamed")
    matrix = np.array([[exp(1j * angle), 0], [0, exp(1j * pi / 2)]])
    definition = UnitaryMatrix(matrix)

    result = definition.subs({angle: renamed})
    assert result.matrix[0, 0] == exp(1j * renamed)
    assert isinstance(result.matrix[1, 1], complex)
    result.matrix[0, 0] = 1
    assert definition.matrix[0, 0] == exp(1j * angle)


def test_unitary_matrix_rename_validates_mutated_matrix():
    angle, renamed = symbols("angle renamed")
    definition = UnitaryMatrix(np.array([[exp(1j * angle), 0], [0, 1]]))
    definition.matrix[1, 1] = 2

    with pytest.raises(ValueError, match="Matrices defining gates have to be unitary"):
        definition.subs({angle: renamed})


@pytest.mark.parametrize(
    "gate, matrix",
    [
        (
            SWAP(0, 1),
            np.array(
                [
                    [1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j],
                ]
            ),
        ),
        (
            SWAP(0, 2),
            np.array(
                [
                    [
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                    ],
                ]
            ),
        ),
        (
            CNOT(0, 1),
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0, 0.0],
                ]
            ),
        ),
        (
            CNOT(1, 0),
            np.array(
                [
                    [1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                ]
            ),
        ),
        (
            CNOT(0, 2),
            np.array(
                [
                    [
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                ]
            ),
        ),
        (
            CNOT(1, 2),
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0, 0.0],
                ]
            ),
        ),
        (
            TOF([0, 1], 2),
            np.array(
                [
                    [
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                ]
            ),
        ),
        (
            TOF([0, 2], 1),
            np.array(
                [
                    [
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                ]
            ),
        ),
        (
            CZ(0, 1),
            np.array(
                [
                    [1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, -1.0 + 0.0j],
                ]
            ),
        ),
        (
            CRk(2, 0, 1),
            np.array(
                [
                    [
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        6.123234e-17 + 1.0j,
                    ],
                ]
            ),
        ),
        (
            CRk(2, 1, 0),
            np.array(
                [
                    [
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        6.123234e-17 + 1.0j,
                    ],
                ]
            ),
        ),
        (
            CRk(2, 2, 0),
            np.array(
                [
                    [
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        6.123234e-17 + 1.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        1.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                    ],
                    [
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        0.000000e00 + 0.0j,
                        6.123234e-17 + 1.0j,
                    ],
                ]
            ),
        ),
        (
            CRk(3, 0, 2),
            np.array(
                [
                    [
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.70710678j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                    ],
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.70710678j,
                    ],
                ]
            ),
        ),
    ],
)
def test_gate_to_matrix(gate: Gate, matrix: npt.NDArray[np.complex128]):
    gate_matrix = UnitaryMatrix(gate.to_matrix())
    assert gate_matrix.is_equivalent(UnitaryMatrix(matrix))
