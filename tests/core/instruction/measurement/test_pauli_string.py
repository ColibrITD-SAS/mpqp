from copy import deepcopy
from itertools import product
from numbers import Real
from operator import (
    add,
    iadd,
    imatmul,
    imul,
    itruediv,
    matmul,
    mul,
    neg,
    pos,
    sub,
    truediv,
)
from random import randint
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

from sympy import symbols

if TYPE_CHECKING:
    from qiskit.quantum_info import SparsePauliOp
    from braket.circuits.observables import I as Braket_I
    from braket.circuits.observables import Sum as BraketSum
    from braket.circuits.observables import X as Braket_X
    from braket.circuits.observables import Y as Braket_Y
    from braket.circuits.observables import Z as Braket_Z
    from cirq.devices.line_qubit import LineQubit
    from cirq.ops.identity import I as Cirq_I
    from cirq.ops.linear_combinations import PauliSum
    from cirq.ops.pauli_gates import X as Cirq_X
    from cirq.ops.pauli_gates import Y as Cirq_Y
    from cirq.ops.pauli_gates import Z as Cirq_Z
    from qat.core.wrappers.observable import Term

import numpy as np
import numpy.typing as npt
import pytest
from sympy import Basic, Expr

from mpqp import Language, pI, pX, pY, pZ
from mpqp.core.instruction.measurement.pauli_string import PauliString, PauliStringAtom
from mpqp.tools.maths import matrix_eq

Coef = Union[Real, float, Expr, Basic]

try:
    from qiskit.quantum_info import SparsePauliOp
except ImportError:
    pass
try:
    from braket.circuits.observables import I as Braket_I
    from braket.circuits.observables import Sum as BraketSum
    from braket.circuits.observables import X as Braket_X
    from braket.circuits.observables import Y as Braket_Y
    from braket.circuits.observables import Z as Braket_Z
except ImportError:
    pass
try:
    from cirq.devices.line_qubit import LineQubit
    from cirq.ops.identity import I as Cirq_I
    from cirq.ops.linear_combinations import PauliSum
    from cirq.ops.pauli_gates import X as Cirq_X
    from cirq.ops.pauli_gates import Y as Cirq_Y
    from cirq.ops.pauli_gates import Z as Cirq_Z

    a, b, c = LineQubit.range(3)
except ImportError:
    pass
try:
    from qat.core.wrappers.observable import Term
except ImportError:
    pass


def pauli_matrix_mapping():
    return [
        (pI, np.eye(2)),
        ((pI @ pI), np.eye(4)),
        ((pI + pI), (2 * np.eye(2))),
        ((pI + pI) @ pI, (2 * np.eye(4))),
        ((pX + pX), np.array([[0, 2.0], [2.0, 0]])),
        ((pX + pZ), np.array([[1.0, 1.0], [1.0, -1.0]])),
        ((2 * pI), (2 * np.eye(2))),
        ((symbols("a") * pI), (symbols("a") * np.eye(2))),
    ]


@pytest.mark.parametrize(
    "ps, matrix, op",
    (
        (ps, matrix, op)
        for (ps, matrix), op in product(
            pauli_matrix_mapping(), [mul, truediv, imul, itruediv]
        )
    ),
)
def test_scalar_bin_operation(
    ps: PauliString, matrix: npt.NDArray[np.complex128], op: Callable[[Any, Any], Any]
):
    a = randint(1, 9)
    ps_clean = deepcopy(ps)
    matrix_clean = deepcopy(matrix)
    assert matrix_eq(op(ps_clean, a).to_matrix(), op(matrix_clean, a))


@pytest.mark.parametrize(
    "ps, matrix, op",
    (
        (ps, matrix, op)
        for (ps, matrix), op in product(pauli_matrix_mapping(), [pos, neg])
    ),
)
def test_un_operation(
    ps: PauliString, matrix: npt.NDArray[np.complex128], op: Callable[[Any], Any]
):
    assert matrix_eq(op(ps).to_matrix(), op(matrix))


@pytest.mark.parametrize(
    "ps1, ps2, matrix1, matrix2, op",
    (
        (ps1, ps2, matrix1, matrix2, op)
        for (ps1, matrix1), (ps2, matrix2), op in product(
            pauli_matrix_mapping(), pauli_matrix_mapping(), [matmul, imatmul]
        )
    ),
)
def test_bin_operation(
    ps1: PauliString,
    ps2: PauliString,
    matrix1: npt.NDArray[np.complex128],
    matrix2: npt.NDArray[np.complex128],
    op: Callable[[Any, Any], Any],
):
    clean_ps1 = deepcopy(ps1)
    clean_matrix1 = deepcopy(matrix1)
    assert matrix_eq(op(clean_ps1, ps2).to_matrix(), np.kron(clean_matrix1, matrix2))


@pytest.mark.parametrize(
    "ps1, ps2, matrix1, matrix2, op",
    (
        (ps1, ps2, matrix1, matrix2, op)
        for (ps1, matrix1), (ps2, matrix2), op in product(
            pauli_matrix_mapping(), pauli_matrix_mapping(), [add, sub, iadd]
        )
    ),
)
def test_homogeneous_bin_operation(
    ps1: PauliString,
    ps2: PauliString,
    matrix1: npt.NDArray[np.complex128],
    matrix2: npt.NDArray[np.complex128],
    op: Callable[[Any, Any], Any],
):
    clean_ps1 = deepcopy(ps1)
    clean_matrix1 = deepcopy(matrix1)
    if clean_ps1.nb_qubits != ps2.nb_qubits:
        return
    if matrix2.dtype == object:
        clean_matrix1 = np.array(clean_matrix1, dtype=object)
    assert matrix_eq(op(clean_ps1, ps2).to_matrix(), op(clean_matrix1, matrix2))


@pytest.mark.parametrize(
    "init_ps, simplified_ps",
    [
        # Test cases with single terms
        (pI @ pI, pI @ pI),
        (2 * pI @ pI, 2 * pI @ pI),
        (-pI @ pI, -pI @ pI),
        (0 * pI @ pI, 0 * pI @ pI),
        # Test cases with multiple terms
        (pI @ pI + pI @ pI + pI @ pI, 3 * pI @ pI),
        (2 * pI @ pI + 3 * pI @ pI - 2 * pI @ pI, 3 * pI @ pI),
        (2 * pI @ pI - 3 * pI @ pI + pI @ pI, 0),
        (-pI @ pI + pI @ pI - pI @ pI, 0),
        (pI @ pI - 2 * pI @ pI + pI @ pI, pI @ pI),
        (2 * pI @ pI + pI @ pI - pI @ pI, 2 * pI @ pI),
        (pI @ pI + pI @ pI + pI @ pI, 3 * pI @ pI),
        (2 * pI @ pI + 3 * pI @ pI, 5 * pI @ pI),
        (pI @ pI - pI @ pI + pI @ pI, pI @ pI),
        # Test cases with cancellation
        (pI @ pI - pI @ pI, 0 * pI @ pI),
        (2 * pI @ pI - 2 * pI @ pI, 0 * pI @ pI),
        (-2 * pI @ pI + 2 * pI @ pI, 0 * pI @ pI),
        (pI @ pI + pI @ pI - 2 * pI @ pI, 0 * pI @ pI),
        # Test cases with mixed terms
        (pI @ pI - 2 * pI @ pI + 3 * pI @ pI, 2 * pI @ pI),
        (2 * pI @ pI + pI @ pI - pI @ pI, 2 * pI @ pI),
        (pI @ pI + pI @ pI + pI @ pI - 3 * pI @ pI, pI @ pI),
        # Test cases with combinations of different gates
        (pI @ pX + pX @ pX - pX @ pI, 2 * pX @ pX),
        (pY @ pZ + pZ @ pY - pZ @ pZ, pY @ pZ + pZ @ pY),
        (pI @ pX + pX @ pY - pY @ pX - pX @ pI, 0 * pI @ pI),
        (
            pI @ pX + pX @ pX - pX @ pY - pY @ pX + pY @ pY,
            pI @ pX - pX @ pY - pY @ pX + pY @ pY,
        ),
        (2 * pX @ pX - pX @ pY + pY @ pX - pX @ pX, pX @ pX - pX @ pY + pY @ pX),
        (pX @ pX + pX @ pY + pY @ pX - pX @ pX - pX @ pY - pY @ pX, 0 * pI @ pI),
        (
            2 * pX @ pX - 3 * pX @ pY + 2 * pY @ pX - pX @ pX,
            pX @ pX - 3 * pX @ pY + 2 * pY @ pX,
        ),
    ],
)
def test_simplify(init_ps: PauliString, simplified_ps: PauliString):
    simplified_ps = init_ps.simplify()
    assert simplified_ps == simplified_ps


@pytest.mark.parametrize(
    "init_ps, subs_dict, expected_ps",
    [
        # Basic substitution with numeric values
        (symbols("theta") * pI @ pX, {"theta": np.pi}, np.pi * pI @ pX),
        (symbols("k") * pX @ pY, {"k": 2}, 2 * pX @ pY),
        (symbols("a") * pY @ pZ, {"a": -1}, -pY @ pZ),
        # Multiple variable substitutions
        (
            symbols("theta") * pI @ pX + symbols("k") * pZ @ pY,
            {"theta": np.pi, "k": 1},
            np.pi * pI @ pX + pZ @ pY,
        ),
        (
            symbols("a") * pX @ pX + symbols("b") * pY @ pY,
            {"a": 0, "b": 3},
            3 * pY @ pY,
        ),
        # Removing symbolic values
        (symbols("theta") * pI @ pX, {"theta": np.pi}, np.pi * pI @ pX),
        (
            symbols("theta") * pX @ pY + symbols("phi") * pY @ pZ,
            {"theta": 1, "phi": 2},
            pX @ pY + 2 * pY @ pZ,
        ),
        # No substitutions (should remain the same)
        (symbols("theta") * pI @ pX, {}, symbols("theta") * pI @ pX),
    ],
)
def test_subs(
    init_ps: PauliString,
    subs_dict: dict[str, Union[float, int]],
    expected_ps: PauliString,
):
    result_ps = init_ps.subs(subs_dict)
    assert result_ps == expected_ps


def pauli_strings_in_all_languages() -> list[
    dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ]
]:
    from qiskit.quantum_info import SparsePauliOp

    return [
        {
            Language.CIRQ: lambda: Cirq_X(a)
            + Cirq_Y(b)  # pyright: ignore[reportOperatorIssue]
            + Cirq_Z(c),
            Language.BRAKET: lambda: Braket_X(0) @ Braket_I(1) @ Braket_I(2)
            + Braket_I(0) @ Braket_Y(1) @ Braket_I(2)
            + Braket_I(0) @ Braket_I(1) @ Braket_Z(2),
            Language.QISKIT: lambda: SparsePauliOp(["IIX", "IYI", "ZII"]),
            Language.MY_QLM: lambda: [
                Term(1, "X", [0]),
                Term(1, "Y", [1]),
                Term(1, "Z", [2]),
            ],
            None: lambda: pX @ pI @ pI + pI @ pY @ pI + pI @ pI @ pZ,
        },
        {
            Language.CIRQ: lambda: Cirq_X(a)
            * Cirq_Y(b)  # pyright: ignore[reportOperatorIssue]
            * Cirq_Z(c),
            Language.BRAKET: lambda: Braket_X(0) @ Braket_Y(1) @ Braket_Z(2),
            Language.QISKIT: lambda: SparsePauliOp(["ZYX"]),
            Language.MY_QLM: lambda: Term(1, "XYZ", [0, 1, 2]),
            None: lambda: pX @ pY @ pZ,
        },
        {
            Language.CIRQ: lambda: Cirq_I(a) + Cirq_Z(b) + Cirq_X(c),
            Language.BRAKET: lambda: Braket_I(0) @ Braket_I(1) @ Braket_I(2)
            + Braket_I(0) @ Braket_Z(1) @ Braket_I(2)
            + Braket_I(0) @ Braket_I(1) @ Braket_X(2),
            Language.QISKIT: lambda: SparsePauliOp(["III", "IZI", "XII"]),
            Language.MY_QLM: lambda: [
                Term(1, "I", [0]),
                Term(1, "Z", [1]),
                Term(1, "X", [2]),
            ],
            None: lambda: pI @ pI @ pI + pI @ pZ @ pI + pI @ pI @ pX,
        },
        {
            Language.CIRQ: lambda: Cirq_Y(a)
            * Cirq_Z(b)  # pyright: ignore[reportOperatorIssue]
            * Cirq_X(c),
            Language.BRAKET: lambda: Braket_Y(0) @ Braket_Z(1) @ Braket_X(2),
            Language.QISKIT: lambda: SparsePauliOp(["XZY"]),
            Language.MY_QLM: lambda: Term(1, "YZX", [0, 1, 2]),
            None: lambda: pY @ pZ @ pX,
        },
        {
            Language.CIRQ: lambda: Cirq_Z(a)
            * Cirq_Y(b)  # pyright: ignore[reportOperatorIssue]
            + Cirq_X(c),
            Language.BRAKET: lambda: Braket_Z(0) @ Braket_Y(1) @ Braket_I(2)
            + Braket_I(0) @ Braket_I(1) @ Braket_X(2),
            Language.QISKIT: lambda: SparsePauliOp(["IYZ", "XII"]),
            Language.MY_QLM: lambda: [Term(1, "ZY", [0, 1]), Term(1, "X", [2])],
            None: lambda: pZ @ pY @ pI + pI @ pI @ pX,
        },
        {
            Language.CIRQ: lambda: Cirq_X(a) + Cirq_I(b) * Cirq_Y(c),
            Language.BRAKET: lambda: Braket_X(0) @ Braket_I(1) @ Braket_I(2)
            + Braket_I(0) @ Braket_I(1) @ Braket_Y(2),
            Language.QISKIT: lambda: SparsePauliOp(["IIX", "YII"]),
            Language.MY_QLM: lambda: [Term(1, "X", [0]), Term(1, "Y", [2])],
            None: lambda: pX @ pI @ pI + pI @ pI @ pY,
        },
        {
            Language.CIRQ: lambda: Cirq_I(a) * Cirq_X(b) + Cirq_Y(c),
            Language.BRAKET: lambda: Braket_I(0) @ Braket_X(1) @ Braket_I(2)
            + Braket_I(0) @ Braket_I(1) @ Braket_Y(2),
            Language.QISKIT: lambda: SparsePauliOp(["IXI", "YII"]),
            Language.MY_QLM: lambda: [Term(1, "X", [1]), Term(1, "Y", [2])],
            None: lambda: pI @ pX @ pI + pI @ pI @ pY,
        },
        {
            Language.CIRQ: lambda: 2 * Cirq_X(a)  # pyright: ignore[reportOperatorIssue]
            + 3 * Cirq_Y(b)  # pyright: ignore[reportOperatorIssue]
            + 4 * Cirq_Z(c),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: 2
            * Braket_X(0)  # pyright: ignore[reportOperatorIssue]
            @ Braket_I(1)
            @ Braket_I(2)
            + 3
            * Braket_I(0)  # pyright: ignore[reportOperatorIssue]
            @ Braket_Y(1)
            @ Braket_I(2)
            + 4
            * Braket_I(0)  # pyright: ignore[reportOperatorIssue]
            @ Braket_I(1)
            @ Braket_Z(2),
            Language.QISKIT: lambda: SparsePauliOp(
                ["IIX", "IYI", "ZII"], coeffs=np.array([2, 3, 4])
            ),
            Language.MY_QLM: lambda: [
                Term(2, "X", [0]),
                Term(3, "Y", [1]),
                Term(4, "Z", [2]),
            ],
            None: lambda: 2 * pX @ pI @ pI + 3 * pI @ pY @ pI + 4 * pI @ pI @ pZ,
        },
        {
            Language.CIRQ: lambda: -Cirq_X(a)  # pyright: ignore[reportOperatorIssue]
            * (1.5 * Cirq_Y(b))  # pyright: ignore[reportOperatorIssue]
            * (0.5 * Cirq_Z(c)),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: (
                -1 * Braket_X(0)
            )  # pyright: ignore[reportOperatorIssue]
            @ (1.5 * Braket_Y(1))  # pyright: ignore[reportOperatorIssue]
            @ (0.5 * Braket_Z(2)),  # pyright: ignore[reportOperatorIssue]
            Language.QISKIT: lambda: SparsePauliOp(
                ["ZYX"], coeffs=np.array([-1 * 1.5 * 0.5])
            ),
            Language.MY_QLM: lambda: Term(-0.75, "XYZ", [0, 1, 2]),
            None: lambda: -pX @ (1.5 * pY) @ (0.5 * pZ),
        },
        {
            Language.CIRQ: lambda: 0.5
            * Cirq_Z(a)  # pyright: ignore[reportOperatorIssue]
            * 0.5
            * Cirq_Y(b)
            + 2 * Cirq_X(c),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: (
                0.5 * Braket_Z(0)
            )  # pyright: ignore[reportOperatorIssue]
            @ (0.5 * Braket_Y(1))  # pyright: ignore[reportOperatorIssue]
            @ Braket_I(2)
            + Braket_I(0)
            @ Braket_I(1)
            @ (2 * Braket_X(2)),  # pyright: ignore[reportOperatorIssue]
            Language.QISKIT: lambda: SparsePauliOp(
                ["IYZ", "XII"], coeffs=np.array([0.5 * 0.5, 2])
            ),
            Language.MY_QLM: lambda: [Term(0.25, "ZY", [0, 1]), Term(2, "X", [2])],
            None: lambda: ((0.5 * pZ) @ (0.5 * pY) @ pI) + (2 * pI @ pI @ pX),
        },
        {
            Language.CIRQ: lambda: 1.5
            * Cirq_X(a)  # pyright: ignore[reportOperatorIssue]
            + Cirq_I(b) * -2.5 * Cirq_Y(c),
            Language.BRAKET: lambda: 1.5
            * Braket_X(0)  # pyright: ignore[reportOperatorIssue]
            @ Braket_I(1)
            @ Braket_I(2)
            + Braket_I(0)
            @ Braket_I(1)
            @ (-2.5 * Braket_Y(2)),  # pyright: ignore[reportOperatorIssue]
            Language.QISKIT: lambda: SparsePauliOp(
                ["IIX", "YII"], coeffs=np.array([1.5, -2.5])
            ),
            Language.MY_QLM: lambda: [Term(1.5, "X", [0]), Term(-2.5, "Y", [2])],
            None: lambda: (1.5 * pX @ pI @ pI) + (pI @ pI @ (-2.5 * pY)),
        },
        {
            Language.CIRQ: lambda: 0.25 * Cirq_I(a) * 4 * Cirq_X(b)
            + 3 * Cirq_Y(c),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: (
                0.25 * Braket_I(0)
            )  # pyright: ignore[reportOperatorIssue]
            @ (4 * Braket_X(1))  # pyright: ignore[reportOperatorIssue]
            @ Braket_I(2)
            + Braket_I(0)
            @ Braket_I(1)
            @ (3 * Braket_Y(2)),  # pyright: ignore[reportOperatorIssue]
            Language.QISKIT: lambda: SparsePauliOp(
                ["IXI", "YII"], coeffs=np.array([0.25 * 4, 3])
            ),
            Language.MY_QLM: lambda: [Term(4 * 0.25, "X", [1]), Term(3, "Y", [2])],
            None: lambda: ((0.25 * pI) @ (4 * pX) @ pI) + (pI @ pI @ (3 * pY)),
        },
        {
            Language.CIRQ: lambda: Cirq_I(a),
            Language.BRAKET: lambda: Braket_I(0),
            Language.QISKIT: lambda: SparsePauliOp(["I"]),
            Language.MY_QLM: lambda: Term(1, "I", [0]),
            None: lambda: pI,
        },
        {
            Language.CIRQ: lambda: Cirq_X(a),
            Language.BRAKET: lambda: Braket_X(0),
            Language.QISKIT: lambda: SparsePauliOp(["X"]),
            Language.MY_QLM: lambda: Term(1, "X", [0]),
            None: lambda: pX,
        },
        {
            Language.CIRQ: lambda: Cirq_Z(a),
            Language.BRAKET: lambda: Braket_Z(0),
            Language.QISKIT: lambda: SparsePauliOp(["Z"]),
            Language.MY_QLM: lambda: Term(1, "Z", [0]),
            None: lambda: pZ,
        },
        {
            Language.CIRQ: lambda: Cirq_Y(a),
            Language.BRAKET: lambda: Braket_Y(0),
            Language.QISKIT: lambda: SparsePauliOp(["Y"]),
            Language.MY_QLM: lambda: Term(1, "Y", [0]),
            None: lambda: pY,
        },
        {
            Language.CIRQ: lambda: 1 * Cirq_I(b),
            Language.BRAKET: lambda: Braket_I(0) @ Braket_I(1),
            Language.QISKIT: lambda: SparsePauliOp(["II"]),
            Language.MY_QLM: lambda: Term(1, "II", [0, 1]),
            None: lambda: pI @ pI,
        },
        {
            Language.CIRQ: lambda: 1
            * Cirq_X(b),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: Braket_I(0) @ Braket_X(1),
            Language.QISKIT: lambda: SparsePauliOp(["XI"]),
            Language.MY_QLM: lambda: Term(1, "X", [1]),
            None: lambda: pI @ pX,
        },
        {
            Language.CIRQ: lambda: 1
            * Cirq_Z(b),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: Braket_I(0) @ Braket_Z(1),
            Language.QISKIT: lambda: SparsePauliOp(["ZI"]),
            Language.MY_QLM: lambda: Term(1, "Z", [1]),
            None: lambda: pI @ pZ,
        },
        {
            Language.CIRQ: lambda: 1
            * Cirq_Y(b),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: Braket_I(0) @ Braket_Y(1),
            Language.QISKIT: lambda: SparsePauliOp(["YI"]),
            Language.MY_QLM: lambda: Term(1, "Y", [1]),
            None: lambda: pI @ pY,
        },
        {
            Language.CIRQ: lambda: 1 * Cirq_I(a) + 1 * Cirq_I(a),
            Language.BRAKET: lambda: Braket_I(0) + Braket_I(0),
            Language.QISKIT: lambda: SparsePauliOp(["I", "I"]),
            Language.MY_QLM: lambda: [Term(1, "I", [0]), Term(1, "I", [0])],
            None: lambda: pI + pI,
        },
        {
            Language.CIRQ: lambda: 1 * Cirq_I(a)
            + 1 * Cirq_X(a),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: Braket_I(0) + Braket_X(0),
            Language.QISKIT: lambda: SparsePauliOp(["I", "X"]),
            Language.MY_QLM: lambda: [Term(1, "I", [0]), Term(1, "X", [0])],
            None: lambda: pI + pX,
        },
        {
            Language.CIRQ: lambda: 1 * Cirq_X(a)  # pyright: ignore[reportOperatorIssue]
            + 1 * Cirq_Z(a),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: Braket_Z(0) + Braket_X(0),
            Language.QISKIT: lambda: SparsePauliOp(["Z", "X"]),
            Language.MY_QLM: lambda: [Term(1, "Z", [0]), Term(1, "X", [0])],
            None: lambda: pZ + pX,
        },
        {
            Language.CIRQ: lambda: 1 * Cirq_Y(a)  # pyright: ignore[reportOperatorIssue]
            + 1 * Cirq_Z(a),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: Braket_Y(0) + Braket_Z(0),
            Language.QISKIT: lambda: SparsePauliOp(["Y", "Z"]),
            Language.MY_QLM: lambda: [Term(1, "Y", [0]), Term(1, "Z", [0])],
            None: lambda: pY + pZ,
        },
        {
            Language.CIRQ: lambda: 1 * Cirq_X(a)  # pyright: ignore[reportOperatorIssue]
            + 1 * Cirq_Y(a),  # pyright: ignore[reportOperatorIssue]
            Language.BRAKET: lambda: Braket_X(0) + Braket_Y(0),
            Language.QISKIT: lambda: SparsePauliOp(["X", "Y"]),
            Language.MY_QLM: lambda: [Term(1, "X", [0]), Term(1, "Y", [0])],
            None: lambda: pX + pY,
        },
    ]


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_from_other_language_cirq(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(
            pauli_strings[Language.CIRQ](),
            pauli_strings[
                None
            ]().nb_qubits,  # pyright: ignore[reportAttributeAccessIssue]
        )
        == pauli_strings[None]()
    )


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_from_other_language_braket(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(pauli_strings[Language.BRAKET]())
        == pauli_strings[None]()
    )


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_from_other_language_qiskit(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(pauli_strings[Language.QISKIT]())
        == pauli_strings[None]()
    )


@pytest.mark.provider("myqlm")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_from_other_language_my_qlm(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(pauli_strings[Language.MY_QLM]())
        == pauli_strings[None]()
    )


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_other_language_cirq(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        pauli_strings[
            None
        ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue]
            Language.CIRQ
        )
        == pauli_strings[Language.CIRQ]()
    )


@pytest.mark.provider("cirq")
def test_cirq_symbolic_monomial():
    from cirq.ops.pauli_string import PauliString as CirqPauliString

    from mpqp.core.instruction.measurement.pauli_string import PauliStringMonomial

    x = symbols("x")
    result = PauliStringMonomial(x, [pX, pI, pZ]).to_other_language(Language.CIRQ)
    assert not isinstance(result, list)
    assert isinstance(result, CirqPauliString)
    assert result.coefficient == x
    assert dict(result) == {LineQubit(0): Cirq_X, LineQubit(2): Cirq_Z}


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_other_language_braket(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        pauli_strings[
            None
        ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue, reportOperatorIssue]
            Language.BRAKET
        )
        == pauli_strings[Language.BRAKET]()
    )


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_other_language_qiskit(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        pauli_strings[
            None
        ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue]
            Language.QISKIT
        )
        == pauli_strings[Language.QISKIT]()
    )


@pytest.mark.provider("myqlm")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_other_language_my_qlm(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        pauli_strings[
            None
        ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue]
            Language.MY_QLM
        )
        == pauli_strings[Language.MY_QLM]()
    )


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_from_other_language_cirq(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(
            pauli_strings[
                None
            ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue]
                Language.CIRQ
            ),
            pauli_strings[
                None
            ]().nb_qubits,  # pyright: ignore[reportAttributeAccessIssue]
        )
        == pauli_strings[None]()
    )


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_from_other_language_braket(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(
            pauli_strings[
                None
            ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue]
                Language.BRAKET
            ),
            pauli_strings[
                None
            ]().nb_qubits,  # pyright: ignore[reportAttributeAccessIssue]
        )
        == pauli_strings[None]()
    )


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_from_other_language_qiskit(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(
            pauli_strings[
                None
            ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue]
                Language.QISKIT
            ),
            pauli_strings[
                None
            ]().nb_qubits,  # pyright: ignore[reportAttributeAccessIssue]
        )
        == pauli_strings[None]()
    )


@pytest.mark.provider("myqlm")
@pytest.mark.parametrize(
    "pauli_strings",
    pauli_strings_in_all_languages(),
)
def test_to_from_other_language_my_qlm(
    pauli_strings: dict[
        Optional[Language],
        "Callable[[], Union[PauliSum, BraketSum, SparsePauliOp, Term, PauliString]]",
    ],
):
    assert (
        PauliString.from_other_language(
            pauli_strings[
                None
            ]().to_other_language(  # pyright: ignore[reportAttributeAccessIssue]
                Language.MY_QLM
            ),
            pauli_strings[
                None
            ]().nb_qubits,  # pyright: ignore[reportAttributeAccessIssue]
        )
        == pauli_strings[None]()
    )


@pytest.mark.parametrize(
    "input_str, subs_dict, expected_str",
    [
        ("2*XZ", None, 2 * pX @ pZ),
        ("theta*IX", {}, symbols("theta") * pI @ pX),
        ("theta*IX", {"theta": 2}, 2 * pI @ pX),
        ("k*XY", {"k": 2}, 2 * pX @ pY),
        ("theta*IX + k*ZY", {"theta": 7, "k": 1}, 7 * pI @ pX + pZ @ pY),
        ("-a*YZ", {"a": -1}, pY @ pZ),
        ("o2*XZ + YI - 3*ZZ", {"o": 3}, 6 * pX @ pZ + pY @ pI - 3 * pZ @ pZ),
        (
            "o*2*XZ + YI - 3o*ZZ",
            None,
            symbols("o") * 2 * pX @ pZ + pY @ pI - 3 * symbols("o") * pZ @ pZ,
        ),
    ],
)
def test_pauli_string_from_str(
    input_str: str, subs_dict: Optional[dict[str, Coef]], expected_str: PauliString
):
    assert PauliString.from_str(input_str, subs_dict) == expected_str


@pytest.mark.parametrize(
    "prefix, atom, postfix, expected_ps",
    [
        (3, pX, None, pI @ pI @ pI @ pX),
        (0, pY, 2, pY @ pI @ pI),
        (2, pZ, 1, pI @ pI @ pZ @ pI),
        (0, pI, 1, pI @ pI),
        (0, pX, 0, pX),
    ],
)
def test_pauli_monomial_from_atom(
    prefix: int, atom: PauliStringAtom, postfix: Optional[int], expected_ps: PauliString
):
    result = atom(prefix) if postfix is None else atom(prefix, postfix)
    assert result == expected_ps


@pytest.mark.parametrize(
    ("ps", "targets", "expected"),
    [
        (pX @ pY, [1, 0], pY @ pX),
        (pX @ pI @ pZ, [1, 0, 2], pI @ pX @ pZ),
        (pX @ pY @ pZ, [2, 0, 1], pY @ pZ @ pX),
    ],
)
def test_rearrange(ps: PauliString, targets: list[int], expected: PauliString):
    assert ps.rearrange(targets) == expected


@pytest.mark.skip(reason="to be solved in another branch")
@pytest.mark.parametrize("scalar", [np.int64(2), np.float32(2.0), 2, 2.0])
def test_inplace_ops_accept_numpy_scalars(scalar: Any):
    monomial = 4 * pX @ pZ
    monomial /= scalar
    assert monomial.coef == 2.0

    atom = pX
    atom *= scalar
    assert atom.coef == 2.0


def test_inplace_division_accepts_symbolic_coefficients():
    a = symbols("a")
    monomial = 4 * pX @ pZ
    monomial /= a
    assert monomial.coef == 4 / a
