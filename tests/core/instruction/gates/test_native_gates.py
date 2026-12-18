from copy import deepcopy

import numpy as np
import pytest
from sympy import Abs, Expr, I, Pow, Rational, acos, asin, atan, pi, sqrt, symbols

from mpqp.core.circuit import QCircuit
from mpqp.core.languages import Language
from mpqp.gates import *
from mpqp.tools.generics import Matrix, classproperty
from mpqp.tools.maths import cos, exp, matrix_eq, sin
from tests._translation import (
    NATIVE_LANGUAGES,
    assert_gate_translation,
    assert_mimiq_gate_matrix,
    reference_unitary,
    translated_unitary,
)

theta: Expr
phi: Expr
k: Expr
theta, phi, k = symbols("θ φ k")

c, s, e = cos(theta), sin(theta), exp(1.0 * I * theta)
c2, s2, e2 = (
    cos(theta / 2),
    sin(theta / 2),
    exp(1.0 * I * theta / 2),
)
e_phi = exp(1.0 * I * phi)


@pytest.mark.parametrize(
    "angle, result_matrix",
    [
        (0, np.eye(2)),
        (np.pi, np.diag([1, -1])),
        (np.pi / 3, np.diag([1, 0.5 + 0.8660254j])),
        (theta, np.diag([1, e])),  # pyright: ignore
    ],
)
def test_P(angle: float, result_matrix: Matrix):
    assert matrix_eq(P(angle, 0).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "theta, phi, gamma, result_matrix",
    [
        (0, 0, 0, np.eye(2)),
        (0, 0, np.pi, np.diag([1, -1])),
        (0, np.pi, 0, np.diag([1, -1])),
        (np.pi, 0, 0, np.array([[0, -1], [1, 0]])),
        (
            2.75,
            1.23,
            3.08,
            np.array(
                [
                    [0.19454771 + 0.0j, 0.97903306 - 0.06037761j],
                    [0.32785147 + 0.92448072j, -0.07618831 - 0.1790088j],
                ]
            ),
        ),
        (
            theta,
            0,
            0,
            np.array(
                [
                    [c2, -1.0 * s2],
                    [1.0 * s2, 1.0 * c2],
                ]
            ),
        ),
    ],
)
def test_U(theta: float, phi: float, gamma: float, result_matrix: Matrix):
    assert matrix_eq(U(theta, phi, gamma, 0).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle, result_matrix",
    [
        (0, np.eye(2)),
        (np.pi, np.array([[0, -1j], [-1j, 0]])),
        (
            np.pi / 5,
            np.array(
                [
                    [0.95105652 + 0.0j, 0.0 - 0.30901699j],
                    [0.0 - 0.30901699j, 0.95105652 + 0.0j],
                ]
            ),
        ),
        (
            theta,
            np.array(
                [
                    [c2, -1j * s2],
                    [-1j * s2, c2],
                ]
            ),
        ),
    ],
)
def test_Rx(angle: float, result_matrix: Matrix):
    assert matrix_eq(Rx(angle, 0).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle, result_matrix",
    [
        (0, np.eye(2)),
        (np.pi, np.array([[0, -1], [1, 0]])),
        (
            np.pi / 5,
            np.array([[[0.95105652, -0.30901699], [0.30901699, 0.95105652]]]),
        ),
        (
            theta,
            np.array([[c2, -s2], [s2, c2]]),
        ),
    ],
)
def test_Ry(angle: float, result_matrix: Matrix):
    assert matrix_eq(Ry(angle, 0).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle, result_matrix",
    [
        (0, np.eye(2)),
        (np.pi, np.diag([-1j, 1j])),
        (np.pi / 5, np.diag([0.95105652 - 0.30901699j, 0.95105652 + 0.30901699j])),
        (theta, np.diag([1 / e2, e2])),  # pyright: ignore
    ],
)
def test_Rz(angle: float, result_matrix: Matrix):
    assert matrix_eq(Rz(angle, 0).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle, result_matrix",
    [
        (0, np.eye(4)),
        (
            np.pi,
            np.array(
                [
                    [0, 0, 0, -1j],
                    [0, 0, -1j, 0],
                    [0, -1j, 0, 0],
                    [-1j, 0, 0, 0],
                ]
            ),
        ),
        (
            theta,
            np.array(
                [
                    [c2, 0, 0, -1j * s2],
                    [0, c2, -1j * s2, 0],
                    [0, -1j * s2, c2, 0],
                    [-1j * s2, 0, 0, c2],
                ]
            ),
        ),
    ],
)
def test_Rxx(angle: float, result_matrix: Matrix):
    assert matrix_eq(Rxx(angle, 0, 1).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle, result_matrix",
    [
        (0, np.eye(4)),
        (
            np.pi,
            np.array(
                [
                    [0, 0, 0, 1j],
                    [0, 0, -1j, 0],
                    [0, -1j, 0, 0],
                    [1j, 0, 0, 0],
                ]
            ),
        ),
        (
            theta,
            np.array(
                [
                    [c2, 0, 0, 1j * s2],
                    [0, c2, -1j * s2, 0],
                    [0, -1j * s2, c2, 0],
                    [1j * s2, 0, 0, c2],
                ]
            ),
        ),
    ],
)
def test_Ryy(angle: float, result_matrix: Matrix):
    assert matrix_eq(Ryy(angle, 0, 1).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle, result_matrix",
    [
        (0, np.eye(4)),
        (np.pi, np.diag([-1j, 1j, 1j, -1j])),
        (
            np.pi / 3,
            np.diag(
                [
                    np.exp(-1j * np.pi / 6),
                    np.exp(1j * np.pi / 6),
                    np.exp(1j * np.pi / 6),
                    np.exp(-1j * np.pi / 6),
                ]
            ),
        ),
        (theta, np.diag([1 / e2, e2, e2, 1 / e2])),  # pyright: ignore
    ],
)
def test_Rzz(angle: float, result_matrix: Matrix):
    assert matrix_eq(Rzz(angle, 0, 1).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "theta, phi, result_matrix",
    [
        (0, 0, np.eye(2)),
        (np.pi, 0, np.array([[0, -1j], [-1j, 0]])),
        (np.pi, np.pi / 2, np.array([[0, -1], [1, 0]])),
        (
            theta,
            phi,
            np.array(
                [
                    [c2, -1j * s2 / e_phi],
                    [-1j * s2 * e_phi, c2],
                ]
            ),
        ),
    ],
)
def test_PRX(theta: float, phi: float, result_matrix: Matrix):
    assert matrix_eq(PRX(theta, phi, 0).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle_bin_pow, result_matrix",
    [
        (0, np.diag([1, 1])),
        (1, np.diag([1, -1])),
        (5, np.diag([1, np.exp(1j * np.pi / 2**4)])),
        (k, np.diag([1, exp(1.0 * 2 ** (1 - k) * I * pi)])),  # pyright: ignore
    ],
)
def test_Rk(angle_bin_pow: int, result_matrix: Matrix):
    assert matrix_eq(Rk(angle_bin_pow, 0).to_matrix(), result_matrix)


@pytest.mark.parametrize(
    "angle_bin_pow, result_matrix",
    [
        (0, np.diag([1, 1, 1, 1])),
        (1, np.diag([1, 1, 1, -1])),
        (5, np.diag([1, 1, 1, np.exp(1j * np.pi / 2**4)])),
        (k, np.diag([1, 1, 1, exp(1.0 * 2 ** (1 - k) * I * pi)])),  # pyright: ignore
    ],
)
def test_CRk(angle_bin_pow: int, result_matrix: Matrix):
    assert matrix_eq(CRk(angle_bin_pow, 0, 1).to_matrix(), result_matrix)


@pytest.fixture
def symbolic_circuits() -> list[tuple[QCircuit, dict[str, float], float]]:
    assumed_theta = symbols("assumed_theta", real=True)
    return [
        (
            QCircuit([Ry(2 * theta + phi, 0)]),
            {"θ": 0.2, "φ": 0.1},
            float(np.sin(0.25) ** 2),
        ),
        (
            QCircuit([Ry(theta, 0), Ry(theta, 0)]),
            {"θ": 0.2},
            float(np.sin(0.2) ** 2),
        ),
        (
            QCircuit([Ry(pi / 2, 0), Ry(theta, 0)]),
            {"θ": 0.2},
            float(np.sin((np.pi / 2 + 0.2) / 2) ** 2),
        ),
        (QCircuit([Ry(pi / 2, 0)]), {}, 0.5),
        (
            QCircuit([Ry(sin(theta), 0), Ry(theta, 0)]),
            {"θ": 0.2},
            float(np.sin((np.sin(0.2) + 0.2) / 2) ** 2),
        ),
        (
            QCircuit([Ry(assumed_theta, 0)]),
            {"assumed_theta": 0.2},
            float(np.sin(0.1) ** 2),
        ),
    ]


@pytest.mark.provider("qiskit")
def test_qiskit_symbolic_expressions(
    symbolic_circuits: list[tuple[QCircuit, dict[str, float], float]],
):
    from qiskit.quantum_info import Statevector

    for circuit, values, expected_probability in symbolic_circuits:
        translated = circuit.to_other_language(Language.QISKIT)
        assert {parameter.name for parameter in translated.parameters} == set(values)
        assert len(translated.parameters) == len(values)
        bound = translated.assign_parameters(
            {parameter: values[parameter.name] for parameter in translated.parameters}
        )
        assert Statevector(bound).probabilities()[1] == pytest.approx(
            expected_probability
        )
        assert len(translated.parameters) == len(values)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "angle, expected_angle",
    [
        (asin(theta), np.arcsin(-0.25)),
        (acos(theta), np.arccos(-0.25)),
        (atan(theta), np.arctan(-0.25)),
        (Abs(theta), 0.25),
    ],
)
def test_qiskit_symbolic_function_names(angle: Expr, expected_angle: float):
    translated = QCircuit([Ry(angle, 0)]).to_other_language(Language.QISKIT)
    bound = translated.assign_parameters({"θ": -0.25})
    assert float(bound.data[0].operation.params[0]) == pytest.approx(expected_angle)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "angle, expected_angle",
    [(sqrt(theta), 0.5), (Pow(theta, Rational(-1, 2)), 2.0)],
)
def test_qiskit_symbolic_square_roots(angle: Expr, expected_angle: float):
    translated = QCircuit([Ry(angle, 0)]).to_other_language(Language.QISKIT)
    bound = translated.assign_parameters({"θ": 0.25})
    assert float(bound.data[0].operation.params[0]) == pytest.approx(expected_angle)


@pytest.mark.provider("braket")
def test_braket_symbolic_expressions(
    symbolic_circuits: list[tuple[QCircuit, dict[str, float], float]],
):
    from braket.devices import LocalSimulator

    simulator = LocalSimulator()
    for circuit, values, expected_probability in symbolic_circuits:
        translated = circuit.to_other_language(Language.BRAKET)
        assert {str(parameter) for parameter in translated.parameters} == set(values)
        assert len(translated.parameters) == len(values)
        bound = translated.make_bound_circuit(
            values  # pyright: ignore[reportArgumentType]
        )
        result = simulator.run(
            bound.probability(), shots=0  # pyright: ignore[reportAttributeAccessIssue]
        ).result()
        assert result.values[0][  # pyright: ignore[reportAttributeAccessIssue]
            1
        ] == pytest.approx(expected_probability)
        assert len(translated.parameters) == len(values)


@pytest.mark.provider("cirq")
def test_cirq_symbolic_expressions(
    symbolic_circuits: list[tuple[QCircuit, dict[str, float], float]],
):
    import cirq

    simulator = cirq.Simulator(dtype=np.complex128)
    for circuit, values, expected_probability in symbolic_circuits:
        translated = circuit.to_other_language(Language.CIRQ)
        assert cirq.parameter_names(translated) == set(values)
        bound = cirq.resolve_parameters(
            translated, values  # pyright: ignore[reportArgumentType]
        )
        assert not cirq.is_parameterized(bound)
        result = simulator.simulate(bound)
        assert abs(result.final_state_vector[1]) ** 2 == pytest.approx(
            expected_probability
        )
        assert cirq.parameter_names(translated) == set(values)


NUMERIC_TRANSLATION_GATES = [
    X(0),
    Y(2),
    Z(1),
    H(0),
    S(1),
    S_dagger(2),
    T(0),
    P(0.3, 1),
    Rx(0.4, 2),
    Ry(-0.2, 0),
    Rz(0.8, 1),
    U(0.2, 0.4, -0.7, 0),
    Rk(3, 1),
    Rk_dagger(3, 1),
    CNOT(2, 0),
    CP(0.3, 2, 0),
    CZ(0, 2),
    SWAP(2, 0),
    TOF([2, 0], 1),
    Id(2),
    CRk(3, 2, 0),
    CRk_dagger(3, 0, 2),
]


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
@pytest.mark.parametrize('gate', NUMERIC_TRANSLATION_GATES)
def test_native_gate_translation_matches_matrix(gate: Gate, language: Language):
    assert_gate_translation(gate, language)


@pytest.mark.provider('mimiq')
@pytest.mark.parametrize('gate', NUMERIC_TRANSLATION_GATES)
def test_mimiq_native_gate_conversion_matches_canonical_matrix(gate: Gate):
    original = deepcopy(gate)
    assert_mimiq_gate_matrix(gate)
    assert gate == original


class InheritedH(H):
    pass


class InheritedXX(Rxx):
    pass


@pytest.mark.provider('mimiq')
@pytest.mark.parametrize(
    'gate, native_type',
    [(InheritedH(0), "GateH"), (InheritedXX(0.3, 2, 0), "GateRXX")],
)
def test_mimiq_inherited_gate_equivalence_keeps_native_operation(
    gate: Gate, native_type: str
):
    translated = QCircuit([gate]).to_other_language(Language.MIMIQ)
    assert type(next(iter(translated)).operation).__name__ == native_type
    np.testing.assert_allclose(
        translated_unitary(QCircuit([gate]), Language.MIMIQ),
        reference_unitary(QCircuit([gate])),
        atol=1e-12,
    )


@pytest.mark.provider('mimiq')
def test_mimiq_gate_equivalence_override_is_used_by_circuit_translation():
    import mimiqcircuits as mc
    from mimiqcircuits import Gate as MimiqGate

    lookups: list[bool] = []

    class NativeH(H):
        @classproperty
        def mimiq_gate(cls) -> type[MimiqGate]:
            lookups.append(True)
            return mc.GateH

    translated = QCircuit([NativeH(0)]).to_other_language(Language.MIMIQ)
    assert isinstance(next(iter(translated)).operation, mc.GateH)
    assert lookups


@pytest.mark.provider('mimiq')
@pytest.mark.parametrize(
    'gate, expected, value',
    [
        (Rx(theta, 0), Rx(0.37, 0), 0.37),
        (Rk(theta, 0), Rk(3, 0), 3),
        (Rk_dagger(theta, 0), Rk_dagger(3, 0), 3),
        (PRX(theta, -0.2, 0), PRX(0.37, -0.2, 0), 0.37),
        (U(theta, -0.2, 0.4, 0), U(0.37, -0.2, 0.4, 0), 0.37),
    ],
)
def test_mimiq_symbolic_gate_conversion_preserves_parameters(
    gate: Gate, expected: Gate, value: float
):
    import mimiqcircuits as mc

    translated = gate.to_other_language(Language.MIMIQ)
    assert isinstance(translated, mc.Gate)
    evaluated = translated.evaluate({theta: value})
    np.testing.assert_allclose(
        np.asarray(evaluated.matrix().tolist(), dtype=np.complex128),
        np.asarray(expected.to_canonical_matrix(), dtype=np.complex128),
        atol=1e-12,
    )


@pytest.mark.provider('mimiq')
def test_mimiq_symbolic_expressions(
    symbolic_circuits: list[tuple[QCircuit, dict[str, float], float]],
):
    from tests._translation import mimiq_circuit_unitary

    for circuit, values, expected_probability in symbolic_circuits:
        translated = circuit.to_other_language(Language.MIMIQ)
        variables = set(translated.listvars())
        assert {str(variable) for variable in variables} == set(values)
        bound = translated.evaluate(values)
        assert not bound.is_symbolic()
        assert abs(
            mimiq_circuit_unitary(bound, circuit.nb_qubits)[1, 0]
        ) ** 2 == pytest.approx(expected_probability)
        assert set(translated.listvars()) == variables


@pytest.mark.parametrize(
    'gate_type, pauli',
    [
        (Rxx, X(0).to_canonical_matrix()),
        (Ryy, Y(0).to_canonical_matrix()),
        (Rzz, Z(0).to_canonical_matrix()),
    ],
)
@pytest.mark.parametrize('targets', [[0, 2], [2, 0], [1, 3]])
def test_rotation_matrix_preserves_noncontiguous_qubit_order(
    gate_type: type[Rxx] | type[Ryy] | type[Rzz], pauli: Matrix, targets: list[int]
):
    angle = 0.37
    gate = gate_type(angle, targets[0], targets[1])
    expected = np.cos(angle / 2) * np.eye(8) - 1j * np.sin(angle / 2) * np.kron(
        pauli, np.kron(np.eye(2), pauli)
    )
    np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12, rtol=1e-12)
    product = np.eye(1)
    for qubit in range(5):
        product = np.kron(product, pauli if qubit in targets else np.eye(2))
    explicit = np.cos(angle / 2) * np.eye(32) - 1j * np.sin(angle / 2) * product
    np.testing.assert_allclose(gate.to_matrix(5), explicit, atol=1e-12, rtol=1e-12)


def test_rotation_matrix_rejects_width_equal_to_last_qubit_index():
    with pytest.raises(ValueError, match='at least 3'):
        Rxx(0.37, 0, 2).to_matrix(2)
