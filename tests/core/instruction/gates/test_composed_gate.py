import numpy as np
import pytest

from mpqp.core.circuit import QCircuit
from mpqp.core.instruction.gates.gate_decomposition import (
    resolve_composed_gate,
    resolve_gate,
)
from mpqp.core.languages import Language
from mpqp.gates import *
from mpqp.tools.errors import UnsupportedGateError
from mpqp.tools.generics import classproperty
from mpqp.tools.maths import matrix_eq
from tests._translation import (
    NATIVE_LANGUAGES,
    assert_gate_translation,
    assert_mimiq_gate_matrix,
    reference_unitary,
    translated_unitary,
)

COMPOSED_GATES = [
    Rxx(np.pi / 2, 0, 1),
    Rzz(np.pi / 2, 0, 1),
    Ryy(np.pi / 2, 0, 1),
    PRX(np.pi / 3, 1, 0),
]


@pytest.mark.parametrize(
    "gate ,language",
    [
        pytest.param(
            Rxx(np.pi / 2, 0, 1),
            Language.QISKIT,
            marks=pytest.mark.provider("qiskit"),
        ),
        pytest.param(
            Ryy(np.pi / 2, 0, 1),
            Language.QISKIT,
            marks=pytest.mark.provider("qiskit"),
        ),
        pytest.param(
            Rzz(np.pi / 2, 0, 1),
            Language.BRAKET,
            marks=pytest.mark.provider("braket"),
        ),
        pytest.param(
            PRX(np.pi / 3, 1, 0),
            Language.BRAKET,
            marks=pytest.mark.provider("braket"),
        ),
    ],
)
def test_composedgate_compatible(gate: Gate, language: Language) -> None:
    translated = QCircuit([gate]).to_other_language(language)
    assert translated is not None


@pytest.mark.parametrize(
    "gate,gate_set,expected",
    [
        (PRX(1.0, 0.5, 0), {Rx, Rz}, [Rz, Rx, Rz]),
        (Rzz(1.0, 0, 1), {CNOT, Rz}, [CNOT, Rz, CNOT]),
    ],
)
def test_composed_gate_is_decomposed(
    gate: Gate,
    gate_set: set[type[Gate]],
    expected: list[type[Gate]],
) -> None:
    resolved = resolve_gate(gate, gate_set)

    assert [type(item) for item in resolved] == expected


@pytest.mark.parametrize(
    "language, provider, gate_set_getter, gate, native_gates",
    [
        pytest.param(
            Language.QISKIT,
            "qiskit",
            "get_qiskit_gate_set",
            Rxx(np.pi / 2, 0, 1),
            {Rx},
            marks=pytest.mark.provider("qiskit"),
        ),
        pytest.param(
            Language.QISKIT,
            "qiskit",
            "get_qiskit_gate_set",
            Ryy(np.pi / 2, 0, 1),
            {Rx, Rz},
            marks=pytest.mark.provider("qiskit"),
        ),
        pytest.param(
            Language.BRAKET,
            "braket",
            "get_braket_gate_set",
            Rzz(np.pi / 2, 0, 1),
            {Rz},
            marks=pytest.mark.provider("braket"),
        ),
        pytest.param(
            Language.CIRQ,
            "cirq",
            "get_cirq_gate_set",
            PRX(np.pi / 3, 1, 0),
            {Rx},
            marks=pytest.mark.provider("cirq"),
        ),
    ],
)
def test_composedgate_not_compatible_with_provider(
    monkeypatch: pytest.MonkeyPatch,
    language: Language,
    provider: str,
    gate_set_getter: str,
    gate: Gate,
    native_gates: set[type[Gate]],
) -> None:
    monkeypatch.setattr(
        f"mpqp.translation.{provider}.{gate_set_getter}",
        lambda: native_gates,
    )

    with pytest.raises(ValueError):
        QCircuit([gate]).to_other_language(language)


def define_parameters():
    provider_by_language = {
        Language.QISKIT: "qiskit",
        Language.BRAKET: "braket",
        Language.CIRQ: "cirq",
        Language.MY_QLM: "myqlm",
    }
    return [
        pytest.param(
            gate,
            language,
            marks=(
                pytest.mark.provider(provider_by_language[language])
                if language in provider_by_language
                else ()
            ),
        )
        for gate in COMPOSED_GATES
        for language in [
            Language.QISKIT,
            Language.BRAKET,
            Language.CIRQ,
            Language.MY_QLM,
            Language.QASM2,
            Language.QASM3,
        ]
    ]


@pytest.mark.parametrize(
    "gate, language",
    define_parameters(),
)
def test_composedgate_translation_no_decomposition(gate: Gate, language: Language):
    c = QCircuit()
    c.add(gate)
    translated = c.to_other_language(language)
    c_re = QCircuit().from_other_language(translated)
    assert matrix_eq(c_re.to_matrix(), c.to_matrix())


@pytest.mark.parametrize(
    "gate, language",
    define_parameters(),
)
def test_composedgate_translation_decomposition(gate: Gate, language: Language):
    c = QCircuit()
    c.add(gate)
    translated = c.to_other_language(language)
    c_re = QCircuit().from_other_language(translated)
    assert matrix_eq(c_re.to_matrix(), c.to_matrix(), 1e-5, 1e-5)


@pytest.mark.provider("cirq")
@pytest.mark.parametrize("gate_type", [Rxx, Ryy, Rzz])
@pytest.mark.parametrize(
    "angle, global_shift", [(np.pi / 2, -0.5), (0.37, -0.5), (-0.6, 0.25)]
)
def test_cirq_rotation_import_preserves_phase(
    gate_type: type[Rxx] | type[Ryy] | type[Rzz],
    angle: float,
    global_shift: float,
):
    import cirq

    qubits = cirq.LineQubit.range(3)
    source = cirq.Circuit(
        cirq.H(qubits[0]),
        cirq.MatrixGate(cirq.unitary(cirq.S))(qubits[1]),
        gate_type.cirq_gate(exponent=angle / np.pi, global_shift=global_shift)(
            qubits[2], qubits[0]
        ),
        cirq.global_phase_operation(np.exp(0.23j)),
        cirq.CNOT(qubits[1], qubits[2]),
    )
    original = source.copy()

    restored = QCircuit().from_other_language(source)

    assert matrix_eq(restored.to_matrix(), source.unitary(qubit_order=qubits))
    assert gate_type(angle, 2, 0) in restored.instructions
    assert source == original


@pytest.mark.parametrize(
    "gate",
    COMPOSED_GATES,
)
def test_composedgates_decomposition(gate: ComposedGate):
    c = QCircuit(gate.decompose())
    assert matrix_eq(c.to_matrix(), gate.to_matrix())


@pytest.mark.parametrize(
    "gate, qasm",
    [
        (
            PRX(1.0, 0.5, 2)
            .to_other_language(Language.QASM2)
            .splitlines(),  # pyright: ignore[reportAttributeAccessIssue]
            [
                "rz(-0.5) q[2];",
                "rx(1.0) q[2];",
                "rz(0.5) q[2];",
            ],
        )
    ],
)
def test_prx_qasm2_translation_matches_decomposition(gate: Gate, qasm: list[str]):
    assert gate == qasm


@pytest.mark.parametrize("gate", [Rxx(np.pi / 2, 0, 1)])
def test_composedgates_error(gate: Gate):
    with pytest.raises(
        UnsupportedGateError,
        match=r"Rxx cannot be represented.*Missing gates: CNOT",
    ):
        resolve_composed_gate(gate, {Rx})


FORWARD_TRANSLATION_GATES = [
    PRX(0.3, -0.5, 2),
    Rxx(0.3, 2, 0),
    Ryy(0.7, 0, 2),
    Rzz(-0.6, 2, 1),
]


@pytest.mark.parametrize('language', NATIVE_LANGUAGES)
@pytest.mark.parametrize('gate', FORWARD_TRANSLATION_GATES)
def test_composed_gate_forward_translation(gate: Gate, language: Language):
    assert_gate_translation(gate, language)


@pytest.mark.provider('mimiq')
@pytest.mark.parametrize('gate', FORWARD_TRANSLATION_GATES)
def test_mimiq_composed_gate_direct_conversion(gate: Gate):
    assert_mimiq_gate_matrix(gate)


@pytest.mark.provider('mimiq')
def test_composed_gate_without_native_equivalence_is_decomposed():
    import mimiqcircuits as mc
    from mimiqcircuits import Gate as MimiqGate

    class DecomposedXX(Rxx):
        @classproperty
        def mimiq_gate(cls) -> type[MimiqGate]:
            raise NotImplementedError

    gate = DecomposedXX(0.37, 2, 0)
    circuit = QCircuit([gate])
    translated = circuit.to_other_language(Language.MIMIQ)
    assert not any(isinstance(item.operation, mc.GateRXX) for item in translated)
    np.testing.assert_allclose(
        translated_unitary(circuit, Language.MIMIQ),
        reference_unitary(circuit),
        atol=1e-12,
    )
