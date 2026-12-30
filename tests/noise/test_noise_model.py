from itertools import product

import numpy as np
import pytest

from mpqp import (
    CNOT,
    SWAP,
    BasisMeasure,
    Gate,
    H,
    IBMDevice,
    Language,
    QCircuit,
    X,
    Z,
    run,
)
from mpqp.core.instruction.gates.native_gates import NativeGate
from mpqp.execution.providers.ibm import generate_qiskit_noise_model
from mpqp.noise import AmplitudeDamping, BitFlip, Depolarizing, NoiseModel, PhaseDamping
from mpqp.tools.theoretical_simulation import theoretical_probs


def test_depolarizing_valid_params():
    noise = Depolarizing(0.1, [0])
    assert noise.prob == 0.1


@pytest.mark.parametrize(
    "args, error",
    [
        (
            (-0.1, [0], 1),
            "Invalid probability: -0.1 but should have been between 0 and 1.",
        ),
        (
            (1.5, [0], 1),
            "Invalid probability: 1.5 but should have been between 0 and 1.",
        ),
        (
            (0.1, [0], 2),
            "Number of target qubits 1 should be higher than the dimension 2.",
        ),
        (
            (0.1, [0], 0),
            "Dimension of a multi-dimensional NoiseModel must be strictly greater"
            " than 1, but got 0 instead.",
        ),
    ],
)
def test_depolarizing_wrong_params(args: tuple[float, list[int], int], error: str):
    with pytest.raises(ValueError, match=error):
        Depolarizing(*args)


@pytest.fixture
def noise():
    return Depolarizing(0.3, [0])


@pytest.mark.provider("braket")
def test_depolarizing_braket_export(noise: NoiseModel):
    from braket.circuits.noises import Depolarizing as BraketDepolarizing

    braket_noise = noise.to_other_language(Language.BRAKET)
    assert isinstance(braket_noise, BraketDepolarizing)
    assert braket_noise.probability == 0.3
    assert braket_noise.qubit_count == 1


@pytest.mark.provider("myqlm")
def test_depolarizing_qlm_export(noise: NoiseModel):
    from qat.quops.quantum_channels import QuantumChannelKraus

    qlm_noise = noise.to_other_language(Language.MY_QLM)
    assert isinstance(qlm_noise, QuantumChannelKraus)


@pytest.fixture
def circuit():
    return QCircuit([H(0), CNOT(0, 1), SWAP(1, 2), Z(2)])


@pytest.mark.parametrize(
    "prob, targets, dimension, gates, expected_noisy_gates",
    [
        (0.3, None, 1, None, ["cx", "z", "swap", "h"]),
        (0.3, [0, 1, 2], 1, None, ["cx", "z", "swap", "h"]),
        (0.3, None, 1, [H, Z], ["z", "h"]),
        (0.3, [0, 1, 2], 1, [H, Z], ["z", "h"]),
        (0.3, [0, 1], 1, None, ["noisy_identity_0", "cx", "h"]),
        (0.3, [0, 1], 1, [H, Z], ["h"]),
        (0.3, None, 2, None, ["swap", "cx"]),
        (0.3, [0, 1, 2], 2, None, ["swap", "cx"]),
        (0.3, None, 2, [CNOT, SWAP], ["swap", "cx"]),
        (0.3, [0, 1, 2], 2, [CNOT, SWAP], ["swap", "cx"]),
        (0.3, [0, 1], 2, None, ["cx"]),
        (0.3, [1, 2], 2, None, ["swap"]),
    ],
)
def test_depolarizing_qiskit_export(
    circuit: QCircuit,
    prob: float,
    targets: list[int],
    dimension: int,
    gates: list[type[NativeGate]],
    expected_noisy_gates: list[str],
):
    from qiskit_aer.noise import NoiseModel as Qiskit_NoiseModel
    from qiskit_aer.noise.errors.standard_errors import depolarizing_error

    noise = Depolarizing(prob=prob, targets=targets, dimension=dimension, gates=gates)

    assert isinstance(circuit, QCircuit)
    circuit.add(noise)

    qiskit_error = noise.to_other_language(Language.QISKIT)
    nb_paulis = 4**dimension
    expected_error = depolarizing_error(prob * nb_paulis / (nb_paulis - 1), dimension)

    qiskit_noise_model, _ = generate_qiskit_noise_model(circuit)
    noisy_instructions = qiskit_noise_model.noise_instructions

    assert qiskit_error == expected_error
    assert isinstance(qiskit_noise_model, Qiskit_NoiseModel)
    assert sorted(noisy_instructions) == sorted(expected_noisy_gates)


@pytest.mark.parametrize(
    "prob, targets, gates, expected_noisy_gates",
    [
        (0.3, None, None, ["h", "z", "swap", "cx"]),
        (0.3, [0, 1, 2], None, ["h", "z", "swap", "cx"]),
        (0.3, None, [H, CNOT, SWAP, Z], ["h", "z", "swap", "cx"]),
        (0.3, [0, 1, 2], [CNOT, SWAP], ["cx", "swap"]),
        (0.3, [0, 1], None, ["h", "noisy_identity_0", "cx"]),
        (0.3, [0, 1], [H, CNOT, SWAP], ["h", "noisy_identity_0", "cx"]),
    ],
)
def test_bitflip_qiskit_export(
    circuit: QCircuit,
    prob: float,
    targets: list[int],
    gates: list[type[NativeGate]],
    expected_noisy_gates: list[str],
):
    from qiskit_aer.noise import NoiseModel as Qiskit_NoiseModel
    from qiskit_aer.noise.errors.standard_errors import pauli_error

    noise = BitFlip(prob=prob, targets=targets, gates=gates)

    assert isinstance(circuit, QCircuit)
    circuit.add(noise)

    qiskit_error = noise.to_other_language(Language.QISKIT)
    expected_error = pauli_error([("X", prob), ("I", 1 - prob)])

    qiskit_noise_model, _ = generate_qiskit_noise_model(circuit)
    noisy_instructions = qiskit_noise_model.noise_instructions

    assert qiskit_error == expected_error
    assert isinstance(qiskit_noise_model, Qiskit_NoiseModel)
    assert sorted(noisy_instructions) == sorted(expected_noisy_gates)


@pytest.mark.parametrize(
    "gamma, prob, targets, gates, expected_noisy_gates",
    [
        (0.3, 1.0, None, None, ["h", "z", "swap", "cx"]),
        (0.3, 0.1, [0, 1, 2], None, ["h", "z", "swap", "cx"]),
        (0.3, 0.1, None, [H, CNOT, SWAP, Z], ["h", "z", "swap", "cx"]),
        (0.3, 0.1, [0, 1, 2], [CNOT, SWAP], ["cx", "swap"]),
        (0.3, 0.1, [0, 1], None, ["h", "noisy_identity_0", "cx"]),
        (0.3, 0.1, [0, 1], [H, CNOT, SWAP], ["h", "noisy_identity_0", "cx"]),
    ],
)
def test_amplitudedamping_qiskit_export(
    circuit: QCircuit,
    gamma: float,
    prob: float,
    targets: list[int],
    gates: list[type[NativeGate]],
    expected_noisy_gates: list[str],
):
    from qiskit_aer.noise import NoiseModel as Qiskit_NoiseModel
    from qiskit_aer.noise.errors.standard_errors import amplitude_damping_error

    noise = AmplitudeDamping(gamma=gamma, prob=prob, targets=targets, gates=gates)

    assert isinstance(circuit, QCircuit)
    circuit.add(noise)

    qiskit_error = noise.to_other_language(Language.QISKIT)
    expected_error = amplitude_damping_error(
        gamma, 1 - prob  # pyright: ignore[reportArgumentType]
    )

    qiskit_noise_model, _ = generate_qiskit_noise_model(circuit)
    noisy_instructions = qiskit_noise_model.noise_instructions

    assert qiskit_error == expected_error
    assert isinstance(qiskit_noise_model, Qiskit_NoiseModel)
    assert sorted(noisy_instructions) == sorted(expected_noisy_gates)


@pytest.mark.parametrize(
    "gamma, targets, gates, expected_noisy_gates",
    [
        (0.3, None, None, ["h", "z", "swap", "cx"]),
        (0.3, [0, 1, 2], None, ["h", "z", "swap", "cx"]),
        (0.3, None, [H, CNOT, SWAP, Z], ["h", "z", "swap", "cx"]),
        (0.3, [0, 1, 2], [CNOT, SWAP], ["cx", "swap"]),
        (0.3, [0, 1], None, ["h", "noisy_identity_0", "cx"]),
        (0.3, [0, 1], [H, CNOT, SWAP], ["h", "noisy_identity_0", "cx"]),
    ],
)
def test_phasedamping_qiskit_export(
    circuit: QCircuit,
    gamma: float,
    targets: list[int],
    gates: list[type[NativeGate]],
    expected_noisy_gates: list[str],
):
    from qiskit_aer.noise import NoiseModel as Qiskit_NoiseModel
    from qiskit_aer.noise.errors.standard_errors import phase_damping_error

    noise = PhaseDamping(gamma=gamma, targets=targets, gates=gates)

    assert isinstance(circuit, QCircuit)
    circuit.add(noise)

    qiskit_error = noise.to_other_language(Language.QISKIT)
    expected_error = phase_damping_error(gamma)

    qiskit_noise_model, _ = generate_qiskit_noise_model(circuit)
    noisy_instructions = qiskit_noise_model.noise_instructions

    assert qiskit_error == expected_error
    assert isinstance(qiskit_noise_model, Qiskit_NoiseModel)
    assert sorted(noisy_instructions) == sorted(expected_noisy_gates)


def _expected_depolarizing_superop(prob: float, dimension: int):
    """With probability ``prob``, one of the non-identity Pauli errors happens,
    all of them being equally likely."""
    from qiskit.quantum_info import Pauli, SuperOp

    paulis = ["".join(label) for label in product("IXYZ", repeat=dimension)]
    return sum(
        (
            (1 - prob if set(label) == {"I"} else prob / (4**dimension - 1))
            * SuperOp(Pauli(label)).data
            for label in paulis
        ),
        start=np.zeros((4**dimension, 4**dimension), dtype=np.complex128),
    )


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("prob", [0.0, 0.01, 0.3, 0.75])
@pytest.mark.parametrize("dimension", [1, 2])
def test_depolarizing_qiskit_channel(prob: float, dimension: int):
    noise = Depolarizing(prob, list(range(dimension)), dimension=dimension)
    qiskit_noise = noise.to_other_language(Language.QISKIT)
    np.testing.assert_allclose(
        qiskit_noise.to_quantumchannel().data,  # pyright: ignore[reportAttributeAccessIssue]
        _expected_depolarizing_superop(prob, dimension),
        atol=1e-12,
    )


@pytest.mark.parametrize("prob", [0.0, 0.01, 0.3, 0.75])
def test_depolarizing_theoretical_probs(prob: float):
    # after an X gate, only the X and Y errors flip the qubit back
    probs = theoretical_probs(QCircuit([X(0), Depolarizing(prob)]))
    np.testing.assert_allclose(probs, [2 * prob / 3, 1 - 2 * prob / 3], atol=1e-6)


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "gates, noise, expected",
    [
        ([X(0)], Depolarizing(0.3, gates=[X]), [0.2, 0.8]),
        (
            # each of the 4 results gets the 4 Paulis that flip the same qubits
            [CNOT(0, 1)],
            Depolarizing(0.3, [0, 1], dimension=2, gates=[CNOT]),
            [0.76, 0.08, 0.08, 0.08],
        ),
    ],
)
def test_depolarizing_qiskit_execution(
    gates: list[Gate], noise: Depolarizing, expected: list[float]
):
    shots = 100_000
    circuit = QCircuit([*gates, noise, BasisMeasure(shots=shots)])
    result = run(circuit, IBMDevice.AER_SIMULATOR)
    # 5 standard deviations
    tolerance = 5 * np.sqrt(np.array(expected) * (1 - np.array(expected)) / shots)
    assert np.all(np.abs(result.probabilities - np.array(expected)) < tolerance)
