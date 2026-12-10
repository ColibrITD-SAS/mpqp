import numpy as np
import pytest
from sympy import Symbol

from mpqp import (
    AWSDevice,
    BasisMeasure,
    CircuitBinding,
    GOOGLEDevice,
    IBMDevice,
    QCircuit,
    run,
)
from mpqp.execution.devices import AvailableDevice
from mpqp.execution.vqa.vqa import VQAModule
from mpqp.gates import Ry
from mpqp.noise import AmplitudeDamping, NoiseModel

theta = Symbol("theta")


@pytest.fixture(
    params=[
        pytest.param(IBMDevice.AER_SIMULATOR, marks=pytest.mark.provider("qiskit")),
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ]
)
def device(request: pytest.FixtureRequest) -> AvailableDevice:
    return request.param


@pytest.mark.parametrize("integrated_measurement", [False, True])
@pytest.mark.parametrize("noise_on_inner_binding", [False, True])
def test_nested_binding_noise(
    device: AvailableDevice, integrated_measurement: bool, noise_on_inner_binding: bool
) -> None:
    circuit = QCircuit([Ry(theta, 0)])
    measurement = BasisMeasure([0], shots=64)
    if integrated_measurement:
        circuit.add(measurement)
    noises: list[NoiseModel] = [AmplitudeDamping(1.0, targets=[0], gates=[Ry])]
    inner = CircuitBinding(
        circuit,
        measurements=None if integrated_measurement else measurement,
        noises=noises if noise_on_inner_binding else None,
    )
    binding = CircuitBinding(inner, noises=None if noise_on_inner_binding else noises)
    bound = CircuitBinding(binding, values=[{theta: np.pi}, {theta: 0}])

    assert [result.counts for result in run(bound, device)] == [[64, 0], [64, 0]]
    results = VQAModule(binding, device).evaluate_batch([[np.pi], [0]])
    assert [result.counts for (result,) in results] == [[64, 0], [64, 0]]
    assert circuit.noises == []


def test_vqa_preserves_circuit_specific_noise(device: AvailableDevice) -> None:
    clean = QCircuit([Ry(theta, 0), BasisMeasure([0], shots=64)])
    noisy = QCircuit(
        [Ry(theta, 0), BasisMeasure([0], shots=64), AmplitudeDamping(1.0, gates=[Ry])]
    )
    results = VQAModule([clean, noisy, clean], device).evaluate_batch([[np.pi], [0]])
    assert [[result.counts for result in row] for row in results] == [
        [[0, 64], [64, 0], [0, 64]],
        [[64, 0], [64, 0], [64, 0]],
    ]
    assert len(noisy.noises) == 1
