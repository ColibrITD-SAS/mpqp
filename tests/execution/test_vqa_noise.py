"""Check VQA noise through local provider execution."""

from copy import deepcopy

import numpy as np
import pytest
from sympy import Symbol

from mpqp import (
    AWSDevice,
    BasisMeasure,
    BitFlip,
    CircuitBinding,
    GOOGLEDevice,
    IBMDevice,
    QCircuit,
    Ry,
    VQAModule,
    X,
)
from mpqp.execution.devices import AvailableDevice


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(IBMDevice.AER_SIMULATOR, marks=pytest.mark.provider("qiskit")),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
    ],
)
@pytest.mark.parametrize("source_kind", ["circuit", "binding", "nested"])
def test_vqa_preserves_noise(device: AvailableDevice, source_kind: str) -> None:
    theta = Symbol("theta")
    bare = QCircuit([X(0), Ry(theta, 0)])
    noise = BitFlip(0.5, gates=[X])
    measurement = BasisMeasure(shots=1024)
    source: QCircuit | CircuitBinding
    if source_kind == "circuit":
        source = bare + QCircuit([noise, measurement])
    else:
        source = CircuitBinding(bare, measurements=measurement, noises=[noise])
        if source_kind == "nested":
            source = CircuitBinding(source)
    original = deepcopy(source)

    module = VQAModule(source, device)
    # A 50% bit flip after X produces the maximally mixed state. A subsequent
    # unitary rotation leaves both measurement probabilities equal to one half.
    for angle in (0.0, 0.6, 0.0):
        result = module.evaluate([angle])[0]
        np.testing.assert_allclose(result.probabilities, [0.5, 0.5], atol=0.08)
    assert repr(source) == repr(original)


@pytest.mark.provider("braket")
def test_vqa_keeps_different_noise_models_in_input_order() -> None:
    theta = Symbol("theta")
    circuits = [
        QCircuit(
            [
                X(0),
                Ry(theta, 0),
                BitFlip(probability, gates=[X]),
                BasisMeasure(shots=1024),
            ]
        )
        for probability in (0.0, 0.5, 0.0)
    ]
    module = VQAModule(circuits, AWSDevice.BRAKET_LOCAL_SIMULATOR)
    results = module.evaluate([0.0])
    assert [result.probabilities[1] for result in results] == pytest.approx(
        [1.0, 0.5, 1.0], abs=0.08
    )
