"""Check zero-shot VQA basis changes against explicit state amplitudes."""

from typing import Any

import numpy as np
import pytest
from sympy import Symbol

from mpqp import (
    AWSDevice,
    BasisMeasure,
    CircuitBinding,
    GOOGLEDevice,
    HadamardBasis,
    IBMDevice,
    QCircuit,
    QUANTINUUMDevice,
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
        pytest.param(
            QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
            marks=pytest.mark.provider("quantinuum"),
        ),
    ],
)
@pytest.mark.parametrize("shots", [0, 32])
@pytest.mark.parametrize("binding", [False, True])
def test_zero_shot_vqa_preserves_measurement_basis(
    monkeypatch: pytest.MonkeyPatch,
    device: AvailableDevice,
    shots: int,
    binding: bool,
) -> None:
    theta = Symbol("theta")
    measurement = BasisMeasure(shots=shots, basis=HadamardBasis())
    bare = QCircuit([X(0), Ry(theta, 0)])
    source = (
        CircuitBinding(bare, measurements=measurement)
        if binding
        else bare + QCircuit([measurement])
    )
    translations = []
    original = QCircuit.to_other_device

    def translate(self: QCircuit, *args: Any, **kwargs: Any) -> Any:
        translations.append(args[0])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(QCircuit, "to_other_device", translate)
    module = VQAModule(source, device)
    for angle in (0.0, 0.4, 0.0):
        result = module.evaluate([angle], shots=0 if shots else None)[0]
        cosine, sine = np.cos(angle / 2), np.sin(angle / 2)
        expected = np.array([cosine - sine, -sine - cosine]) / np.sqrt(2)
        np.testing.assert_allclose(result.amplitudes, expected, atol=1e-7)
    if isinstance(device, IBMDevice):
        assert translations == [device, device]
    assert measurement.shots == shots
    assert bare.variables() == {theta}
    assert len(bare.instructions) == 2
