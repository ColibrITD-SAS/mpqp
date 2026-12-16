"""Local execution devices shared by provider-independent tests."""

from collections.abc import Callable

import pytest

from mpqp import (
    ATOSDevice,
    AWSDevice,
    GOOGLEDevice,
    IBMDevice,
    MIMIQDevice,
    QUANTINUUMDevice,
)
from mpqp.execution.devices import AvailableDevice


LOCAL_DEVICE_TYPES = {
    'qiskit': IBMDevice,
    'cirq': GOOGLEDevice,
    'braket': AWSDevice,
    'myqlm': ATOSDevice,
    'quantinuum': QUANTINUUMDevice,
    'mimiq': MIMIQDevice,
}


def local_devices(capability: Callable[[AvailableDevice], bool]):
    """Select every local device supporting a contract, retaining provider marks."""
    return [
        pytest.param(
            device,
            id=f'{provider}-{device.name.lower()}',
            marks=pytest.mark.provider(provider),
        )
        for provider, device_type in LOCAL_DEVICE_TYPES.items()
        for device in device_type
        if not device.is_remote() and capability(device)
    ]


STATE_VECTOR_DEVICES = local_devices(lambda device: device.supports_state_vector())
SAMPLING_DEVICES = local_devices(lambda device: device.supports_samples())
# Restricted Aer simulators cannot execute the arbitrary gates in these cases.
UNIVERSAL_SAMPLING_DEVICES = local_devices(
    lambda device: device.supports_samples()
    and (not isinstance(device, IBMDevice) or not device.has_reduced_gate_set())
)


LOCAL_SIMULATORS = [
    pytest.param(
        IBMDevice.AER_SIMULATOR, id='qiskit', marks=pytest.mark.provider('qiskit')
    ),
    pytest.param(
        GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, id='cirq', marks=pytest.mark.provider('cirq')
    ),
    pytest.param(
        AWSDevice.BRAKET_LOCAL_SIMULATOR,
        id='braket',
        marks=pytest.mark.provider('braket'),
    ),
    pytest.param(
        ATOSDevice.MYQLM_PYLINALG, id='myqlm', marks=pytest.mark.provider('myqlm')
    ),
    pytest.param(
        QUANTINUUMDevice.TKET_QULACS_SIMULATOR,
        id='quantinuum',
        marks=pytest.mark.provider('quantinuum'),
    ),
    pytest.param(
        MIMIQDevice.LOCAL_STATEVECTOR, id='mimiq', marks=pytest.mark.provider('mimiq')
    ),
]
