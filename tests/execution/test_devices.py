import pytest

from mpqp import (
    CZ,
    PRX,
    QCircuit,
    Rx,
    Rxx,
    Ryy,
    Rz,
    Rzz,
)
from mpqp.execution.devices import (
    ATOSDevice,
    AvailableDevice,
    AWSDevice,
    GOOGLEDevice,
    IBMDevice,
    MIMIQDevice,
    QUANTINUUMDevice,
)


def test_from_arn():
    arn = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
    assert AWSDevice.from_arn(arn) == AWSDevice.BRAKET_SV1_SIMULATOR


@pytest.mark.parametrize(
    ("device", "circuit", "expected_instructions"),
    [
        pytest.param(
            AWSDevice.AQT_IBEX_Q1,
            QCircuit([PRX(0.1, 0.2, 0), Rxx(0.3, 0, 1), Rz(0.4, 0)]),
            ["PRx", "XX", "Rz"],
            id="aqt",
        ),
        pytest.param(
            AWSDevice.IQM_GARNET,
            QCircuit([PRX(0.1, 0.2, 0), CZ(0, 1)]),
            ["PRx", "CZ"],
            id="iqm",
        ),
        pytest.param(
            AWSDevice.IONQ_FORTE_1,
            QCircuit([Rzz(0.1, 0, 1)]),
            ["ZZ"],
            id="ionq",
        ),
        pytest.param(
            AWSDevice.RIGETTI_ANKAA_3,
            QCircuit([Rx(0.1, 0), Rz(0.2, 0)]),
            ["Rx", "Rz"],
            id="rigetti",
        ),
    ],
)
@pytest.mark.provider("braket")
def test_native_gates_are_preserved_during_translation(
    device: AWSDevice,
    circuit: QCircuit,
    expected_instructions: list[str],
):
    translated = circuit.to_other_device(device, native_gate_set=True)

    assert [
        instruction.operator.name for instruction in translated.instructions
    ] == expected_instructions


@pytest.mark.provider("braket")
def test_iqm_translation_preserves_qubit_indices():
    circuit = QCircuit([PRX(0.1, 0.2, 0), CZ(0, 2)])

    translated = circuit.to_other_device(AWSDevice.IQM_GARNET)

    assert circuit.instructions[0].targets == [0]
    controlled_gate = circuit.instructions[1]
    assert isinstance(controlled_gate, CZ)
    assert controlled_gate.controls == [0]
    assert controlled_gate.targets == [2]

    translated_cz = translated.instructions[-1]
    assert translated_cz.operator.name == "CZ"
    assert [int(qubit) for qubit in translated_cz.target] == [0, 2]


@pytest.mark.provider("braket")
def test_iqm_translation_preserves_supported_rotation_gates():
    circuit = QCircuit(
        [
            Rxx(0.1, 0, 1),
            Ryy(0.2, 0, 1),
            Rzz(0.3, 0, 1),
        ]
    )

    translated = circuit.to_other_device(AWSDevice.IQM_GARNET)

    assert [instruction.operator.name for instruction in translated.instructions] == [
        "XX",
        "YY",
        "ZZ",
    ]


@pytest.mark.provider("braket")
def test_iqm_translation_decomposes_prx():
    circuit = QCircuit([PRX(0.1, 0.2, 0)])

    translated = circuit.to_other_device(AWSDevice.IQM_GARNET)

    assert [instruction.operator.name for instruction in translated.instructions] == [
        "Rz",
        "Rx",
        "Rz",
    ]


@pytest.mark.parametrize(
    'device, observable, noisy',
    [
        (IBMDevice.AER_SIMULATOR, True, True),
        (GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, True, True),
        (AWSDevice.BRAKET_LOCAL_SIMULATOR, True, True),
        (ATOSDevice.MYQLM_PYLINALG, True, False),
        (QUANTINUUMDevice.TKET_QULACS_SIMULATOR, True, False),
        (MIMIQDevice.LOCAL_STATEVECTOR, False, False),
    ],
)
def test_local_simulator_capabilities(
    device: AvailableDevice, observable: bool, noisy: bool
):
    assert not device.is_remote()
    assert device.supports_state_vector()
    assert device.supports_samples()
    assert device.supports_observable() == observable
    assert device.is_noisy_simulator() == noisy
