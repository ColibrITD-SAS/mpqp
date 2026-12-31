import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mpqp import (
    CNOT,
    CZ,
    SWAP,
    BasisMeasure,
    ExpectationMeasure,
    GOOGLEDevice,
    H,
    Observable,
    QCircuit,
    Rx,
    Ry,
    S,
    T,
    run,
)
from mpqp.measures import pI, pX, pZ
from mpqp.tools.errors import DeviceJobIncompatibleError
from mpqp.translation.qasm.qasm_to_cirq import qasm2_to_cirq_Circuit

if TYPE_CHECKING:
    from cirq.circuits.circuit import Circuit


@pytest.mark.provider("cirq")
def test_processor_observables_after_routing_swaps():
    angles = [0.4, 1.2, 2.6]
    measure = ExpectationMeasure(
        [Observable(pZ @ pI @ pI), Observable(pI @ pZ @ pI), Observable(pI @ pI @ pZ)],
        shots=4096,
    )
    circuit = QCircuit(
        [Rx(angle, i) for i, angle in enumerate(angles)]
        + [CZ(0, 1), CZ(1, 2), CZ(2, 0), measure]
    )
    values = run(circuit, GOOGLEDevice.PROCESSOR_WEBER).expectation_values
    assert isinstance(values, dict)
    np.testing.assert_allclose(
        [values[f"observable_{i}"] for i in range(3)], np.cos(angles), atol=0.08
    )


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "device", [GOOGLEDevice.PROCESSOR_WEBER, GOOGLEDevice.PROCESSOR_RAINBOW]
)
@pytest.mark.parametrize("optimize", [True, False])
def test_processor_observable_order(device: GOOGLEDevice, optimize: bool):
    angles = [0.4, 1.2]
    measure = ExpectationMeasure(
        [Observable(pZ @ pI), Observable(pI @ pZ)],
        shots=4096,
        optimize_measurement=optimize,
    )
    circuit = QCircuit([Rx(angles[0], 0), Rx(angles[1], 1), CZ(0, 1), measure])
    values = run(circuit, device).expectation_values
    assert isinstance(values, dict)
    np.testing.assert_allclose(
        [values["observable_0"], values["observable_1"]], np.cos(angles), atol=0.08
    )


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "device", [GOOGLEDevice.PROCESSOR_WEBER, GOOGLEDevice.PROCESSOR_RAINBOW]
)
def test_processor_requires_shots(device: GOOGLEDevice):
    assert device.supports_observable()
    assert not device.supports_observable_ideal()
    circuit = QCircuit([Rx(0.4, 0), ExpectationMeasure(Observable(pZ), shots=0)])
    with pytest.raises(DeviceJobIncompatibleError):
        run(circuit, device)


@pytest.mark.provider("cirq")
def test_cirq_ideal_observable():
    device = GOOGLEDevice.CIRQ_LOCAL_SIMULATOR
    assert device.supports_observable_ideal()
    circuit = QCircuit([Rx(0.4, 0), ExpectationMeasure(Observable(pZ), shots=0)])
    assert run(circuit, device).expectation_values == pytest.approx(np.cos(0.4))


@pytest.mark.provider("cirq")
@pytest.mark.parametrize(
    "circuit",
    [
        # SAMPLE JOB
        QCircuit(
            [
                T(0),
                CNOT(0, 1),
                Ry(np.pi / 2, 2),
                S(1),
                CZ(2, 1),
                SWAP(2, 0),
                BasisMeasure(list(range(3)), shots=2000),
            ]
        ),
        # STATEVECTOR JOB
        QCircuit(
            [
                T(0),
                CNOT(0, 1),
                Ry(np.pi / 2, 2),
                S(1),
                CZ(2, 1),
                SWAP(2, 0),
                BasisMeasure(list(range(3)), shots=0),
            ]
        ),
        # OBSERVABLE JOB
        QCircuit(
            [
                H(0),
                Rx(1.76, 1),
                ExpectationMeasure(
                    observable=Observable(
                        np.array(
                            [
                                [0.63, 0.5, 1, 1],
                                [0.5, 0.82, 1, 1],
                                [1, 1, 1, 0.33],
                                [1, 1, 0.33, 0.3],
                            ],
                        )
                    ),
                    targets=[0, 1],
                    shots=1000,
                ),
            ]
        ),
    ],
)
def test_running_local_cirq(circuit: QCircuit):
    run(circuit, GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)


@pytest.mark.provider("cirq")
def remote_google_ionq_observable_binds_job_ids():
    circuit = QCircuit(
        [
            H(0),
            ExpectationMeasure(
                Observable(pX + pZ),
                shots=1,
                optimize_measurement=True,
            ),
        ]
    )

    result = run(circuit, GOOGLEDevice.IONQ_SIMULATOR)

    assert isinstance(result.job.id, list)
    assert len(result.job.id) == 2
    assert all(isinstance(job_id, str) and job_id for job_id in result.job.id)


@pytest.fixture
def list_cirq() -> list[tuple["Circuit", str]]:
    from cirq.circuits.circuit import Circuit
    from cirq.ops.common_gates import CNOT as CirqCNOT
    from cirq.ops.identity import I as CirqI
    from cirq.ops.measure_util import measure
    from cirq.ops.named_qubit import NamedQubit
    from cirq.ops.pauli_gates import X as CirqX

    return [
        (
            Circuit(
                CirqI(NamedQubit("q_0")),
                CirqI(NamedQubit("q_1")),
                CirqX(NamedQubit("q_0")),
                CirqCNOT(NamedQubit("q_0"), NamedQubit("q_1")),
                measure(NamedQubit("q_1"), key="c_1"),
                measure(NamedQubit("q_0"), key="c_0"),
            ),
            "all",
        )
    ]


@pytest.mark.provider("cirq")
def test_qasm2_to_cirq_Circuit(list_cirq: list[tuple[QCircuit, str]]):
    # 3M-TODO test everything
    for circuit, qasm_filename in list_cirq:
        with open(
            f"tests/core/test_circuit/{qasm_filename}.qasm2",
            "r",
            encoding="utf-8",
        ) as f:
            assert qasm2_to_cirq_Circuit(f.read()) == circuit


if "--long-costly" in sys.argv:
    test_remote_google_ionq_observable_binds_job_ids = (
        remote_google_ionq_observable_binds_job_ids
    )
