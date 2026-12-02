"""Offline execution against the native Exaqt simulator."""

import json
import os
import subprocess
from pathlib import Path
import sys
from copy import deepcopy
from numbers import Complex
from typing import cast
from unittest.mock import Mock
import numpy as np
import pytest
from sympy import Symbol, symbols
from mpqp import (
    CNOT,
    TOF,
    BasisMeasure,
    BatchResult,
    BindingMode,
    CircuitBinding,
    CustomControlledGate,
    CustomGate,
    Depolarizing,
    ExpectationMeasure,
    H,
    HadamardBasis,
    JobStatus,
    MIMIQDevice,
    Observable,
    QCircuit,
    Rxx,
    Ry,
    S,
    X,
    run,
    submit,
)
from mpqp.execution.providers.providers_params import MimiqParams, QiskitParams
from mpqp.tools.errors import DeviceJobIncompatibleError, RemoteExecutionError

pytest.importorskip('exaqt')
pytestmark = pytest.mark.provider('mimiq')
DEVICE = MIMIQDevice.LOCAL_STATEVECTOR


@pytest.fixture(autouse=True)
def no_cloud(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        'mimiqcircuits.MimiqConnection',
        Mock(side_effect=AssertionError('Local execution contacted the cloud.')),
    )


@pytest.mark.parametrize(
    'circuit, indices, amplitudes',
    [
        (QCircuit([X(0)], nb_qubits=3), [4], [1]),
        (QCircuit([X(2)], nb_qubits=3), [1], [1]),
        (QCircuit([X(2), CNOT(2, 0)], nb_qubits=3), [5], [1]),
        (QCircuit([X(0), X(2), TOF([2, 0], 1)]), [7], [1]),
        (
            QCircuit([H(0), S(0)], nb_qubits=3),
            [0, 4],
            [1 / np.sqrt(2), 1j / np.sqrt(2)],
        ),
        (
            QCircuit([Rxx(0.37, 2, 0)], nb_qubits=3),
            [0, 5],
            [np.cos(0.37 / 2), -1j * np.sin(0.37 / 2)],
        ),
        (
            QCircuit(
                [
                    CustomGate(
                        np.asarray(
                            np.kron([[0, 1], [1, 0]], H(0).to_canonical_matrix()),
                            dtype=np.complex128,
                        ),
                        [2, 0],
                    )
                ],
                nb_qubits=3,
            ),
            [1, 5],
            [1 / np.sqrt(2), 1 / np.sqrt(2)],
        ),
        (
            QCircuit([X(0), X(2), CustomControlledGate([2, 0], Ry(np.pi, 1))]),
            [7],
            [1],
        ),
        (QCircuit(3), [0], [1]),
    ],
)
def test_mimiq_local_statevector_order_and_phase(
    circuit: QCircuit, indices: list[int], amplitudes: list[complex]
):
    original = deepcopy(circuit)
    circuit.input_g_phase = 0.23
    original.input_g_phase = 0.23
    expected = np.zeros(2**circuit.nb_qubits, dtype=np.complex128)
    expected[indices] = np.asarray(amplitudes) * np.exp(0.23j)

    result = run(circuit, DEVICE)

    np.testing.assert_allclose(result.amplitudes, expected, atol=1e-12)
    assert result.amplitudes.dtype == np.complex128
    assert result.job.status == JobStatus.DONE
    assert result.job.id is None
    assert circuit == original


@pytest.mark.parametrize(
    'targets, c_targets, expected',
    [
        ([2, 0], None, '01'),
        ([2, 0], [3, 1], '01'),
        ([0, 2], [3, 1], '10'),
        ([2], [4], '0'),
    ],
)
def test_mimiq_local_partial_and_reordered_sampling(
    targets: list[int], c_targets: list[int] | None, expected: str
):
    circuit = QCircuit(
        [X(0), BasisMeasure(targets, c_targets=c_targets, shots=32)], nb_qubits=3
    )
    original = deepcopy(circuit)

    result = run(circuit, DEVICE, provider_params=MimiqParams(seed=0))

    assert [(sample.bin_str, sample.count) for sample in result.samples] == [
        (expected, 32)
    ]
    assert result.shots == 32
    assert result.job.status == JobStatus.DONE
    assert circuit == original


def test_mimiq_local_sampling_basis_change():
    circuit = QCircuit(
        [H(2), H(0), BasisMeasure([2, 0], shots=32, basis=HadamardBasis())],
        nb_qubits=3,
    )
    original = deepcopy(circuit)
    result = run(circuit, DEVICE, provider_params=MimiqParams(seed=0))
    assert [(sample.bin_str, sample.count) for sample in result.samples] == [('00', 32)]
    assert circuit == original


def test_mimiq_local_zero_shots_returns_full_statevector():
    circuit = QCircuit([X(0), BasisMeasure([2], shots=0)], nb_qubits=3)
    result = run(circuit, DEVICE)
    expected = np.zeros(8, dtype=np.complex128)
    expected[4] = 1
    np.testing.assert_allclose(result.amplitudes, expected, atol=1e-12)
    assert result.shots == 0


def test_mimiq_local_zero_shots_applies_basis_change():
    circuit = QCircuit(
        [H(2), H(0), BasisMeasure([2, 0], shots=0, basis=HadamardBasis())],
        nb_qubits=3,
    )
    expected = np.zeros(8, dtype=np.complex128)
    expected[[0, 2]] = 1 / np.sqrt(2)
    np.testing.assert_allclose(run(circuit, DEVICE).amplitudes, expected, atol=1e-12)


def test_mimiq_local_seed_and_reuse():
    circuit = QCircuit([H(0), H(1), BasisMeasure(shots=128)])
    original = deepcopy(circuit)
    params = MimiqParams(seed=0)
    first = run(circuit, DEVICE, provider_params=params)
    second = run(circuit, DEVICE, provider_params=params)
    assert first.counts == second.counts
    assert sum(first.counts) == 128
    assert circuit == original


def test_mimiq_local_symbolic_binding():
    theta = symbols('theta')
    circuit = QCircuit([Ry(theta, 2)], nb_qubits=3)
    result = run(circuit, DEVICE, values={theta: cast(Complex, np.pi)})
    expected = np.zeros(8, dtype=np.complex128)
    expected[1] = 1
    np.testing.assert_allclose(result.amplitudes, expected, atol=1e-12)
    assert theta in circuit.variables()
    with pytest.raises(ValueError, match='Bind all circuit parameters'):
        run(circuit, DEVICE)


def test_mimiq_local_capabilities():
    assert not DEVICE.is_remote()
    assert DEVICE.supports_state_vector()
    assert DEVICE.supports_samples()
    assert not DEVICE.supports_observable()
    assert not DEVICE.is_noisy_simulator()


def test_mimiq_local_rejects_unsupported_jobs():
    with pytest.raises(DeviceJobIncompatibleError):
        run(QCircuit([H(0), Depolarizing(0.1)]), DEVICE)
    with pytest.raises(DeviceJobIncompatibleError):
        run(
            QCircuit([ExpectationMeasure(Observable(np.array([[0, 1], [1, 0]])))]),
            DEVICE,
        )
    with pytest.raises(RemoteExecutionError):
        submit(QCircuit([X(0)]), DEVICE)
    with pytest.raises(ValueError, match='at least one qubit'):
        run(QCircuit(0), DEVICE)


def test_mimiq_local_missing_extra(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, 'exaqt', None)
    with pytest.raises(ModuleNotFoundError, match=r'mpqp\[mimiq\]'):
        run(QCircuit([X(0)]), DEVICE)


def test_mimiq_local_rejects_other_provider_parameters():
    with pytest.raises(TypeError, match='MimiqParams'):
        run(QCircuit([X(0)]), DEVICE, provider_params=QiskitParams())


@pytest.mark.parametrize('shots', [0, 8])
def test_mimiq_local_direct_binding_rebinding_and_overrides(shots: int):
    theta = symbols('theta')
    circuit = QCircuit([Ry(theta, 1), BasisMeasure([1], shots=shots)], nb_qubits=2)
    original = deepcopy(circuit)
    dimension = 2 if shots else 4
    zero = np.eye(1, dimension, 0)[0]
    one = np.eye(1, dimension, 1)[0]

    circuit.bind_parameters(DEVICE, {theta: cast(Complex, np.pi)})
    np.testing.assert_allclose(run(circuit, DEVICE).probabilities, one, atol=1e-12)

    circuit.bind_parameters(DEVICE, {theta: cast(Complex, 0.0)})
    np.testing.assert_allclose(run(circuit, DEVICE).probabilities, zero, atol=1e-12)
    np.testing.assert_allclose(
        run(circuit, DEVICE, values={theta: cast(Complex, np.pi)}).probabilities,
        one,
        atol=1e-12,
    )
    np.testing.assert_allclose(run(circuit, DEVICE).probabilities, zero, atol=1e-12)
    assert circuit == original
    assert circuit.variables() == {theta}

    circuit.add(X(0))
    with pytest.raises(ValueError, match='Bind all circuit parameters'):
        run(circuit, DEVICE)


@pytest.mark.parametrize(
    'seed,error', [(True, TypeError), (-1, ValueError), (2**63, ValueError)]
)
def test_mimiq_local_seed_validation(seed: int, error: type[Exception]):
    with pytest.raises(error):
        MimiqParams(seed=seed)


@pytest.mark.parametrize('mode', [BindingMode.PRODUCT, BindingMode.ZIP])
@pytest.mark.parametrize('nested', [False, True])
def test_mimiq_binding_order_and_input_ownership(mode: BindingMode, nested: bool):
    theta = Symbol('theta')
    first = QCircuit([Ry(theta, 0)], nb_qubits=2)
    second = QCircuit([Ry(theta, 1)], nb_qubits=2)
    measure = BasisMeasure([1, 0], c_targets=[2, 0], shots=8)
    originals = deepcopy([first, second, measure])
    binding = CircuitBinding(
        [first, second],
        values=[{theta: cast(Complex, 0.0)}, {theta: cast(Complex, np.pi)}],
        measurements=measure,
        mode=mode,
    )
    if nested:
        binding = CircuitBinding(binding)

    result = run(binding, DEVICE, provider_params=MimiqParams(seed=3))

    assert isinstance(result, BatchResult)
    expected = ['00', '01', '00', '10'] if mode == BindingMode.PRODUCT else ['00', '10']
    assert [
        [(sample.bin_str, sample.count) for sample in item.samples] for item in result
    ] == [[(bits, 8)] for bits in expected]
    expected_inputs = (
        [first, first, second, second]
        if mode == BindingMode.PRODUCT
        else [first, second]
    )
    assert all(
        item.input_circuit is original
        for item, original in zip(result, expected_inputs)
    )
    assert [first, second, measure] == originals


def test_mimiq_binding_preserves_measurement_basis():
    circuit = QCircuit([H(0)])
    measure = BasisMeasure([0], shots=8, basis=HadamardBasis())
    original = deepcopy(measure)
    result = run(CircuitBinding(circuit, measurements=measure), DEVICE)
    assert result[0].counts == [8, 0]
    assert measure == original
    assert circuit.measurements == []


def test_mimiq_binding_statevectors_override_prepared_values():
    theta = Symbol('theta')
    circuit = QCircuit([Ry(theta, 1)], nb_qubits=2)
    original = deepcopy(circuit)
    circuit.bind_parameters(DEVICE, {theta: cast(Complex, np.pi)})
    binding = CircuitBinding(
        circuit,
        values=[{theta: cast(Complex, 0.0)}, {theta: cast(Complex, np.pi)}],
    )
    result = run(binding, DEVICE)
    assert isinstance(result, BatchResult)
    np.testing.assert_allclose(result[0].amplitudes, [1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(result[1].amplitudes, [0, 1, 0, 0], atol=1e-12)
    assert circuit == original
    assert circuit.variables() == {theta}


def test_mimiq_binding_vqa_example():
    root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment['PYTHONPATH'] = os.pathsep.join(
        [str(root), environment.get('PYTHONPATH', '')]
    )
    process = subprocess.run(
        [
            sys.executable,
            str(root / 'examples/scripts/mimiq_vqa.py'),
            '--device',
            'local',
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads(process.stdout)
    assert result['energy'] < -0.97
    assert result['analytic_energy'] < -0.97
    assert 0 < result['executions'] <= 24
