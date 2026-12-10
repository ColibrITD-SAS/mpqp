"""Exaqt-specific execution settings, results, and error handling."""

import sys
from copy import deepcopy
from numbers import Complex
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
from sympy import symbols

from mpqp import (
    BasisMeasure,
    Depolarizing,
    ExpectationMeasure,
    JobStatus,
    MIMIQDevice,
    Observable,
    QCircuit,
    run,
    submit,
)
from mpqp.execution.providers.providers_params import MimiqParams, QiskitParams
from mpqp.gates import *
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


def test_mimiq_local_seed_and_reuse():
    circuit = QCircuit([H(0), H(1), BasisMeasure(shots=128)])
    original = deepcopy(circuit)
    params = MimiqParams(seed=0)
    first = run(circuit, DEVICE, provider_params=params)
    second = run(circuit, DEVICE, provider_params=params)
    assert first.counts == second.counts
    assert sum(first.counts) == 128
    assert circuit == original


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


def test_mimiq_local_missing_extra():
    with patch.dict(sys.modules, {'exaqt': None}):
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


def test_mimiq_local_result_metadata():
    result = run(QCircuit([X(0)], nb_qubits=2), DEVICE)

    assert result.amplitudes.dtype == np.complex128
    assert result.job.status == JobStatus.DONE
    assert result.job.id is None


def test_mimiq_local_rejects_unbound_parameters():
    theta = symbols('theta')
    with pytest.raises(ValueError, match='Bind all circuit parameters'):
        run(QCircuit([Ry(theta, 2)], nb_qubits=3), DEVICE)
