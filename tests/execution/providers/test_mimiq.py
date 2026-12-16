"""Exaqt-specific execution settings and error handling."""

import sys
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mpqp import (
    BasisMeasure,
    Depolarizing,
    ExpectationMeasure,
    MIMIQDevice,
    Observable,
    QCircuit,
    run,
)
from mpqp.execution.providers.providers_params import MimiqParams, QiskitParams
from mpqp.gates import *
from mpqp.tools.errors import DeviceJobIncompatibleError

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
    assert first.job.id is None
    assert sum(first.counts) == 128
    assert circuit == original


def test_mimiq_local_rejects_unsupported_jobs():
    with pytest.raises(DeviceJobIncompatibleError):
        run(QCircuit([H(0), Depolarizing(0.1)]), DEVICE)
    with pytest.raises(DeviceJobIncompatibleError):
        run(
            QCircuit([ExpectationMeasure(Observable(np.array([[0, 1], [1, 0]])))]),
            DEVICE,
        )
    with pytest.raises(ValueError, match='at least one qubit'):
        run(QCircuit(0), DEVICE)


def test_mimiq_local_missing_extra():
    with patch.dict(sys.modules, {'exaqt': None}):
        with pytest.raises(ModuleNotFoundError, match=r'mpqp\[mimiq\]'):
            run(QCircuit([X(0)]), DEVICE)


def test_mimiq_local_rejects_other_provider_parameters():
    with pytest.raises(TypeError, match='MimiqParams'):
        run(QCircuit([X(0)]), DEVICE, provider_params=QiskitParams())


@pytest.mark.parametrize(
    'seed,error', [(True, TypeError), (-1, ValueError), (2**63, ValueError)]
)
def test_mimiq_local_seed_validation(seed: int, error: type[Exception]):
    with pytest.raises(error):
        MimiqParams(seed=seed)


def test_mimiq_local_has_no_job_id():
    assert run(QCircuit([X(0)], nb_qubits=2), DEVICE).job.id is None
