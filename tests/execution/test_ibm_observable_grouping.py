# pyright: reportPrivateUsage=false
"""IBM binding broadcasting and measurement grouping, without remote jobs."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest
from sympy import Symbol

from mpqp import (
    BindingMode,
    CircuitBinding,
    ExpectationMeasure,
    IBMDevice,
    Observable,
    QCircuit,
    Result,
    Ry,
    X,
    pI,
    pZ,
    run,
)
from mpqp.execution.job import Job, JobType
from mpqp.execution.providers.ibm import (
    _extract_ibm_binding_results,
    _get_exact_aer_estimator,
    _IBMEstimatorBinding,
    _prepare_ibm_binding,
    compute_expectation_value,
)
from mpqp.execution.runner import generate_job
from mpqp.noise import AmplitudeDamping

pytestmark = pytest.mark.provider("qiskit")


@pytest.mark.parametrize("parameterized", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_binding_groups_commuting_observables(
    parameterized: bool, ragged: bool
) -> None:
    from qiskit.primitives import BackendEstimatorV2
    from qiskit.primitives.containers.estimator_pub import EstimatorPub
    from qiskit_aer import AerSimulator

    theta = Symbol("theta")
    circuit = QCircuit([Ry(theta if parameterized else 0.0, 0)], nb_qubits=2)
    observables = [
        Observable(pZ @ pI, "first"),
        Observable(pI @ pZ, "second"),
        Observable(pZ @ pZ, "parity"),
    ]
    measures = [
        ExpectationMeasure(observables, shots=64),
        ExpectationMeasure(observables[:1] if ragged else observables, shots=64),
    ]
    binding = CircuitBinding(
        circuit,
        values=[{theta: 0.0}, {theta: np.pi}] if parameterized else None,
        measurements=measures,
        mode=BindingMode.ZIP,
    )
    device = IBMDevice.AER_SIMULATOR
    prepared = _prepare_ibm_binding(Job(JobType.OBSERVABLE, binding, device))
    assert isinstance(prepared, _IBMEstimatorBinding)
    assert len(prepared.pubs) == 1
    pub = EstimatorPub.coerce(prepared.pubs[0])
    estimator = BackendEstimatorV2(
        backend=AerSimulator(), options={"abelian_grouping": True}
    )
    # One measurement basis per parameter set, not per observable.
    assert len(estimator._preprocess_pub(pub).circuits) == (2 if parameterized else 1)
    if parameterized:
        assert pub.parameter_values.shape == (2, 1)
        assert pub.shape == (2, 3)

    local_job = estimator.run(prepared.pubs, precision=0.125)
    raw = local_job.result()
    result = _extract_ibm_binding_results(
        [raw[index] for index in range(len(raw))], prepared, device, local_job.job_id()
    )
    assert len(result.results) == 2
    for index, item in enumerate(result.results):
        assert item.job.id == local_job.job_id()
        expected = {
            "first": -1.0 if parameterized and index == 1 else 1.0,
            "second": 1.0,
            "parity": -1.0 if parameterized and index == 1 else 1.0,
        }
        if ragged and index == 1:
            assert item.expectation_values == pytest.approx(expected["first"])
        else:
            assert item.expectation_values == pytest.approx(expected)
    assert circuit.measurements == []


def test_exact_aer_estimator_reuses_only_compatible_options() -> None:
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    automatic = IBMDevice.AER_SIMULATOR
    density_matrix = IBMDevice.AER_SIMULATOR_DENSITY_MATRIX
    exact = ExpectationMeasure(Observable(pZ), shots=0)
    clean = QCircuit([X(0), exact])
    noisy = QCircuit([X(0), exact, AmplitudeDamping(1.0, targets=[0], gates=[X])])

    _get_exact_aer_estimator.cache_clear()
    try:
        for circuit, device, expected in (
            (clean, automatic, -1.0),
            (clean, automatic, -1.0),
            (noisy, density_matrix, 1.0),
            (clean, density_matrix, -1.0),
            (noisy, density_matrix, 1.0),
            (clean, density_matrix, -1.0),
        ):
            result = run(circuit, device)
            assert isinstance(result, Result)
            assert result.expectation_values == pytest.approx(expected)
            assert result.shots == 0

        translated = clean.transpiled_for_device(automatic)
        assert isinstance(translated, QuantumCircuit)
        for seed in (712, 713, 712):
            result = compute_expectation_value(
                generate_job(clean, automatic),
                AerSimulator(method=automatic.value, seed_simulator=seed),
                translated,
            )
            assert isinstance(result, Result)
            assert result.expectation_values == pytest.approx(-1.0)

        cache = _get_exact_aer_estimator.cache_info()
        assert (cache.hits, cache.misses) == (3, 4)

        with ThreadPoolExecutor(max_workers=2) as pool:
            excited = pool.submit(run, clean, automatic)
            ground = pool.submit(run, QCircuit([exact], nb_qubits=1), automatic)
            for future, expected in ((excited, -1.0), (ground, 1.0)):
                result = future.result()
                assert isinstance(result, Result)
                assert result.expectation_values == pytest.approx(expected)
    finally:
        _get_exact_aer_estimator.cache_clear()


def test_local_runtime_estimator_keeps_requested_shots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qiskit_ibm_runtime

    factory = Mock(wraps=qiskit_ibm_runtime.EstimatorV2)
    monkeypatch.setattr(qiskit_ibm_runtime, "EstimatorV2", factory)
    for shots in (64, 137, 64):
        circuit = QCircuit([X(0), ExpectationMeasure(Observable(pZ), shots=shots)])
        result = run(circuit, IBMDevice.AER_SIMULATOR)
        assert isinstance(result, Result)
        assert result.expectation_values == pytest.approx(-1.0)
        assert result.shots == shots

    assert [
        call.kwargs["options"]["default_shots"] for call in factory.call_args_list
    ] == [
        64,
        137,
        64,
    ]
