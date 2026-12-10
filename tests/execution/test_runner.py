from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
from sympy import Symbol

from mpqp import (
    AWSDevice,
    BasisMeasure,
    BindingMode,
    CircuitBinding,
    ExpectationMeasure,
    GOOGLEDevice,
    H,
    IBMDevice,
    Observable,
    QCircuit,
    QUANTINUUMDevice,
    Rx,
    Ry,
    X,
    pI,
    pX,
    pY,
    pZ,
    run,
    submit,
)
from mpqp.core.instruction.measurement import PauliString
from mpqp.execution import adjust_measure
from mpqp.execution.devices import AvailableDevice
from mpqp.execution.job import Job, JobStatus, JobType
from mpqp.execution.providers.providers_params import QiskitParams
from mpqp.execution.result import Result, Sample
from mpqp.noise import AmplitudeDamping
from mpqp.tools.errors import NumberQubitsError
from mpqp.tools.maths import matrix_eq


def test_diagonal_optimization_preserves_provider_parameters(
    monkeypatch: pytest.MonkeyPatch,
):
    params = QiskitParams(
        instance="selected-instance",
        options={"environment": {"private": True, "job_tags": ["experiment"]}},
    )
    monkeypatch.setattr(params, "qctrl_function", object())

    def execute(job: Job, qiskit_params: QiskitParams | None = None) -> Result:
        assert qiskit_params is params
        assert job.job_type == JobType.SAMPLE
        assert isinstance(job.measure, BasisMeasure)
        assert job.measure.shots == 100
        job.id = "sampling-job-id"
        job.status = JobStatus.DONE
        return Result(job, [Sample(1, index=1, count=100)], shots=100)

    monkeypatch.setattr("mpqp.execution.runner.run_ibm", execute)
    circuit = QCircuit(
        [
            X(0),
            ExpectationMeasure(Observable(pZ), shots=100, optim_diagonal=True),
        ]
    )

    result = run(circuit, IBMDevice.IBM_FEZ, provider_params=params)

    assert isinstance(result, Result)
    assert result.expectation_values == pytest.approx(-1.0)
    assert result.job.id == "sampling-job-id"


@pytest.mark.parametrize(
    "measure_targets, circuit, nb_ids_before, nb_ids_after",
    [
        ([0, 1], QCircuit([H(0), Rx(1.76, 2)]), 0, 1),
        ([1, 2], QCircuit([H(0), Rx(1.76, 2)]), 1, 0),
        ([1, 2], QCircuit([H(0), Rx(1.76, 3)]), 1, 1),
    ],
)
def test_adjust_measure(
    measure_targets: list[int],
    circuit: QCircuit,
    nb_ids_before: int,
    nb_ids_after: int,
):
    obs_matrix = np.array(
        [
            [0.63, 0.5, 1, 1],
            [0.5, 0.82, 1, 1],
            [1, 1, 1, 0.33],
            [1, 1, 0.33, 0.3],
        ],
    )
    measure = ExpectationMeasure(Observable(obs_matrix), measure_targets)
    adjusted_observable_matrix = np.kron(
        np.kron(
            np.eye(2**nb_ids_before, dtype=np.complex128), measure.observables[0].matrix
        ),
        np.eye(2**nb_ids_after),
    )
    assert matrix_eq(
        adjust_measure(measure, circuit).observables[0].matrix,
        adjusted_observable_matrix,
    )


@pytest.mark.parametrize(
    ("observable", "measure_targets", "circuit_size", "expected_observable"),
    [
        (pX @ pZ, [0, 2], 3, pX @ pI @ pZ),  # ordered, non-contiguous
        (pX @ pZ, [2, 0], 3, pZ @ pI @ pX),  # unordered, non-contiguous
        (
            pX @ pY @ pZ,
            [1, 2, 0],
            4,
            pZ @ pX @ pY @ pI,
        ),  # unordered targets, multiple positions reordered
    ],
)
def test_adjust_measure_target_order(
    observable: PauliString,
    measure_targets: list[int],
    circuit_size: int,
    expected_observable: PauliString,
):
    with pytest.warns(
        UserWarning,
        match=(
            r"^Non contiguous or non sorted observable target will introduce "
            r"additional CNOT/SWAP gates\.$"
        ),
    ):
        measure = ExpectationMeasure(Observable(observable), measure_targets)

        adjusted_measure = adjust_measure(measure, QCircuit(circuit_size))

        assert adjusted_measure.targets == list(range(circuit_size))
        assert matrix_eq(
            adjusted_measure.observables[0].matrix,
            expected_observable.to_matrix(),
        )


def test_adjust_measure_matrix_reordering():
    observable = Observable((pX @ pY @ pZ).to_matrix())
    with pytest.warns(
        UserWarning,
        match=(
            r"^Non contiguous or non sorted observable target will introduce "
            r"additional CNOT/SWAP gates\.$"
        ),
    ):
        measure = ExpectationMeasure(
            observable,
            targets=[1, 2, 0],
            optimize_measurement=False,
        )
        original_matrix = observable.matrix

        adjusted_measure = adjust_measure(measure, QCircuit(3))

        assert matrix_eq(
            adjusted_measure.observables[0].matrix,
            (pZ @ pX @ pY).to_matrix(),
        )
        assert matrix_eq(measure.observables[0].matrix, original_matrix)


@pytest.mark.parametrize(
    ("pauli_string", "expected_pauli_string"),
    [
        (pX @ pZ, pZ @ pX),
        (
            2 * (pY @ pI) - 0.5 * (pZ @ pX),
            2 * (pI @ pY) - 0.5 * (pX @ pZ),
        ),
        (pI @ pX, pX @ pI),
    ],
    ids=["tensor-product", "weighted-sum", "identity"],
)
def test_adjust_measure_without_register_expansion_preserves_representations(
    pauli_string: PauliString,
    expected_pauli_string: PauliString,
):
    matrix_observable = Observable((pX @ pZ).to_matrix())
    measure = ExpectationMeasure(
        [matrix_observable, Observable(pauli_string)],
        targets=[2, 0],
        optimize_measurement=True,
    )

    adjusted_measure = adjust_measure(
        measure,
        QCircuit(3),
        expand_to_full_register=False,
    )

    assert adjusted_measure.targets == [0, 2]
    assert adjusted_measure.observables[0].nb_qubits == 2
    assert (
        adjusted_measure.observables[
            0
        ]._pauli_string  # pyright: ignore[reportPrivateUsage]
        is None
    )
    assert matrix_eq(
        adjusted_measure.observables[0].matrix,
        (pZ @ pX).to_matrix(),
    )
    pauli_observable = adjusted_measure.observables[1]
    assert pauli_observable.pauli_string == expected_pauli_string
    assert pauli_observable._matrix is None  # pyright: ignore[reportPrivateUsage]


def test_adjust_measure_targets_mismatch():
    with pytest.raises(
        NumberQubitsError, match="Target size 2 doesn't match observable size 1"
    ):
        ExpectationMeasure(Observable(pX), targets=[0, 1])


@pytest.mark.provider("qiskit", "braket")
def test_run_batch_order_is_circuit_major():
    c1 = QCircuit([X(0), BasisMeasure([0], shots=10)], label="c1")
    c2 = QCircuit([BasisMeasure([0], shots=10)], label="c2")
    devices = [IBMDevice.AER_SIMULATOR, AWSDevice.BRAKET_LOCAL_SIMULATOR]
    batch = run([c1, c2], devices)
    order = [
        (r.job.circuit.label, r.device)  # pyright: ignore[reportAttributeAccessIssue]
        for r in batch.results
    ]
    assert order == [
        ("c1", devices[0]),
        ("c1", devices[1]),
        ("c2", devices[0]),
        ("c2", devices[1]),
    ]


@pytest.fixture(
    params=[
        pytest.param(
            GOOGLEDevice.CIRQ_LOCAL_SIMULATOR, marks=pytest.mark.provider("cirq")
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ]
)
def local_exact_device(request: pytest.FixtureRequest) -> AvailableDevice:
    return request.param


@pytest.mark.parametrize("reuse_circuit", [False, True])
def test_local_exact_binding_reuses_each_template(
    local_exact_device: AvailableDevice, reuse_circuit: bool
):
    # Braket reserves both names. Bind their values without altering the MPQP input.
    theta, offset = Symbol("b"), Symbol("q")
    first = QCircuit([Ry(theta + offset, 0)])
    second = first if reuse_circuit else QCircuit([Ry(2 * theta - offset, 0)])
    angles = np.linspace(-1, 1, 13)
    values = [{str(theta): angle, str(offset): 0.24} for angle in angles]
    binding = CircuitBinding(
        [
            CircuitBinding(
                first, values=values, measurements=ExpectationMeasure(Observable(pZ))
            ),
            CircuitBinding(
                second, values=values, measurements=ExpectationMeasure(Observable(pX))
            ),
        ],
        mode=BindingMode.ZIP,
    )
    if local_exact_device == GOOGLEDevice.CIRQ_LOCAL_SIMULATOR:
        from cirq.sim.sparse_simulator import Simulator

        constructor = patch("cirq.sim.sparse_simulator.Simulator", wraps=Simulator)
    else:
        from mpqp.execution.providers.aws import get_braket_device

        constructor = patch(
            "mpqp.execution.providers.aws.get_braket_device", wraps=get_braket_device
        )

    with constructor as simulator, patch.object(
        QCircuit, "to_other_device", autospec=True, side_effect=QCircuit.to_other_device
    ) as translate:
        results = run(binding, local_exact_device)

    assert simulator.call_count == 1
    assert translate.call_count == 2
    second_angles = angles + 0.24 if reuse_circuit else 2 * angles - 0.24
    np.testing.assert_allclose(
        [cast(float, result.expectation_values) for result in results],
        np.concatenate([np.cos(angles + 0.24), np.sin(second_angles)]),
        atol=2e-7,
    )
    assert all(
        result.input_circuit is circuit
        for result, circuit in zip(results, [first] * 13 + [second] * 13, strict=True)
    )
    assert first.variables() == second.variables() == {theta, offset}
    assert first.measurements == second.measurements == []


@pytest.mark.provider("cirq")
@pytest.mark.parametrize("noisy_first", [False, True])
def test_cirq_exact_bindings_isolate_noise(noisy_first: bool):
    theta = Symbol("theta")
    circuit = QCircuit([Ry(theta, 0)])
    measurement = ExpectationMeasure(Observable(pZ))
    values = [{"theta": float(np.pi)}, {"theta": 0.0}]
    for noisy in (noisy_first, not noisy_first):
        binding = CircuitBinding(
            circuit,
            values=values,
            measurements=measurement,
            noises=[AmplitudeDamping(1.0, gates=[Ry])] if noisy else None,
        )
        results = run(binding, GOOGLEDevice.CIRQ_LOCAL_SIMULATOR)
        np.testing.assert_allclose(
            [cast(float, result.expectation_values) for result in results],
            [1.0 if noisy else -1.0, 1.0],
            atol=1e-7,
        )
    assert circuit.noises == []


@pytest.mark.provider("quantinuum")
def test_submit_rejects_separate_values_for_circuit_binding():
    theta = Symbol("theta")
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        measurements=BasisMeasure(shots=10),
    )

    with pytest.raises(
        ValueError,
        match="values must be specified in CircuitBinding",
    ):
        submit(  # pyright: ignore[reportCallIssue]
            binding,
            QUANTINUUMDevice.NEXUS_AER_SIMULATOR,
            values={theta: 0.5},  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.provider("quantinuum")
def test_submit_rejects_circuit_binding_on_unsupported_device():
    binding = CircuitBinding(
        QCircuit([X(0)]),
        measurements=BasisMeasure(shots=10),
    )

    with pytest.raises(
        NotImplementedError,
        match="currently only supported on Quantinuum Nexus",
    ):
        submit(  # pyright: ignore[reportCallIssue]
            binding,
            IBMDevice.IBM_FEZ,  # pyright: ignore[reportArgumentType]
        )
