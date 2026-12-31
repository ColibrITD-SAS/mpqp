# pyright: reportPrivateUsage=false
"""Exercise IBM bindings locally, without credentials or submission."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pytest
from sympy import Symbol

from mpqp import BasisMeasure, BindingMode, CircuitBinding, IBMDevice, QCircuit
from mpqp.core._types import BindingParameters
from mpqp.execution.job import ExecutionMode, Job, JobStatus, JobType
from mpqp.execution.providers import ibm
from mpqp.execution.providers.providers_params import QiskitParams
from mpqp.execution.runner import run
from mpqp.execution.simulated_devices import IBMSimulatedDevice
from mpqp.gates import P, Ry, X

if TYPE_CHECKING:
    from qiskit import QuantumCircuit
    from qiskit.primitives.containers import SamplerPubLike


pytestmark = pytest.mark.provider("qiskit")


@pytest.mark.parametrize("batched", [False, True])
def test_aer_sampling_seed(batched: bool, monkeypatch: pytest.MonkeyPatch):
    from qiskit_aer import AerSimulator

    seeds = []
    original = AerSimulator.run

    def record(simulator: AerSimulator, circuits: Any, **options: Any):
        seeds.append(simulator.options.seed_simulator)
        return original(simulator, circuits, **options)

    monkeypatch.setattr(AerSimulator, "run", record)

    def sample(params: QiskitParams | None):
        circuit = QCircuit([Ry(np.pi / 2, 0), BasisMeasure(shots=512)])
        if batched:
            results = run(
                CircuitBinding([circuit, circuit]),
                IBMDevice.AER_SIMULATOR,
                provider_params=params,
            )
            return [item.counts for item in results]
        return [run(circuit, IBMDevice.AER_SIMULATOR, provider_params=params).counts]

    params = QiskitParams(seed_simulator=0)
    assert sample(params) == sample(params)
    sample(None)
    assert seeds == [0, 0, None]


@pytest.mark.parametrize("shots", [0, 32])
def test_aer_binding_preserves_interleaved_results(
    monkeypatch: pytest.MonkeyPatch, shots: int
) -> None:
    from qiskit_aer import AerSimulator

    theta = Symbol("theta")
    variable = QCircuit([Ry(2 * theta, 0), P(theta, 0)])
    fixed = QCircuit([X(0)])
    measure = BasisMeasure(shots=shots) if shots else None
    binding = CircuitBinding(
        [variable, fixed, variable, variable],
        values=[{theta: 0}, {}, {"theta": np.pi / 2}, {theta: 0}],
        measurements=measure,
        mode=BindingMode.ZIP,
    )
    submitted = []
    original_run = AerSimulator.run

    def record_run(
        simulator: AerSimulator, circuits: list[QuantumCircuit], **options: Any
    ):
        submitted.append((circuits, options["parameter_binds"]))
        return original_run(simulator, circuits, **options)

    monkeypatch.setattr(AerSimulator, "run", record_run)
    result = run(binding, IBMDevice.AER_SIMULATOR)
    [(templates, parameter_binds)] = submitted
    assert len(templates) == 2
    assert [list(entry.values()) for entry in parameter_binds] == [
        [[0, np.pi / 2, 0]],
        [],
    ]
    assert [item.input_circuit is variable for item in result] == [
        True,
        False,
        True,
        True,
    ]
    expected = [[1, 0], [0, 1], [0, 1], [1, 0]]
    if shots:
        assert [item.counts for item in result] == [
            [zero * shots, one * shots] for zero, one in expected
        ]
        assert result[0].job.measure is not result[2].job.measure
        assert measure is not None and measure.targets == []
    else:
        expected_amplitudes = [[1, 0], [0, 1], [0, 1j], [1, 0]]
        np.testing.assert_allclose(
            [item.amplitudes for item in result], expected_amplitudes, atol=1e-12
        )
    assert variable.variables() == {theta}
    assert variable.measurements == []


def test_aer_binding_uses_the_selected_measurement() -> None:
    from mpqp import HadamardBasis
    from mpqp.gates import H

    theta = Symbol("theta")
    circuit = QCircuit([H(0), Ry(theta, 0), X(1)])
    basis = HadamardBasis(2)
    first = BasisMeasure([0, 1], c_targets=[1, 0], shots=32, basis=basis)
    second = BasisMeasure([0, 1], shots=32, basis=basis)
    binding = CircuitBinding(
        circuit,
        values=[{theta: 0}, {theta: 0}],
        measurements=[first, second],
        mode=BindingMode.ZIP,
    )
    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert result[0].counts[1] + result[0].counts[3] == 0
    assert sum(result[1].counts[2:]) == 0


def test_aer_binding_respects_custom_measurement_translation() -> None:
    from qiskit.circuit import Clbit, Measure, Qubit

    class ReversedClassicalMeasure(Measure):
        def broadcast_arguments(
            self, qargs: list[list[Qubit]], cargs: list[list[Clbit]]
        ):
            return super().broadcast_arguments(qargs, [bits[::-1] for bits in cargs])

    class ReversedMeasurement(BasisMeasure):
        def to_other_language(self, *args: Any, **kwargs: Any) -> Measure:
            return ReversedClassicalMeasure()

    theta = Symbol("theta")
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)], nb_qubits=2),
        values=[{theta: 0}, {theta: np.pi}],
        measurements=ReversedMeasurement([0, 1], shots=32),
    )
    results = run(binding, IBMDevice.AER_SIMULATOR)
    assert [result.counts for result in results] == [[32, 0, 0, 0], [0, 32, 0, 0]]


def test_aer_binding_applies_noise_to_each_parameter_set() -> None:
    from mpqp.noise import AmplitudeDamping

    theta = Symbol("theta")
    circuit = QCircuit([Ry(theta, 0)])
    binding = CircuitBinding(
        circuit,
        values=[{theta: np.pi}, {theta: 0}],
        measurements=BasisMeasure([0], shots=32),
        noises=[AmplitudeDamping(1.0, targets=[0], gates=[Ry])],
    )
    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert [item.counts for item in result] == [[32, 0], [32, 0]]
    assert circuit.noises == []


def test_aer_binding_on_static_ibm_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    from qiskit_aer import AerSimulator

    from mpqp.noise import AmplitudeDamping
    from mpqp.tools.errors import DeviceJobIncompatibleError

    original_run = AerSimulator.run

    def check_options(simulator: AerSimulator, *args: Any, **kwargs: Any):
        assert simulator.options.noise_model is not None
        assert simulator.options.seed_simulator == 123
        return original_run(simulator, *args, **kwargs)

    monkeypatch.setattr(AerSimulator, "run", check_options)
    theta = Symbol("theta")
    circuit = QCircuit([Ry(theta, 0)])
    values: list[BindingParameters] = [{theta: 0}, {theta: np.pi}]
    device = IBMSimulatedDevice.FakeManilaV2
    binding = CircuitBinding(
        circuit,
        values=values,
        measurements=BasisMeasure([0], shots=1024),
        noises=[AmplitudeDamping(1.0, targets=[0])],
    )
    with pytest.warns(UserWarning, match="NoiseModel are ignored"):
        result = run(binding, device, provider_params=QiskitParams(seed_simulator=123))
    assert result[0].counts[0] > 900
    assert result[1].counts[1] > 900

    with pytest.raises(
        DeviceJobIncompatibleError, match="Cannot reconstruct state vector"
    ):
        run(CircuitBinding(circuit, values=values), device)


@pytest.mark.parametrize("mode", list(ExecutionMode))
@pytest.mark.parametrize("binding_mode", list(BindingMode))
def test_remote_sample_binding(
    monkeypatch: pytest.MonkeyPatch, mode: ExecutionMode, binding_mode: BindingMode
) -> None:
    import qiskit_ibm_runtime
    from qiskit.primitives import StatevectorSampler
    from qiskit.primitives.containers.sampler_pub import SamplerPub

    import mpqp.execution.connection.ibm_connection as connection

    theta = Symbol("theta")
    phase = Symbol("phase")
    circuit = QCircuit([X(0), Ry(theta, 2), P(phase, 2)])
    measure = BasisMeasure([2, 0], shots=32)
    binding = CircuitBinding(
        circuit,
        values=[{theta: 0.0, phase: 0.1}, {"theta": np.pi, "phase": 0.2}],
        measurements=[measure, measure] if binding_mode == BindingMode.ZIP else measure,
        mode=binding_mode,
    )
    backend = SimpleNamespace(name="ibm_fez")
    session = object()
    submitted = []
    translations = []
    options = {"environment": {"private": True, "job_tags": ["sample-binding"]}}
    params = QiskitParams(instance="requested-instance", options=options)

    def get_backend(device: IBMDevice, instance: str) -> SimpleNamespace:
        assert device is IBMDevice.IBM_LEAST_BUSY
        assert instance == "requested-instance"
        return backend

    def translate(
        circuit: QCircuit, device: IBMDevice, backend_sim: object
    ) -> QuantumCircuit:
        from mpqp.core.languages import Language

        assert device is IBMDevice.IBM_FEZ
        assert backend_sim is backend
        translations.append(circuit)
        from qiskit import QuantumCircuit

        translated = circuit.to_other_language(Language.QISKIT)
        assert isinstance(translated, QuantumCircuit)
        return translated

    class LocalSampler:
        def __init__(self, mode: object, options: dict[str, Any]) -> None:
            assert mode is (
                session if mode_expected == ExecutionMode.SESSION else backend
            )
            assert options == params.options
            assert options is not params.options

        def run(self, pubs: Sequence[SamplerPubLike], shots: int) -> SimpleNamespace:
            submitted.append((pubs, shots))
            result = StatevectorSampler(seed=123).run(pubs, shots=shots).result()
            return SimpleNamespace(job_id=lambda: "local-only", result=lambda: result)

    mode_expected = mode
    monkeypatch.setattr(QCircuit, "transpiled_for_device", translate)
    monkeypatch.setattr(ibm, "get_backend", get_backend)
    monkeypatch.setattr(connection, "get_or_create_ibm_session", lambda *args: session)
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", LocalSampler)
    result = run(binding, IBMDevice.IBM_LEAST_BUSY, mode=mode, provider_params=params)
    assert len(submitted) == 1
    assert len(translations) == 1
    [(pubs, shots)] = submitted
    [payload] = pubs
    pub = SamplerPub.coerce(payload)
    assert pub.shape == (2,)
    assert pub.shots == shots == 32
    np.testing.assert_allclose(
        pub.parameter_values.as_array(), [[0.1, 0], [0.2, np.pi]]
    )
    assert len(result.results) == 2
    assert [r.counts for r in result.results] == [
        [0, 32, 0, 0],
        [0, 0, 0, 32],
    ]
    assert all(r.shots == 32 for r in result.results)
    assert all(r.job.id == "local-only" for r in result.results)
    assert all(r.job.status == JobStatus.DONE for r in result.results)
    assert params.options == options
    assert all(s.nb_qubits == 2 for r in result.results for s in r.samples)
    assert circuit.variables() == {theta, phase}
    assert circuit.measurements == []
    assert circuit.transpiled_circuit == {}


def test_sample_binding_requires_all_parameters() -> None:
    theta = Symbol("theta")
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]), measurements=BasisMeasure([0], shots=32)
    )
    with pytest.raises(ValueError, match="Missing IBM sample parameters"):
        ibm._prepare_ibm_binding(Job(JobType.SAMPLE, binding, IBMDevice.AER_SIMULATOR))


def test_vectorized_remote_sample_binding_on_fake_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    import mpqp.execution.connection.ibm_connection as connection

    backend = FakeManilaV2()
    monkeypatch.setattr(connection, "get_backend", lambda *_: backend)
    monkeypatch.setattr(ibm, "get_backend", lambda *_: backend)

    theta = Symbol("theta")
    variable = QCircuit([Ry(theta, 0)])
    fixed = QCircuit([X(1)])
    measure = BasisMeasure(shots=1024)
    binding = CircuitBinding(
        [variable, fixed, variable, fixed, variable],
        values=[{theta: 0}, {}, {theta: np.pi}, {}, {"theta": 0}],
        measurements=measure,
        mode=BindingMode.ZIP,
    )
    result = run(binding, IBMDevice.IBM_FEZ)

    assert [item.input_circuit is variable for item in result] == [
        True,
        False,
        True,
        False,
        True,
    ]
    assert all(item.shots == 1024 for item in result)
    assert [int(np.argmax(item.counts)) for item in result] == [0, 1, 1, 1, 0]
    assert [len(item.counts) for item in result] == [2, 4, 2, 4, 2]
    first = result[0].job.measure
    repeated = result[2].job.measure
    assert isinstance(first, BasisMeasure)
    assert isinstance(repeated, BasisMeasure)
    first.targets.clear()
    assert repeated.targets == [0]
    first_circuit = result[0].job.circuit
    assert isinstance(first_circuit, QCircuit)
    first_gate = first_circuit.gates[0]
    first_gate.targets.clear()
    repeated_circuit = result[2].job.circuit
    assert isinstance(repeated_circuit, QCircuit)
    assert repeated_circuit.gates[0].targets == variable.gates[0].targets == [0]
    assert measure.targets == []
    assert measure.c_targets is None
    assert variable.measurements == fixed.measurements == []


def test_remote_binding_rejects_statevector() -> None:
    binding = CircuitBinding(QCircuit([X(0)]))
    with pytest.raises(NotImplementedError, match="observable and sample"):
        ibm._prepare_ibm_binding(Job(JobType.STATE_VECTOR, binding, IBMDevice.IBM_FEZ))


def test_sample_binding_mixed_registers_and_numeric_circuits() -> None:
    from qiskit.primitives import StatevectorSampler

    binding = CircuitBinding(
        [QCircuit([X(0)]), QCircuit([X(2)])],
        measurements=[BasisMeasure([0], shots=16), BasisMeasure([0, 1, 2], shots=16)],
        mode=BindingMode.ZIP,
    )
    prepared = ibm._prepare_ibm_binding(
        Job(JobType.SAMPLE, binding, IBMDevice.AER_SIMULATOR)
    )
    assert isinstance(prepared, ibm._IBMSamplerBinding)
    raw = StatevectorSampler(seed=123).run(prepared.pubs).result()
    results = ibm._extract_ibm_binding_results(
        [raw[index] for index in range(len(raw))],
        prepared,
        IBMDevice.AER_SIMULATOR,
        "local-only",
    )
    assert [r.counts for r in results.results] == [
        [0, 16],
        [0, 16, 0, 0, 0, 0, 0, 0],
    ]


def test_sample_binding_rejects_zero_shots() -> None:
    from mpqp.tools.errors import DeviceJobIncompatibleError

    binding = CircuitBinding(QCircuit([X(0)]), measurements=BasisMeasure([0], shots=0))
    with pytest.raises(DeviceJobIncompatibleError, match="positive shot count"):
        ibm._prepare_ibm_binding(Job(JobType.SAMPLE, binding, IBMDevice.IBM_FEZ))


def test_sampler_prepares_current_circuit_measurement_and_target() -> None:
    from qiskit.primitives import StatevectorSampler
    from qiskit.primitives.containers.sampler_pub import SamplerPub
    from qiskit.providers.fake_provider import GenericBackendV2

    circuit = QCircuit([X(0), X(1)])
    measure = BasisMeasure([0], shots=16)
    binding = CircuitBinding(circuit, measurements=measure)
    job = Job(JobType.SAMPLE, binding, IBMDevice.IBM_FEZ)
    backend = GenericBackendV2(2, seed=123, noise_info=False)

    def sample() -> tuple[int, list[int]]:
        prepared = ibm._prepare_ibm_binding(job, backend)
        assert isinstance(prepared, ibm._IBMSamplerBinding)
        [pub] = prepared.pubs
        raw = StatevectorSampler(seed=123).run([pub]).result()
        result = ibm._extract_ibm_binding_results(
            [raw[0]], prepared, IBMDevice.IBM_FEZ, "local-only"
        )
        return SamplerPub.coerce(pub).circuit.num_qubits, result[0].counts

    assert sample() == (2, [0, 16])
    circuit.add(X(0))
    assert sample() == (2, [16, 0])
    measure.targets[0] = 1
    assert sample() == (2, [0, 16])
    backend = GenericBackendV2(3, seed=123, noise_info=False)
    assert sample() == (3, [0, 16])


@pytest.mark.parametrize(
    "difference", ["none", "targets", "basis", "c_targets", "dynamic"]
)
def test_sampler_groups_compatible_measurements(
    difference: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from copy import deepcopy

    from qiskit.primitives.containers.sampler_pub import SamplerPub

    from mpqp import HadamardBasis

    first = BasisMeasure([0, 1], shots=32)
    second = deepcopy(first)
    if difference == "targets":
        second = BasisMeasure([1, 0], shots=32)
    elif difference == "basis":
        second = BasisMeasure([0, 1], shots=32, basis=HadamardBasis(2))
    elif difference == "c_targets":
        second = BasisMeasure([0, 1], c_targets=[1, 0], shots=32)
    elif difference == "dynamic":
        first = BasisMeasure(shots=32)
        QCircuit([first], nb_qubits=1)
        second = BasisMeasure([0], c_targets=[0], shots=32)
    binding = CircuitBinding(
        QCircuit([X(0)], nb_qubits=2),
        measurements=[first, second],
        mode=BindingMode.ZIP,
    )
    without_measurements = QCircuit.without_measurements
    builds: list[QCircuit] = []

    def build(circuit: QCircuit, deep_copy: bool = True) -> QCircuit:
        builds.append(circuit)
        return without_measurements(circuit, deep_copy)

    monkeypatch.setattr(QCircuit, "without_measurements", build)
    prepared = ibm._prepare_ibm_binding(
        Job(JobType.SAMPLE, binding, IBMDevice.AER_SIMULATOR)
    )
    assert isinstance(prepared, ibm._IBMSamplerBinding)
    pubs = [SamplerPub.coerce(pub) for pub in prepared.pubs]
    shapes = [pub.shape for pub in pubs]
    assert shapes == ([(2,)] if difference == "none" else [(1,), (1,)])
    assert len(builds) == len(pubs)
    assert all(pub.parameter_values.num_parameters == 0 for pub in pubs)
    if difference == "dynamic":
        assert [pub.circuit.num_clbits for pub in pubs] == [2, 1]
