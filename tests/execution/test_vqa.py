from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier
from types import MappingProxyType, SimpleNamespace
from typing import Any, Iterator, Sequence
from unittest.mock import Mock
from weakref import ref

import numpy as np
import numpy.typing as npt
import pytest
from sympy import Expr, symbols

from mpqp import (
    BasisMeasure,
    BindingMode,
    CircuitBinding,
    ExpectationMeasure,
    IBMDevice,
    Observable,
    QCircuit,
    pI,
    pX,
    pZ,
    run,
)
from mpqp.execution.devices import AvailableDevice
from mpqp.execution.job import ExecutionMode, JobStatus
from mpqp.execution.providers.providers_params import QiskitParams
from mpqp.execution.result import BatchResult, Result
from mpqp.execution.simulated_devices import IBMSimulatedDevice
from mpqp.execution.vqa.optimizer import (
    OptimizableFunc,
    OptimizerInput,
    OptimizerOptions,
)
from mpqp.execution.vqa.vqa import Optimizer, OptimizerData, VQAModule
from mpqp.gates import CNOT, H, Ry, Rz, X

pytestmark = pytest.mark.provider("qiskit")
theta, phi, scale = symbols("theta phi scale")
DEVICE = IBMDevice.AER_SIMULATOR


def circuit(
    angle: Expr = theta, measurement: BasisMeasure | ExpectationMeasure | None = None
) -> QCircuit:
    return QCircuit([Ry(angle, 0), measurement or ExpectationMeasure(Observable(pZ))])


@pytest.mark.parametrize(
    "mode", [ExecutionMode.JOB, ExecutionMode.BATCH, ExecutionMode.SESSION]
)
def test_remote_vqa_prepares_for_the_selected_ibm_target(
    monkeypatch: pytest.MonkeyPatch, mode: ExecutionMode
) -> None:
    import qiskit_ibm_runtime
    from qiskit.primitives import PubResult, StatevectorEstimator
    from qiskit.primitives.containers.estimator_pub import EstimatorPub
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import preset_passmanagers
    from qiskit_ibm_runtime.utils.validations import validate_isa_circuits

    from mpqp.execution.connection import ibm_connection
    from mpqp.execution.providers import ibm

    device = IBMDevice.IBM_LEAST_BUSY
    other = GenericBackendV2(2, seed=11, noise_info=False)
    selected = GenericBackendV2(3, seed=12, noise_info=False)
    fallback_lookup = Mock(return_value=other)
    selected_lookup = Mock(side_effect=[selected, other])
    monkeypatch.setattr(ibm_connection, "get_backend", fallback_lookup)
    monkeypatch.setattr(ibm, "get_backend", selected_lookup)
    session = object()
    session_lookup = Mock(return_value=session)
    monkeypatch.setattr(ibm_connection, "get_or_create_ibm_session", session_lookup)

    pass_manager = preset_passmanagers.generate_preset_pass_manager

    def with_layout(*args: Any, **kwargs: Any):
        backend = kwargs.get("backend")
        kwargs["initial_layout"] = [2, 0] if backend is selected else [1, 0]
        return pass_manager(*args, **kwargs)

    monkeypatch.setattr(
        preset_passmanagers, "generate_preset_pass_manager", with_layout
    )
    submitted_targets: list[object] = []
    submitted_widths: list[int] = []
    options = {"environment": {"private": True, "job_tags": ["vqa"]}}

    class OfflineEstimator:
        def __init__(self, mode: object, options: dict[str, Any]):
            assert options == params.options
            assert options is not params.options
            submitted_targets.append(mode)
            self.options = SimpleNamespace()

        def run(self, pubs: list[Any]):
            [pub] = [EstimatorPub.coerce(item) for item in pubs]
            backend = selected if len(submitted_widths) == 0 else other
            assert pub.circuit.num_qubits == backend.num_qubits
            validate_isa_circuits([pub.circuit], backend.target)
            submitted_widths.append(pub.circuit.num_qubits)
            raw = StatevectorEstimator().run([pub]).result()
            remote_job = Mock()
            remote_job.job_id.return_value = f"offline-vqa-{len(submitted_widths)}"
            remote_job.result.return_value = [
                PubResult(raw[0].data, {"shots": self.options.default_shots})
            ]
            return remote_job

    monkeypatch.setattr(qiskit_ibm_runtime, "EstimatorV2", OfflineEstimator)
    measure = ExpectationMeasure(Observable(pZ @ pI), shots=128)
    source = QCircuit([Ry(theta, 0), measure], nb_qubits=2)
    cached = source.transpiled_for_device(device, backend_sim=other)
    vqa = VQAModule(source, device)
    fallback_lookup.assert_not_called()
    selected_lookup.assert_not_called()
    params = QiskitParams(instance="explicit-instance", options=options)
    if mode == ExecutionMode.JOB:
        rows = (vqa.evaluate([np.pi], provider_params=params),)
        expected = [-1]
    else:
        rows = vqa.evaluate_batch([[np.pi], [0.0]], mode=mode, provider_params=params)
        expected = [-1, 1]
    assert [row[0].expectation_values for row in rows] == pytest.approx(expected)
    for (item,) in rows:
        assert item.shots == 128
        assert item.job.id == "offline-vqa-1"
        assert item.job.status == JobStatus.DONE
    [result] = vqa.evaluate([0.0], provider_params=params)
    assert result.expectation_values == pytest.approx(1)
    assert result.shots == 128
    assert result.job.id == "offline-vqa-2"
    assert params.options == options
    assert submitted_widths == [3, 2]
    if mode == ExecutionMode.SESSION:
        session_lookup.assert_called_once_with(selected)
        assert submitted_targets == [session, other]
    else:
        session_lookup.assert_not_called()
        assert submitted_targets == [selected, other]
    assert selected_lookup.call_count == 2
    selected_lookup.assert_called_with(device, "explicit-instance")
    fallback_lookup.assert_not_called()
    assert source.transpiled_circuit[device] is cached


def test_vqa_on_ibm_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    from qiskit.transpiler import preset_passmanagers
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    fake_instances: list[FakeManilaV2] = []
    aer_instances: list[AerSimulator] = []
    fake_init = FakeManilaV2.__init__
    aer_init = AerSimulator.__init__
    aer_run = AerSimulator.run
    pass_manager = preset_passmanagers.generate_preset_pass_manager

    def init_fake(backend: FakeManilaV2) -> None:
        fake_instances.append(backend)
        fake_init(backend)

    def init_aer(simulator: AerSimulator, **options: Any) -> None:
        aer_instances.append(simulator)
        aer_init(simulator, **options)

    def seeded_run(simulator: AerSimulator, circuits: Any, **options: Any):
        assert getattr(simulator.options, "noise_model", None) is not None
        return aer_run(simulator, circuits, **(options | {"seed_simulator": 11}))

    def seeded_pass_manager(**options: Any):
        options["seed_transpiler"] = 11
        return pass_manager(**options)

    monkeypatch.setattr(FakeManilaV2, "__init__", init_fake)
    monkeypatch.setattr(AerSimulator, "__init__", init_aer)
    monkeypatch.setattr(AerSimulator, "run", seeded_run)
    monkeypatch.setattr(
        preset_passmanagers, "generate_preset_pass_manager", seeded_pass_manager
    )

    def evaluate() -> None:
        device = IBMSimulatedDevice.FakeManilaV2
        observable = circuit(measurement=ExpectationMeasure(Observable(pZ), shots=128))
        vqa = VQAModule(observable, device)
        single = vqa.evaluate([0.4], shots=256)[0]
        assert single.shots == 256
        assert single.expectation_values == pytest.approx(np.cos(0.4), abs=0.15)
        assert vqa.cost([0.4]) == pytest.approx(np.cos(0.4), abs=0.15)

        scalar = run(
            QCircuit([Ry(0.4, 0), ExpectationMeasure(Observable(pZ), shots=64)]),
            device,
        )
        assert isinstance(scalar, Result)
        assert scalar.shots == 64
        assert scalar.expectation_values == pytest.approx(np.cos(0.4), abs=0.20)

        # Routing the CX and embedding the reordered targets both affect the PUB.
        routed = QCircuit(3)
        routed.add(
            [
                X(0),
                CNOT(0, 2),
                Ry(theta, 2),
                ExpectationMeasure(
                    [Observable(pZ @ pI, label="Z2"), Observable(pI @ pZ, label="Z0")],
                    targets=[2, 0],
                    shots=128,
                ),
            ]
        )
        batch = VQAModule([observable, routed], device).evaluate_batch(
            [[0.4], [1.3]], shots=512
        )
        for angle, (plain, routed_result) in zip((0.4, 1.3), batch, strict=True):
            assert plain.shots == routed_result.shots == 512
            assert plain.expectation_values == pytest.approx(np.cos(angle), abs=0.20)
            assert routed_result.expectation_values == pytest.approx(
                {"Z2": -np.cos(angle), "Z0": -1}, abs=0.20
            )

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(evaluate).result()

    assert len(fake_instances) == len(aer_instances) == 1


def test_compile_once_and_bind_expressions(monkeypatch: pytest.MonkeyPatch) -> None:
    original = QCircuit.to_other_device
    calls = []

    def counted(self: QCircuit, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(QCircuit, "to_other_device", counted)
    source = circuit(2 * theta + phi)
    vqa = VQAModule(source, DEVICE, parameters=[theta, phi])
    for params in ([0.2, 0.1], [0.7, -0.2], [0.2, 0.1]):
        assert vqa.cost(params) == pytest.approx(np.cos(2 * params[0] + params[1]))
    assert len(calls) == 1
    assert source.transpiled_circuit == {}
    assert source.variables() == {theta, phi}


def test_shared_parameters_and_observable_dictionary() -> None:
    measure = ExpectationMeasure([Observable(pZ), Observable(pX)])
    vqa = VQAModule([circuit(theta, measure), circuit(theta)], DEVICE)
    assert vqa.variables == (theta,)
    assert vqa.cost([0.3]) == pytest.approx(2 * np.cos(0.3) + np.sin(0.3))


def test_custom_cost_with_classical_parameter() -> None:
    def loss(params: npt.NDArray[np.float64], results: Sequence[Result]) -> float:
        expectation = results[0].expectation_values
        assert not isinstance(expectation, dict)
        return float((params[1] * expectation - 0.5) ** 2 + params[1] ** 2)

    vqa = VQAModule(circuit(), DEVICE, parameters=[theta, scale], cost_function=loss)
    assert vqa.cost([0.2, 2]) == pytest.approx((2 * np.cos(0.2) - 0.5) ** 2 + 4)


def test_statevector_and_sampling() -> None:
    state = VQAModule(
        QCircuit([Ry(theta, 0)]),
        DEVICE,
        cost_function=lambda p, results: results[0].probabilities[1],
    )
    assert state.cost([0.4]) == pytest.approx(np.sin(0.2) ** 2)
    assert state.cost([0.8]) == pytest.approx(np.sin(0.4) ** 2)
    source = circuit(measurement=BasisMeasure(shots=32))
    sampled = VQAModule(
        source, DEVICE, cost_function=lambda p, results: sum(results[0].counts)
    )
    assert sampled.cost([0], shots=16) == 16
    assert sampled.cost([0]) == 32
    assert source.measurements[0].shots == 32


def test_failure_does_not_poison_template(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    module = importlib.import_module("mpqp.execution.vqa.vqa")
    vqa = VQAModule(circuit(), DEVICE)
    original = module.run

    def fail(binding: CircuitBinding, device: AvailableDevice, **kwargs: Any) -> Result:
        nested = binding.circuits[0]
        assert isinstance(nested, QCircuit)
        nested.transpiled_circuit[device] = object()
        raise RuntimeError("provider failure")

    monkeypatch.setattr(module, "run", fail)
    with pytest.raises(RuntimeError, match="provider failure"):
        vqa.evaluate([0.9])
    monkeypatch.setattr(module, "run", original)
    assert vqa.cost([0.2]) == pytest.approx(np.cos(0.2))


def test_optimizer_converges_and_preserves_configuration() -> None:
    options = {"gtol": 1e-7}
    callback_values = []
    config = OptimizerData(
        Optimizer.BFGS,
        [0.4],
        maxiter=30,
        optimizer_options=options,
        callback=lambda x: callback_values.append(x.copy()),
        jac=lambda x: np.array([-np.sin(x[0])]),
    )
    vqa = VQAModule(circuit(), DEVICE)
    result = vqa.minimize(config)
    assert result.loss == pytest.approx(-1, abs=1e-7)
    assert result.optimizer_results is not None
    assert result.optimizer_results.success
    assert result.loss_total
    assert callback_values
    assert options == {"gtol": 1e-7}
    assert config.init_params == [0.4]
    assert result.angles[theta] == pytest.approx(result.optimizer_results.x[0])


def test_trf_minimizes_custom_residuals_and_preserves_configuration() -> None:
    def residuals(
        params: npt.NDArray[np.float64], results: Sequence[Result]
    ) -> npt.NDArray[np.float64]:
        expectation = results[0].expectation_values
        assert not isinstance(expectation, dict)
        return np.array([expectation])

    options = {"gtol": 1e-12, "xtol": 1e-12, "ftol": 1e-12}
    config = OptimizerData(
        Optimizer.TRF,
        [0.4],
        maxiter=30,
        optimizer_options=options,
        bounds=[(0, np.pi)],
    )
    vqa = VQAModule(circuit(), DEVICE, residual_function=residuals)
    result = vqa.minimize(config)

    assert result.angles[theta] == pytest.approx(np.pi / 2, abs=1e-7)
    assert result.loss < 1e-12
    assert result.optimizer_results is not None
    assert result.loss == pytest.approx(2 * result.optimizer_results.cost)
    assert result.loss_total
    assert options == {"gtol": 1e-12, "xtol": 1e-12, "ftol": 1e-12}
    assert config.init_params == [0.4]


def test_trf_requires_a_residual_function() -> None:
    vqa = VQAModule(circuit(), DEVICE)
    with pytest.raises(ValueError, match="requires a residual_function"):
        vqa.minimize(OptimizerData(Optimizer.TRF, [0.4], maxiter=1))


@pytest.mark.parametrize("values", [[1, 2], [[1]], [float("nan")], [1j]])
def test_invalid_parameter_vectors(values: Any) -> None:
    with pytest.raises(ValueError):
        VQAModule(circuit(), DEVICE).evaluate(values)


def test_parameter_order_validation() -> None:
    source = QCircuit([Ry(theta, 0), Rz(phi, 0)])
    assert VQAModule(source, DEVICE).variables == (phi, theta)
    for order in ([theta], [theta, theta, phi]):
        with pytest.raises(ValueError):
            VQAModule(source, DEVICE, parameters=order)


def test_custom_optimizer_and_objective_override() -> None:
    def optimizer(
        fun: OptimizableFunc, initial: OptimizerInput, options: dict[str, object]
    ) -> tuple[float, OptimizerInput]:
        options["changed"] = True
        existing = options["existing"]
        assert isinstance(existing, list)
        existing.append(2)
        return fun([0.5]), [0.5]

    options: OptimizerOptions = MappingProxyType({"existing": [1]})
    config = OptimizerData(optimizer, [0.1], optimizer_options=options)
    vqa = VQAModule(circuit(), DEVICE)
    result = vqa.minimize(config, eval_func=lambda x: x[0] ** 2)
    assert result.loss == 0.25
    assert result.angles == {theta: 0.5}
    assert options == {"existing": [1]}


@pytest.mark.parametrize("initial_shots", [0, 32])
def test_sampling_statevector_switch_prepares_each_variant_once(
    monkeypatch: pytest.MonkeyPatch, initial_shots: int
) -> None:
    original = QCircuit.to_other_device
    calls = []

    def counted(self: QCircuit, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(QCircuit, "to_other_device", counted)
    source = circuit(measurement=BasisMeasure(shots=initial_shots))
    vqa = VQAModule(source, DEVICE)
    for angle in (0.4, 0.8):
        state = vqa.evaluate([angle], shots=0)[0]
        assert state.probabilities[1] == pytest.approx(np.sin(angle / 2) ** 2)
        sampled = vqa.evaluate([0.0], shots=16)[0]
        assert sum(sampled.counts) == 16
        assert sampled.counts[0] == 16
    assert len(calls) == 1
    assert source.measurements[0].shots == initial_shots


def test_circuit_binding_multiple_circuits_order_and_custom_cost() -> None:
    binding = CircuitBinding(
        [QCircuit([Ry(theta, 0)]), QCircuit([Ry(theta, 0)])],
        values=[{theta: 9.0}, {"theta": -9.0}],
        measurements=[
            ExpectationMeasure(Observable(pZ)),
            ExpectationMeasure(Observable(pX)),
        ],
        mode=BindingMode.ZIP,
    )

    def loss(params: npt.NDArray[np.float64], results: Sequence[Result]) -> float:
        first, second = (result.expectation_values for result in results)
        assert isinstance(first, float) and isinstance(second, float)
        return float(first + 2 * second + 0.1 * np.dot(params, params))

    vqa = VQAModule(binding, DEVICE, cost_function=loss)
    results = vqa.evaluate([0.4])
    assert [result.expectation_values for result in results] == pytest.approx(
        [np.cos(0.4), np.sin(0.4)]
    )
    assert vqa.cost([0.4]) == pytest.approx(
        np.cos(0.4) + 2 * np.sin(0.4) + 0.1 * 0.4**2
    )


def test_evaluate_and_parameter_batch_use_zip_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    module = importlib.import_module("mpqp.execution.vqa.vqa")
    original = module.run
    bindings: list[CircuitBinding] = []

    def inspected(binding: CircuitBinding, *args: Any, **kwargs: Any) -> Any:
        bindings.append(binding)
        return original(binding, *args, **kwargs)

    monkeypatch.setattr(module, "run", inspected)
    source = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        measurements=[
            ExpectationMeasure(Observable(pZ)),
            ExpectationMeasure(Observable(pX)),
        ],
    )
    vqa = VQAModule(source, DEVICE)
    batch = vqa.evaluate_batch([[0.0], [np.pi / 2]], mode=ExecutionMode.BATCH)
    assert len(bindings) == 1
    assert bindings[0].mode is BindingMode.ZIP
    executions = bindings[0].unroll()
    assert len(executions) == 4
    assert len({id(c) for c, _, _ in executions}) == 1
    assert executions[0][2] is executions[1][2]
    assert executions[2][2] is executions[3][2]
    assert executions[0][2] is not executions[2][2]
    assert [
        result.expectation_values for point in batch for result in point
    ] == pytest.approx([1, 0, 0, 1])


def test_byte_budgeted_blocks_preserve_payload_order_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit.result import Result as QiskitResult

    get_counts = QiskitResult.get_counts
    draws = (0, 1, 0, 0, 1)

    def controlled_counts(raw: QiskitResult, experiment: int = 0) -> dict[str, int]:
        # Aer supplies the deterministic bits. Use common draws for the H qubit
        # because changing the batch size also changes Aer's experiment seeds.
        counts = get_counts(raw, experiment)
        assert isinstance(counts, dict)
        prefix = next(iter(counts))[0]
        assert set(counts).issubset({f"{prefix}01", f"{prefix}11"})
        assert sum(counts.values()) == len(draws)
        return {f"{prefix}{bit}1": draws.count(bit) for bit in (0, 1)}

    monkeypatch.setattr(QiskitResult, "get_counts", controlled_counts)
    exact = QCircuit([Ry(theta, 1)], nb_qubits=2, label="exact")
    sampled = QCircuit(
        [
            X(0),
            H(2),
            Ry(theta, 3),
            BasisMeasure([3, 0, 2], c_targets=[2, 0, 1], shots=len(draws)),
        ],
        label="sampled",
    )
    vqa = VQAModule([exact, sampled], DEVICE)
    vectors = [[multiple * np.pi] for multiple in range(5)]
    expected = vqa.evaluate_batch(vectors)
    row_bytes = 4 * 24 + len(draws) * 17
    visited: list[list[float]] = []

    def points() -> Iterator[list[float]]:
        for vector in vectors:
            visited.append(vector)
            yield vector

    def check_block(block: tuple[tuple[Result, ...], ...], offset: int) -> None:
        for row, reference, (angle,) in zip(
            block,
            expected[offset : offset + len(block)],
            visited[offset:],
            strict=True,
        ):
            state, samples = row
            np.testing.assert_allclose(state.amplitudes, reference[0].amplitudes)
            np.testing.assert_allclose(
                state.amplitudes,
                [np.cos(angle / 2), np.sin(angle / 2), 0, 0],
                atol=1e-12,
            )
            np.testing.assert_allclose(state.probabilities, reference[0].probabilities)
            low_bit = round(angle / np.pi) % 2
            assert (
                samples.sparse_counts
                == reference[1].sparse_counts
                == {
                    4 + low_bit: 3,
                    6 + low_bit: 2,
                }
            )
            assert samples.samples == reference[1].samples
            for result, baseline in zip(row, reference, strict=True):
                assert result.device == baseline.device
                assert result.job.job_type == baseline.job.job_type
                assert result.job.mode == baseline.job.mode
                assert result.job.status == baseline.job.status
                assert result.job.id
                assert result.job.values == baseline.job.values
                assert result.job.measure == baseline.job.measure
                assert result.shots == baseline.shots
                assert result.input_circuit == baseline.input_circuit

    blocks = vqa.iter_evaluate_batches(points(), 2 * row_bytes)
    assert not visited
    offset = 0
    for block_length in (2, 2, 1):
        block = next(blocks)
        assert len(block) == block_length
        assert visited == vectors[: offset + block_length]
        check_block(block, offset)
        released = ref(block[-1][0])
        del block
        assert released() is None
        offset += block_length
    assert next(blocks, None) is None


def test_byte_budget_uses_effective_shots_and_rejects_oversized_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit_aer import AerSimulator

    vqa = VQAModule(QCircuit([Ry(theta, 1), BasisMeasure([1], shots=9)]), DEVICE)
    assert [len(block) for block in vqa.iter_evaluate_batches([[0], [1]], 34)] == [1, 1]
    single_shot = vqa.iter_evaluate_batches([[0], [1]], 34, shots=1)
    assert [len(block) for block in single_shot] == [2]
    exact = vqa.iter_evaluate_batches([[0], [1]], 96, shots=0)
    assert [len(block) for block in exact] == [1, 1]
    monkeypatch.setattr(AerSimulator, "run", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="96 bytes"):
        next(vqa.iter_evaluate_batches([[0]], 95, shots=0))
    with pytest.raises(ValueError, match="statevectors or samples"):
        next(VQAModule(circuit(), DEVICE).iter_evaluate_batches([[0]], 1024))
    with pytest.raises(ValueError, match="local IBM Aer"):
        remote = VQAModule(circuit(), IBMDevice.IBM_LEAST_BUSY)
        next(remote.iter_evaluate_batches([[0]], 1024))


@pytest.mark.parametrize("shots", [0, 16])
def test_byte_budget_copies_job_circuit_only_on_access(
    monkeypatch: pytest.MonkeyPatch, shots: int
) -> None:
    from mpqp.execution import job

    source = QCircuit([Ry(theta, 0), BasisMeasure([0], shots=shots)], nb_qubits=2)
    vqa = VQAModule(source, DEVICE)
    copies = Mock(wraps=deepcopy)
    monkeypatch.setattr(job, "deepcopy", copies)
    [((first,), (second,))] = vqa.iter_evaluate_batches([[0.0], [np.pi]], 4096)
    assert first.job.values == {"theta": 0.0}
    assert second.job.values == {"theta": np.pi}
    first_measure = second_measure = None
    if shots:
        assert first.sparse_counts == {0: shots}
        assert second.sparse_counts == {1: shots}
        first_measure = first.job.measure
        second_measure = second.job.measure
        assert isinstance(first_measure, BasisMeasure)
        assert isinstance(second_measure, BasisMeasure)
        first_measure.shots = 1
        assert second_measure.shots == shots
        assert source.measurements[0].shots == shots
        assert first.job.measure is first_measure
    else:
        np.testing.assert_allclose(first.probabilities, [1, 0, 0, 0])
        np.testing.assert_allclose(second.probabilities, [0, 0, 1, 0], atol=1e-12)
    assert not any(isinstance(call.args[0], QCircuit) for call in copies.call_args_list)

    first_circuit = first.job.circuit
    assert isinstance(first_circuit, QCircuit)
    first_circuit.instructions[0].targets[0] = 1
    assert first.job.circuit is first_circuit
    second_circuit = second.job.circuit
    assert isinstance(second_circuit, QCircuit)
    assert second_circuit.instructions[0].targets == [0]
    if shots:
        assert first_circuit.measurements[0] is first.job.measure is first_measure
        assert second_circuit.measurements[0] is second.job.measure is second_measure
    batch = BatchResult([first, second])
    assert first.input_circuit is not None
    assert batch.get_matching(circuit=first.input_circuit).results == [first, second]
    assert batch.get_matching(circuit=first_circuit).results == [first]


def test_cost_batch_applies_custom_post_processing_in_order() -> None:
    vqa = VQAModule(
        circuit(),
        DEVICE,
        cost_function=lambda params, results: float(
            results[0].expectation_values + params[0] ** 2
        ),
    )
    values = [0.0, 0.4, np.pi / 2]
    assert vqa.cost_batch([[value] for value in values]) == pytest.approx(
        [np.cos(value) + value**2 for value in values]
    )


def test_costs_and_residuals_use_overridden_evaluations() -> None:
    class CalibratedVQA(VQAModule):
        def evaluate(self, *args: Any, **kwargs: Any) -> tuple[Result, ...]:
            (result,) = super().evaluate(*args, **kwargs)
            return (Result(result.job, 0.25, None, result.shots),)

        def evaluate_batch(
            self, *args: Any, **kwargs: Any
        ) -> tuple[tuple[Result, ...], ...]:
            return tuple(
                (Result(result.job, 0.5, None, result.shots),)
                for (result,) in super().evaluate_batch(*args, **kwargs)
            )

    vqa = CalibratedVQA(
        circuit(),
        DEVICE,
        residual_function=lambda _, results: np.array([results[0].expectation_values]),
    )
    assert vqa.cost([0.0]) == 0.25
    np.testing.assert_array_equal(vqa.residuals([0.0]), [0.25])
    assert vqa.cost_batch([[0.0], [np.pi]]) == (0.5, 0.5)
    vqa.block_cost_function = lambda _, results: np.array(
        [row[0].expectation_values for row in results], dtype=float
    )
    assert vqa.cost_batch([[0.0], [np.pi]]) == (0.5, 0.5)
    budgeted = CalibratedVQA(
        circuit(),
        DEVICE,
        block_cost_function=vqa.block_cost_function,
        max_result_bytes=96,
    )
    with pytest.raises(ValueError, match="requires the built-in evaluate_batch"):
        budgeted.cost_batch([[0.0], [np.pi]])


@pytest.mark.parametrize("result_count", [1, 3])
def test_cost_batch_rejects_wrong_result_count(result_count: int) -> None:
    class WrongResultCountVQA(VQAModule):
        def evaluate_batch(
            self, *args: Any, **kwargs: Any
        ) -> tuple[tuple[Result, ...], ...]:
            results = super().evaluate_batch(*args, **kwargs)
            return (results[0],) * result_count

    vqa = WrongResultCountVQA(
        circuit(),
        DEVICE,
        batch_cost_function=lambda *_: pytest.fail("Batch cost callback was called"),
    )
    with pytest.raises(RuntimeError, match=f"{result_count} result rows for 2"):
        vqa.cost_batch([[0.0], [np.pi]])


@pytest.mark.parametrize("by_block", [False, True])
def test_vectorized_cost_receives_vectors_and_results_in_public_order(
    monkeypatch: pytest.MonkeyPatch, by_block: bool
) -> None:
    monkeypatch.setattr("mpqp.execution.vqa.vqa._LOCAL_BATCH_EXECUTIONS", 6)
    vectors = [[2.0, 0.4], [0.5, -0.7], [1.0, 0.2]]
    calls: list[int] = []
    previous_results: list[ref[Result]] = []
    evaluate_chunk = getattr(VQAModule, "_evaluate_chunk")

    def inspect_chunk(self: VQAModule, *args: Any, **kwargs: Any) -> Any:
        if by_block and previous_results:
            assert all(result() is None for result in previous_results)
        return evaluate_chunk(self, *args, **kwargs)

    monkeypatch.setattr(VQAModule, "_evaluate_chunk", inspect_chunk)

    def population_cost(
        params: npt.NDArray[np.float64], results: Sequence[Sequence[Result]]
    ) -> npt.NDArray[np.float64]:
        offset = sum(calls)
        calls.append(len(params))
        np.testing.assert_array_equal(params, vectors[offset : offset + len(params)])
        previous_results[:] = [ref(result) for row in results for result in row]
        first = np.array([row[0].expectation_values for row in results], dtype=float)
        second = np.array([row[1].probabilities[0] for row in results])
        third = np.array([row[2].expectation_values for row in results], dtype=float)
        return params[:, 0] * first + 3 * second + 5 * third

    vqa = VQAModule(
        [
            circuit(measurement=ExpectationMeasure(Observable(pZ), shots=0)),
            QCircuit([Ry(theta, 0)]),
            circuit(measurement=ExpectationMeasure(Observable(pX), shots=0)),
        ],
        DEVICE,
        parameters=[scale, theta],
        cost_function=lambda params, _: float(params[0]),
        batch_cost_function=None if by_block else population_cost,
        block_cost_function=population_cost if by_block else None,
    )
    assert vqa.cost(vectors[0]) == 2.0
    assert not calls
    assert vqa.cost_batch(vectors) == pytest.approx(
        [s * np.cos(t) + 3 * np.cos(t / 2) ** 2 + 5 * np.sin(t) for s, t in vectors]
    )
    assert calls == ([2, 1] if by_block else [3])
    assert all(result() is None for result in previous_results)
    assert not vqa.result.loss_total


def test_block_cost_matches_population_at_controlled_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit.result import Result as QiskitResult

    get_counts = QiskitResult.get_counts

    def controlled_counts(raw: QiskitResult, experiment: int) -> dict[str, int]:
        counts = get_counts(raw, experiment)
        bit = next(iter(counts))[-1]
        assert set(counts).issubset({f"0{bit}", f"1{bit}"})
        return {f"0{bit}": 3, f"1{bit}": 5}

    monkeypatch.setattr(QiskitResult, "get_counts", controlled_counts)
    sampled = QCircuit([Ry(theta, 0), H(1), BasisMeasure([0, 1], shots=8)])
    exact = QCircuit([Ry(theta, 0)])
    vectors = [[angle] for angle in (0.0, np.pi, np.pi, 0.0, np.pi)]
    calls: list[int] = []

    def cost(
        params: npt.NDArray[np.float64], results: Sequence[Sequence[Result]]
    ) -> list[float]:
        calls.append(len(params))
        return [
            angle + (8 - samples.sparse_counts.get(0, 0)) / 8 + state.probabilities[1]
            for (angle,), (samples, state) in zip(params, results, strict=True)
        ]

    whole = VQAModule([sampled, exact], DEVICE, batch_cost_function=cost)
    blocked = VQAModule(
        [sampled, exact], DEVICE, block_cost_function=cost, max_result_bytes=232
    )
    assert (
        blocked.cost_batch(vectors)
        == whole.cost_batch(vectors)
        == pytest.approx([5 / 8, np.pi + 2, np.pi + 2, 5 / 8, np.pi + 2])
    )
    assert calls == [2, 2, 1, 5]


def test_budgeted_block_cost_rejects_oversized_candidate_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit_aer import AerSimulator

    callback = Mock(side_effect=AssertionError)
    run = Mock(side_effect=AssertionError)
    monkeypatch.setattr(AerSimulator, "run", run)
    vqa = VQAModule(
        QCircuit([Ry(theta, 1), BasisMeasure([1], shots=1)]),
        DEVICE,
        block_cost_function=callback,
        max_result_bytes=95,
    )
    with pytest.raises(ValueError, match=r"must fit one result row \(96 bytes\)"):
        vqa.cost_batch([[0.0]], shots=0)
    run.assert_not_called()
    callback.assert_not_called()


@pytest.mark.parametrize(
    "costs", [0.0, [], [1.0, 2.0], [[1.0]], [np.nan], [np.inf], [1 + 0j], ["1"]]
)
@pytest.mark.parametrize("by_block", [False, True])
def test_vectorized_cost_rejects_invalid_output(costs: Any, by_block: bool) -> None:
    def cost(*_: Any) -> Any:
        return costs

    vqa = VQAModule(
        circuit(),
        DEVICE,
        batch_cost_function=None if by_block else cost,
        block_cost_function=cost if by_block else None,
    )
    with pytest.raises(ValueError, match="Batch cost function"):
        vqa.cost_batch([[0.4]])


def test_cannot_configure_both_vectorized_cost_callbacks() -> None:
    def cost(*_: Any) -> list[float]:
        return [0.0]

    with pytest.raises(ValueError, match="Choose either"):
        VQAModule(circuit(), DEVICE, batch_cost_function=cost, block_cost_function=cost)


def test_population_cost_propagates_callback_error_after_input_validation() -> None:
    error = RuntimeError("post-processing failed")

    def fail(*_: Any) -> Sequence[float]:
        raise error

    vqa = VQAModule(circuit(), DEVICE, batch_cost_function=fail)
    with pytest.raises(ValueError, match="parameter_batch"):
        vqa.cost_batch([])
    with pytest.raises(ValueError):
        vqa.cost_batch([[0.4], [0.1, 0.2]])
    with pytest.raises(RuntimeError) as exc_info:
        vqa.cost_batch([[0.4]])
    assert exc_info.value is error


def test_minimize_stages_carries_parameters_without_mutating_configs() -> None:
    initial_values = []

    def first_optimizer(
        fun: OptimizableFunc, initial: OptimizerInput, options: OptimizerOptions
    ) -> tuple[float, OptimizerInput]:
        initial_values.append(np.asarray(initial).copy())
        candidate = np.array([0.5])
        return fun(candidate), candidate

    def second_optimizer(
        fun: OptimizableFunc, initial: OptimizerInput, options: OptimizerOptions
    ) -> tuple[float, OptimizerInput]:
        initial_values.append(np.asarray(initial).copy())
        candidate = np.array([0.25])
        return fun(candidate), candidate

    stages = [
        OptimizerData(first_optimizer, init_params=[0.8]),
        OptimizerData(second_optimizer),
    ]
    vqa = VQAModule(circuit(), DEVICE)
    results = vqa.minimize_stages(stages, eval_func=lambda x: float(x[0] ** 2))

    assert initial_values[0] == pytest.approx([0.8])
    assert initial_values[1] == pytest.approx([0.5])
    assert [result.loss for result in results] == pytest.approx([0.25, 0.0625])
    assert stages[0].init_params == [0.8]
    assert stages[1].init_params is None


def test_minimize_stages_validates_stage_configuration() -> None:
    vqa = VQAModule(circuit(), DEVICE)
    with pytest.raises(ValueError, match="at least one stage"):
        vqa.minimize_stages([])
    with pytest.raises(ValueError, match="one value per optimizer stage"):
        vqa.minimize_stages([OptimizerData(Optimizer.BFGS)], shots=[10, 20])


def test_shot_priority_and_vqa_provider_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        measurements=BasisMeasure(),
        shots=24,
    )
    module = importlib.import_module("mpqp.execution.vqa.vqa")
    original = module.run
    seen: list[dict[str, Any]] = []

    def inspected(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "run", inspected)
    params = QiskitParams(instance="instance")
    vqa = VQAModule(binding, DEVICE, provider_params=params)
    assert sum(vqa.evaluate([0])[0].counts) == 24
    assert seen[-1]["provider_params"] is params
    override = QiskitParams(instance="override")
    assert (
        sum(
            vqa.evaluate(
                [0],
                shots=7,
                mode=ExecutionMode.BATCH,
                provider_params=override,
            )[0].counts
        )
        == 7
    )
    assert seen[-1]["mode"] is ExecutionMode.BATCH
    assert seen[-1]["provider_params"] is override


def test_cmaes_returns_best_candidate_and_preserves_options() -> None:
    pytest.importorskip("cma")
    popsize = 6
    options = {
        "seed": 42,
        "verbose": -9,
        "sigma0": 0.3,
        "tolfun": 1e-10,
        "popsize": popsize,
    }
    before = options.copy()
    callbacks = []
    tested: list[tuple[tuple[float, ...], float]] = []
    vqa = VQAModule(
        circuit(),
        DEVICE,
        parameters=[theta, scale],
    )

    def cost(x: OptimizerInput) -> float:
        value = float(np.dot(x, x))
        tested.append((tuple(x), value))
        return value

    result = vqa.minimize(
        OptimizerData(
            Optimizer.CMAES,
            [0.4, 0.6],
            maxiter=100,
            optimizer_options=options,
            callback=lambda x: callbacks.append(x.copy()),
        ),
        eval_func=cost,
    )
    assert result.loss < 1e-7
    assert result.loss == pytest.approx(min(result.loss_total))
    assert sum(value**2 for value in result.angles.values()) == pytest.approx(
        result.loss
    )
    assert callbacks
    assert len(result.generation_best) == len(callbacks)
    assert len(tested) == len(callbacks) * popsize
    for generation, (loss, parameters) in enumerate(result.generation_best):
        start = popsize * generation
        population = tested[start : start + popsize]
        assert loss == min(cost for _, cost in population)
        assert (parameters, loss) in population
    assert options == before


@pytest.mark.parametrize(
    ("maxiter", "extra_options", "criterion", "limit"),
    [(2, {}, "maxiter", 2), (20, {"tolfun": 1.0}, "tolfun", 1.0)],
)
def test_cmaes_reports_native_stopping_condition(
    maxiter: int, extra_options: dict[str, float], criterion: str, limit: float
) -> None:
    pytest.importorskip("cma")
    vqa = VQAModule(circuit(), DEVICE, parameters=[theta, scale])
    result = vqa.minimize(
        OptimizerData(
            Optimizer.CMAES,
            [0.4, 0.6],
            maxiter=maxiter,
            optimizer_options={"seed": 42, "verbose": -9, **extra_options},
        ),
        eval_func=lambda x: float(np.dot(x, x)),
    )
    optimizer = result.optimizer_results
    assert optimizer is not None
    assert optimizer.termination_criteria == {criterion: limit}
    assert optimizer.message == criterion
    if criterion == "maxiter":
        assert len(result.generation_best) == maxiter
    else:
        assert 0 < len(result.generation_best) < maxiter


@pytest.mark.parametrize("by_block", [False, True])
def test_cmaes_uses_vectorized_cost_for_every_generation(by_block: bool) -> None:
    pytest.importorskip("cma")
    tested: list[npt.NDArray[np.float64]] = []
    callbacks: list[tuple[float, ...]] = []

    def population_cost(
        params: npt.NDArray[np.float64], results: Sequence[Sequence[Result]]
    ) -> list[float]:
        offset = 10 * (sum(map(len, tested)) // 4)
        tested.append(params.copy())
        return [float(2 * row[0].probabilities[0] - 1 + offset) for row in results]

    vqa = VQAModule(
        QCircuit([Ry(theta, 0)]),
        DEVICE,
        batch_cost_function=None if by_block else population_cost,
        block_cost_function=population_cost if by_block else None,
        max_result_bytes=96 if by_block else None,
    )

    def callback(params: OptimizerInput) -> None:
        callbacks.append(tuple(params))
        assert len(vqa.result.generation_best) == len(callbacks)

    solution = vqa.minimize(
        OptimizerData(
            Optimizer.CMAES,
            [1.0],
            maxiter=2,
            optimizer_options={"seed": 42, "verbose": -9, "popsize": 4},
            callback=callback,
        )
    )
    assert [len(block) for block in tested] == ([2, 2, 2, 2] if by_block else [4, 4])
    populations = np.concatenate(tested).reshape(2, 4, 1)
    expected = np.concatenate(
        [np.cos(populations[0, :, 0]), 10 + np.cos(populations[1, :, 0])]
    )
    assert solution.loss_total == pytest.approx(expected)
    for offset, population, (loss, params) in zip(
        (0, 10), populations, solution.generation_best
    ):
        best = int(np.argmin(np.cos(population[:, 0])))
        assert loss == pytest.approx(offset + np.cos(population[best, 0]))
        assert params == tuple(population[best])
    first, second = solution.generation_best
    assert second[0] > first[0]
    assert callbacks == [first[1], first[1]]
    assert solution.loss == pytest.approx(min(solution.loss_total))
    assert solution.loss == pytest.approx(np.cos(solution.angles[theta]))


@pytest.mark.parametrize("width", [1, 2])
def test_exact_evaluation_detaches_circuits_only_on_access(
    monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    source = QCircuit([Ry(theta, 0)], nb_qubits=2)
    vqa = VQAModule([source] * width, DEVICE)
    with monkeypatch.context() as patch:
        patch.setattr(
            QCircuit, "__deepcopy__", Mock(side_effect=AssertionError), raising=False
        )
        results = vqa.evaluate([np.pi])
    assert len(results) == width
    for result in results:
        np.testing.assert_allclose(result.probabilities, [0, 0, 1, 0], atol=1e-12)
    job = results[0].job.circuit
    recorded = results[0].input_circuit
    assert isinstance(job, QCircuit) and recorded is not None
    job.instructions[0].targets[0] = 1
    assert recorded.instructions[0].targets == [0]
    recorded.instructions[0].targets[0] = 1
    for result in (*results[1:], *vqa.evaluate([np.pi])):
        assert result.input_circuit is not None
        assert isinstance(result.job.circuit, QCircuit)
        assert result.input_circuit.instructions[0].targets == [0]
        assert result.job.circuit.instructions[0].targets == [0]


def test_exact_aer_rebinds_prepared_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    import qiskit_aer
    from qiskit_aer.backends import aer_compiler

    vqa = VQAModule([QCircuit([Ry(theta, 0)]), QCircuit([Ry(2 * theta, 0)])], DEVICE)
    assemble = Mock(wraps=aer_compiler.assemble_circuits)
    monkeypatch.setattr(aer_compiler, "assemble_circuits", assemble)

    def check(points: list[float]) -> None:
        rows = vqa.evaluate_batch([[point] for point in points])
        assert len(rows) == len(points)
        for point, row in zip(points, rows):
            assert len(row) == 2
            for factor, result in enumerate(row, start=1):
                angle = factor * point / 2
                np.testing.assert_allclose(
                    result.amplitudes, [np.cos(angle), np.sin(angle)], atol=1e-12
                )

    check([0.3])
    check([0.8, -0.5, 1.1])
    check([0.2])
    if qiskit_aer.__version__ == "0.17.2":
        assert assemble.call_count == 1
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(check, [-0.1, 0.6]).result()
        assert assemble.call_count == 2
    monkeypatch.setattr(qiskit_aer, "__version__", "unsupported")
    standard = Mock(wraps=qiskit_aer.AerSimulator.run)
    monkeypatch.setattr(
        qiskit_aer.AerSimulator, "run", lambda *a, **kw: standard(*a, **kw)
    )
    check([0.7])
    standard.assert_called_once()


@pytest.mark.parametrize("mutation", ["append", "gate", "provider_cache", "job_gate"])
def test_result_mutation_does_not_change_vqa_template(mutation: str) -> None:
    vqa = VQAModule(QCircuit([X(0)]), DEVICE)
    results = vqa.evaluate_batch([[], []])
    first_job = results[0][0].job.circuit
    other_job = results[1][0].job.circuit
    assert isinstance(first_job, QCircuit) and isinstance(other_job, QCircuit)
    if mutation == "job_gate":
        first_job.instructions[0].targets[0] = 1
    exposed = results[0][0].input_circuit
    other = results[1][0].input_circuit
    assert exposed is not None and other is not None
    if mutation == "append":
        exposed.add(X(0))
    elif mutation == "gate":
        exposed.instructions[0].targets[0] = 1
    elif mutation == "provider_cache":
        from qiskit import QuantumCircuit

        compiled = exposed.transpiled_circuit[DEVICE]
        assert isinstance(compiled, QuantumCircuit)
        compiled.x(0)
    assert len(other.instructions) == 1
    assert other.instructions[0].targets == [0]
    assert exposed.instructions[0].targets == ([1] if mutation == "gate" else [0])
    assert other_job.instructions[0].targets == [0]
    np.testing.assert_allclose(vqa.evaluate([])[0].probabilities, [0, 1])


def test_concurrent_batches_own_their_circuit_and_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    module = importlib.import_module("mpqp.execution.vqa.vqa")
    original = module.run
    ready = Barrier(2, timeout=10)
    bindings: list[CircuitBinding] = []

    def inspected(binding: CircuitBinding, *args: Any, **kwargs: Any) -> Any:
        bindings.append(binding)
        ready.wait()
        return original(binding, *args, **kwargs)

    vqa = VQAModule(circuit(measurement=BasisMeasure(shots=32)), DEVICE)
    monkeypatch.setattr(module, "run", inspected)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(vqa.evaluate_batch, [[0.0], [np.pi]], 10)
        second = pool.submit(vqa.evaluate_batch, [[np.pi], [0.0]], 20)
        assert [point[0].counts for point in first.result()] == [[10, 0], [0, 10]]
        assert [point[0].counts for point in second.result()] == [[0, 20], [20, 0]]

    left, right = [binding.unroll() for binding in bindings]
    assert left[0][0] is left[1][0]
    assert left[0][2] is left[1][2]
    assert left[0][0] is not right[0][0]
    assert left[0][2] is not right[0][2]


def test_mixed_shot_counts_preserve_point_and_circuit_order() -> None:
    circuits = [
        QCircuit([Ry(theta, 0), BasisMeasure([0], shots=shots)])
        for shots in (10, 20, 10)
    ]
    vqa = VQAModule(circuits, DEVICE)
    results = vqa.evaluate_batch([[0], [np.pi]])
    assert [[r.shots for r in point] for point in results] == [[10, 20, 10]] * 2
    assert [r.counts for r in results[0]] == [[10, 0], [20, 0], [10, 0]]
    assert [r.counts for r in results[1]] == [[0, 10], [0, 20], [0, 10]]
    assert [r.shots for r in vqa.evaluate([0], shots=30)] == [30, 30, 30]
    assert [c.measurements[0].shots for c in circuits] == [10, 20, 10]


@pytest.mark.parametrize(
    "device, limit, batch_sizes",
    [
        (DEVICE, 2, [2, 1, 1] * 3),
        (DEVICE, 8, [6, 2, 3, 1]),
    ],
)
def test_batch_sizes_and_result_error_order(
    monkeypatch: pytest.MonkeyPatch,
    device: IBMDevice,
    limit: int,
    batch_sizes: list[int],
) -> None:
    from importlib import import_module

    module = import_module("mpqp.execution.vqa.vqa")
    original = module.run
    sizes: list[int] = []

    def inspected(
        binding: CircuitBinding, target: AvailableDevice, **kwargs: Any
    ) -> BatchResult:
        assert target is device
        batch: BatchResult = original(binding, DEVICE, **kwargs)
        sizes.append(len(batch))
        for result in batch:
            executable = result.job.circuit
            assert isinstance(executable, QCircuit) and executable.label is not None
            assert result.job.values is not None
            (angle,) = result.job.values.values()
            assert isinstance(angle, float)
            result.error = int(executable.label) + angle
        return batch

    monkeypatch.setattr(module, "_LOCAL_BATCH_EXECUTIONS", limit)
    monkeypatch.setattr(module, "run", inspected)
    shots = (10, 20, 10, 10)
    vqa = VQAModule(
        [
            QCircuit([Ry(theta, 0), BasisMeasure(shots=shots)], label=str(index))
            for index, shots in enumerate(shots)
        ],
        DEVICE,
    )
    vqa.backend = device
    angles = [0.0, np.pi, 2 * np.pi]
    results = vqa.evaluate_batch([[angle] for angle in angles])
    assert sizes == batch_sizes
    assert [[result.shots for result in point] for point in results] == [
        list(shots)
    ] * 3
    for point, angle in zip(results, angles):
        assert [result.error for result in point] == [i + angle for i in range(4)]
        expected = [[0, s] if angle == np.pi else [s, 0] for s in shots]
        assert [result.counts for result in point] == expected
