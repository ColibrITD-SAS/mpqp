"""Measure local VQA throughput and process memory with Aer."""

import argparse
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from importlib import import_module
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.jobs import AerJob
from sympy import Symbol

from mpqp import BasisMeasure, IBMDevice, QCircuit
from mpqp.execution.job import JobType
from mpqp.execution.providers import ibm
from mpqp.execution.result import Result
from mpqp.execution.vqa.vqa import VQAModule
from mpqp.gates import CNOT, CZ, Rx, Ry

EULER_POPULATION = 13


def peak_memory_mib() -> float:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20

    from resource import RUSAGE_SELF, getrusage

    return getrusage(RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 2**10
    )


def sampling_workload(
    args: argparse.Namespace, make_module: Callable[..., VQAModule] = VQAModule
) -> tuple[VQAModule, list[np.ndarray]]:
    theta = Symbol("theta")
    circuit = QCircuit(args.qubits)
    for _ in range(args.layers):
        for target in range(args.qubits):
            circuit.add(Ry(theta, target))
        for target in range(args.qubits - 1):
            circuit.add(CNOT(target, target + 1))
    targets = list(range(args.qubits)) if args.all_targets else [0]
    circuit.add(BasisMeasure(targets, shots=args.shots))
    vqa = make_module(circuit, IBMDevice.AER_SIMULATOR_STATEVECTOR)
    return vqa, list(np.linspace(0, np.pi, args.points).reshape(-1, 1))


def euler_workload(
    args: argparse.Namespace, make_module: Callable[..., VQAModule] = VQAModule
) -> tuple[VQAModule, list[np.ndarray]]:
    """Reproduce the quantum part of the H-DES stationary Euler population."""
    circuits = []
    parameters = []
    for field in ("density", "velocity"):
        angles = [Symbol(f"{field}_{target}") for target in range(args.qubits)]
        parameters.extend([Symbol(f"{field}_scale"), *angles])
        circuit = QCircuit(args.qubits)
        for target, angle in enumerate(angles):
            circuit.add(Rx(angle, target))
        for target in range(args.qubits - 1):
            circuit.add(CZ(target, target + 1))
        circuit.add(BasisMeasure(list(range(args.qubits)), shots=0))
        circuits.append(circuit)
    vqa = make_module(circuits, IBMDevice.AER_SIMULATOR, parameters=parameters)
    rng = np.random.default_rng(1741)
    candidates = rng.normal(0.0, 0.15, (EULER_POPULATION, len(parameters)))
    candidates[:, [0, args.qubits + 1]] += 1.0
    return vqa, [candidates[i % EULER_POPULATION] for i in range(args.points)]


def psr_workload(args: argparse.Namespace) -> tuple[VQAModule, list[np.ndarray]]:
    psr = import_module("HDES.methods.hdes.jacobian.psr")
    config = import_module("parameters_configuration.hdes_params")
    case = "md" if args.hdes_psr == "md" else "cfd_euler"
    use_case = import_module(f"parameters_configuration.use_cases.{case}")
    build = getattr(use_case, f"build_{case}_use_case")
    session = config.build_quantum_session(build())
    name = args.field
    function = session.model.eq_group.functions[name]
    depth = function.depth if session.model.ansatz_params.ansatz.is_periodic() else 1
    prepared = psr._prepare_psr(session, name, depth)
    assert prepared.module is not None
    angles = session.model.initial_parameters_by_func[name][1:]
    points = psr.shifted_parameters(angles, depth, np.pi / 2, prepared.active)
    return prepared.module, list(points)


@contextmanager
def aer_configuration(args: argparse.Namespace) -> Iterator[None]:
    run = AerSimulator.run

    def configured_run(self: AerSimulator, *args_run: Any, **kwargs: Any) -> Any:
        return run(
            self,
            *args_run,
            max_parallel_threads=args.threads,
            max_parallel_experiments=args.experiments,
            max_parallel_shots=1,
            seed_simulator=1741,
            **kwargs,
        )

    module = import_module("mpqp.execution.vqa.vqa")
    with patch.object(module, "_LOCAL_BATCH_EXECUTIONS", args.batch):
        with patch.object(AerSimulator, "run", configured_run):
            yield


def validate_statevectors(
    vqa: VQAModule,
    points: Sequence[np.ndarray],
    args: argparse.Namespace,
    reference_count: int,
) -> None:
    serial = argparse.Namespace(**(vars(args) | {"threads": 1, "experiments": 1}))
    with aer_configuration(serial):
        reference = [vqa.evaluate(point) for point in points[:reference_count]]

    settings = set()
    aer_result = AerJob.result

    def inspect_result(self: AerJob, timeout: float | None = None) -> Any:
        result = aer_result(self, timeout=timeout)
        settings.add(
            (
                len(result.results),
                result.metadata["parallel_experiments"],
                result.results[0].metadata["parallel_state_update"],
            )
        )
        return result

    with aer_configuration(args), patch.object(AerJob, "result", inspect_result):
        offset = 0
        for block in result_blocks(vqa, points, args):
            for index, row in enumerate(block, offset):
                expected_row = reference[index % reference_count]
                for actual, expected in zip(row, expected_row, strict=True):
                    np.testing.assert_allclose(
                        actual.amplitudes, expected.amplitudes, atol=1e-12, rtol=1e-12
                    )
                    np.testing.assert_allclose(
                        actual.probabilities,
                        expected.probabilities,
                        atol=1e-12,
                        rtol=1e-12,
                    )
            offset += len(block)
            del row, actual, block
        assert offset == len(points)
    print(f"Aer (executions, parallel experiments, state threads): {sorted(settings)}")


def result_blocks(
    vqa: VQAModule, points: Sequence[np.ndarray], args: argparse.Namespace
) -> Iterator[tuple[tuple[Result, ...], ...]]:
    if args.max_result_bytes is None:
        yield vqa.evaluate_batch(points)
    else:
        yield from vqa.iter_evaluate_batches(points, args.max_result_bytes)


def payload_bytes(result: Result) -> int:
    if result.job.job_type == JobType.STATE_VECTOR:
        return result.amplitudes.nbytes + result.state_vector.probabilities.nbytes
    return sum(16 + (len(sample.bin_str) + 7) // 8 for sample in result.samples)


def measure_costs(args: argparse.Namespace) -> None:
    max_rows = 0

    def cost(params: np.ndarray, results: Sequence[Sequence[Result]]) -> list[float]:
        nonlocal max_rows
        max_rows = max(max_rows, len(params))
        if args.euler:
            return [sum(result.probabilities[0] for result in row) for row in results]
        return [
            sum(result.sparse_counts.get(0, 0) / result.shots for result in row)
            for row in results
        ]

    if args.cost == "population":
        make_module = partial(VQAModule, batch_cost_function=cost)
    else:
        make_module = partial(
            VQAModule, block_cost_function=cost, max_result_bytes=args.max_result_bytes
        )
    workload = euler_workload if args.euler else sampling_workload
    vqa, points = workload(args, make_module)
    elapsed = []
    losses: tuple[float, ...] = ()
    with aer_configuration(args):
        for _ in range(args.repeat):
            start = perf_counter()
            losses = vqa.cost_batch(points)
            elapsed.append(perf_counter() - start)
            assert len(losses) == len(points)
    digest = sha256(np.asarray(losses, dtype="<f8").tobytes()).hexdigest()
    print(
        f"{args.cost}: {len(losses)} costs, {max_rows} rows per callback at most, "
        f"{peak_memory_mib():.1f} MiB peak, median {median(elapsed):.3f} s, "
        f"SHA-256 {digest}"
    )


def measure(args: argparse.Namespace) -> None:
    import psutil

    if args.cost is not None:
        measure_costs(args)
        return

    if args.euler:
        vqa, points = euler_workload(args)
    elif args.hdes_psr:
        vqa, points = psr_workload(args)
    else:
        vqa, points = sampling_workload(args)

    process = psutil.Process()
    elapsed = []
    simulation_times = []
    extraction_times = []
    live_rss = []
    peak_payload = 0
    simulate = AerSimulator._execute_circuits
    extract = ibm.extract_result
    simulation = extraction = 0.0

    def timed_simulation(self: AerSimulator, *pos: Any, **kw: Any) -> Any:
        nonlocal simulation
        start = perf_counter()
        output = simulate(self, *pos, **kw)
        simulation += perf_counter() - start
        return output

    def timed_extraction(*pos: Any, **kw: Any) -> Any:
        nonlocal extraction
        start = perf_counter()
        result = extract(*pos, **kw)
        extraction += perf_counter() - start
        return result

    with aer_configuration(args):
        circuit_count = len(vqa.evaluate(points[0]))
        baseline_rss = process.memory_info().rss / 2**20
        with (
            patch.object(AerSimulator, "_execute_circuits", timed_simulation),
            patch.object(ibm, "extract_result", timed_extraction),
        ):
            for _ in range(args.repeat):
                simulation = extraction = 0.0
                rows = 0
                start = perf_counter()
                for block in result_blocks(vqa, points, args):
                    payload = sum(
                        payload_bytes(result) for row in block for result in row
                    )
                    peak_payload = max(peak_payload, payload)
                    if args.max_result_bytes is None:
                        live_rss.append(process.memory_info().rss / 2**20)
                    else:
                        assert payload <= args.max_result_bytes
                    if rows == 0 and not (args.euler or args.hdes_psr):
                        assert block[0][0].sparse_counts == {0: args.shots}
                    rows += len(block)
                    del block
                assert rows == len(points)
                elapsed.append(perf_counter() - start)
                simulation_times.append(simulation)
                extraction_times.append(extraction)
                if args.max_result_bytes is not None:
                    live_rss.append(process.memory_info().rss / 2**20)
        peak = peak_memory_mib()
    if args.euler or args.hdes_psr:
        reference_count = (
            min(len(points), EULER_POPULATION) if args.euler else len(points)
        )
        validate_statevectors(vqa, points, args, reference_count)

    executions = circuit_count * len(points)
    rate = [executions / duration for duration in elapsed]
    print(
        f"{executions} executions, {median(rate):.1f} executions/s "
        f"({min(rate):.1f}–{max(rate):.1f}), "
        f"{peak:.1f} MiB peak, RSS {baseline_rss:.1f} MiB before and "
        f"{median(live_rss):.1f} MiB after evaluation, "
        f"{peak_payload / 2**20:.2f} MiB maximum live result payload"
    )
    print(
        f"Median total {median(elapsed) * 1000:.1f} ms, "
        f"Aer simulation {median(simulation_times) * 1000:.1f} ms, "
        f"MPQP extraction {median(extraction_times) * 1000:.1f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", type=int, default=128, help="Maximum executions per submission"
    )
    parser.add_argument("--points", type=int, default=512)
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument(
        "--layers", type=int, default=2, help="Layers in the sampling workload"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--experiments", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--shots", type=int, default=128, help="Shots in the sampling workload"
    )
    parser.add_argument("--all-targets", action="store_true", help="Sample all qubits")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument(
        "--euler", action="store_true", help="Use the H-DES Euler statevectors"
    )
    workload.add_argument(
        "--hdes-psr", choices=("md", "cfd"), help="Use one field of an H-DES PSR case"
    )
    parser.add_argument("--field", choices=("F_0", "F_1"), default="F_0")
    parser.add_argument(
        "--cost", choices=("population", "block"), help="Measure the cost callback"
    )
    parser.add_argument(
        "--max-result-bytes",
        type=int,
        help="Budget for results released after each block",
    )
    args = parser.parse_args()
    if (
        min(
            args.batch,
            args.points,
            args.qubits,
            args.layers,
            args.repeat,
            args.experiments,
            args.threads,
            args.shots,
            args.max_result_bytes if args.max_result_bytes is not None else 1,
        )
        < 1
    ):
        parser.error("Numeric arguments must be positive.")
    if args.experiments > args.threads:
        parser.error("Parallel experiments must fit within the thread budget.")
    if args.cost is not None and args.hdes_psr:
        parser.error("Cost measurements support the sampling and Euler workloads.")
    if args.cost == "population" and args.max_result_bytes is not None:
        parser.error(
            "Use --cost block to apply a result byte budget to a cost callback."
        )
    measure(args)


if __name__ == "__main__":
    main()
