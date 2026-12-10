"""Measure local VQA throughput and process memory with Aer."""

import argparse
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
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


def sampling_workload(args: argparse.Namespace) -> tuple[VQAModule, list[np.ndarray]]:
    theta = Symbol("theta")
    circuit = QCircuit(args.qubits)
    for _ in range(args.layers):
        for target in range(args.qubits):
            circuit.add(Ry(theta, target))
        for target in range(args.qubits - 1):
            circuit.add(CNOT(target, target + 1))
    circuit.add(BasisMeasure([0], shots=128))
    vqa = VQAModule(circuit, IBMDevice.AER_SIMULATOR_STATEVECTOR)
    return vqa, list(np.linspace(0, np.pi, args.points).reshape(-1, 1))


def euler_workload(args: argparse.Namespace) -> tuple[VQAModule, list[np.ndarray]]:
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
    vqa = VQAModule(circuits, IBMDevice.AER_SIMULATOR, parameters=parameters)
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
    point_limit: int,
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
        for start in range(0, len(points), point_limit):
            vectors = points[start : start + point_limit]
            block = vqa.evaluate_batch(vectors)
            assert len(block) == len(vectors)
            for index, row in enumerate(block, start):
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
            del block
    print(f"Aer (executions, parallel experiments, state threads): {sorted(settings)}")


def measure_statevectors(args: argparse.Namespace) -> None:
    import psutil

    vqa, points = euler_workload(args) if args.euler else psr_workload(args)
    circuit_count = 2 if args.euler else 1
    reference_count = min(len(points), EULER_POPULATION) if args.euler else len(points)
    process = psutil.Process()
    point_limit = args.batch // circuit_count
    elapsed = []
    live_rss = []
    with aer_configuration(args):
        warmup = vqa.evaluate(points[0])
        state_bytes = sum(r.amplitudes.nbytes + r.probabilities.nbytes for r in warmup)
        del warmup
        baseline_rss = process.memory_info().rss / 2**20
        for _ in range(args.repeat):
            start = perf_counter()
            if args.release:
                for offset in range(0, len(points), point_limit):
                    block = vqa.evaluate_batch(points[offset : offset + point_limit])
                    del block
                elapsed.append(perf_counter() - start)
                live_rss.append(process.memory_info().rss / 2**20)
            else:
                results = vqa.evaluate_batch(points)
                elapsed.append(perf_counter() - start)
                live_rss.append(process.memory_info().rss / 2**20)
                del results
        peak = peak_memory_mib()
    validate_statevectors(
        vqa, points, args, point_limit if args.release else len(points), reference_count
    )

    executions = circuit_count * len(points)
    rate = [executions / duration for duration in elapsed]
    live_points = min(len(points), point_limit) if args.release else len(points)
    payload = live_points * state_bytes / 2**20
    print(
        f"{executions} executions, {median(rate):.1f} executions/s "
        f"({min(rate):.1f}–{max(rate):.1f}), "
        f"{peak:.1f} MiB peak, RSS {baseline_rss:.1f} MiB before and "
        f"{median(live_rss):.1f} MiB after evaluation, "
        f"{payload:.2f} MiB maximum live state payload"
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
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument(
        "--euler", action="store_true", help="Use the H-DES Euler statevectors"
    )
    workload.add_argument(
        "--hdes-psr", choices=("md", "cfd"), help="Use one field of an H-DES PSR case"
    )
    parser.add_argument("--field", choices=("F_0", "F_1"), default="F_0")
    parser.add_argument(
        "--release",
        action="store_true",
        help="Release each statevector block immediately",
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
        )
        < 1
    ):
        parser.error("Numeric arguments must be positive.")
    if args.experiments > args.threads:
        parser.error("Parallel experiments must fit within the thread budget.")
    if args.release and not (args.euler or args.hdes_psr):
        parser.error("--release requires --euler or --hdes-psr.")
    if args.euler and args.batch < 2:
        parser.error("The Euler workload requires room for two circuits.")
    if args.euler or args.hdes_psr:
        measure_statevectors(args)
        return

    vqa, points = sampling_workload(args)
    elapsed = []
    with aer_configuration(args):
        vqa.evaluate(points[0])
        for _ in range(args.repeat):
            start = perf_counter()
            results = vqa.evaluate_batch(points)
            elapsed.append(perf_counter() - start)
            assert len(results) == args.points
            assert results[0][0].counts == [128, 0]
            del results
    print(
        f"{args.points / median(elapsed):.1f} executions/s, {peak_memory_mib():.1f} MiB peak"
    )


if __name__ == "__main__":
    main()
