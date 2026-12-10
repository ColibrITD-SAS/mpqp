"""Measure local VQA sampling throughput and peak process memory with Aer."""

import argparse
import sys
from importlib import import_module
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
from qiskit_aer import AerSimulator
from sympy import Symbol

from mpqp import BasisMeasure, IBMDevice, QCircuit
from mpqp.execution.vqa.vqa import VQAModule
from mpqp.gates import CNOT, Ry


def peak_memory_mib() -> float:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20

    from resource import RUSAGE_SELF, getrusage

    return getrusage(RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 2**10
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", type=int, default=128, help="VQA executions per batch"
    )
    parser.add_argument("--points", type=int, default=512)
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--experiments", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    theta = Symbol("theta")
    circuit = QCircuit(args.qubits)
    for _ in range(args.layers):
        for target in range(args.qubits):
            circuit.add(Ry(theta, target))
        for target in range(args.qubits - 1):
            circuit.add(CNOT(target, target + 1))
    circuit.add(BasisMeasure([0], shots=128))
    vqa = VQAModule(circuit, IBMDevice.AER_SIMULATOR_STATEVECTOR)
    points = list(np.linspace(0, np.pi, args.points).reshape(-1, 1))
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

    elapsed: list[float] = []
    module = import_module("mpqp.execution.vqa.vqa")
    with patch.object(module, "_LOCAL_BATCH_EXECUTIONS", args.batch, create=True):
        with patch.object(AerSimulator, "run", configured_run):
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
