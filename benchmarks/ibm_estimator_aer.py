"""Compare fresh and reused IBM Runtime Estimators through local MPQP runs."""

import argparse
from importlib.metadata import version
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import EstimatorV2
from sympy import Symbol

from mpqp import BatchResult, CircuitBinding, IBMDevice, QCircuit, run
from mpqp.gates import CNOT, Ry
from mpqp.measures import ExpectationMeasure, Observable, pI, pX, pZ


def workloads() -> dict[str, tuple[QCircuit | CircuitBinding, int]]:
    scalar = QCircuit([Ry(0.3, 0), ExpectationMeasure(Observable(pZ), shots=64)])

    qubits = 6
    theta = Symbol("theta")
    circuit = QCircuit(qubits)
    for layer in range(2):
        for target in range(qubits):
            circuit.add(Ry(theta / (target + 1) + 0.2 * layer, target))
        for target in range(qubits - 1):
            circuit.add(CNOT(target, target + 1))
    observables = [
        Observable(pZ @ pI @ pI @ pI @ pI @ pI, label="Z0"),
        Observable(pZ @ pZ @ pI @ pI @ pI @ pI, label="Z0Z1"),
        Observable(pX @ pI @ pI @ pI @ pI @ pI, label="X0"),
    ]
    circuit.add(ExpectationMeasure(observables, shots=512))
    sweep = CircuitBinding(
        circuit, values=[{theta: float(angle)} for angle in np.linspace(0.2, 1, 16)]
    )
    return {"one qubit": (scalar, 64), "six-qubit sweep": (sweep, 512)}


def compare(
    circuit: QCircuit | CircuitBinding, shots: int, repeats: int, calls: int
) -> None:
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    aer_run = AerSimulator.run

    def seeded_run(backend: AerSimulator, circuits: Any, **options: Any) -> Any:
        return aer_run(
            backend,
            circuits,
            **(options | {"seed_simulator": 1741, "max_parallel_threads": 1}),
        )

    construction_times = []
    reuse = False
    cached: EstimatorV2 | None = None

    def estimator(mode: AerSimulator, options: dict[str, int]) -> EstimatorV2:
        nonlocal cached
        assert isinstance(mode, AerSimulator) and mode.options.noise_model is None
        assert options == {"default_shots": shots}
        if reuse and cached is not None:
            return cached
        start = perf_counter()
        instance = EstimatorV2(mode=mode, options=options)
        construction_times.append(perf_counter() - start)
        if reuse:
            cached = instance
        return instance

    def values() -> list[float | dict[str, float]]:
        result = run(circuit, device)
        rows = result.results if isinstance(result, BatchResult) else [result]
        return [row.expectation_values for row in rows]

    fresh_times, reused_times = [], []
    with patch.object(AerSimulator, "run", seeded_run), patch(
        "qiskit_ibm_runtime.EstimatorV2", estimator
    ):
        fresh_values = values()
        reuse = True
        reused_values = values()
        assert fresh_values == reused_values == values()
        if isinstance(circuit, CircuitBinding):
            assert len(fresh_values) == 16
        else:
            z = fresh_values[0]
            assert isinstance(z, float) and abs(z - np.cos(0.3)) < 0.15
        construction_times.clear()

        for repeat in range(repeats):
            for reuse in (False, True) if repeat % 2 == 0 else (True, False):
                start = perf_counter()
                for _ in range(calls):
                    run(circuit, device)
                elapsed = (perf_counter() - start) / calls
                (reused_times if reuse else fresh_times).append(elapsed)

    assert len(construction_times) == repeats * calls
    construction = median(construction_times)
    fresh = median(fresh_times)
    reused = median(reused_times)
    gains = [
        100 * (1 - reused_time / fresh_time)
        for fresh_time, reused_time in zip(fresh_times, reused_times, strict=True)
    ]
    print(
        f"  Construction: {construction * 1e6:.0f} us "
        f"({100 * construction / fresh:.2f}% of fresh)"
    )
    print(f"  Fresh: {fresh * 1e3:.2f} ms; reused: {reused * 1e3:.2f} ms")
    print(
        f"  Paired gain: {median(gains):+.2f}% "
        f"(range {min(gains):+.2f}% to {max(gains):+.2f}%)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--calls", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1 or args.calls < 1:
        parser.error("--repeats and --calls must be positive")
    packages = ("qiskit", "qiskit-aer", "qiskit-ibm-runtime")
    print(", ".join(f"{package} {version(package)}" for package in packages))
    for name, (circuit, shots) in workloads().items():
        print(f"{name}, {shots} shots")
        compare(circuit, shots, args.repeats, args.calls)
