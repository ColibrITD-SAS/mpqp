"""Measure repeated local TKET batches through the MPQP public API."""

from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
from sympy import Symbol

from mpqp import CNOT, BasisMeasure, CircuitBinding, QCircuit, QUANTINUUMDevice, Ry, run
from mpqp.execution.providers import quantinuum
from mpqp.execution.providers.providers_params import QuantinuumParams

if TYPE_CHECKING:
    from pytket.backends.backend import Backend
    from pytket.circuit import Circuit


def measure(device: QUANTINUUMDevice, level: int, qubits: int, depth: int) -> None:
    sampling = device == QUANTINUUMDevice.TKET_AER_SIMULATOR
    circuit = QCircuit(qubits)
    symbols: list[Symbol] = []
    for layer in range(depth):
        for qubit in range(qubits):
            symbol = Symbol(f"theta_{qubit}_{layer}")
            symbols.append(symbol)
            circuit.add(Ry(symbol, qubit))
        for qubit in range(qubits - 1):
            circuit.add(CNOT(qubit, qubit + 1))

    angles = [0.0, np.pi, 0.0, np.pi] if sampling else [0.0, np.pi, 0.23, -0.7]
    binding = CircuitBinding(
        circuit,
        values=[dict.fromkeys(symbols, angle) for angle in angles],
        measurements=BasisMeasure(shots=32) if sampling else None,
    )
    params = QuantinuumParams(level)
    create = quantinuum._get_local_tket_backend  # pyright: ignore[reportPrivateUsage]
    symbolic_options = (
        quantinuum._symbolic_compilation_options  # pyright: ignore[reportPrivateUsage]
    )
    creation_times: list[int] = []
    compilation_times: list[int] = []

    def timed_creation(device: QUANTINUUMDevice) -> "Backend":
        start = perf_counter_ns()
        backend = create(device)
        creation_times.append(perf_counter_ns() - start)
        return backend

    def timed_compilation(
        backend: "Backend",
        device: QUANTINUUMDevice,
        circuits: list["Circuit"],
        level: int,
    ) -> list["Circuit"]:
        start = perf_counter_ns()
        compiled = backend.get_compiled_circuits(
            circuits, optimisation_level=level, **symbolic_options(device, circuits)
        )
        compilation_times.append(perf_counter_ns() - start)
        return compiled

    run(binding, device, provider_params=params)
    baseline_times: list[int] = []
    cached_times: list[int] = []
    for _ in range(8):
        with (
            patch.object(quantinuum, "_get_local_tket_backend", timed_creation),
            patch.object(quantinuum, "_compile_local_tket_binding", timed_compilation),
        ):
            start = perf_counter_ns()
            baseline = run(binding, device, provider_params=params)
            baseline_times.append(perf_counter_ns() - start)
        start = perf_counter_ns()
        cached = run(binding, device, provider_params=params)
        cached_times.append(perf_counter_ns() - start)
        for expected, actual in zip(baseline, cached, strict=True):
            if sampling:
                assert actual.counts == expected.counts
            else:
                np.testing.assert_allclose(
                    actual.amplitudes, expected.amplitudes, atol=1e-12
                )

    print(
        f"{device.name}, level {level}, {qubits} qubits, depth {depth}\n"
        f"  Backend {median(creation_times) / 1e6:.2f} ms, "
        f"compilation {median(compilation_times) / 1e6:.2f} ms\n"
        f"  Batch {median(baseline_times) / 1e6:.2f} ms without cache, "
        f"{median(cached_times) / 1e6:.2f} ms with cache enabled"
    )


if __name__ == "__main__":
    for device in (
        QUANTINUUMDevice.TKET_AER_SIMULATOR,
        QUANTINUUMDevice.TKET_AER_STATEVECTOR_SIMULATOR,
        QUANTINUUMDevice.TKET_QULACS_SIMULATOR,
    ):
        for level, qubits, depth in [(0, 6, 4), (1, 6, 4), (2, 4, 3)]:
            measure(device, level, qubits, depth)
