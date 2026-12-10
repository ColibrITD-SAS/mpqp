"""Measure construction, sampling, and result lookup for a full-width basis."""

import argparse
from time import perf_counter

from benchmarks.vqa_aer import peak_memory_mib
from mpqp import BasisMeasure, IBMDevice, QCircuit, X, run
from mpqp.execution.result import BatchResult


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, default=14)
    parser.add_argument("--sparse", action="store_true", help="Read only sparse counts")
    args = parser.parse_args()

    start = perf_counter()
    circuit = QCircuit([X(0), BasisMeasure(shots=128)], nb_qubits=args.qubits)
    constructed = perf_counter()
    batch = run([circuit], IBMDevice.AER_SIMULATOR_STATEVECTOR)
    sampled = perf_counter()
    assert isinstance(batch, BatchResult)
    outcome = 1 << (args.qubits - 1)
    if args.sparse:
        assert batch[0].sparse_counts == {outcome: 128}
    else:
        assert batch[0].counts[outcome] == 128
        assert sum(batch[0].counts) == 128
    assert batch.get_matching(circuit=circuit).results == batch.results
    finished = perf_counter()

    print(
        f"{args.qubits} qubits, {'sparse' if args.sparse else 'dense'} counts, "
        f"construction {constructed - start:.6f} s, "
        f"sampling {sampled - constructed:.3f} s, "
        f"counts and lookup {finished - sampled:.6f} s, "
        f"{peak_memory_mib():.1f} MiB peak"
    )


if __name__ == "__main__":
    main()
