"""Optimize a two-qubit Bell state using MIMIQ circuit bindings.

Run ``python examples/scripts/mimiq_vqa.py`` for local Exaqt execution.
Choose ``--device cloud-mps`` or ``--device cloud-statevector`` after configuring
an account with ``setup_connections``. Cloud modes submit at most 24 jobs,
with 2048 shots and a one-minute execution limit per job.

The ansatz is Ry(theta) on qubit 0 followed by CNOT(0, 1). Its energy for
H = -(ZZ + XX)/2 is -(1 + sin(theta))/2, with exact minimum -1 at theta = pi/2.
MIMIQ supplies basis samples; a callable cost computes the Pauli correlations
for MPQP's classical minimizer.
"""

import argparse
import json
from math import sin
from numbers import Complex
from typing import cast

import numpy as np
from sympy import Symbol

from mpqp import (
    CNOT,
    BasisMeasure,
    CircuitBinding,
    HadamardBasis,
    MIMIQDevice,
    Optimizer,
    QCircuit,
    Ry,
    minimize,
    run,
)
from mpqp.execution.providers.providers_params import MimiqParams
from mpqp.execution.vqa.vqa import OptimizerInput


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--device', choices=['local', 'cloud-mps', 'cloud-statevector'], default='local'
    )
    args = parser.parse_args()
    device = {
        'local': MIMIQDevice.LOCAL_STATEVECTOR,
        'cloud-mps': MIMIQDevice.CLOUD_MPS,
        'cloud-statevector': MIMIQDevice.CLOUD_STATEVECTOR,
    }[args.device]
    theta = Symbol('theta')
    circuit = QCircuit([Ry(theta, 0), CNOT(0, 1)], nb_qubits=2)
    measurements = [
        BasisMeasure([0, 1], shots=2048),
        BasisMeasure([0, 1], shots=2048, basis=HadamardBasis()),
    ]
    settings = MimiqParams(seed=7, bonddim=4, entdim=4, timelimit=1)
    evaluations = 0

    def objective(parameters: OptimizerInput) -> float:
        nonlocal evaluations
        if evaluations >= 12:
            raise RuntimeError('The VQA evaluation limit was reached.')
        evaluations += 1
        sweep = CircuitBinding(
            circuit, values={theta: cast(Complex, float(parameters[0]))}
        )
        binding = CircuitBinding(sweep, measurements=measurements)
        results = run(
            binding, device, provider_params=settings, display_breakpoints=False
        )
        zz, xx = [
            float(np.dot([1, -1, -1, 1], result.probabilities)) for result in results
        ]
        return -0.5 * (zz + xx)

    energy, parameters = minimize(
        objective,
        Optimizer.COBYLA,
        init_params=[0.2],
        optimizer_options={'maxiter': 12, 'rhobeg': 1.0, 'tol': 0.04},
    )
    angle = float(parameters[0])
    print(
        json.dumps(
            {
                'device': args.device,
                'energy': energy,
                'theta': angle,
                'analytic_energy': -0.5 * (1 + sin(angle)),
                'known_minimum': -1.0,
                'evaluations': evaluations,
                'executions': 2 * evaluations,
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
