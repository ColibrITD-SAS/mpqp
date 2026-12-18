"""Fit a scaled quantum expectation with successive local optimizers."""

from typing import Sequence

import numpy as np
import numpy.typing as npt
from sympy import symbols

from mpqp import ExpectationMeasure, IBMDevice, Observable, QCircuit, Ry, pZ
from mpqp.execution.result import Result
from mpqp.execution.vqa import Optimizer, OptimizerData, VQAModule, VQAResult
from mpqp.execution.vqa.vqa import OptimizerBounds


def make_module(depth: int = 1, with_boundary: bool = False) -> VQAModule:
    """Fit scale * cos(depth * theta) to 0.5, with scale constrained toward 1."""
    scale, theta = symbols("scale theta")
    circuit = QCircuit(
        [
            Ry(depth * theta, 0),
            ExpectationMeasure(Observable(pZ)),
        ]
    )

    def residuals(
        parameters: npt.NDArray[np.float64], results: Sequence[Result]
    ) -> npt.NDArray[np.float64]:
        scale = parameters[0]
        expectation = results[0].expectation_values
        assert isinstance(expectation, float)
        values = [scale * expectation - 0.5, scale - 1.0]
        if with_boundary:
            values.append(scale * expectation**2 - 0.25)
        return np.asarray(values)

    def cost(parameters: npt.NDArray[np.float64], results: Sequence[Result]) -> float:
        values = residuals(parameters, results)
        return float(values @ values)

    return VQAModule(
        circuit,
        IBMDevice.AER_SIMULATOR,
        parameters=[scale, theta],
        cost_function=cost,
        residual_function=residuals,
    )


def residual_jacobian(
    parameters: npt.NDArray[np.float64], depth: int = 1, with_boundary: bool = False
) -> npt.NDArray[np.float64]:
    """Differentiate the complete residuals, including classical scaling."""
    scale, theta = parameters
    expectation = np.cos(depth * theta)
    derivative = -depth * np.sin(depth * theta)
    rows = [[expectation, scale * derivative], [1.0, 0.0]]
    if with_boundary:
        rows.append([expectation**2, 2 * scale * expectation * derivative])
    return np.asarray(rows)


def optimize_stages(bounds: OptimizerBounds | None = None) -> tuple[VQAResult, ...]:
    """Run exact TRF then BFGS (L-BFGS-B when bounds are supplied)."""
    module = make_module()
    stages = [
        OptimizerData(
            Optimizer.TRF,
            init_params=[1.2, 0.3],
            jac=residual_jacobian,
            bounds=bounds,
            maxiter=100,
        ),
        OptimizerData(
            Optimizer.BFGS if bounds is None else Optimizer.L_BFGS_B,
            bounds=bounds,
            maxiter=100,
        ),
    ]
    return module.minimize_stages(stages)


if __name__ == "__main__":
    for result in optimize_stages():
        print(result)
