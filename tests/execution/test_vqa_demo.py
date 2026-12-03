"""Run the versioned VQA example through the public MPQP API."""

import numpy as np
import pytest

from examples.scripts.vqa_demo import make_module, optimize_stages, residual_jacobian
from mpqp.execution.vqa import Optimizer

pytestmark = pytest.mark.provider("qiskit")


@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("method", [Optimizer.TRF, Optimizer.BFGS])
@pytest.mark.parametrize("with_boundary", [False, True])
def test_demo_jacobian_matches_finite_difference(
    depth: int, method: Optimizer, with_boundary: bool
) -> None:
    module = make_module(depth, with_boundary)
    point = np.array([1.2, 0.23])
    jacobian = residual_jacobian(point, depth, with_boundary)
    if method == Optimizer.TRF:
        objective = module.residuals
        actual = jacobian
    else:
        objective = module.cost
        actual = 2 * module.residuals(point) @ jacobian
    step = 1e-6
    columns = [
        (objective(point + step * unit) - objective(point - step * unit)) / (2 * step)
        for unit in np.eye(len(point))
    ]
    expected = (
        np.column_stack(columns) if method == Optimizer.TRF else np.array(columns)
    )
    np.testing.assert_allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize("bounds", [None, [(0.8, 2.0), (0.0, 2.0)]])
def test_demo_optimization_stages(bounds: list[tuple[float, float]] | None) -> None:
    results = optimize_stages(bounds)
    assert len(results) == 2
    for result in results:
        assert result.loss < 1e-10
        scale, theta = result.angles.values()
        assert scale == pytest.approx(1.0, abs=1e-5)
        assert np.cos(theta) == pytest.approx(0.5, abs=1e-5)
        if bounds is not None:
            assert all(
                lower <= value <= upper
                for value, (lower, upper) in zip(result.angles.values(), bounds)
            )
