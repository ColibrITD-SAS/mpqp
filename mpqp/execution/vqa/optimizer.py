"""SciPy and CMA-ES minimization for variational algorithms."""

from collections.abc import Mapping
from copy import deepcopy
from enum import Enum
from typing import (
    Callable,
    Optional,
    Sequence,
    SupportsFloat,
    SupportsIndex,
    Union,
    cast,
)

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult
from scipy.optimize import minimize as scipy_minimize

OptimizerInput = Union[list[float], npt.NDArray[np.float64]]
OptimizableFunc = Callable[[OptimizerInput], float]
OptimizerOptions = Mapping[str, object]


class Optimizer(Enum):
    """Enum used to select the optimizer for the VQA."""

    BFGS = "BFGS"
    L_BFGS_B = "L-BFGS-B"
    COBYLA = "COBYLA"
    POWELL = "POWELL"
    NELDER_MEAD = "Nelder-Mead"
    SLSQP = "SLSQP"
    TRF = "trf"

    CMAES = "CMAES"


def run_optimizer(
    eval_func: OptimizableFunc,
    method: Optimizer,
    init_params: OptimizerInput,
    optimizer_options: Optional[OptimizerOptions] = None,
    callback: Optional[Callable[[OptimizerInput], None]] = None,
    batch_eval: Optional[
        Callable[[Sequence[npt.NDArray[np.float64]]], Sequence[float]]
    ] = None,
    generation_best: Optional[list[tuple[float, tuple[float, ...]]]] = None,
) -> tuple[float, npt.NDArray[np.float64]]:
    """Return the best loss and parameters. See :func:`run_optimizer_result`."""
    result = run_optimizer_result(
        eval_func,
        method,
        init_params,
        optimizer_options,
        callback,
        batch_eval,
        generation_best,
    )
    return float(result.fun), np.asarray(result.x, dtype=float)


def run_optimizer_result(
    eval_func: OptimizableFunc,
    method: Optimizer,
    init_params: OptimizerInput,
    optimizer_options: Optional[OptimizerOptions] = None,
    callback: Optional[Callable[[OptimizerInput], None]] = None,
    batch_eval: Optional[
        Callable[[Sequence[npt.NDArray[np.float64]]], Sequence[float]]
    ] = None,
    generation_best: Optional[list[tuple[float, tuple[float, ...]]]] = None,
) -> OptimizeResult:
    """Minimize an objective using SciPy or the optional CMA-ES implementation.

    Args:
        eval_func: Objective evaluated at a parameter vector.
        method: Optimizer to run.
        init_params: Initial parameter vector.
        optimizer_options: Optimizer-specific options, copied before use.
            CMA-ES accepts ``sigma0`` for its initial search scale.
        callback: Function receiving the current parameters after each iteration.
            For CMA-ES, these are the best parameters seen so far.
        batch_eval: Optional population evaluator for CMA-ES. Results must
            follow the order of candidate vectors. Ignored by SciPy optimizers.
        generation_best: Optional list to append each CMA-ES generation's lowest
            cost and corresponding parameters to before calling ``callback``.

    Returns:
        Best loss and parameters in a SciPy result. For CMA-ES,
        ``termination_criteria`` contains the native stopping conditions
        and ``message`` lists their names.

    Raises:
        ImportError: If CMA-ES is selected but the ``cma`` package is unavailable.

    Note:
        This function does not modify the supplied optimizer options.
    """

    options = deepcopy(dict(optimizer_options or {}))

    x0 = np.asarray(init_params, dtype=float)

    if method == Optimizer.CMAES:
        import cma

        sigma0 = float(
            cast(SupportsFloat | SupportsIndex | str, options.pop("sigma0", 0.5))
        )
        es = cma.CMAEvolutionStrategy([float(x) for x in x0], sigma0, options)

        while not (stop := es.stop()):
            solutions = es.ask()

            if batch_eval is not None:
                candidates = [np.asarray(x, dtype=float) for x in solutions]
                fit = [float(v) for v in batch_eval(candidates)]
            else:
                fit = [float(eval_func(np.asarray(x, dtype=float))) for x in solutions]

            best_member = None
            if generation_best is not None:
                best_index = min(
                    range(len(fit)), key=lambda i: (np.isnan(fit[i]), fit[i])
                )
                best_member = fit[best_index], tuple(map(float, solutions[best_index]))

            es.tell(solutions, fit)
            es.disp()

            if generation_best is not None and best_member is not None:
                generation_best.append(best_member)
            if callback is not None:
                callback(np.asarray(es.best.x, dtype=float))

        return OptimizeResult(
            fun=float(es.result.fbest),
            x=np.asarray(es.result.xbest, dtype=float),
            termination_criteria=dict(stop),
            message=", ".join(stop),
        )

    return scipy_minimize(
        eval_func,
        x0=x0,
        method=method.value,
        options=options,
        callback=callback,
    )
