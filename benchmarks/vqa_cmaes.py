"""Compare population-batched CMA-ES restarts under a shared evaluation cap."""

import argparse
from dataclasses import dataclass
from statistics import median
from typing import Callable, Sequence

import numpy as np
import numpy.typing as npt
from sympy import Symbol

from mpqp import ExpectationMeasure, IBMDevice, Observable, QCircuit
from mpqp.execution.vqa.optimizer import Optimizer, OptimizerInput, run_optimizer
from mpqp.execution.vqa.vqa import VQAModule
from mpqp.gates import Ry

Vector = npt.NDArray[np.float64]
BatchObjective = Callable[[Sequence[Vector]], Sequence[float]]
POPULATION = 8
TOLERANCE = 1e-8
RESTART_METHODS = ("fixed", "ipop", "bipop")


class BudgetExhausted(Exception):
    """The next full population exceeds the remaining budget."""


@dataclass
class Trial:
    best_gap: float
    evaluations: int
    runs: int


def make_objective(name: str) -> tuple[BatchObjective, Vector, float]:
    if name == "ising":
        # Ferromagnetic ring with a field favoring |1111> over |0000>.
        n = 4
        spins = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        energies = -np.sum(spins * np.roll(spins, 1, axis=1), axis=1)
        energies = energies + np.sum(spins, axis=1) / 4
        angles = [Symbol(f"theta{i}") for i in range(n)]
        circuit = QCircuit([Ry(angle, i) for i, angle in enumerate(angles)])
        circuit.add(ExpectationMeasure(Observable(np.diag(energies))))
        vqa = VQAModule(circuit, IBMDevice.AER_SIMULATOR, parameters=angles)
        return vqa.cost_batch, np.full(n, 0.2), -5.0

    def objective(points: Sequence[Vector]) -> list[float]:
        values = np.stack(points)
        terms = values**2
        if name == "rastrigin":
            terms += 10 * (1 - np.cos(2 * np.pi * values))
        return np.sum(terms, axis=1).tolist()

    return objective, np.full(4, 1.2), 0.0


def trial(
    method: str,
    objective: BatchObjective,
    initial: Vector,
    optimum: float,
    seed: int,
    budget: int,
) -> tuple[Trial, list[float]]:
    import cma

    options = {
        "seed": seed,
        "popsize": POPULATION,
        "verbose": -9,
        "verb_log": 0,
        "eval_final_mean": False,
    }
    rng = np.random.default_rng(seed)
    sigma = 0.5
    evaluations = runs = 0
    popsize = POPULATION
    started = False
    best = float("inf")
    initial_losses: list[float] = []

    def initial_point() -> list[float]:
        if runs == 0:
            return initial.tolist()
        return rng.uniform(-np.pi, np.pi, size=initial.size).tolist()

    def start_run(es: cma.CMAEvolutionStrategy) -> None:
        nonlocal popsize, started
        popsize = es.popsize
        started = False

    def evaluate(points: Sequence[Vector]) -> list[float]:
        nonlocal best, evaluations, runs, started
        if len(points) != popsize:
            raise RuntimeError("CMA-ES requested an incomplete population")
        if evaluations + popsize > budget:
            raise BudgetExhausted
        losses = list(objective(points))
        if len(losses) != popsize or not np.isfinite(losses).all():
            raise ValueError("Expected one finite loss per candidate")
        if not started:
            runs += 1
            started = True
        if runs == 1:
            initial_losses.extend(losses)
        evaluations += popsize
        best = min(best, min(losses))
        return losses

    def reject_scalar(_: OptimizerInput) -> float:
        raise RuntimeError("CMA-ES requested a scalar evaluation")

    try:
        if method == "reference":
            loss, _ = run_optimizer(
                reject_scalar,
                Optimizer.CMAES,
                initial,
                {**options, "sigma0": sigma},
                batch_eval=evaluate,
            )
            if loss != best:
                raise RuntimeError("Reference result differs from the evaluated best")
        else:
            cma.fmin2(
                None,
                initial_point,
                sigma,
                options,
                parallel_objective=evaluate,
                restarts=9,
                incpopsize=1 if method == "fixed" else 2,
                bipop=method == "bipop",
                init_callback=start_run,
            )
    except BudgetExhausted:
        pass
    return Trial(best - optimum, evaluations, runs), initial_losses


def compare(name: str, seeds: int, budget: int) -> None:
    objective, initial, optimum = make_objective(name)
    results: dict[str, list[Trial]] = {
        method: [] for method in ("reference", *RESTART_METHODS)
    }
    for seed in range(1, seeds + 1):
        reference, reference_losses = trial(
            "reference", objective, initial, optimum, seed, budget
        )
        results["reference"].append(reference)
        for method in RESTART_METHODS:
            sample, initial_losses = trial(
                method, objective, initial, optimum, seed, budget
            )
            if initial_losses != reference_losses:
                raise RuntimeError(f"{method} diverged before its first restart")
            results[method].append(sample)

    print(f"\n{name} | {seeds} paired seeds | cap {budget} evaluations")
    print("method       median gap  solved    evals min–max    runs min–max  W/T/L")
    reference = results["reference"]
    for method, samples in results.items():
        gaps = [sample.best_gap for sample in samples]
        evaluations = [sample.evaluations for sample in samples]
        runs = [sample.runs for sample in samples]
        wins = sum(
            a.best_gap < b.best_gap - TOLERANCE for a, b in zip(samples, reference)
        )
        losses = sum(
            a.best_gap > b.best_gap + TOLERANCE for a, b in zip(samples, reference)
        )
        solved = sum(gap <= TOLERANCE for gap in gaps)
        print(
            f"{method:10} {median(gaps):12.3g} {solved:7} "
            f"{min(evaluations):8}–{max(evaluations):<7} "
            f"{min(runs):7}–{max(runs):<6} {wins}/{seeds-wins-losses}/{losses}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--objective",
        choices=("sphere", "rastrigin", "ising"),
        nargs="+",
        default=["sphere", "rastrigin", "ising"],
    )
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()
    if args.budget < POPULATION or args.seeds < 1:
        parser.error(f"Provide at least {POPULATION} evaluations and one seed")
    for name in args.objective:
        compare(name, args.seeds, args.budget)


if __name__ == "__main__":
    main()
