from math import cos, sin
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from sympy import Symbol

from mpqp.core.binding import BindingMode, CircuitBinding
from mpqp.core.circuit import QCircuit
from mpqp.core.instruction.measurement import BasisMeasure
from mpqp.core.instruction.measurement.expectation_value import (
    ExpectationMeasure,
    Observable,
)
from mpqp.core.instruction.measurement.pauli_string import (
    pI,
    pX,
    pZ,
)
from mpqp.execution.devices import AWSDevice
from mpqp.gates import *

t = Symbol("t")
r = Symbol("r")
c1 = QCircuit([Ry(t, 0), Rx(r, 0)])
c2 = QCircuit([Rz(t, 0), Rz(r, 0)])
o = [
    ExpectationMeasure([Observable(pZ)], optimize_measurement=False, shots=100),
    ExpectationMeasure([Observable(pX - pZ)], optimize_measurement=False, shots=100),
]


@pytest.mark.provider("braket")
def test_native_observable_translation_is_cached_across_parameter_rows():
    from mpqp.translation.braket import (
        _cached_observable_translation_info,  # pyright: ignore[reportPrivateUsage]
    )

    measurement = ExpectationMeasure(
        Observable(pZ), optimize_measurement=False, shots=100
    )
    cache = {}
    translation_info = ([], [1])

    with patch(
        "mpqp.translation.braket.observable_translation_info",
        return_value=translation_info,
    ) as translate:
        first = _cached_observable_translation_info(measurement, cache)
        second = _cached_observable_translation_info(measurement, cache)

    assert first is translation_info
    assert second is translation_info
    translate.assert_called_once_with(measurement)


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "circuit, nbr_results, nbr_entries",
    [
        (
            CircuitBinding(
                [
                    CircuitBinding(
                        c1, values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}]
                    )
                ],
                measurements=o,
                mode=BindingMode.ZIP,
            ),
            4,
            6,
        ),
        (
            CircuitBinding(
                [CircuitBinding(c1, measurements=o)],
                values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                mode=BindingMode.ZIP,
            ),
            4,
            6,
        ),
        (
            CircuitBinding(
                c1,
                values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                measurements=o,
                mode=BindingMode.ZIP,
            ),
            2,
            3,
        ),
        (
            CircuitBinding(
                [c1, c2],
                values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                measurements=o,
                mode=BindingMode.PRODUCT,
            ),
            8,
            12,
        ),
        (
            CircuitBinding(
                [c1, c2],
                values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                measurements=o,
                mode=BindingMode.ZIP,
            ),
            2,
            3,
        ),
        (
            CircuitBinding(
                c1,
                measurements=o,
                mode=BindingMode.ZIP,
            ),
            2,
            3,
        ),
        (
            CircuitBinding(
                [
                    c2,
                    CircuitBinding(
                        c1, values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}]
                    ),
                ],
                measurements=o,
                mode=BindingMode.ZIP,
            ),
            3,
            5,
        ),
        (
            CircuitBinding(
                [
                    c2,
                    CircuitBinding(
                        c1,
                        values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                        mode=BindingMode.ZIP,
                    ),
                ],
                measurements=o,
                mode=BindingMode.PRODUCT,
            ),
            6,
            9,
        ),
        (
            CircuitBinding(
                [c2, CircuitBinding(c1)],
                values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                measurements=o,
                mode=BindingMode.PRODUCT,
            ),
            8,
            12,
        ),
    ],
)
def test_translation_nbr_jobs(
    circuit: CircuitBinding, nbr_results: int, nbr_entries: int
):
    from mpqp.translation.braket import circuitbinding_to_programset

    ps, contexts = circuitbinding_to_programset(
        circuit, AWSDevice.BRAKET_LOCAL_SIMULATOR, flatten=True
    )
    assert ps.total_executables == nbr_entries
    assert len(contexts) == nbr_results
    assert ps.total_executables == sum(
        (
            len(context.eigenvalues or [])
            if context.optimized
            else sum(context.executable_spans) or 1
        )
        for context in contexts
    )


@pytest.mark.provider("braket")
def test_groups_parameter_sets_for_one_circuit():
    binding = CircuitBinding(
        c1,
        values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
        measurements=BasisMeasure(),
    )

    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert len(program_set) == 1
    assert program_set.total_executables == 2
    assert len(program_set[0].input_sets) == 2  # type: ignore
    assert len(contexts) == 2


@pytest.mark.provider("braket")
def test_preserves_repeated_bare_circuit_executions():
    circuit = QCircuit([H(0)])
    measure = BasisMeasure(shots=100)
    binding = CircuitBinding([circuit, circuit], measurements=measure)

    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert len(program_set) == 2
    assert program_set.total_executables == 2
    assert len(contexts) == 2


@pytest.mark.provider("braket")
def test_preserves_repeated_parameterized_executions():
    measure = BasisMeasure(shots=100)
    values = {"t": 1.0, "r": 0.0}
    binding = CircuitBinding([c1, c1], values=values, measurements=measure)

    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert len(program_set) == 1
    assert program_set.total_executables == 2
    assert program_set[0].input_sets == [values, values]  # type: ignore
    assert len(contexts) == 2


@pytest.mark.provider("braket")
def test_preserves_repeated_observable_executions():
    measure = ExpectationMeasure(
        [Observable(pZ), Observable(pZ + pX)], optimize_measurement=False, shots=100
    )
    binding = CircuitBinding([c1], measurements=measure)

    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert len(program_set) == 1
    assert program_set.total_executables == 3
    assert len(program_set[0].observables) == 3  # type: ignore
    assert len(contexts) == 1


@pytest.mark.provider("braket")
def test_groups_simple_observables_and_parameter_sets_for_one_circuit():
    measurements = [
        ExpectationMeasure(Observable(pX), optimize_measurement=False, shots=100),
        ExpectationMeasure(Observable(pZ), optimize_measurement=False, shots=100),
    ]
    binding = CircuitBinding(
        c1,
        values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
        measurements=measurements,
        mode=BindingMode.PRODUCT,
    )
    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert len(program_set) == 1
    assert program_set.total_executables == 4
    assert len(program_set[0].input_sets) == 2  # type: ignore
    assert len(program_set[0].observables) == 2  # type: ignore
    assert len(contexts) == 4


@pytest.mark.provider("braket")
def test_does_not_cross_product_zipped_parameters_and_observables():
    binding = CircuitBinding(
        c1,
        values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
        measurements=[
            ExpectationMeasure(Observable(pX), optimize_measurement=False, shots=100),
            ExpectationMeasure(Observable(pZ), optimize_measurement=False, shots=100),
        ],
        mode=BindingMode.ZIP,
    )

    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert len(program_set) == 2
    assert program_set.total_executables == 2
    assert len(contexts) == 2


@pytest.mark.provider("braket")
def test_multi_observable_measure_returns_one_result():
    from mpqp.execution.runner import run

    binding = CircuitBinding(
        c1,
        values={"t": 0.0, "r": 0.0},
        measurements=ExpectationMeasure(
            [
                Observable(pZ, label="Z"),
                Observable(pX - pZ, label="X-Z"),
            ],
            shots=1000,
            optimize_measurement=True,
        ),
    )

    program_set, _ = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)
    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert len(program_set) == 2
    assert len(result.results) == 1
    assert result.results[0].expectation_values == pytest.approx(
        {"Z": 1.0, "X-Z": -1.0}, abs=0.15
    )


@pytest.mark.provider("braket")
def test_pauli_grouping_shares_one_execution_between_observables():
    from mpqp.execution.runner import run

    binding = CircuitBinding(
        QCircuit(2),
        measurements=ExpectationMeasure(
            [
                Observable(pZ @ pI, label="ZI"),
                Observable(pI @ pZ, label="IZ"),
            ],
            shots=100,
            optimize_measurement=True,
        ),
    )

    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)
    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert program_set.total_executables == 1
    assert len(contexts) == 1
    assert contexts[0].optimized
    assert result.results[0].expectation_values == {"ZI": 1.0, "IZ": 1.0}


@pytest.mark.provider("braket")
@pytest.mark.parametrize("mode", [BindingMode.PRODUCT, BindingMode.ZIP])
def test_mixed_optimization_binding_preserves_grouping_and_order(mode: BindingMode):
    from mpqp.execution.runner import run

    binding = CircuitBinding(
        QCircuit([Ry(t, 0), X(1)]),
        values=[{"t": 0.0}, {"t": np.pi}],
        measurements=[
            ExpectationMeasure(
                [Observable(pZ @ pI, label="ZI"), Observable(pI @ pZ, label="IZ")],
                shots=100,
            ),
            ExpectationMeasure(
                Observable(pZ @ pZ), shots=100, optimize_measurement=False
            ),
        ],
        mode=mode,
    )
    program_set, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)
    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)
    assert any(context.optimized for context in contexts)
    assert any(not context.optimized for context in contexts)
    expected = (
        [{"ZI": 1.0, "IZ": -1.0}, -1.0, {"ZI": -1.0, "IZ": -1.0}, 1.0]
        if mode == BindingMode.PRODUCT
        else [{"ZI": 1.0, "IZ": -1.0}, 1.0]
    )
    assert program_set.total_executables == len(expected)
    assert [r.expectation_values for r in result.results] == expected


@pytest.mark.provider("braket")
def test_native_weighted_observable_has_zero_variance_when_deterministic():
    from mpqp.execution.runner import run

    binding = CircuitBinding(
        QCircuit(1),
        measurements=ExpectationMeasure(
            Observable(2 * pZ), shots=100, optimize_measurement=False
        ),
    )

    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR).results[0]

    assert result.expectation_values == 2.0
    assert result.error == pytest.approx(0.0)


@pytest.mark.provider("braket")
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mode", [None, BindingMode.PRODUCT, BindingMode.ZIP])
def test_native_unequal_pauli_sums_keep_result_order(
    reverse: bool, mode: BindingMode | None
):
    from mpqp.execution.runner import run

    measurements = [
        ExpectationMeasure(
            Observable(2 * pZ @ pI + 3 * pI @ pZ), shots=100, optimize_measurement=False
        ),
        ExpectationMeasure(Observable(pZ @ pI), shots=100, optimize_measurement=False),
    ]
    expected_rows = [[-1.0, 1.0], [-5.0, -1.0]]
    if reverse:
        measurements.reverse()
        expected_rows = [row[::-1] for row in expected_rows]
    circuit = QCircuit([X(1)], nb_qubits=2)
    if mode is not None:
        circuit = QCircuit([Ry(t, 0), X(1)])
    binding = CircuitBinding(
        circuit,
        values=None if mode is None else [{"t": 0.0}, {"t": np.pi}],
        measurements=measurements,
        mode=mode or BindingMode.PRODUCT,
    )

    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    # |01> and |11> give the weighted sum -1 and -5, and ZI = +1 and -1.
    expected = (
        expected_rows[0]
        if mode is None
        else (
            [value for row in expected_rows for value in row]
            if mode == BindingMode.PRODUCT
            else [expected_rows[0][0], expected_rows[1][1]]
        )
    )
    assert [r.expectation_values for r in result.results] == expected


@pytest.mark.provider("braket")
@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("coefficient", [2, -3])
def test_observable_standard_error_scales_with_shots_and_coefficient(
    optimized: bool, coefficient: int
):
    from mpqp.execution.runner import run
    import math

    shots = 1000
    binding = CircuitBinding(
        QCircuit([H(0)]),
        measurements=ExpectationMeasure(
            Observable(coefficient * pZ), shots=shots, optimize_measurement=optimized
        ),
    )

    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR).results[0]

    assert isinstance(result.expectation_values, float)
    if optimized:
        assert isinstance(result.error, float | int)
        standard_error = result.error
        scale = 1
    else:
        assert isinstance(result.error, float)
        standard_error = result.error
        scale = abs(coefficient)
    assert standard_error == pytest.approx(
        scale * math.sqrt((1 - (result.expectation_values / coefficient) ** 2) / shots)
    )


@pytest.mark.provider("braket")
def test_native_pauli_sum_combines_independent_standard_errors():
    from mpqp.execution.runner import run

    shots = 1000
    binding = CircuitBinding(
        QCircuit([H(0), H(1)]),
        measurements=ExpectationMeasure(
            Observable(2 * pZ @ pI + 3 * pI @ pZ),
            shots=shots,
            optimize_measurement=False,
        ),
    )

    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR).results[0]

    # Each independent term has zero true mean and variance equal to its
    # squared coefficient. Sampling makes the estimated variance slightly lower.
    assert result.error == pytest.approx(np.sqrt(13 / shots), abs=1e-3)


@pytest.mark.provider("braket")
@pytest.mark.parametrize("circuit_count, parameter_count", [(1, 16), (16, 1), (16, 16)])
def test_pauli_grouping_diagonal_storage_does_not_grow_with_binding(
    circuit_count: int, parameter_count: int
):
    def diagonal_storage_size(circuit_count: int, parameter_count: int) -> int:
        binding = CircuitBinding(
            [
                QCircuit([Ry(t, index % 2)], nb_qubits=2)
                for index in range(circuit_count)
            ],
            values=[{"t": float(index)} for index in range(parameter_count)],
            measurements=ExpectationMeasure(
                [Observable(pX @ pI + pI @ pZ), Observable(pZ @ pI)], shots=100
            ),
        )
        _, contexts = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)

        buffers: list[npt.NDArray[np.int8]] = []
        for context in contexts:
            assert context.eigenvalues is not None
            for group_eigenvalues in context.eigenvalues:
                for diagonal in group_eigenvalues.values():
                    # Count shared storage once, including distinct views of it.
                    if not any(
                        np.shares_memory(diagonal, buffer) for buffer in buffers
                    ):
                        buffers.append(diagonal)
        return sum(buffer.nbytes for buffer in buffers)

    baseline_size = diagonal_storage_size(1, 1)
    assert baseline_size > 0
    assert diagonal_storage_size(circuit_count, parameter_count) == baseline_size


@pytest.mark.provider("braket")
def test_pauli_grouping_sweep_preserves_embedded_weighted_expectations():
    from mpqp.execution.runner import run

    binding = CircuitBinding(
        [
            QCircuit([Ry(t, 0), H(1)]),
            QCircuit([Ry(t, 0), H(1), X(2)]),
        ],
        values=[{"t": 0.0}, {"t": np.pi}],
        measurements=ExpectationMeasure(
            [
                Observable(2 * pZ @ pI + 3 * pI @ pX, label="weighted"),
                Observable(pZ @ pX, label="ZX"),
            ],
            shots=100,
        ),
    )
    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    # Ry(0) and Ry(pi) give Z = +1 and -1; H prepares X = +1 on qubit 1.
    assert [r.expectation_values for r in result.results] == [
        {"weighted": 5.0, "ZX": 1.0},
        {"weighted": 1.0, "ZX": -1.0},
    ] * 2


@pytest.mark.parametrize(
    "c, value",
    [
        (
            CircuitBinding(
                c1,
                values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                measurements=ExpectationMeasure(
                    [Observable(pX - pZ)],
                    optimize_measurement=False,
                ),
                mode=BindingMode.PRODUCT,
                shots=500,
            ),
            [sin(1) - cos(1), -cos(1)],
        ),
        (
            CircuitBinding(
                [c1, c2],
                values=[{"t": 1.0, "r": 0.0}, {"t": 0.0, "r": 1.0}],
                measurements=[
                    ExpectationMeasure(
                        Observable(pX + pZ),
                        optimize_measurement=False,
                    ),
                    ExpectationMeasure(
                        Observable(pX),
                        optimize_measurement=False,
                    ),
                ],
                mode=BindingMode.ZIP,
                shots=500,
            ),
            [sin(1) + cos(1), 0],
        ),
    ],
)
@pytest.mark.provider("braket")
def test_run_multiple_monomials_obs(c: CircuitBinding, value: list[float]):
    from mpqp.execution.runner import run

    res = run(c, AWSDevice.BRAKET_LOCAL_SIMULATOR).results
    for i in range(len(res)):
        exp_value = res[i].expectation_values
        assert isinstance(exp_value, float)
        assert abs(exp_value - value[i]) <= 0.2
