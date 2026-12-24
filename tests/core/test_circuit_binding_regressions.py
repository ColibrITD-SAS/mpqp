from copy import deepcopy
from importlib import import_module
from itertools import permutations, product
from typing import Any, Optional, cast
from unittest.mock import patch

import numpy as np
import pytest
from sympy import Symbol

from mpqp import (
    AWSDevice,
    BasisMeasure,
    ExpectationMeasure,
    IBMDevice,
    QUANTINUUMDevice,
    Observable,
    QCircuit,
    Ry,
    Rz,
    X,
    pI,
    pX,
    pZ,
    run,
)
from mpqp.core.binding import BindingMode, CircuitBinding
from mpqp.core.instruction.gates.native_gates import Y, Z
from mpqp.core.instruction.measurement.measure import Measure
from mpqp.execution.devices import AvailableDevice
from mpqp.execution.job import Job, JobType
from mpqp.execution.providers.providers_params import QiskitParams
from mpqp.execution.result import BatchResult, Result, StateVector


@pytest.mark.parametrize(
    "inner_enabled, outer_enabled, expected",
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_nested_optimization_checks_measurements_at_every_level(
    inner_enabled: bool, outer_enabled: bool, expected: bool
):
    measured = CircuitBinding(
        QCircuit(1),
        measurements=ExpectationMeasure(
            Observable(pZ), optimize_measurement=inner_enabled
        ),
    )
    # Mixing measured and unmeasured bindings is only allowed at a level that
    # carries its own measurements; flags from every level must be combined.
    binding = CircuitBinding(
        [measured, CircuitBinding(QCircuit(1))],
        measurements=ExpectationMeasure(
            Observable(pZ), optimize_measurement=outer_enabled
        ),
    )
    assert binding.job_type == JobType.OBSERVABLE
    assert binding.all_measurement_optimized is expected


def test_binding_rejects_mixing_measured_and_unmeasured_without_measurements():
    measured = CircuitBinding(
        QCircuit(1), measurements=ExpectationMeasure(Observable(pZ))
    )
    with pytest.raises(ValueError, match="same job type"):
        CircuitBinding([measured, CircuitBinding(QCircuit(1))])


def test_unmeasured_binding_does_not_request_measurement_optimization():
    assert not CircuitBinding(CircuitBinding(QCircuit(1))).all_measurement_optimized


@pytest.mark.provider("braket")
@pytest.mark.parametrize("optimize_measurement", [False, True])
def test_outer_noise_reaches_nested_braket_bindings(optimize_measurement: bool):
    from mpqp.noise import BitFlip

    circuit = QCircuit([X(0)])
    nested = CircuitBinding(CircuitBinding(circuit))
    binding = CircuitBinding(
        nested,
        measurements=ExpectationMeasure(
            Observable(pZ), shots=1000, optimize_measurement=optimize_measurement
        ),
        noises=[BitFlip(0.5, [0])],
    )

    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    # A 50% bit flip after X produces equal populations of |0> and |1>.
    assert result.results[0].expectation_values == pytest.approx(0.0, abs=0.2)
    assert circuit.noises == []
    assert nested.noises is None


@pytest.mark.provider("braket")
@pytest.mark.parametrize("mode", list(BindingMode))
def test_outer_measurement_keeps_nested_parameter_sweep_grouped(mode: BindingMode):
    theta = Symbol("theta")
    sweep = CircuitBinding(
        CircuitBinding(
            QCircuit([Ry(theta, 0), X(1)]),
            values=[{"theta": 0.0}, {"theta": np.pi}],
            mode=mode,
        ),
        mode=mode,
    )
    binding = CircuitBinding(
        sweep,
        measurements=ExpectationMeasure(
            [Observable(pZ @ pI, label="ZI"), Observable(pI @ pZ, label="IZ")],
            shots=100,
        ),
        mode=mode,
    )

    assert not sweep.all_measurement_optimized
    assert binding.all_measurement_optimized
    program_set, _ = binding.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)
    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    assert program_set.total_executables == 2
    assert [r.expectation_values for r in result.results] == [
        {"ZI": 1.0, "IZ": -1.0},
        {"ZI": -1.0, "IZ": -1.0},
    ]
    assert sweep.job_type == JobType.STATE_VECTOR
    assert sweep.measurements is None


def _expectation_confidence_radius(
    observable: Observable, shots: int, alpha: float = 1e-3
) -> float:
    """Bound the difference between two independently sampled expectations."""
    monomials = observable.pauli_string.monomials
    coefficient_norm = sum(
        abs(complex(cast(complex, monomial.coef))) for monomial in monomials
    )
    # Apply Hoeffding to every Pauli term in both executions, then use a union
    # bound and the triangle inequality for the observable's weighted sum.
    return float(
        2
        * coefficient_norm
        * np.sqrt(2 * np.log(4 * max(1, len(monomials)) / alpha) / shots)
    )


def _assert_expectations_in_confidence_interval(first: Result, second: Result) -> None:
    first_measure = first.job.measure
    second_measure = second.job.measure
    assert isinstance(first_measure, ExpectationMeasure)
    assert isinstance(second_measure, ExpectationMeasure)
    assert first_measure.shots == second_measure.shots

    first_values = first.expectation_values
    second_values = second.expectation_values
    if isinstance(first_values, dict):
        assert isinstance(second_values, dict)
        assert first_values.keys() == second_values.keys()
        observables_and_values = [
            (
                observable,
                first_values[observable.label or f"observable_{index}"],
                second_values[observable.label or f"observable_{index}"],
            )
            for index, observable in enumerate(first_measure.observables)
        ]
    else:
        assert isinstance(first_values, float)
        assert isinstance(second_values, float)
        observables_and_values = [
            (first_measure.observables[0], first_values, second_values)
        ]

    for observable, first_value, second_value in observables_and_values:
        assert abs(first_value - second_value) <= _expectation_confidence_radius(
            observable, first_measure.shots
        )


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR_STATEVECTOR, marks=pytest.mark.provider("qiskit")
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ],
)
def test_binding_sweep_uses_symbolic_template_after_direct_binding(
    device: AvailableDevice,
):
    theta = Symbol("theta")
    circuit = QCircuit([Ry(theta, 0)])
    circuit.bind_parameters(device, {theta: 0.0})
    binding = CircuitBinding(
        circuit,
        values=[{theta: np.pi}, {theta: 0.0}],
        measurements=ExpectationMeasure(
            Observable(pZ), shots=100 if isinstance(device, AWSDevice) else 0
        ),
    )

    result = run(binding, device)
    assert [item.expectation_values for item in result] == pytest.approx([-1, 1])
    assert run(circuit, device).probabilities == pytest.approx([1, 0])


@pytest.mark.provider("qiskit")
def test_binding_cache_detects_gate_edit_after_first_run():
    gate = X(0)
    circuit = QCircuit([gate], nb_qubits=2)
    binding = CircuitBinding(
        circuit, measurements=ExpectationMeasure(Observable(pZ @ pI))
    )
    device = IBMDevice.AER_SIMULATOR_STATEVECTOR
    assert run(binding, device)[0].expectation_values == pytest.approx(-1)
    gate.targets = [1]
    assert run(binding, device)[0].expectation_values == pytest.approx(1)


def test_extracting_measurements_does_not_clear_source_transpilation_cache():
    circuit = QCircuit([X(0), BasisMeasure()])
    source_cache = {IBMDevice.AER_SIMULATOR: object()}
    setattr(circuit, "transpiled_circuit", source_cache)

    binding = CircuitBinding(circuit)

    assert circuit.transpiled_circuit is source_cache
    inner_binding = binding.circuits[0]
    assert isinstance(inner_binding, CircuitBinding)
    extracted_circuit = inner_binding.circuits[0]
    assert isinstance(extracted_circuit, QCircuit)
    assert extracted_circuit.transpiled_circuit == {}


def test_zip_keeps_observables_on_their_own_register():
    circuits = [QCircuit(3), QCircuit(4)]
    measurements = [
        ExpectationMeasure(Observable(pI @ pI @ pZ)),
        ExpectationMeasure(Observable(pI @ pI @ pI @ pZ)),
    ]
    original = deepcopy(measurements)
    binding = CircuitBinding(circuits, measurements=measurements, mode=BindingMode.ZIP)
    for _ in range(2):
        executions = binding.unroll()
        assert [c.nb_qubits for c, _, _ in executions] == [3, 4]
        assert [
            m.observables[  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
                0
            ].nb_qubits
            for _, _, m in executions
        ] == [
            3,
            4,
        ]
    assert measurements == original
    assert all(not c.measurements for c in circuits)


@pytest.mark.parametrize("mode", list(BindingMode))
@pytest.mark.parametrize("nested", [False, True])
def test_shared_measure_is_embedded_per_resolved_circuit(
    mode, nested  # pyright: ignore[reportMissingParameterType]
):
    circuits = [QCircuit(3), QCircuit(4)]
    # Reordered targets also exercise adjust_measure's in-place reordering path.
    measurement = ExpectationMeasure(Observable(pZ @ pX), targets=[2, 0])
    original = deepcopy(measurement)
    branches = [CircuitBinding(c) for c in circuits] if nested else circuits
    binding = CircuitBinding(branches, measurements=measurement, mode=mode)
    for _ in range(2):
        executions = binding.unroll()
        assert len(executions) == 2
        for (circuit, _, adjusted), expected in zip(
            executions, [pX @ pI @ pZ, pX @ pI @ pZ @ pI]
        ):
            assert (
                adjusted.targets  # pyright: ignore[reportOptionalMemberAccess]
                == list(range(circuit.nb_qubits))
            )
            np.testing.assert_allclose(
                adjusted.observables[  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
                    0
                ].matrix,
                Observable(expected).matrix,
            )
    assert measurement == original


def test_binding_measurement_with_empty_targets():
    from mpqp.tools.binding_utils import create_binding_execution_circuit

    measurement = BasisMeasure(shots=10)
    circuits = [
        QCircuit([X(0)]),
        QCircuit([X(1)], nb_qubits=2),
    ]

    execution_measurements = [
        create_binding_execution_circuit(circuit, measurement).measurements[0]
        for circuit in circuits
    ]

    assert all(
        execution_measurement is not measurement
        for execution_measurement in execution_measurements
    )
    assert [measure.targets for measure in execution_measurements] == [[0], [0, 1]]
    assert measurement.targets == []


def test_binding_execution_circuit_reuses_observables():
    from mpqp.tools.binding_utils import create_binding_execution_circuit

    measurement = ExpectationMeasure(
        Observable(np.diag([1, -1, -1, 1])),
        targets=[0, 1],
    )

    execution_circuit = create_binding_execution_circuit(QCircuit(2), measurement)
    execution_measurement = execution_circuit.measurements[0]

    assert isinstance(execution_measurement, ExpectationMeasure)
    original_observable = measurement.observables[0]
    execution_observable = execution_measurement.observables[0]

    assert execution_measurement is not measurement
    assert execution_measurement.targets == measurement.targets
    assert execution_measurement.targets is not measurement.targets
    assert execution_observable is original_observable


def test_product_rejects_measurement_too_wide_for_one_circuit():
    binding = CircuitBinding(
        [QCircuit(3), QCircuit(4)],
        measurements=ExpectationMeasure(Observable(pI @ pI @ pI @ pZ)),
        mode=BindingMode.PRODUCT,
    )
    with pytest.raises(ValueError, match="resolved circuit"):
        binding.unroll()


@pytest.mark.parametrize("lengths", list(product((1, 2), repeat=3)))
@pytest.mark.parametrize("nested", [False, True])
def test_zip_broadcasts_each_axis(lengths: tuple[int, int, int], nested: bool):
    theta = Symbol("theta")
    circuits = [QCircuit([Ry(theta, 0)]), QCircuit([Ry(theta, 0), X(0)])]
    values = [{"theta": 0.0}, {"theta": np.pi}]
    measurements = [
        ExpectationMeasure(Observable(pZ), label="Z"),
        ExpectationMeasure(Observable(pX), label="X"),
    ]
    nc, nv, nm = lengths
    branches = [CircuitBinding(circuit) for circuit in circuits] if nested else circuits
    binding = CircuitBinding(
        branches[:nc],
        values=values[:nv],
        measurements=measurements[:nm],
        mode=BindingMode.ZIP,
    )

    executions = binding.unroll()

    assert len(executions) == max(lengths)
    for i, (circuit, parameters, measurement) in enumerate(executions):
        assert circuit is circuits[0 if nc == 1 else i]
        assert parameters == values[0 if nv == 1 else i]
        assert measurement is not None
        assert measurement.label == measurements[0 if nm == 1 else i].label


@pytest.mark.parametrize("omit_values", [False, True])
@pytest.mark.parametrize("omit_measurements", [False, True])
def test_zip_broadcasts_omitted_axes(omit_values: bool, omit_measurements: bool):
    values = None if omit_values else [{"theta": 0.0}, {"theta": np.pi}]
    measurements = (
        None
        if omit_measurements
        else [ExpectationMeasure(Observable(pZ)), ExpectationMeasure(Observable(pX))]
    )
    binding = CircuitBinding(
        [QCircuit(1), QCircuit(1)],
        values=values,
        measurements=measurements,
        mode=BindingMode.ZIP,
    )

    executions = binding.unroll()

    assert len(executions) == 2
    for i, (_, parameters, measurement) in enumerate(executions):
        assert parameters == (None if values is None else values[i])
        if measurements is None:
            assert measurement is None
        else:
            assert isinstance(measurement, ExpectationMeasure)
            assert measurement.observables == measurements[i].observables


@pytest.mark.parametrize(
    "lengths",
    list(permutations((1, 2, 3))) + [(2, 3, None), (2, None, 3), (1, 0, 1), (1, 1, 0)],
)
def test_zip_rejects_incompatible_axes_at_construction(
    lengths: tuple[int, int | None, int | None],
):
    nc, nv, nm = lengths
    with pytest.raises(ValueError, match="each axis must have length 1"):
        CircuitBinding(
            [QCircuit(1) for _ in range(nc)],
            values=None if nv is None else [{} for _ in range(nv)],
            measurements=(
                None
                if nm is None
                else [ExpectationMeasure(Observable(pZ)) for _ in range(nm)]
            ),
            mode=BindingMode.ZIP,
        )


@pytest.mark.parametrize("lengths", list(product((1, 2), repeat=3)))
@pytest.mark.parametrize(
    "device",
    [
        pytest.param(IBMDevice.AER_SIMULATOR, marks=pytest.mark.provider("qiskit")),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
    ],
)
def test_zip_broadcast_execution_order_and_values(
    lengths: tuple[int, int, int], device: IBMDevice | AWSDevice
):
    theta = Symbol("theta")
    nc, nv, nm = lengths
    circuits = [QCircuit([Ry(theta, 0)]), QCircuit([Ry(theta, 0), X(0)])]
    binding = CircuitBinding(
        circuits[:nc],
        values=[{"theta": 0.0}, {"theta": np.pi}][:nv],
        measurements=[
            ExpectationMeasure(Observable(pZ), shots=1000),
            ExpectationMeasure(Observable(pI), shots=1000),
        ][:nm],
        mode=BindingMode.ZIP,
    )
    # At position 1, X and Ry(pi) each flip Z's sign when their axes vary.
    # The second measurement is identity, whose expectation is always one.
    expected = [1.0]
    if max(lengths) == 2:
        expected.append(1.0 if nm == 2 else (-1.0) ** ((nc == 2) + (nv == 2)))

    result = run(binding, device)

    assert isinstance(result, BatchResult)
    assert [r.expectation_values for r in result.results] == pytest.approx(expected)


@pytest.mark.provider("qiskit")
def test_mixed_register_ibm_pubs_validate_without_submission():
    from qiskit.primitives.containers.estimator_pub import EstimatorPub

    from mpqp.execution.providers.ibm import (
        _normalize_estimator_pubs,  # pyright: ignore[reportPrivateUsage]
    )

    binding = CircuitBinding(
        [QCircuit([X(0)], nb_qubits=3), QCircuit([X(0)], nb_qubits=4)],
        measurements=[
            ExpectationMeasure(Observable(pI @ pI @ pZ)),
            ExpectationMeasure(Observable(pI @ pI @ pI @ pZ)),
        ],
        mode=BindingMode.ZIP,
    )
    translated = binding.to_other_device(IBMDevice.AER_SIMULATOR)
    # Coercion validates shapes locally without submitting a job.
    pubs = [
        EstimatorPub.coerce(pub)
        for pub in _normalize_estimator_pubs([pub for pub, _ in translated])
    ]
    assert [pub.circuit.num_qubits for pub in pubs] == [3, 4]


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("mode", list(BindingMode))
@pytest.mark.parametrize("symbol_keys", [False, True])
def test_parameter_order_and_observable_association(
    mode: BindingMode, symbol_keys: bool
):
    a, z = Symbol("a"), Symbol("z")
    circuit = QCircuit([Ry(z, 0), Rz(a, 0)])
    values = [{a: 0.0, z: 0.0}, {a: 0.0, z: np.pi}]
    if not symbol_keys:
        values = [{str(k): v for k, v in item.items()} for item in values]
    binding = CircuitBinding(circuit, values=values, measurements=None, mode=mode)  # type: ignore
    # Put the measurement on an outer level to broadcast it in both modes.
    binding = CircuitBinding(
        binding,
        measurements=ExpectationMeasure(
            [Observable(pZ, label="Z"), Observable(pX, label="X")]
        ),
    )
    # Deliberately reverse the set's possible order to catch positional binding.
    with patch.object(circuit, "variables", return_value=[z, a]):
        result = run(binding, IBMDevice.AER_SIMULATOR)
    assert len(result.results) == 2
    assert result.results[0].expectation_values == pytest.approx({"Z": 1, "X": 0})
    assert result.results[1].expectation_values == pytest.approx({"Z": -1, "X": 0})


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("targets", [[0], [1], [1, 0]])
@pytest.mark.parametrize("explicit_cbits", [False, True])
def test_explicit_measurement_registers(targets: list[int], explicit_cbits: bool):
    measure = BasisMeasure(
        targets,
        c_targets=list(range(len(targets))) if explicit_cbits else None,
        shots=16,
    )
    original = deepcopy(measure)
    binding = CircuitBinding(QCircuit([X(0)], nb_qubits=2), measurements=measure)
    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert isinstance(result, BatchResult)
    execution = result.results[0]
    expected = int("".join("1" if target == 0 else "0" for target in targets), 2)
    assert execution.counts[expected] == 16
    assert sum(execution.counts) == 16
    assert measure == original


@pytest.mark.parametrize("many_circuits", [False, True])
@pytest.mark.parametrize("many_devices", [False, True])
def test_provider_parameters_forwarded(many_circuits: bool, many_devices: bool):
    runner = import_module("mpqp.execution.runner")
    circuits = [QCircuit(1), QCircuit(1)] if many_circuits else QCircuit(1)
    devices = (
        [IBMDevice.AER_SIMULATOR, IBMDevice.AER_SIMULATOR_STATEVECTOR]
        if many_devices
        else IBMDevice.AER_SIMULATOR
    )
    params = QiskitParams(instance="selected-instance")
    with patch.object(
        runner,
        "_run_single",
        side_effect=lambda circuit, device, *args, **kwargs: Result(
            Job(JobType.STATE_VECTOR, circuit, device),
            StateVector(np.array([1, 0], dtype=np.complex128)),
        ),
    ) as execute:
        runner.run(circuits, devices, provider_params=params)
    assert execute.call_count == (2 if many_circuits else 1) * (
        2 if many_devices else 1
    )
    assert all(
        call.kwargs["provider_params"] is params for call in execute.call_args_list
    )


def test_binding_runs_on_every_device():
    runner = import_module("mpqp.execution.runner")
    binding = CircuitBinding(QCircuit(1))
    devices = [IBMDevice.AER_SIMULATOR, IBMDevice.AER_SIMULATOR_STATEVECTOR]
    with patch.object(
        runner, "_run_circuit_binding", side_effect=[BatchResult([]), BatchResult([])]
    ) as execute:
        result = runner.run(binding, devices)
    assert isinstance(result, BatchResult)
    assert [call.args[1] for call in execute.call_args_list] == devices


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize(
    "mode, expected",
    [
        (BindingMode.ZIP, [1.0, 0.0]),
        (BindingMode.PRODUCT, [1.0, 0.0, -1.0, 0.0]),
    ],
)
def test_grouped_binding_modes(mode: BindingMode, expected: float):
    theta = Symbol("theta")
    circuit = QCircuit([Ry(theta, 0)])
    binding = CircuitBinding(
        circuit,
        values=[{theta: 0.0}, {theta: np.pi}],
        measurements=[
            ExpectationMeasure(Observable(pZ)),
            ExpectationMeasure(Observable(pX)),
        ],
        mode=mode,
    )
    with patch.object(binding, "unroll", wraps=binding.unroll) as unroll:
        pubs = binding.to_other_device(IBMDevice.AER_SIMULATOR)
    assert unroll.call_count == 1
    assert len(pubs) == 1
    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert [r.expectation_values for r in result.results] == pytest.approx(expected)


@pytest.mark.provider("qiskit")
def test_grouped_pub_without_parameters_and_ragged_observables():
    circuit = QCircuit([X(0)])
    binding = CircuitBinding(
        [circuit, circuit],
        measurements=[
            ExpectationMeasure(Observable(pZ, label="Z")),
            ExpectationMeasure([Observable(pZ, label="Z"), Observable(pX, label="X")]),
        ],
        mode=BindingMode.ZIP,
    )
    pubs = binding.to_other_device(IBMDevice.AER_SIMULATOR)
    assert len(pubs) == 1
    assert len(pubs[0][0]) == 2  # type: ignore
    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert len(result.results) == 2
    assert result.results[0].expectation_values == pytest.approx(-1)
    assert result.results[1].expectation_values == pytest.approx({"Z": -1, "X": 0})


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(IBMDevice.AER_SIMULATOR, marks=pytest.mark.provider("qiskit")),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR, marks=pytest.mark.provider("braket")
        ),
        pytest.param(
            QUANTINUUMDevice.TKET_AER_SIMULATOR,
            marks=pytest.mark.provider("quantinuum"),
        ),
    ],
)
def test_binding_preserves_pre_measurement_basis(device: IBMDevice | AWSDevice):
    from mpqp import H
    from mpqp.core.instruction.measurement.basis import HadamardBasis

    measure = BasisMeasure(shots=16, basis=HadamardBasis())
    binding = CircuitBinding(QCircuit([H(0)]), measurements=measure)
    result = run(binding, device)
    assert isinstance(result, BatchResult)
    assert result.results[0].counts == [16, 0]


def _hadamard_measurement_cases():
    from mpqp import H

    # (preparation, nb_qubits, targets, expected bitstring)
    # Each preparation produces an eigenvector of the X basis, so the expected
    # outcome is deterministic. A measurement performed in the computational
    # basis instead returns uniformly random bits.
    return [
        pytest.param([H(0), H(1)], 2, [0, 1], "00", id="plus-plus"),
        pytest.param([X(0), H(0), H(1)], 2, [0, 1], "10", id="minus-plus"),
        pytest.param([X(0), X(1), X(2), H(2)], 3, [2], "1", id="subset-of-register"),
    ]


@pytest.mark.provider("braket")
@pytest.mark.parametrize(
    "preparation, nb_qubits, targets, expected", _hadamard_measurement_cases()
)
def test_braket_binding_measures_in_hadamard_basis(
    preparation: list[Any], nb_qubits: int, targets: list[int], expected: str
):
    from mpqp import HadamardBasis

    shots = 32
    expected_counts = [0] * 2 ** len(targets)
    expected_counts[int(expected, 2)] = shots

    # Reference: the same measurement outside of a binding.
    reference = run(
        QCircuit(
            [*preparation, BasisMeasure(targets, shots=shots, basis=HadamardBasis())],
            nb_qubits=nb_qubits,
        ),
        AWSDevice.BRAKET_LOCAL_SIMULATOR,
    )
    assert isinstance(reference, Result)
    assert reference.counts == expected_counts

    binding = CircuitBinding(
        QCircuit(preparation, nb_qubits=nb_qubits),
        measurements=BasisMeasure(targets, shots=shots, basis=HadamardBasis()),
    )
    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)
    assert isinstance(result, BatchResult)
    assert result.results[0].counts == expected_counts


@pytest.mark.provider("braket")
def test_braket_binding_sweep_keeps_measurement_basis_per_row():
    from mpqp import HadamardBasis

    shots = 64
    theta = Symbol("theta")
    # Ry(pi/2)|0> = |+> and Ry(-pi/2)|0> = |->: outcomes 0 then 1 in the X basis.
    # The two rows share one circuit, so Braket packs them into a single
    # program with two input sets.
    binding = CircuitBinding(
        QCircuit([Ry(theta, 0)]),
        values=[{theta: np.pi / 2}, {theta: -np.pi / 2}],
        measurements=BasisMeasure([0], shots=shots, basis=HadamardBasis()),
    )
    result = run(binding, AWSDevice.BRAKET_LOCAL_SIMULATOR)
    assert isinstance(result, BatchResult)
    assert [r.counts for r in result.results] == [[shots, 0], [0, shots]]


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("nested", [False, True])
def test_grouping_preserves_execution_associations(nested: bool):
    first = QCircuit([X(0)])
    second = QCircuit(1)
    binding = CircuitBinding(
        [first, second, first],
        measurements=[
            ExpectationMeasure(Observable(pZ), label="first_Z"),
            ExpectationMeasure(Observable(pZ), label="second_Z"),
            ExpectationMeasure(Observable(pX), label="first_X"),
        ],
        mode=BindingMode.ZIP,
    )
    if nested:
        binding = CircuitBinding(binding)
    pubs = binding.to_other_device(IBMDevice.AER_SIMULATOR)
    assert len(pubs) == 2
    for (_, contexts), expected_circuit in zip(pubs, [first, second]):
        for context in contexts:
            assert isinstance(context.job.circuit, QCircuit)
            assert context.job.circuit.gates == expected_circuit.gates
    assert [[context.index for context in contexts] for _, contexts in pubs] == [
        [0, 2],
        [1],
    ]
    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert len(result.results) == 3
    # Associate values through their execution metadata, independently of PUB order.
    actual = {}
    for execution in result.results:
        assert execution.job.measure is not None
        actual[execution.job.measure.label] = execution.expectation_values
    assert actual == pytest.approx({"first_Z": -1, "second_Z": 1, "first_X": 0})
    assert [r.expectation_values for r in result.results] == pytest.approx([-1, 1, 0])


@pytest.mark.parametrize(
    "shots, override, expected",
    [
        (0, None, JobType.STATE_VECTOR),
        (16, None, JobType.SAMPLE),
        (1024, 0, JobType.STATE_VECTOR),
        (1024, 16, JobType.SAMPLE),
    ],
)
def test_binding_basis_measure_job_type(
    shots: int, override: int | None, expected: JobType
):
    binding = CircuitBinding(
        QCircuit([X(0)]), measurements=BasisMeasure(shots=shots), shots=override
    )
    assert binding.job_type == expected


@pytest.mark.parametrize("shots", [0, 16])
def test_binding_expectation_measure_job_type(shots: int):
    binding = CircuitBinding(
        QCircuit(1), measurements=ExpectationMeasure(Observable(pZ), shots=shots)
    )
    assert binding.job_type == JobType.OBSERVABLE


@pytest.mark.parametrize("expectation_first", [False, True])
def test_binding_rejects_mixed_measurement_types(expectation_first: bool):
    measurements = [BasisMeasure(shots=0), ExpectationMeasure(Observable(pZ))]
    if expectation_first:
        measurements.reverse()
    with pytest.raises(ValueError, match="same type"):
        CircuitBinding(QCircuit(1), measurements=measurements)


def test_binding_rejects_different_circuit_job_types():
    state_circuit = QCircuit(1)
    sample_circuit = QCircuit([X(0), BasisMeasure(shots=10)])

    with pytest.raises(
        ValueError,
        match="All circuits in CircuitBinding must have the same job type",
    ):
        CircuitBinding([state_circuit, sample_circuit])


@pytest.mark.parametrize(
    ("child_measurement", "parent_measurement"),
    [
        (
            BasisMeasure(shots=10),
            ExpectationMeasure(Observable(pZ), shots=10),
        ),
        (
            ExpectationMeasure(Observable(pZ), shots=10),
            BasisMeasure(shots=10),
        ),
    ],
)
def test_nested_binding_rejects_different_job_types(
    child_measurement: Measure,
    parent_measurement: Measure,
):
    child_binding = CircuitBinding(QCircuit(1), measurements=child_measurement)
    nested_binding = CircuitBinding(child_binding)

    with pytest.raises(
        ValueError,
        match="Nested CircuitBindings cannot combine different job types",
    ):
        CircuitBinding(nested_binding, measurements=parent_measurement)


def test_binding_rejects_empty_circuits():
    with pytest.raises(
        ValueError,
        match="CircuitBinding requires at least one circuit",
    ):
        CircuitBinding(())


def test_binding_rejects_empty_values():
    with pytest.raises(
        ValueError,
        match="CircuitBinding values cannot be empty",
    ):
        CircuitBinding(QCircuit(1), values=())


def test_binding_rejects_empty_measurements():
    with pytest.raises(
        ValueError,
        match="CircuitBinding measurements cannot be empty",
    ):
        CircuitBinding(QCircuit(1), measurements=())


@pytest.mark.provider("qiskit")
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_binding_zero_shots_returns_state_vector(embedded: bool, override: bool):
    measure = BasisMeasure() if override else BasisMeasure(shots=0)
    shots = 0 if override else None
    binding = (
        CircuitBinding(QCircuit([X(0), measure]), shots=shots)
        if embedded
        else CircuitBinding(QCircuit([X(0)]), measurements=measure, shots=shots)
    )
    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert len(result.results) == 1
    execution = result.results[0]
    assert execution.job.job_type == JobType.STATE_VECTOR
    np.testing.assert_allclose(execution.amplitudes, [0, 1], atol=1e-12)
    assert execution.shots == 0


@pytest.mark.skip(reason="Re-enable after merging the branch with the VQA one.")
@pytest.mark.parametrize("widths", [(1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize(
    "measure",
    [ExpectationMeasure(Observable(pZ), targets=[0]), BasisMeasure(targets=[0])],
)
def test_binding_rejects_mixed_widths_with_fixed_measurement(
    widths: tuple[int, int], measure: Measure
):
    circuits = [QCircuit(width) for width in widths]
    if widths[0] == widths[1]:
        CircuitBinding(circuits, measurements=measure)
    else:
        with pytest.raises(ValueError, match="(?i)(qubit|width)"):
            CircuitBinding(circuits, measurements=measure)


@pytest.mark.skip(reason="Re-enable after merging the branch with the VQA one.")
@pytest.mark.parametrize("widths", [(1, 2), (2, 1)])
@pytest.mark.parametrize("mode", list(BindingMode))
def test_binding_accepts_mixed_widths_with_dynamic_measurement(
    widths: tuple[int, int], mode: BindingMode
):
    binding = CircuitBinding(
        [QCircuit(width) for width in widths],
        measurements=BasisMeasure(),
        mode=mode,
    )

    executions = binding.unroll()
    assert [circuit.nb_qubits for circuit, _, _ in executions] == list(widths)
    assert all(isinstance(measure, BasisMeasure) for _, _, measure in executions)


@pytest.mark.parametrize("expectation", [False, True])
@pytest.mark.parametrize("many", [False, True])
def test_binding_shot_override_preserves_input_measurement(
    expectation: bool, many: bool
):
    measure = ExpectationMeasure(Observable(pZ)) if expectation else BasisMeasure()
    original = deepcopy(measure)
    original_shots = measure.shots
    measurements = [measure, deepcopy(measure)] if many else [measure]
    binding = CircuitBinding(
        QCircuit(1), measurements=measurements if many else measure, shots=16
    )
    reused = CircuitBinding(QCircuit(1), measurements=measure)

    assert measure.shots == original_shots
    assert measure == original
    assert binding.shots == 16
    assert binding.measurements is not None
    assert binding.measurements[0] is not measure
    assert binding.measurements[0].shots == 16
    assert len(binding.measurements) == len(measurements)
    for supplied, bound in zip(measurements, binding.measurements):
        assert supplied == original
        assert supplied.shots == original_shots
        assert bound is not supplied
        assert bound.shots == 16
    assert reused.shots == original_shots
    assert reused.measurements is not None
    assert reused.measurements[0].shots == original_shots


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            IBMDevice.AER_SIMULATOR,
            marks=pytest.mark.provider("qiskit"),
        ),
        pytest.param(
            AWSDevice.BRAKET_LOCAL_SIMULATOR,
            marks=pytest.mark.provider("braket"),
        ),
        pytest.param(
            QUANTINUUMDevice.TKET_AER_SIMULATOR,
            marks=pytest.mark.provider("quantinuum"),
        ),
    ],
)
@pytest.mark.parametrize("mode", list(BindingMode))
def test_interleaved_repeated_circuits_keep_input_order(
    device: AvailableDevice,
    mode: BindingMode,
):
    first = QCircuit([X(0)])
    second = QCircuit(1)
    binding = CircuitBinding(
        [first, second, first],
        measurements=ExpectationMeasure(Observable(pZ), shots=10),
        mode=mode,
    )

    batch = run(binding, device)

    assert len(batch.results) == 3
    assert [result.expectation_values for result in batch.results] == pytest.approx(
        [-1, 1, -1]
    )


@pytest.mark.provider("qiskit")
def test_interleaved_parameterized_circuits_keep_input_order():
    theta = Symbol("theta")
    first = QCircuit([Ry(theta, 0)])
    second = QCircuit([Rz(theta, 0)])
    binding = CircuitBinding(
        [first, second, first],
        values=[{theta: 0.0}, {theta: 0.0}, {theta: np.pi}],
        measurements=[ExpectationMeasure(Observable(pZ)) for _ in range(3)],
        mode=BindingMode.ZIP,
    )

    result = run(binding, IBMDevice.AER_SIMULATOR)
    assert len(result.results) == 3
    assert [r.expectation_values for r in result.results] == pytest.approx([1, 1, -1])


@pytest.mark.provider("braket")
@pytest.mark.parametrize("params", [None, {"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 3}])
def test_optimized_measurements_preserve_binding_results_order(
    params: Optional[dict[str, Any]],
):
    c = QCircuit([X(0), Z(1), Y(2)])
    m1 = ExpectationMeasure(
        [Observable(pZ @ pI @ pI), Observable(pI @ pZ @ pI), Observable(pI @ pI @ pZ)],
        shots=1000,
    )
    m2 = ExpectationMeasure(
        [Observable(pZ @ pI @ pI), Observable(pI @ pZ @ pI), Observable(pI @ pI @ pZ)],
        shots=1000,
        optimize_measurement=False,
    )

    binding_with = CircuitBinding(
        [c],
        values=params,
        measurements=m1,
        mode=BindingMode.ZIP,
    )

    binding_without = CircuitBinding(
        [c],
        values=params,
        measurements=m2,
        mode=BindingMode.ZIP,
    )

    result_with = run(binding_with, AWSDevice.BRAKET_LOCAL_SIMULATOR)
    result_without = run(binding_without, AWSDevice.BRAKET_LOCAL_SIMULATOR)

    ps1, _ = binding_with.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)
    ps2, _ = binding_without.to_other_device(AWSDevice.BRAKET_LOCAL_SIMULATOR)
    assert ps1.total_executables != ps2.total_executables

    assert len(result_with.results) == len(result_without.results)
    for r_with, r_without in zip(result_with.results, result_without.results):
        _assert_expectations_in_confidence_interval(r_with, r_without)
