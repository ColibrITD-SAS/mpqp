"""Once the computation ended, the :class:`Result` contains all the data from
the execution.

The job type affects the data contained in the :class:`Result`. For a given
``result``, here are how to retrieve the data depending on the job type:

- for a job type ``STATE_VECTOR`` you can retrieve the :class:`StateVector` from
  ``result.state_vector``. If you want to directly get the amplitudes of your
  state vector, you can reach for ``result.amplitudes``;
- for a job type ``SAMPLE`` you can retrieve ``result.samples`` or use
  ``result.sparse_counts`` for nonzero counts by outcome index. The
  ``result.counts`` and ``result.probabilities`` properties give dense results;
- for a job type ``OBSERVABLE`` you can retrieve the expectation value (a
  ``float``) from ``result.expectation_value``.

When several devices are given to :func:`~mpqp.execution.runner.run`, the
results are stored in a :class:`BatchResult`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from copy import copy, deepcopy
from functools import cached_property
from numbers import Complex
from operator import index
from typing import TYPE_CHECKING, Any, Optional, Union, overload

import numpy as np
import numpy.typing as npt

from mpqp.core._keys import Snapshot, circuits_match
from mpqp.core.circuit import QCircuit
from mpqp.core.instruction.measurement.basis_measure import BasisMeasure
from mpqp.core.instruction.measurement.measure import Measure
from mpqp.execution import Job, JobStatus, JobType
from mpqp.execution.devices import AvailableDevice
from mpqp.tools.display import clean_1D_array, clean_number_repr
from mpqp.tools.errors import ResultAttributeError


class _Unset:
    def __repr__(self) -> str:
        return "<unspecified>"


_UNSET = _Unset()


def _validate_matching_criteria(
    circuit: object, device: object, measurement: object
) -> None:
    """Validate runtime inputs independently of the public type annotations."""
    if circuit is not None and not isinstance(circuit, QCircuit):
        raise TypeError("circuit must be a QCircuit or None")
    if device is not None and not isinstance(device, AvailableDevice):
        raise TypeError("device must be an AvailableDevice or None")
    if not isinstance(measurement, (_Unset, Measure, type(None))):
        raise TypeError("measurement must be a Measure or None")


class StateVector:
    """Class representing the state vector of a multi-qubit quantum system.

    Args:
        vector: List of amplitudes defining the state vector.
        nb_qubits: Number of qubits of the state.
        probabilities: Optional probabilities to copy into the state vector.

    Example:
        >>> state_vector = StateVector(np.array([1, 1, 1, -1])/2, 2)
        >>> state_vector.probabilities
        array([0.25, 0.25, 0.25, 0.25])
        >>> print(state_vector)
          State vector: [0.5, 0.5, 0.5, -0.5]
          Probabilities: [0.25, 0.25, 0.25, 0.25]
          Number of qubits: 2

    """

    def __init__(
        self,
        vector: list[Complex] | npt.NDArray[np.complex128],
        nb_qubits: Optional[int] = None,
        probabilities: Optional[list[float] | npt.NDArray[np.float64]] = None,
    ):
        if len(np.asarray(vector)) == 0:
            raise ValueError("vector should not be empty")

        self.vector: npt.NDArray[np.complex128] = np.array(vector, dtype=complex)

        self.nb_qubits = (
            int(math.log(len(vector), 2)) if nb_qubits is None else nb_qubits
        )
        """See parameter description."""
        if probabilities is not None:
            self.probabilities = np.array(probabilities, dtype=np.float64)

    @cached_property
    def probabilities(self) -> npt.NDArray[np.float64]:
        """Return the stored, writable probabilities in computational basis order.

        If omitted at construction, compute them from the current amplitudes on
        first access. Later amplitude edits leave the stored probabilities unchanged.
        """
        return (abs(self.vector) ** 2).astype(np.float64)

    @property
    def amplitudes(self):
        """Return the amplitudes of the state vector"""
        return self.vector

    def __str__(self):
        return f"""  State vector: {clean_1D_array(self.vector)}
  Probabilities: {clean_1D_array(self.probabilities)}
  Number of qubits: {self.nb_qubits}"""

    def __repr__(self) -> str:
        return f"StateVector({clean_1D_array(self.vector)})"

    def to_dict(self) -> dict[str, list[str] | Any | int]:
        """
        Converts the StateVector object into a dictionary format.

        Returns:
            A dictionary representation of the StateVector instance.
        """
        vector_dict = [str(complex_num) for complex_num in self.vector]
        probabilities_dict = self.probabilities.tolist()

        return {
            "vector": vector_dict,
            "probabilities": probabilities_dict,
            "nb_qubits": self.nb_qubits,
        }

    def to_sample_list(self) -> list[Sample]:
        """
        Converts the StateVector object into a list of Samples. This allows
        to quickly have a binary representation of the basis states composing
        a StateVector.

        Note that the samples will be instantiated with probabilities, so
        we cannot come back after that to the StateVector amplitudes.

        Returns:
            A list of Samples representing the possible measurement outcomes
            of the state represented by this StateVector.

        Example:
            >>> state_vector = StateVector(np.array([1, 0, 0, -1])/np.sqrt(2), 2)  # doctest: +ELLIPSIS
            >>> state_vector.to_sample_list()  # doctest: +ELLIPSIS
            [Sample(2, index=0, count=None, probability=...), Sample(2, index=3, count=None, probability=...)]

        """
        return [
            Sample(self.nb_qubits, index=index, probability=proba)
            for index, proba in enumerate(self.probabilities)
            if not np.isclose(proba, 0)
        ]

    def __eq__(self, other) -> bool:  # pyright: ignore[reportMissingParameterType]
        if not isinstance(other, StateVector):
            return False

        if self.nb_qubits != other.nb_qubits:
            return False

        if not np.allclose(self.vector, other.vector):
            return False

        if not np.allclose(self.probabilities, other.probabilities):
            return False

        return True


class Sample:
    """A sample is a partial result of job job with type ``SAMPLE``. It contains
    the count (and potentially the associated probability) for a given basis
    state, *i.e.* the number of times this basis state was measured.

    Args:
        nb_qubits: Number of qubits of the quantum system of the experiment.
        probability: Probability of measuring the basis state associated to this
            sample.
        index: Index in decimal notation representing the basis state.
        count: Number of times this basis state was measured during the
            experiment.
        bin_str: String representing the basis state in binary notation.

    Examples:
        >>> print(Sample(3, index=3, count=250, bin_str="011"))
        State: 011, Index: 3, Count: 250, Probability: None

        >>> print(Sample(4, index=6, probability=0.5))
        State: 0110, Index: 6, Count: None, Probability: 0.5

        >>> print(Sample(5, bin_str="01011", count=1234))
        State: 01011, Index: 11, Count: 1234, Probability: None

    """

    def __init__(
        self,
        nb_qubits: int,
        probability: Optional[float] = None,
        index: Optional[int] = None,
        count: Optional[int] = None,
        bin_str: Optional[str] = None,
    ):
        self.nb_qubits = nb_qubits
        """See parameter description."""
        self.count = count
        """See parameter description."""
        self.probability = probability
        """See parameter description."""
        self.bin_str: str
        """See parameter description."""
        self.index: int
        """See parameter description."""

        if index is None:
            if bin_str is None:
                raise ValueError(
                    "At least one of `bin_str` and `index` arguments is necessary"
                )
            else:
                self.index = int(bin_str, 2)
                self.bin_str = bin_str
        else:
            computed_bin_str = bin(index)[2:].zfill(self.nb_qubits)
            if bin_str is None:
                self.index = index
                self.bin_str = computed_bin_str
            else:
                if computed_bin_str == bin_str:
                    self.index = index
                    self.bin_str = bin_str
                else:
                    raise ResultAttributeError(
                        f"The value of bin_str {bin_str} doesn't match with the"
                        f" index provided {index} and the number of qubits {self.nb_qubits}"
                    )

    def to_dict(self) -> dict[str, int | float | str | None]:
        """
        Converts the Sample object into a dictionary format.

        Returns:
            A dictionary representation of the Sample instance.
        """
        return {
            "nb_qubits": self.nb_qubits,
            "probability": self.probability,
            "index": self.index,
            "count": self.count,
            "bin_str": self.bin_str,
        }

    def __str__(self):
        return (
            f"State: {self.bin_str}, Index: {self.index}, Count: {self.count}"
            + f", Probability: {np.round(self.probability, 5) if self.probability is not None else None}"
        )

    def __repr__(self):
        return f"Sample({self.nb_qubits}, index={self.index}, count={self.count}, probability={self.probability})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sample):
            return False
        if (
            self.nb_qubits == other.nb_qubits
            and self.index == other.index
            and self.bin_str == other.bin_str
            and self.count == other.count
            and self.probability == other.probability
        ):
            return True
        else:
            return False


class Result:
    """Result associated to a submitted job.

    The data type in a result depends on the job type, according to the
    following chart:

    +-------------+---------------------------+
    | Job Type    | Data Type                 |
    +=============+===========================+
    | OBSERVABLE  | float | dict[str, float]  |
    +-------------+---------------------------+
    | SAMPLE      | list[Sample]              |
    +-------------+---------------------------+
    | STATE_VECTOR| StateVector               |
    +-------------+---------------------------+

    Args:
        job: Type of the job related to this result.
        data: Data of the result, can be an expectation value (float), a
            StateVector, or a list of sample depending on the job_type.
        errors: Information about the error or the variance in the measurement.
        shots: Number of shots of the experiment (equal to zero if the exact
            value was required).
        label: Display label for this result. When omitted, the recorded circuit's
            label is used. Batch execution may assign an automatic display name
            without changing the circuit label.
        input_circuit: Circuit supplied to a binding for this run, before its
            measurements are extracted or execution is prepared. Retained by
            reference. ``None`` when this association is unavailable.

    Examples:
        >>> job = Job(JobType.STATE_VECTOR, QCircuit(2), ATOSDevice.MYQLM_CLINALG)
        >>> print(Result(job, StateVector(np.array([1, 1, 1, -1], dtype=np.complex128) / 2, 2), 0, 0)) # doctest: +NORMALIZE_WHITESPACE
        Result: ATOSDevice, MYQLM_CLINALG
          State vector: [0.5, 0.5, 0.5, -0.5]
          Probabilities: [0.25, 0.25, 0.25, 0.25]
          Number of qubits: 2
        >>> job = Job(
        ...     JobType.SAMPLE,
        ...     QCircuit([BasisMeasure([0, 1], shots=1000)]),
        ...     ATOSDevice.MYQLM_CLINALG,
        ... )
        >>> print(Result(job, [
        ...     Sample(2, index=0, count=250),
        ...     Sample(2, index=3, count=250)
        ... ], 0.034, 500)) # doctest: +NORMALIZE_WHITESPACE
        Result: ATOSDevice, MYQLM_CLINALG
          Counts: [250, 0, 0, 250]
          Probabilities: [0.5, 0, 0, 0.5]
          Samples:
            State: 00, Index: 0, Count: 250, Probability: 0.5
            State: 11, Index: 3, Count: 250, Probability: 0.5
          Error: 0.034
        >>> job = Job(JobType.OBSERVABLE, QCircuit(2), ATOSDevice.MYQLM_CLINALG)
        >>> print(Result(job, -3.09834, 0.021, 2048)) # doctest: +NORMALIZE_WHITESPACE
        Result: ATOSDevice, MYQLM_CLINALG
          Expectation value: -3.09834
          Error/Variance: 0.021

    """

    # TODO: in this class, there is a lot of manual type checking, this is an
    #  anti-pattern in my opinion, it should probably be fixed using subclasses

    def __init__(
        self,
        job: Job,
        data: float | dict["str", float] | StateVector | list[Sample] | None,
        errors: Optional[float | dict[Any, Any]] = None,
        shots: int = 0,
        g_phase_handling: bool = True,
        label: Optional[str] = None,
        *,
        input_circuit: Optional[QCircuit] = None,
    ):
        from mpqp.core.binding import CircuitBinding

        if isinstance(job.circuit, CircuitBinding):
            job = copy(job)
        self.job = job
        """See parameter description."""
        self._expectation_values = None
        self._state_vector = None
        self._counts: dict[int, int] | list[int] | None = None
        self._samples = None
        self._sample_size: int | None = None
        self._sample_probabilities: dict[int, np.float64] = {}
        self._unobserved_probability = 0.0
        self.shots = shots
        """See parameter description."""
        self.error = errors
        """See parameter description."""
        self._data = data
        self.label = label
        self._input_circuit = input_circuit
        self._copy_input_circuit_on_access = False
        if isinstance(job.circuit, CircuitBinding):
            if len(job.circuit.circuits) == 1:
                if TYPE_CHECKING:
                    assert job.circuit.measurements
                # Keep the binding's measurement when unwrapping its circuit.
                job._measurement = (  # pyright: ignore[reportPrivateUsage]
                    job.circuit.measurements[0]
                )
                job.circuit = job.circuit.circuits[0]
            else:
                raise ValueError(
                    "The `Result` class should be only use to hold the result of "
                    "a single job. Use a `BatchResult` for more complex circuit "
                    "bindings."
                )
        if data is None:
            if job.status != JobStatus.ERROR:
                raise TypeError("Result data cannot be None unless job.status == ERROR")
            return

        # depending on the type of job, fills the result info from the data in parameter
        if job.job_type == JobType.OBSERVABLE:
            if not isinstance(data, float) and not isinstance(data, dict):
                raise TypeError(
                    "Wrong type of data in the Result. Expecting `float` or "
                    "`dict[str, float]` for expectation value of observable(s),"
                    f"but got `{type(data).__name__}`"
                )
            else:
                self._expectation_values = data
        elif job.job_type == JobType.STATE_VECTOR:
            if not isinstance(data, StateVector):
                raise TypeError(
                    "Wrong type of data in the result. Expecting `StateVector`"
                )
            else:
                self._state_vector = data
                gphase = (
                    job.circuit.input_g_phase  # pyright: ignore[reportAttributeAccessIssue]
                    + job.circuit._generated_g_phase  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
                )
                if g_phase_handling and gphase != 0:
                    # Reverse the global phase introduced when using CustomGate, due to Qiskit decomposition in QASM2
                    self._state_vector.vector *= np.exp(1j * gphase)
        elif job.job_type == JobType.SAMPLE:
            if not isinstance(data, list):
                raise TypeError(
                    "Wrong type of data in the result (not a list). Expecting "
                    "`list` of `Sample`"
                )
            if self.job.measure is None:
                raise ValueError(
                    f"{self.job=} has no measure, making the counting impossible"
                )
            nb_qubits = self.job.measure.nb_qubits
            if nb_qubits == 0:
                nb_qubits = self.job.circuit.nb_qubits
            shots = self.job.measure.shots
            self._samples = data
            has_counts = all(sample.count is not None for sample in data)
            has_probabilities = all(sample.probability is not None for sample in data)
            if not (has_counts or has_probabilities):
                raise ValueError(
                    f"For {JobType.SAMPLE.name} jobs, all samples must contain"
                    " either `count` or `probability` (and the non-None "
                    "attribute amongst the two must be the same in all samples)."
                )

            size = self._sample_size = 2**nb_qubits
            indices: list[int] = []
            counts: dict[int, int] = {}
            probabilities = self._sample_probabilities
            for sample in data:
                outcome = index(sample.index)
                if not -size <= outcome < size:
                    raise IndexError(f"Sample index {outcome} out of range")
                outcome %= size
                indices.append(outcome)
                if has_counts:
                    assert sample.count is not None
                    counts[outcome] = sample.count
                if has_probabilities:
                    assert sample.probability is not None
                    probabilities[outcome] = np.float64(sample.probability)

            if has_counts:
                assert shots != 0
                if not has_probabilities:
                    if self.shots == 0:
                        self._unobserved_probability = np.nan
                    outcomes = np.array(list(counts.values()), dtype=np.float64)
                    probabilities.update(zip(counts, outcomes / self.shots))
                    for sample, outcome in zip(data, indices):
                        sample.probability = probabilities[outcome]
            else:
                counts = {
                    outcome: int(np.rint(shots * probability))
                    for outcome, probability in probabilities.items()
                }
                for sample, outcome in zip(data, indices):
                    sample.count = counts[outcome]

            self._counts = {outcome: n for outcome, n in counts.items() if n}
            self.samples.sort(key=lambda sample: sample.bin_str)
        else:
            raise ValueError(f"{job.job_type} not handled")

    @property
    def input_circuit(self) -> Optional[QCircuit]:
        """Original circuit associated with this binding result, when available."""
        if self._copy_input_circuit_on_access:
            self._input_circuit = deepcopy(self._input_circuit)
            self._copy_input_circuit_on_access = False
        return self._input_circuit

    @input_circuit.setter
    def input_circuit(self, circuit: Optional[QCircuit]) -> None:
        self._input_circuit = circuit
        self._copy_input_circuit_on_access = False

    def _isolate_binding_context(self, defer_circuit_copy: bool = False) -> None:
        """Detach a result from the other uses of a shared execution circuit."""
        self.job = self.job._copy_for_result(
            defer_circuit_copy
        )  # pyright: ignore[reportPrivateUsage]
        self._copy_input_circuit_on_access = True

    @property
    def device(self) -> AvailableDevice:
        """Device on which the job of this result was run"""
        return self.job.device

    @property
    def expectation_values(self) -> Union[float, dict[str, float]]:
        """Get the expectation value stored in this result"""
        if self.job.job_type != JobType.OBSERVABLE:
            raise ResultAttributeError(
                f"Job type: {self.job.job_type.name} but cannot get expectation"
                " values if the job type is not OBSERVABLE."
            )
        if TYPE_CHECKING:
            assert self._expectation_values is not None
        return self._expectation_values

    @property
    def amplitudes(self) -> npt.NDArray[np.complex128]:
        """Get the amplitudes of the state of this result"""
        if self.job.job_type != JobType.STATE_VECTOR:
            from mpqp.tools.errors import result_error_message

            raise ResultAttributeError(
                "Cannot get amplitudes if the job was not of type STATE_VECTOR\n"
                + result_error_message(self.job.job_type)
            )
        if TYPE_CHECKING:
            assert self._state_vector is not None
        return self._state_vector.amplitudes

    @property
    def state_vector(self) -> StateVector:
        """Get the state vector of the state associated with this result"""
        if self.job.job_type != JobType.STATE_VECTOR:
            from mpqp.tools.errors import result_error_message

            raise ResultAttributeError(
                "Cannot get state vector if the job was not of type STATE_VECTOR\n"
                + result_error_message(self.job.job_type)
            )
        if TYPE_CHECKING:
            assert self._state_vector is not None
        return self._state_vector

    @property
    def samples(self) -> list[Sample]:
        """Get the list of samples of the result"""
        if self.job.job_type != JobType.SAMPLE:
            from mpqp.tools.errors import result_error_message

            raise ResultAttributeError(
                "Cannot get samples if the job was not of type SAMPLE\n"
                + result_error_message(self.job.job_type)
            )
        if TYPE_CHECKING:
            assert self._samples is not None
        return self._samples

    @property
    def probabilities(self) -> npt.NDArray[np.float64]:
        """Return a dense copy of the outcome probabilities in index order."""
        if self.job.job_type not in (JobType.SAMPLE, JobType.STATE_VECTOR):
            from mpqp.tools.errors import result_error_message

            raise ResultAttributeError(
                "Cannot get probabilities if the job was not of"
                " type SAMPLE or STATE_VECTOR\n"
                + result_error_message(self.job.job_type)
            )
        if self._sample_size is not None:
            probabilities = np.full(
                self._sample_size, self._unobserved_probability, dtype=np.float64
            )
            for outcome, probability in self._sample_probabilities.items():
                probabilities[outcome] = probability
            return probabilities
        if self._state_vector is not None:
            return self._state_vector.probabilities.astype(np.float64)
        raise ResultAttributeError("Cannot get probabilities without result data")

    @property
    def counts(self) -> list[int]:
        """Return the shared, mutable dense list of SAMPLE counts by outcome index."""
        if self.job.job_type != JobType.SAMPLE:
            from mpqp.tools.errors import result_error_message

            raise ResultAttributeError(
                "Cannot get counts if the job was not of type SAMPLE\n"
                + result_error_message(self.job.job_type)
            )

        stored = self._counts
        if isinstance(stored, dict):
            assert self._sample_size is not None
            counts = [0] * self._sample_size
            for outcome, count in stored.items():
                counts[outcome] = count
            if not isinstance(self._counts, list):
                self._counts = counts
            return self._counts

        if TYPE_CHECKING:
            assert stored is not None
        return stored

    @property
    def sparse_counts(self) -> dict[int, int]:
        """Return a copy of nonzero SAMPLE counts keyed by dense outcome index.

        The keys are the integer values of the binary outcomes in MPQP bit order.
        Edits to ``counts`` are reflected here. Edits to ``samples`` or
        ``probabilities`` are independent of the counts.

        Raises:
            ResultAttributeError: If the result has no SAMPLE data.
        """
        stored = self._counts
        if self.job.job_type != JobType.SAMPLE or stored is None:
            raise ResultAttributeError("Cannot get sparse counts without SAMPLE data")
        if isinstance(stored, dict):
            return stored.copy()
        return {outcome: n for outcome, n in enumerate(stored) if n}

    def __str__(self):
        from mpqp import QCircuit

        if not isinstance(self.job.circuit, QCircuit):
            raise ValueError(
                "Result's job should be made for one individual circuit not a CircuitBinding."
            )

        display_label = self.label if self.label is not None else self.job.circuit.label
        label = "" if display_label is None else display_label + ", "
        val = f"\n  Variables: {self.job.values}" if self.job.values else ""
        header = (
            f"Result: {label}{type(self.device).__name__}, {self.device.name}" + val
        )
        if self.job.status == JobStatus.ERROR:
            return f"{header}\n  Status: ERROR\n  Message: {self.job.status_message}"
        if self.job.job_type == JobType.SAMPLE:
            measure = self.job.measure

            if not isinstance(measure, BasisMeasure):
                raise ValueError("Mismatch between measurements type and job type.")

            probabilities = [
                sample.probability
                for sample in self.samples
                if sample.probability is not None
            ]

            if len(probabilities) != len(self.samples):
                raise ValueError(
                    f"Some samples ({len(self.samples)-len(probabilities)} of them) have probabilities to None."
                )

            samples_str = "\n".join(
                f"    State: {measure.basis.binary_to_custom(bin(sample.index)[2:].zfill(self.job.circuit.nb_qubits))}, "
                f"Index: {sample.index}, Count: {sample.count}, Probability: {clean_number_repr(probability)}"
                for sample, probability in zip(self.samples, probabilities)
            )

            return f"""{header}
  Counts: {self.counts}
  Probabilities: {clean_1D_array(self.probabilities)}
  Samples:
{samples_str}
  Error: {self.error}"""

        if self.job.job_type == JobType.STATE_VECTOR:
            return header + "\n" + str(self.state_vector)

        if self.job.job_type == JobType.OBSERVABLE:
            if isinstance(self.expectation_values, float):
                if self.job.measure:
                    from mpqp import ExpectationMeasure

                    assert isinstance(self.job.measure, ExpectationMeasure)
                    observables = f"\n  Observables: {[o.pauli_string for o in self.job.measure.observables]}"
                else:
                    observables = ""
                return f"""{header}
  Expectation value: {self.expectation_values}
  Error/Variance: {self.error}""" + observables
            else:
                if TYPE_CHECKING:
                    assert isinstance(self.expectation_values, dict)
                    assert isinstance(self.error, dict)
                expectation_str = "\n".join(
                    f"  {label}:\n"
                    f"    Expectation value: {self.expectation_values[label]}\n"
                    f"    Error/Variance: {self.error[label]}"
                    for label in self.expectation_values
                )
                return header + "\n" + expectation_str

        raise NotImplementedError(
            f"I don't know how to represent results of {self.job.job_type} jobs"
            " as a string."
        )

    def __repr__(self) -> str:
        return (
            f"Result({repr(self.job)}, {repr(self._data)}, {repr(self.error)}, "
            f"{repr(self.shots)})"
        )

    def plot(self, show: bool = True):
        """Extract sampling info from the result and construct the bar diagram
        plot.

        Args:
            show: ``plt.show()`` is only executed if ``show``, useful to batch
                plots.

        Example:
            >>> circuit = QCircuit([H(0),H(1),H(2), BasisMeasure()])
            >>> run(circuit, IBMDevice.AER_SIMULATOR).plot()

        .. image:: ../docs/resources/output_plot_example_single.png
        """
        from matplotlib import pyplot as plt

        if show:
            plt.figure()

        x_array, y_array = self._to_display_lists()
        x_axis = range(len(x_array))

        plt.bar(x_axis, y_array, color=(*[random.random() for _ in range(3)], 0.9))
        plt.xticks(x_axis, x_array, rotation=-60)
        plt.xlabel("State")
        plt.ylabel("Counts")
        device = self.job.device
        from mpqp import QCircuit

        if not self.label is None:
            label = self.label
        else:
            if isinstance(self.job.circuit, QCircuit):
                label = "" if self.job.circuit.label is None else self.job.circuit.label
            else:
                label = ""
        plt.title(f"{label}, {type(device).__name__}\n{device.name}")

        if show:
            plt.show()

    def _to_display_lists(self) -> tuple[list[str], list[int]]:
        """Transform a result into an x and y array containing the string of
        basis state with the associated counts.

        Returns:
            The list of each basis state and the corresponding counts.
        """
        if self.job.job_type != JobType.SAMPLE:
            raise NotImplementedError(
                f"{self.job.job_type} not handled, only {JobType.SAMPLE} is handled for now."
            )
        if self.job.measure is None:
            raise ValueError(
                f"{self.job=} has no measure, making the counting impossible"
            )
        n = self.job.measure.nb_qubits
        x_array = [f"|{bin(i)[2:].zfill(n)}⟩" for i in range(2**n)]
        y_array = self.counts
        return x_array, y_array

    def __eq__(self, other):  # pyright: ignore[reportMissingParameterType]
        if not isinstance(other, Result):
            return False
        # TODO: check here if he can compare a dict containing a dict[str, float]
        return self.to_dict() == other.to_dict()

    def to_dict(self):
        """
        Serialize the result to a dictionary.

        Returns:
            dict: A dictionary representation of the result.
        """
        return {
            "job": self.job,
            "device": self.device,
            "data": self._data,
            "error": self.error,
            "shots": self.shots,
        }

    @staticmethod
    def load_all():
        """Get all locally stored results.

        Uses :func:`~mpqp.local_storage.load.get_all_results`.

        Example:
            >>> for result in Result.load_all(): # doctest: +ELLIPSIS
            ...     print(repr(result))
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), ATOSDevice.MYQLM_CLINALG), [Sample(...), Sample(...)], ..., 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), ATOSDevice.MYQLM_CLINALG), [Sample(...), Sample(...)], ..., 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), ATOSDevice.MYQLM_CLINALG), [Sample(...), Sample(...)], ..., 1024)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), StateVector([1, 0, 0, 0]), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), IBMDevice.AER_SIMULATOR), StateVector([1, 0, 0, 0]), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR), StateVector([1, 0, 0, 0]), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), ATOSDevice.MYQLM_CLINALG), StateVector([1, 0, 0, 0]), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), StateVector([1, 0, 0, 0]), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), IBMDevice.AER_SIMULATOR), StateVector([1, 0, 0, 0]), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR), StateVector([1, 0, 0, 0]), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), ATOSDevice.MYQLM_CLINALG), StateVector([1, 0, 0, 0]), 0, 0)

        """
        from mpqp.local_storage.load import get_all_results

        return get_all_results()

    @staticmethod
    def load_by_local_id(result_id: int):
        """Get the locally stored result(s) associated with a local result id.

        Uses :func:`~mpqp.local_storage.load.get_results_with_id`.

        Args:
            result_id: Local id of the result you need.

        Example:
            >>> Result.load_by_local_id(1) # doctest: +ELLIPSIS
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)

        """
        from mpqp.local_storage.load import get_results_with_id

        return get_results_with_id(result_id)[0]

    @staticmethod
    def load_by_local_job_id(job_id: int):
        """Get the locally stored result(s) associated with a specific job.

        Uses :func:`~mpqp.local_storage.load.get_results_with_job_id`.

        Args:
            job_id: Local id of the job you need.

        Example:
            >>> for result in Result.load_by_local_job_id(1): # doctest: +ELLIPSIS
            ...     print(repr(result))
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)

        """
        from mpqp.local_storage.load import get_results_with_job_id

        return get_results_with_job_id(job_id)

    def load_similar(self):
        """Get the results similar to the target result.

        Uses :func:`~mpqp.local_storage.load.get_results_with_result`.

        Example:
            >>> result = Result(Job(
            ...     JobType.STATE_VECTOR,
            ...     QCircuit([], nb_qubits=2),
            ...     IBMDevice.AER_SIMULATOR
            ... ), StateVector([1, 0, 0, 0]), 0, 0)
            >>> for result in result.load_similar(): # doctest: +ELLIPSIS
            ...     print(repr(result))
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), IBMDevice.AER_SIMULATOR), StateVector(...), 0, 0)
            Result(Job(JobType.STATE_VECTOR, QCircuit(...), IBMDevice.AER_SIMULATOR), StateVector(...), 0, 0)
        """
        from mpqp.local_storage.load import get_results_with_result

        return get_results_with_result(self)

    def save(self):
        """Save a result to the local storage and returns the corresponding
        local ``id`` to be used when the result needs to be retrieved.

        The result's display label and associated binding input circuit are
        preserved when it is saved and loaded.

        Uses :func:`~mpqp.local_storage.save.insert_results`."""
        from mpqp.local_storage.save import insert_results

        return insert_results(self)[0]

    @staticmethod
    def delete_by_local_id(result_id: int):
        """Delete the locally stored result associated with a local result id.

        Uses :func:`~mpqp.local_storage.delete.remove_results_with_id`.

        Args:
            result_id: Local id of the result you want to delete.

        Example:
            >>> for result in Result.load_all(): # doctest: +ELLIPSIS
            ...     print(repr(result))
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), ATOSDevice.MYQLM_CLINALG), [Sample(...), Sample(...)], ..., 1024)
            ...
            >>> Result.delete_by_local_id(1)
            >>> for result in Result.load_all(): # doctest: +ELLIPSIS
            ...     print(repr(result))
            Result(Job(JobType.SAMPLE, QCircuit(...), IBMDevice.AER_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), AWSDevice.BRAKET_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)
            Result(Job(JobType.SAMPLE, QCircuit(...), ATOSDevice.MYQLM_CLINALG), [Sample(...), Sample(...)], ..., 1024)
            ...

        """
        from mpqp.local_storage.delete import remove_results_with_id

        remove_results_with_id(result_id)


class BatchResult:
    """Group execution results and filter their recorded metadata.

    Use :meth:`get_matching` to select runs by circuit, device, or measurement.
    Integer indexing, slicing, iteration, and ``len(batch)`` refer to individual
    runs in execution order, including repeated circuits and multiple devices.
    The :attr:`results` property returns an independent list; editing that list
    does not change the batch.

    Args:
        results: List of results.

    Example:
        >>> result1 = Result(
        ...     Job(JobType.STATE_VECTOR,QCircuit(0, label="StateVector circuit"),
        ...     ATOSDevice.MYQLM_PYLINALG),
        ...     StateVector(np.array([1, 1, 1, -1])/2, 2),
        ...     0,
        ...     0
        ... )
        >>> result2 = Result(
        ...     Job(
        ...         JobType.SAMPLE,
        ...         QCircuit([BasisMeasure([0,1],shots=500)], label="Sample circuit"),
        ...         ATOSDevice.MYQLM_PYLINALG,
        ...     ),
        ...     [Sample(2, index=0, count=250), Sample(2, index=3, count=250)],
        ...     0.034,
        ...     500)
        >>> result3 = Result(
        ...     Job(JobType.OBSERVABLE,QCircuit(0, label="Observable circuit"),
        ...     ATOSDevice.MYQLM_PYLINALG),
        ...     -3.09834,
        ...     0.021,
        ...     2048
        ... )
        >>> batch_result = BatchResult([result1, result2, result3])
        >>> print(batch_result)
        BatchResult: 3 results
            Result: StateVector circuit, ATOSDevice, MYQLM_PYLINALG
              State vector: [0.5, 0.5, 0.5, -0.5]
              Probabilities: [0.25, 0.25, 0.25, 0.25]
              Number of qubits: 2
            Result: Sample circuit, ATOSDevice, MYQLM_PYLINALG
              Counts: [250, 0, 0, 250]
              Probabilities: [0.5, 0, 0, 0.5]
              Samples:
                State: 00, Index: 0, Count: 250, Probability: 0.5
                State: 11, Index: 3, Count: 250, Probability: 0.5
              Error: 0.034
            Result: Observable circuit, ATOSDevice, MYQLM_PYLINALG
              Expectation value: -3.09834
              Error/Variance: 0.021
        >>> print(batch_result[0])
        Result: StateVector circuit, ATOSDevice, MYQLM_PYLINALG
          State vector: [0.5, 0.5, 0.5, -0.5]
          Probabilities: [0.25, 0.25, 0.25, 0.25]
          Number of qubits: 2

        >>> batch_result.get_matching(measurement=result2.job.measure).results == [result2]
        True

    Note:
        Filtering uses each result's current circuit, device, and measurement.
        See :meth:`get_matching` for the effects of editing this metadata.

    """

    def __init__(self, results: list[Result]):
        self._results = list(results)

    @property
    def results(self) -> list[Result]:
        """Results in execution order, returned as an independent list."""
        return list(self)

    def __iter__(self) -> Iterator[Result]:
        return iter(self._results)

    def __str__(self):
        header = f"BatchResult: {len(self)} results\n"
        body = "\n".join(
            "    " + line for result in self for line in str(result).splitlines()
        )
        return header + body

    def __repr__(self):
        return f"BatchResult({self.results})"

    @overload
    def __getitem__(self, index: int) -> Result: ...

    @overload
    def __getitem__(self, index: slice) -> list[Result]: ...

    def __getitem__(self, index: int | slice) -> Result | list[Result]:
        """Retrieve results by position in execution order.

        Args:
            index: Integer position or slice.

        Returns:
            The matching result, or a list for a slice.

        Raises:
            IndexError: If the integer position is out of range.
            TypeError: If the index is not an integer or slice.
        """
        return self._results[index]

    def get_matching(
        self,
        *,
        circuit: Optional[QCircuit] = None,
        device: Optional[AvailableDevice] = None,
        measurement: Optional[Measure] | _Unset = _UNSET,
    ) -> BatchResult:
        """Retrieve runs whose input or recorded metadata matches supplied criteria.

        Criteria combine with AND. Comparisons happen only when this method is
        called, and only for the supplied criteria. Constructing or executing a
        batch does not build structural snapshots for filtering. A device-only
        query does not inspect circuits or measurements. Repeated circuits and
        runs on multiple devices retain every individual result.

        Circuit matching includes dimensions, ordered instructions, parameters,
        measurements, noise, input global phase, and the labels of all objects.
        Changing a circuit, gate, measurement, or observable label changes its
        matching criteria. Automatically generated result display names are
        separate from circuit labels. Inferred-size bookkeeping and execution
        caches are ignored. Matching uses exact structural values:
        numerically close matrices and different observable representations are
        not interchangeable. Existing public equality and numerical equivalence
        methods are unchanged.

        Args:
            circuit: Complete circuit supplied to a binding or recorded on the
                result's job, including any measurements in that circuit. A
                structural match against either selects the run. ``None``
                leaves the circuit unrestricted.
            device: Recorded device. ``None`` leaves the device unrestricted.
            measurement: Recorded job measurement. Omission leaves measurements
                unrestricted; ``None`` selects runs without an explicit measure.
                An explicit zero-shot :class:`~mpqp.core.instruction.measurement.basis_measure.BasisMeasure`
                is distinct from having no measurement.

        Returns:
            A new batch in execution order, including repeated runs. Call
            ``get_matching`` again to refine it, iterate over it, or use
            ``list(matches)`` to obtain a list. No criteria returns a copy of
            the full batch; no matches returns an empty batch. The container
            is independent and contains the same :class:`Result` instances.

        Raises:
            TypeError: If a criterion has the wrong type, or a component needed
                for structural comparison is unsupported.

        Examples:
            Filter a batch containing repeated runs. All executions below use
            the local Qiskit simulator:

            >>> from copy import deepcopy
            >>> device = IBMDevice.AER_SIMULATOR
            >>> circuit = QCircuit([H(0)])
            >>> other = QCircuit([X(0), BasisMeasure([0], shots=16)])
            >>> batch = run([circuit, other, deepcopy(other)], device)  # doctest: +QISKIT
            >>> matches = batch.get_matching(circuit=other)  # doctest: +QISKIT
            >>> len(matches)  # doctest: +QISKIT
            2
            >>> batch.get_matching(circuit=deepcopy(other)).results == matches.results  # doctest: +QISKIT
            True

            Refine a selection, or iterate over it as over the original batch:

            >>> refined = matches.get_matching(device=device)  # doctest: +QISKIT
            >>> isinstance(refined, BatchResult)  # doctest: +QISKIT
            True
            >>> list(refined) == list(matches)  # doctest: +QISKIT
            True
            >>> refined[0] is batch[1]  # doctest: +QISKIT
            True

            Combine criteria, or search by measurement across circuits:

            >>> measurement = other.measurements[0]
            >>> batch.get_matching(  # doctest: +QISKIT
            ...     device=device, measurement=measurement
            ... ).results == matches.results
            True
            >>> batch.get_matching(  # doctest: +QISKIT
            ...     circuit=other, device=device, measurement=measurement
            ... ).results == matches.results
            True
            >>> batch.get_matching(measurement=measurement).results == matches.results  # doctest: +QISKIT
            True

            Binding inputs can be queried without adding separately supplied
            measurements to their circuits:

            >>> from mpqp import CircuitBinding, ExpectationMeasure, Observable, pZ
            >>> inputs = [QCircuit([X(0)]), QCircuit([H(0)])]
            >>> binding = CircuitBinding(inputs,
            ...     measurements=ExpectationMeasure(Observable(pZ)))
            >>> bound = run(binding, device)  # doctest: +QISKIT
            >>> len(bound.get_matching(circuit=deepcopy(inputs[0])))  # doctest: +QISKIT
            1
            >>> len(bound.get_matching(circuit=bound[0].job.circuit))  # doctest: +QISKIT
            1

            Labels must match as well as the computation:

            >>> renamed = deepcopy(other)
            >>> renamed.label = "another experiment"
            >>> batch.get_matching(circuit=renamed)  # doctest: +QISKIT
            BatchResult([])

            Omitted criteria are unrestricted. Missing matches return an empty
            batch; ``measurement=None`` selects runs with no explicit measurement:

            >>> len(batch.get_matching())  # doctest: +QISKIT
            3
            >>> batch.get_matching(measurement=None).results == [batch[0]]  # doctest: +QISKIT
            True
            >>> batch.get_matching(circuit=QCircuit([X(0)]))  # doctest: +QISKIT
            BatchResult([])
            >>> batch[:2] == batch.get_matching()[:2]  # doctest: +QISKIT
            True

            Editing recorded metadata changes subsequent matches:

            >>> recorded = batch[0].job.circuit  # doctest: +QISKIT
            >>> original = deepcopy(recorded)  # doctest: +QISKIT
            >>> recorded.label = "edited experiment"  # doctest: +QISKIT
            >>> batch.get_matching(circuit=original)  # doctest: +QISKIT
            BatchResult([])
            >>> batch.get_matching(circuit=recorded).results == [batch[0]]  # doctest: +QISKIT
            True

        Note:
            Matching uses the current metadata held by each result, rather than
            a historical snapshot of submitted inputs. Editing a recorded
            circuit, measurement, nested object, label, or job device can change
            future matches, including after an earlier query. Editing original
            inputs may also affect matching when mutable objects are shared.
            For stable matching, keep result metadata unchanged and edit
            independent copies instead. Filtered batches share the same results,
            so metadata changes are visible through every selection.

            Binding results also retain their supplied circuit by reference.
            Circuit queries match either this input or the recorded circuit,
            so separately supplied binding measurements need not be added to
            the input circuit to query its results. Editing that input can
            change subsequent matches. This association survives saving and
            loading; older stored results only have their recorded circuit.

            Recorded circuits and measurements may reflect parameter
            substitution or preparation for execution. They can therefore differ
            from the original inputs. Inspect ``result.job.circuit`` and
            ``result.job.measure`` when constructing a query. Circuit matching
            compares complete circuits: omitting measurements from a query does
            not act as a wildcard for measurements embedded in either circuit.
        """
        _validate_matching_criteria(circuit, device, measurement)
        if circuit is None and device is None and isinstance(measurement, _Unset):
            return BatchResult(self._results)
        snapshot = Snapshot()

        def matches(result: Result) -> bool:
            # Reject cheap criteria first; unrelated large objects are untouched.
            if device is not None and result.device != device:
                return False
            if not isinstance(measurement, _Unset):
                recorded_measurement = result.job.measure
                if recorded_measurement is None or measurement is None:
                    if recorded_measurement is not measurement:
                        return False
                elif snapshot(recorded_measurement) != snapshot(measurement):
                    return False
            if circuit is None:
                return True
            return circuits_match(
                result.input_circuit, circuit, snapshot
            ) or circuits_match(result.job.circuit, circuit, snapshot)

        return BatchResult([result for result in self._results if matches(result)])

    def __len__(self) -> int:
        return len(self._results)

    def plot(self, show: bool = True):
        """Display the result(s) using ``matplotlib.pyplot``.

        The result(s) must be from a job who's ``job_type`` is ``SAMPLE``. They will
        be displayed as histograms.

        If a ``BatchResult`` is given, the contained results will be displayed in a
        grid using subplots.

        Args:
            show: ``plt.show()`` is only executed if ``show``, useful to batch
                plots.

        Example:
            >>> circuit = QCircuit([H(0),H(1),H(2), BasisMeasure()])
            >>> circuit2 = QCircuit([H(0),X(1),H(2), BasisMeasure()])
            >>> run([circuit,circuit2], IBMDevice.AER_SIMULATOR).plot()

        .. image:: ../docs/resources/output_plot_example_batch.png
        """
        from matplotlib import pyplot as plt

        n_cols = math.ceil((len(self) + 1) // 2)
        n_rows = math.ceil(len(self) / n_cols)

        for index, result in enumerate(self):
            plt.subplot(n_rows, n_cols, index + 1)

            result.plot(show=False)

        plt.tight_layout()

        if show:
            plt.show()

    @staticmethod
    def load_by_local_ids(result_ids: list[int]):
        """Get the locally stored result(s) associated with a local result id.

        Uses :func:`~mpqp.local_storage.load.get_results_with_id`.

        Args:
            result_ids: List of local id of the result you need.

        Example:
            >>> Result.load_by_local_id(1) # doctest: +ELLIPSIS
            Result(Job(JobType.SAMPLE, QCircuit(...), GOOGLEDevice.CIRQ_LOCAL_SIMULATOR), [Sample(...), Sample(...)], None, 1024)

        """
        from mpqp.local_storage.load import get_results_with_id

        return BatchResult(get_results_with_id(result_ids))

    def save(self):
        """Save a batch of results to the local storage and returns the
        corresponding local ``id`` to be used when the results needs to be
        retrieved.

        Uses :func:`~mpqp.local_storage.save.insert_results`."""
        from mpqp.local_storage.save import insert_results

        return insert_results(self)
