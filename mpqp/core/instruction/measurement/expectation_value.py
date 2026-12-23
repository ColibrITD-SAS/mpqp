"""Information about the state can be retrieved using the expectation value of
this state measured by one or several observables. This is done using the :class:`Observable`
class to define your observable, and a :class:`ExpectationMeasure` to perform
the measure."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Literal, Optional, Union, overload
from warnings import warn

import numpy as np
import numpy.typing as npt
from typing_extensions import Never

from mpqp.core._types import BindingParameters
from mpqp.core.instruction.gates.gate import Gate
from mpqp.core.instruction.gates.native_gates import SWAP
from mpqp.core.instruction.measurement.measure import Measure
from mpqp.core.instruction.measurement.pauli_string import (
    CommutingTypes,
    GroupingMethods,
    PauliString,
    PauliStringMonomial,
)
from mpqp.core.languages import Language
from mpqp.tools.display import one_lined_repr
from mpqp.tools.errors import NumberQubitsError
from mpqp.tools.generics import Matrix
from mpqp.tools.maths import is_diagonal, is_hermitian, is_power_of_two

if TYPE_CHECKING:
    from braket.circuits import Circuit as braket_Circuit
    from braket.circuits.observables import Hermitian, Sum
    from cirq.circuits.circuit import Circuit as CirqCircuit
    from cirq.ops.linear_combinations import PauliSum as CirqPauliSum
    from cirq.ops.pauli_string import PauliString as CirqPauliString
    from pytket.utils.operators import QubitPauliOperator
    from qat.core.wrappers.observable import Observable as QLMObservable
    from qiskit._accelerate.circuit import Parameter
    from qiskit.quantum_info import SparsePauliOp
    from sympy import Expr

    from mpqp.execution.devices import AvailableDevice


class Observable:
    """Class defining an observable, used for evaluating expectation values.

    An observable can be defined by using a Hermitian matrix, or using a
    combination of operators in a specific basis Pauli.

    Input data is copied. Use the representation setters to change an
    observable; editing the original array or Pauli string does not change it.

    Args:
        observable: can be either a Hermitian matrix representing the
            observable, or PauliString representing the observable, or a list
            of diagonal elements of the matrix when the observable is diagonal.
        label: Label used to identify the observable.

    Raises:
        ValueError: If the input matrix is not Hermitian or does not have a
            square shape.
        NumberQubitsError: If the number of qubits in the input observable does
            not match the number of target qubits.

    Examples:
        >>> Observable(np.array([[1, 0], [0, -1]]))
        Observable(array([[ 1, 0], [ 0, -1]]))

        >>> Observable(3 * pI @ pZ+ 4 * pX@ pY)
        Observable(3*pI@pZ + 4*pX@pY)

        >>> Observable([1, -2, 3, -4])  # doctest: +NORMALIZE_WHITESPACE
        Observable([ 1., -2., 3., -4.])

    """

    def __init__(
        self,
        observable: Matrix | PauliString | list[float],
        label: Optional[str] = None,
    ):
        self._matrix = None
        self._pauli_string = None
        self._is_diagonal = None
        self._diag_elements: Optional[npt.NDArray[np.float64]] = None
        self._translation_revision = 0
        """Revision incremented when the observable representation changes."""
        self.label = label
        """See parameter description."""
        self.pre_transpiled: dict[
            AvailableDevice,
            Union[
                SparsePauliOp,
                QLMObservable,
                CirqPauliSum,
                CirqPauliString,
                Hermitian,
                Sum,
            ],
        ] = {}
        """Provider-native representations cached by target device."""

        if isinstance(observable, PauliString):
            self._key_source = "_pauli_string"
            self.nb_qubits = observable.nb_qubits
            self._pauli_string = observable.simplify()
        else:
            size_1 = len(observable)

            if not is_power_of_two(size_1):
                raise ValueError("The size of the observable is not a power of two.")

            self.nb_qubits = int(np.log2(size_1))
            """Number of qubits of this observable."""

            if not isinstance(observable, list):
                shape = observable.shape

                if len(shape) > 2:
                    raise ValueError(
                        f"The dimension of the observable matrix {len(shape)} does not correspond "
                        f"to the one of a  matrix (2) or a list (1)."
                    )

                if len(shape) == 2:
                    if shape != (size_1, size_1):
                        raise ValueError(
                            f"The size of the matrix {shape} doesn't neatly fit on a"
                            " quantum register. It should be a square matrix of size a power"
                            " of two."
                        )

                    if not is_hermitian(observable):
                        raise ValueError(
                            "The matrix in parameter is not hermitian (cannot define an observable)."
                        )

                    self._matrix = observable.copy()
                    self._key_source = "_matrix"

                else:
                    self._is_diagonal = True
                    self._diag_elements = observable.real.flatten().astype(np.float64)
                    self._key_source = "_diag_elements"

            # correspond to isinstance(observable, list)
            else:
                self._is_diagonal = True
                self._diag_elements = np.array(observable, dtype=np.float64)
                self._key_source = "_diag_elements"

    @property
    def matrix(self) -> Matrix:
        """The matrix representation of the observable, copied on assignment and access."""
        if self._matrix is None:
            if self.is_diagonal and self._diag_elements is not None:
                if TYPE_CHECKING:
                    assert isinstance(self._diag_elements, np.ndarray)
                self._matrix = np.diag(self._diag_elements.astype(np.complex128))
            else:
                self._matrix = self.pauli_string.to_matrix()
        return self._matrix.astype(np.complex128)

    @property
    def pauli_string(self) -> PauliString:
        """The PauliString representation, copied on assignment and access."""
        if self._pauli_string is None:
            if self.is_diagonal:
                self._pauli_string = PauliString.from_diagonal_elements(
                    self.diagonal_elements
                )
            else:
                self._pauli_string = PauliString.from_matrix(self.matrix)
        pauli_string = copy.deepcopy(self._pauli_string)
        return pauli_string

    @property
    def diagonal_elements(self) -> npt.NDArray[np.float64]:
        """The diagonal elements, copied on assignment and access."""
        if self._diag_elements is None:
            self._diag_elements = np.diagonal(self.matrix).real.astype(np.float64)
        return self._diag_elements.copy()

    @matrix.setter
    def matrix(self, matrix: Matrix):
        shape = matrix.shape
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"The matrix must be square, but got shape {shape}.")

        size_1 = shape[0]
        if not is_power_of_two(size_1):
            raise ValueError(f"Matrix dimension {size_1} must be a power of two.")

        if not is_hermitian(matrix):
            raise ValueError(
                "The matrix is not hermitian (cannot define an observable)."
            )

        self._matrix = matrix.copy()
        self._key_source = "_matrix"
        self._pauli_string = None
        self._diag_elements = None
        self._is_diagonal = None
        self.pre_transpiled.clear()
        self._translation_revision += 1

    @pauli_string.setter
    def pauli_string(self, pauli_string: PauliString):
        self._pauli_string = copy.deepcopy(pauli_string)
        self._key_source = "_pauli_string"
        self._matrix = None
        self._diag_elements = None
        self._is_diagonal = None
        self.pre_transpiled.clear()
        self._translation_revision += 1

    @diagonal_elements.setter
    def diagonal_elements(self, diag_elements: list[float] | npt.NDArray[np.float64]):
        if not is_power_of_two(len(diag_elements)):
            raise ValueError(
                "The size of the diagonal elements of the matrix is not a power of two."
            )
        if isinstance(diag_elements, list):
            self._diag_elements = np.array(diag_elements, dtype=np.float64)
        else:
            self._diag_elements = diag_elements.copy()
        self._is_diagonal = True
        self._pauli_string = None
        self._matrix = None
        self.pre_transpiled.clear()
        self._translation_revision += 1
        self._key_source = "_diag_elements"

    @property
    def is_matrix_set(self):
        """Returns if the matrix is already set in the observable."""
        return self._matrix is not None

    @property
    def is_pauli_set(self):
        """Returns if the pauli string is already set in the observable."""
        return self._pauli_string is not None

    @property
    def is_diagonal(self) -> bool:
        """Returns True if this observable is diagonal.

        Examples:
            >>> Observable(np.array([[3, 0], [0, 8]])).is_diagonal
            True
            >>> Observable(np.array([[3, -1], [-1, 8]])).is_diagonal
            False
            >>> Observable(np.diag([-1,8,4,5])).is_diagonal
            True
            >>> Observable([0, 5, 6, 9, 7, 4, 3, 6]).is_diagonal
            True
            >>> Observable(np.array([7, 4, 3, 6])).is_diagonal
            True
            >>> Observable(pI @ pZ - 3 * pZ @ pZ+ 2* pZ @ pI).is_diagonal
            True
            >>> Observable(pI @ pX - 3* pZ @ pZ+ 2 * pY @ pI).is_diagonal
            False

        """
        if self._is_diagonal is None:
            # We first check if the pauli string is already known, we use it for efficiency
            if self._pauli_string is not None:
                self._is_diagonal = self._pauli_string.is_diagonal()
            # If not we check if the matrix is already known,
            elif self._matrix is not None:
                self._is_diagonal = is_diagonal(self._matrix)
            # If only the diagonal elements are known, it means the observable is diagonal
            elif self._diag_elements is not None:
                self._is_diagonal = True
            # Otherwise, the observable is empty, we raise an error
            else:
                raise ValueError("Cannot determine if an empty observable is diagonal.")

        return self._is_diagonal

    def __repr__(self) -> str:
        if self._is_diagonal and self._diag_elements is not None:
            data = f"{np.array2string(self._diag_elements, separator=', ')}"
        elif self._matrix is not None:
            data = f"{one_lined_repr(self._matrix)}"
        else:
            data = f"{self._pauli_string}"
        label_str = f", '{self.label}'" if self.label is not None else ""
        return f"{type(self).__name__}({data}{label_str})"

    def __mult__(self, other: Expr | float) -> Observable:
        """3M-TODO"""
        ...

    def commutes_with(self, obs: Observable) -> bool:
        """3M-TODO"""
        # Naive version, just computing AB - BA, and compare to 0 matrix.
        # TODO : distinguer si on a l'observable ou le pauli string
        # TODO: traitement spécifique si observable diagonal ?

        if self.is_diagonal:
            if obs.is_diagonal:
                return True
            # TODO: check if self is multiple of identity

        return not np.any(self.matrix.dot(obs.matrix) - obs.matrix.dot(self.matrix))

    def subs(self, values: BindingParameters) -> Observable:
        """3M-TODO"""
        ...

    @overload
    def to_other_language(
        self, language: Literal[Language.BRAKET]
    ) -> Union[Hermitian, Sum]: ...
    @overload
    def to_other_language(
        self, language: Literal[Language.QISKIT]
    ) -> SparsePauliOp: ...
    @overload
    def to_other_language(
        self, language: Literal[Language.MY_QLM]
    ) -> QLMObservable: ...
    @overload
    def to_other_language(
        self,
        language: Literal[Language.CIRQ],
        targets: Optional[list[int]] = None,
        circuit: Optional[CirqCircuit] = None,
    ) -> Union[CirqPauliSum, CirqPauliString]: ...
    @overload
    def to_other_language(
        self, language: Literal[Language.TKET], targets: Optional[list[int]] = None
    ) -> QubitPauliOperator: ...
    @overload
    def to_other_language(
        self, language: Literal[Language.QASM2, Language.QASM3]
    ) -> Never: ...
    @overload
    def to_other_language(
        self,
        language: Language,
        targets: Optional[list[int]] = None,
        circuit: Optional[CirqCircuit] = None,
    ) -> Union[
        SparsePauliOp,
        QLMObservable,
        Hermitian,
        Sum,
        CirqPauliSum,
        CirqPauliString,
        QubitPauliOperator,
    ]: ...

    def to_other_language(
        self,
        language: Language,
        targets: Optional[list[int]] = None,
        circuit: Optional[CirqCircuit] = None,
    ) -> Union[
        SparsePauliOp,
        QLMObservable,
        Hermitian,
        Sum,
        CirqPauliSum,
        CirqPauliString,
        QubitPauliOperator,
    ]:
        """Converts the observable to the representation of another quantum
        programming language.

        Args:
            language: The target programming language.
            targets: The list of qubits that the observable is acting upon
            (required if ``language == Language.TKET``) otherwise defaults at (0,...)
            circuit: The Cirq circuit associated with the observable (required
                if ``language == Language.CIRQ``).

        Returns:
            Depends on the target language.

        Example:
            >>> obs = Observable([0.7, -1, 1, 1])
            >>> obs_qiskit = obs.to_other_language(Language.QISKIT)
            >>> obs_qiskit.to_list()  # doctest: +NORMALIZE_WHITESPACE
            [('II', (0.425+0j)), ('IZ', (-0.575+0j)), ('ZI', (0.425+0j)), ('ZZ', (0.425+0j))]

        """
        if language == Language.QISKIT:
            from qiskit.quantum_info import Operator, SparsePauliOp

            if self._pauli_string:
                return self.pauli_string.to_other_language(Language.QISKIT)
            else:
                return SparsePauliOp.from_operator(
                    Operator(self.matrix).reverse_qargs()
                )
        elif language == Language.MY_QLM:
            from qat.core.wrappers.observable import Observable as QLMObservable

            return QLMObservable(self.nb_qubits, matrix=self.matrix)
        elif language == Language.BRAKET:
            if self._pauli_string:
                from braket.circuits.observables import Sum

                obs = self.pauli_string.to_other_language(Language.BRAKET)
                return obs if isinstance(obs, Sum) else Sum([obs])
            else:
                from braket.circuits.observables import Hermitian

                return Hermitian(
                    self.matrix,
                    display_name=(
                        self.label if self.label is not None else "Hermitian"
                    ),
                )
        elif language == Language.CIRQ:
            return self.pauli_string.to_other_language(Language.CIRQ, circuit=circuit)
        elif language == Language.TKET:
            return self.pauli_string.to_other_language(Language.TKET, targets=targets)
        else:
            raise ValueError(f"Unsupported language: {language}")

    def __eq__(self, other: object) -> bool:
        from mpqp.tools.maths import matrix_eq

        if not isinstance(other, Observable):
            return False

        if self.nb_qubits == other.nb_qubits and self.label == other.label:
            if self._is_diagonal:
                if other.is_diagonal:
                    return matrix_eq(self.diagonal_elements, other.diagonal_elements)
                return False
            elif self.is_matrix_set:
                return matrix_eq(self.matrix, other.matrix)
            else:
                return self.pauli_string == other.pauli_string
        return False


class ExpectationMeasure(Measure):
    """This measure evaluates the expectation value of the output of the circuit
    measured by the observable(s) given as input.

    If the ``targets`` are not sorted and contiguous, some additional swaps will
    be needed. This will affect the performance of your circuit if run on noisy
    hardware. The swaps added can be checked out in the :attr:`pre_measure`
    attribute.

    Args:
        targets: List of indices referring to the qubits on which the measure
            will be applied. Defaults to the first qubits matching the
            observable's size. These targets stay fixed when the circuit is
            resized. The number of targets must match the observable's size.
        observable: Observable used for the measure.
        shots: Number of shots to be performed.
        commuting_type: Type of commutation (grouped in an Enum) used for Pauli grouping when optimizing the observables measurement.
        grouping_method: Enum describing the method used for Pauli grouping.
        label: Label used to identify the measure.
        optimize_measurement: Indicates if the Pauli grouping must be done to
            optimize the number of measurements. Default to True.
        optim_diagonal: Indicates if the computation of expectation value for
            diagonal observables is optimized. Default to False. An already
            prepared provider circuit is executed directly instead of being
            replaced by a newly translated sampling circuit.

    Warns:
        UserWarning: If the ``targets`` are not sorted and contiguous, some
            additional swaps will be needed. This will change the performance if
            your circuit is run on noisy hardware.

    Raises:
        NumberQubitsError: If the number of targets does not match the
            observable's size.

    Examples:
        >>> obs = Observable(np.diag([0.7, -1, 1, 1]))
        >>> c = QCircuit([H(0), CNOT(0,1), ExpectationMeasure(obs, shots=10000)])
        >>> run(c, ATOSDevice.MYQLM_PYLINALG).expectation_values # doctest: +SKIP
        0.85918
        >>> obs2 = Observable( pX@ pY- pY@ pY)
        >>> c = QCircuit([H(0), CNOT(0,1), ExpectationMeasure([obs, obs2], shots=10000)])
        >>> run(c, IBMDevice.AER_SIMULATOR).expectation_values # doctest: +SKIP
        {'observable_0': 0.8514399940967561, 'observable_1': 0.9876}

    """

    def __init__(
        self,
        observable: Union[Observable, list[Observable]],
        targets: Optional[list[int]] = None,
        shots: int = 0,
        commuting_type: CommutingTypes = CommutingTypes.QUBITWISE,
        grouping_method: GroupingMethods = GroupingMethods.QISKIT_COLORING_GREEDY,
        label: Optional[str] = None,
        optimize_measurement: bool = True,
        optim_diagonal: bool = False,
    ):
        super().__init__(targets, shots, label)
        self._observables: list[Observable] = []
        """Private observable storage exposed through :attr:`observables`."""
        self.optim_diagonal = optim_diagonal
        """See parameter description."""
        self.commuting_type = commuting_type
        """See parameter description."""
        self.grouping_method = grouping_method
        """See parameter description."""
        self.optimize_measurement = optimize_measurement
        """See parameter description."""
        self.current_grouping: Optional[
            tuple[list[list[PauliStringMonomial]], GroupingMethods, CommutingTypes]
        ] = None
        """Stores the last computed Pauli grouping to avoid recomputing it."""
        self._grouping_observable_revisions: Optional[list[tuple[int, int]]] = None
        """Observable revisions used to compute ``current_grouping``."""
        self.translated_pre_measures: dict[
            AvailableDevice,
            tuple[list[dict[str, npt.NDArray[np.int8]]], list[braket_Circuit]],
        ] = {}
        """Prepared measurement rotations and eigenvalues per device."""
        self._translated_pre_measure_keys: dict[
            AvailableDevice,
            tuple[
                list[int],
                int,
                GroupingMethods,
                CommutingTypes,
                list[tuple[int, int]],
            ],
        ] = {}
        """Inputs used for each prepared AWS measurement."""

        if isinstance(observable, Observable):
            observable = [observable]
        self.observables = observable

        if targets is None:
            self.targets = list(range(self._observables[0].nb_qubits))
        self._dynamic = False
        self._check_targets_order()

    @property
    def observables(self) -> list[Observable]:
        """Observables measured by this instruction.

        A copy is returned so the collection cannot be modified without cache
        invalidation. Assign a complete observable list to replace it.
        """
        return self._observables.copy()

    @observables.setter
    def observables(self, observables: list[Observable]) -> None:
        if not observables:
            raise ValueError("ExpectationMeasure requires at least one observable.")
        if not all(
            observables[0].nb_qubits == observable.nb_qubits
            for observable in observables[1:]
        ):
            raise ValueError(
                "All observables in ExpectationMeasure must have the same size. "
                f"Sizes: {[observable.nb_qubits for observable in observables]}"
            )
        if (
            hasattr(self, "_pre_measure")
            and len(self.targets) != observables[0].nb_qubits
        ):
            raise NumberQubitsError(
                f"Target size {len(self.targets)} doesn't match observable size "
                f"{observables[0].nb_qubits}."
            )

        label_defined = {observable.label for observable in observables}
        label_counter = 0
        default_label = self.label if self.label is not None else "observable"
        prepared_observables = []
        for observable in observables:
            prepared_observable = observable
            if observable.label is None:
                while f"{default_label}_{label_counter}" in label_defined:
                    label_counter += 1
                prepared_observable = Observable.__new__(Observable)
                prepared_observable.__dict__.update(observable.__dict__)
                prepared_observable.pre_transpiled = observable.pre_transpiled.copy()
                prepared_observable.label = f"{default_label}_{label_counter}"
                label_counter += 1
            prepared_observables.append(prepared_observable)

        self._observables = prepared_observables
        if hasattr(self, "current_grouping"):
            self.current_grouping = None
            self._grouping_observable_revisions = None
            self.translated_pre_measures.clear()
            self._translated_pre_measure_keys.clear()

    @property
    def nb_observables(self) -> int:
        return len(self._observables)

    @property
    def observables_labels(self) -> list[str]:
        return [
            observable.label
            for observable in self._observables
            if observable.label is not None
        ]

    def _check_targets_order(self):
        """Ensures target qubits are ordered and contiguous, rearranging them if
        necessary (private)."""

        if self.nb_qubits != self._observables[0].nb_qubits:
            raise NumberQubitsError(
                f"Target size {self.nb_qubits} doesn't match observable size "
                f"{self._observables[0].nb_qubits}."
            )

        self._pre_measure: list[Gate] = []
        """List of Gates added before the expectation measurement to correctly swap
        target qubits when their are not ordered or contiguous."""
        if len(self.targets) == 0:
            return

        targets_is_ordered = all(
            [self.targets[i] > self.targets[i - 1] for i in range(1, len(self.targets))]
        )
        tweaked_tgt = copy.copy(self.targets)
        if (
            max(tweaked_tgt) - min(tweaked_tgt) + 1 != len(tweaked_tgt)
            or not targets_is_ordered
        ):
            warn(
                "Non contiguous or non sorted observable target will introduce "
                "additional CNOT/SWAP gates."
            )

            for t_index, target in enumerate(tweaked_tgt):  # sort the targets
                min_index = tweaked_tgt.index(min(tweaked_tgt[t_index:]))
                if t_index != min_index:
                    self._pre_measure.append(SWAP(target, tweaked_tgt[min_index]))
                    tweaked_tgt[t_index] = tweaked_tgt[min_index]
                    tweaked_tgt[min_index] = target
            for t_index, target in enumerate(tweaked_tgt):  # compact the targets
                if t_index == 0:
                    continue
                if target != tweaked_tgt[t_index - 1] + 1:
                    self._pre_measure.append(SWAP(target, tweaked_tgt[t_index - 1] + 1))
                    tweaked_tgt[t_index] = tweaked_tgt[t_index - 1] + 1
        self.rearranged_targets = tweaked_tgt
        """Adjusted list of target qubits when they are not initially sorted and
        contiguous."""

    @property
    def pre_measure(self) -> list[Gate]:
        return self._pre_measure

    def get_all_monomials(self) -> list[PauliStringMonomial]:
        """Returns a list of all unique PauliStringMonomials present in the
        observables of the measure. Monomials are identified by their Pauli
        string only: a Pauli string appearing with different coefficients is
        returned once, with the first coefficient encountered.

        Returns:
            A list regrouping all the PauliStringMonomials across all Observables of this ExpectationMeasure.
        """
        monomials: set[PauliStringMonomial] = set()
        if any(not obs.is_pauli_set for obs in self.observables):
            from warnings import warn

            warn(
                "An Observable has not been defined using a PauliString, therefore"
                " the hermitian matrix or diagonal coefficients will require translation "
                "which can affect performance."
            )
        unique: dict[str, PauliStringMonomial] = {}
        for obs in self.observables:
            for monom in obs.pauli_string.monomials:
                unique.setdefault(monom.name, monom)
        return list(unique.values())

    def get_pauli_grouping(self) -> list[list[PauliStringMonomial]]:
        """Return the grouped monomials of the Pauli string of the observable.
        The grouping is done according to the grouping method of the expectation
        measure and the chosen commutativity type."""

        observable_revisions = [
            (
                id(observable),
                observable._translation_revision,  # pyright: ignore[reportPrivateUsage]
            )
            for observable in self._observables
        ]
        if (
            self.current_grouping is not None
            and self.current_grouping[1] == self.grouping_method
            and self.current_grouping[2] == self.commuting_type
            and self._grouping_observable_revisions == observable_revisions
        ):
            return self.current_grouping[0]

        unique_monos = list(
            {
                mono / mono.coef
                for obs in self._observables
                for mono in obs.pauli_string.monomials
            }
        )

        if self.grouping_method == GroupingMethods.GREEDY:
            from mpqp.tools.pauli_grouping import pauli_grouping_greedy

            pauli_grouping = pauli_grouping_greedy(unique_monos, self.commuting_type)
            self.current_grouping = (
                pauli_grouping,
                GroupingMethods.GREEDY,
                self.commuting_type,
            )
            self._grouping_observable_revisions = observable_revisions
            return pauli_grouping

        elif self.grouping_method == GroupingMethods.QISKIT_COLORING_GREEDY:
            from qiskit.quantum_info import PauliList

            pauli_labels = [mono.short_name for mono in unique_monos]
            pauli_list = PauliList(pauli_labels)

            # Choose grouping based on commutativity type
            if self.commuting_type == CommutingTypes.QUBITWISE:
                grouped = pauli_list.group_qubit_wise_commuting()
            elif self.commuting_type == CommutingTypes.FULL:
                grouped = pauli_list.group_commuting()
            else:
                raise NotImplementedError(
                    f"{self.commuting_type} is not yet supported."
                )

            grouped_monomials = [
                [
                    PauliString.from_str(
                        mono.to_label()  # pyright: ignore[reportAttributeAccessIssue]
                    )
                    for mono in pauli
                ]
                for pauli in grouped
            ]
            self.current_grouping = (  # pyright: ignore[reportAttributeAccessIssue]
                grouped_monomials,
                GroupingMethods.QISKIT_COLORING_GREEDY,
                self.commuting_type,
            )
            self._grouping_observable_revisions = observable_revisions
            return grouped_monomials  # pyright: ignore[reportReturnType]

        else:
            raise NotImplementedError(f"{self.grouping_method} is not yet supported.")

    def only_diagonal_observables(self) -> bool:
        """Returns True if all the observables in the ExpectationMeasure are diagonal."""
        return all(observable.is_diagonal for observable in self._observables)

    def __repr__(self) -> str:
        args = []
        observables = (
            f"{self._observables[0]}"
            if len(self._observables) == 1
            else f"{self._observables}"
        )
        args.append(observables)
        if not self._dynamic and len(self.targets) != 0:
            args.append(f"{self.targets}")
        if self.shots != 0:
            args.append(f"shots={self.shots}")
        if self.label is not None:
            args.append(f"label='{self.label}'")
        return f"ExpectationMeasure({', '.join(args)})"

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ) -> None | str:
        raise NotImplementedError(
            "This object should not be exported as is, because other SDKs have "
            "no equivalent. Instead, this object is used to store the "
            "appropriate data, and the data in later used in the needed "
            "locations."
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExpectationMeasure):
            return False
        return self.to_dict() == other.to_dict()

    def to_dict(self):
        """
        Serialize the Expectation Measure to a dictionary.
        Returns:
            dict: A dictionary representation of the Expectation Measure.
        """
        return {
            attr_name: getattr(self, attr_name)
            for attr_name in dir(self)
            if attr_name
            not in {
                "current_grouping",
                "_grouping_observable_revisions",
                "translated_pre_measures",
                "_translated_pre_measure_keys",
            }
            and not attr_name.startswith("__")
            and not callable(getattr(self, attr_name))
        }

    def pre_transpile_observables(self, device: AvailableDevice) -> None:
        """Cache provider-specific observable preparation for ``device``.

        AWS preparation stores the grouped basis-change circuits and associated
        eigenvalues on this measure. IBM preparation stores each translated
        observable on the corresponding :class:`Observable`.

        Args:
            device: Device for which the observables are prepared.

        Raises:
            NotImplementedError: If preparation is not implemented for the
                device's provider.
        """
        from mpqp.execution.devices import AWSDevice, IBMDevice
        from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice

        if isinstance(device, AWSDevice):
            observable_revisions = [
                (
                    id(observable),
                    observable._translation_revision,  # pyright: ignore[reportPrivateUsage]
                )
                for observable in self._observables
            ]
            preparation_key = (
                self.targets.copy(),
                self.shots,
                self.grouping_method,
                self.commuting_type,
                observable_revisions,
            )
            if (
                device in self.translated_pre_measures
                and self._translated_pre_measure_keys.get(device) == preparation_key
            ):
                return
            self.translated_pre_measures.pop(device, None)
            self._translated_pre_measure_keys.pop(device, None)

            from mpqp.core.circuit import QCircuit
            from mpqp.core.instruction.measurement.basis_measure import BasisMeasure
            from mpqp.tools.pauli_grouping import (
                find_qubitwise_rotations,
                pauli_monomial_eigenvalues,
            )

            grouping = self.get_pauli_grouping()
            transpiled_pre_measures = [
                QCircuit(
                    find_qubitwise_rotations(group, self.targets)
                    + ([BasisMeasure(targets=self.targets)] if self.shots != 0 else [])
                ).to_other_language(Language.BRAKET)
                for group in grouping
            ]
            eigenvalues = [
                {monom.name: pauli_monomial_eigenvalues(monom) for monom in group}
                for group in grouping
            ]
            self.translated_pre_measures[device] = (
                eigenvalues,
                transpiled_pre_measures,
            )
            self._translated_pre_measure_keys[device] = preparation_key

        elif isinstance(device, (IBMDevice, StaticIBMSimulatedDevice)):
            for observable in self._observables:
                if device not in observable.pre_transpiled:
                    observable.pre_transpiled[device] = observable.to_other_language(
                        language=Language.QISKIT
                    )
        else:
            raise NotImplementedError(
                f"Pre-transpilation for device {type(device).__name__} is not implemented."
            )
