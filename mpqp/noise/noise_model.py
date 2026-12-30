from __future__ import annotations

import inspect
import sys
from abc import ABC, abstractmethod
from functools import reduce
from itertools import product
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import numpy.typing as npt

from mpqp.measures import pI, pX, pY, pZ
from mpqp.tools.generics import T

if TYPE_CHECKING:
    from braket.circuits.noises import Noise as BraketNoise
    from braket.circuits.noises import TwoQubitDepolarizing
    from qat.quops.class_concepts import QuantumChannel as QLMNoise
    from qiskit_aer.noise.errors.quantum_error import QuantumError
    from cirq.devices.noise_model import NOISE_MODEL_LIKE
    from cirq.ops.raw_types import Gate

from mpqp.core.instruction.gates.native_gates import NativeGate
from mpqp.core.languages import Language
from mpqp.tools.generics import T


def _plural_marker(items: Sequence[T]):
    """Returns the stringified version of a group of items, with a plural
    marker for the previous word if needed.

    Args:
        items: The group of items to be stringified.

    Returns:
        The stringified version of the group.

    Examples:
        >>> print(f"In the 3rd question, you picked the number{_plural_marker([1])}.")
        In the 3rd question, you picked the number 1.
        >>> print(f"In the 3rd question, you picked the number{_plural_marker([1, 3])}.")
        In the 3rd question, you picked the numbers [1, 3].

    """
    if len(items) > 1:
        return f"s {items}"
    return f" {items[0]}"


class NoiseModel(ABC):
    """Abstract class used to represent a generic noise model, specifying
    criteria for applying different noise types to a quantum circuit or some of
    its qubits.

    This class allows one to specify which qubits (targets) and which gates of the circuit
    will be affected by this noise model. If you do not specify a target, the
    operation will apply to all qubits.

    Args:
        targets: Qubits affected by this noise. ``None`` applies the noise to all
            qubits as the circuit grows.
        gates: Gates affected by this noise. Defaults to all gates.

    Raises:
        ValueError: When the target indices are duplicated or negative. When the
            size of the gate is higher than the number of target qubits.
    """

    def __init__(
        self,
        targets: Optional[list[int]] = None,
        gates: Optional[list[type[NativeGate]]] = None,
    ):
        if targets is None:
            targets = []
            self._dynamic = True
        else:
            self._dynamic = False
        if len(set(targets)) != len(targets):
            raise ValueError(f"Duplicate indices in targets: {targets}")

        if any(index < 0 for index in targets):
            raise ValueError(f"Target indices must be non-negative, but got: {targets}")

        if gates is not None:
            for gate in gates:
                nb_qubits = gate.nb_qubits
                if isinstance(nb_qubits, property):
                    raise ValueError(
                        "If you want to pass a custom gate class to specify"
                        " the noise target, please add `nb_qubits` to this "
                        "class as a class attribute."
                    )
                if len(targets) != 0 and nb_qubits > len(
                    targets
                ):  # pyright: ignore[reportOperatorIssue]
                    raise ValueError(
                        "Size mismatch between gate and noise: gate size is "
                        f"{nb_qubits} but noise size is {len(targets)}"
                    )

        self.targets = targets
        """See parameter description."""
        self.gates = gates if gates is not None else []
        """See parameter description."""

    def __hash__(self):
        return hash(repr(self))

    def connections(self) -> set[int]:
        """Qubits to which this is connected (applied to)."""
        return set(self.targets)

    @property
    def min_nb_qubits(self) -> int:
        """Minimum number of qubits required by this noise channel,
        independently of its target selection.
        """
        return 1

    @abstractmethod
    def to_kraus_operators(self) -> list[npt.NDArray[np.complex128]]:
        r"""Noise models can be represented by Kraus operators. They represent how the
        state is affected by the noise following the formula

        `\rho \leftarrow \sum_{K \in \mathcal{K}} K \rho K^\dagger`

        Where `\mathcal{K}` is the set of Kraus operators corresponding to the
        noise model and `\rho` is the state (as a density matrix).

        Returns:
            The Kraus operators of the noise. Note that it is not a unique
            representation.
        """
        pass

    def to_adjusted_kraus_operators(
        self, targets: set[int], size: int
    ) -> list[npt.NDArray[np.complex128]]:
        r"""In some cases, you may prefer the Kraus operators to match the size
        of your circuit, and the targets involved. In particular, the targets of
        the noise application may not match the noise targets, because the noise
        targets signifies all the qubits that the noise is applicable on, but if
        the noise happens at a gate execution, it would only actually impact the
        targets qubits of the gate.

        Note:
            This generic method considers that the default Kraus operators of
            the noise are for one qubit noises. If this is not the case, this
            method should be overloaded in the corresponding class.

        Args:
            targets: Qubits actually affected by the noise.
            size: Size of the desired Kraus operators.

        Returns:
            The Kraus operators adjusted to the targets of the gate on which the
            noise acts and the size of the circuit.
        """
        K = self.to_kraus_operators()
        return [
            reduce(np.kron, ops)
            for ops in product(
                *[K if t in targets else [pI.matrix] for t in range(size)]
            )
        ]  # pyright: ignore[reportReturnType]

    @abstractmethod
    def to_other_language(
        self, language: Language
    ) -> "BraketNoise | QLMNoise | QuantumError | NOISE_MODEL_LIKE":
        """Transforms this noise model into the corresponding object in the
        language specified in the ``language`` arg.

        In the current version, only Braket and my_QLM are available for conversion.

        Args:
            language: Enum representing the target language.

        Returns:
            The corresponding noise model (or channel) in the target language.
        """
        pass

    @classmethod
    def from_other_language(
        cls, qasm3_code: str, noise_type: type[NoiseModel]
    ) -> NoiseModel:
        """
        Transforms the qasm3 code into an MPQP Noise Model instruction.

        In the current version, only Braket is available for conversion.

        Args:
            qasm3_code: the qasm3 string containing the noise model's options.
            noise_type: the mpqp noise model class corresponding to the qasm3 code.

        Returns:
            The corresponding noise model in MPQP.
        """
        import re

        probability_str = re.findall(r'\(([^)]+)\)', qasm3_code)
        probabilities = []
        for group in probability_str:
            probabilities.extend([float(val.strip()) for val in group.split(',')])
        targets_str = re.findall(r'\[([^\]]+)\]', qasm3_code)
        targets = [int(val) for val in targets_str]
        if len(probabilities) <= 1:
            proba = 1
        else:
            proba = probabilities[1]
        if issubclass(noise_type, AmplitudeDamping):
            noise = noise_type(probabilities[0], proba, targets)
        else:
            if TYPE_CHECKING:
                assert issubclass(noise_type, (BitFlip, Depolarizing, PhaseDamping))
            noise = noise_type(probabilities[0], targets)
        return noise

    def info(self) -> str:
        """For usage of pretty prints, this method displays in a string all
        information relevant to the noise at matter.

        Returns:
            The string displaying the noise information in a human readable
            manner.
        """
        noise_info = f"{type(self).__name__} noise:"
        if not self._dynamic:
            noise_info += f" on qubit{_plural_marker(self.targets)}"
        if len(self.gates) != 0:
            noise_info += f" for gate{_plural_marker(self.gates)}"

        return noise_info

    # 3M-TODO: implement the possibility of having a parameterized noise
    # param: Union[float, Expr]
    # @abstractmethod
    # def subs(self):
    #     pass

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, self.__class__):
            return False
        return self.to_dict() == value.to_dict()

    def to_dict(self):
        return {
            attr_name: getattr(self, attr_name)
            for attr_name in dir(self)
            if (
                not attr_name.startswith("_abc_")
                and not attr_name.startswith("__")
                and not callable(getattr(self, attr_name))
            )
        }


class DimensionalNoiseModel(NoiseModel, ABC):
    """Abstract class representing a multi-dimensional NoiseModel.

    Args:
        targets: List of qubit indices affected by this noise.
        dimension: Dimension of the noise model.
        gates: List of :class:`~mpqp.core.instructions.gates.native_gates.NativeGate`
            affected by this noise.

    Raises:
        ValueError: When a negative or zero dimension is input.
        ValueError: When the size of the specified gates is not coherent with
            the number of targets or the dimension.
    """

    def __init__(
        self,
        targets: Optional[list[int]] = None,
        dimension: int = 1,
        gates: Optional[list[type[NativeGate]]] = None,
    ):
        if dimension <= 0:
            raise ValueError(
                "Dimension of a multi-dimensional NoiseModel must be strictly greater"
                f" than 1, but got {dimension} instead."
            )

        if gates is not None:
            if any(
                gate.nb_qubits
                != dimension  # pyright: ignore[reportUnnecessaryComparison]
                for gate in gates
            ):
                raise ValueError(
                    f"Dimension of the noise model is {dimension}, but got specified gate(s) of different size."
                )

        super().__init__(targets, gates)
        self.dimension = dimension
        """Dimension of the depolarizing noise model."""
        self.check_dimension()

    @property
    def min_nb_qubits(self) -> int:
        """Minimum number of qubits required by this noise channel."""
        return self.dimension

    def check_dimension(self):
        if 0 < len(self.targets) < self.dimension:
            raise ValueError(
                f"Number of target qubits {len(self.targets)} should be higher than the dimension {self.dimension}."
            )


class Depolarizing(DimensionalNoiseModel):
    r"""Class representing the depolarizing noise channel, which maps a state
    onto a linear combination of itself and the maximally mixed state. It can
    be applied to a single or multiple qubits, and depends on a single parameter
    (probability or error rate).

    We recall below the associated representation, in terms of Kraus operators,
    where we denote by `p` the depolarizing probability ``prob``:

    `E_0=\sqrt{1-p} \ I`
    `~ ~ E_1 = \sqrt{\frac{p}{3}} \ X`
    `~ ~ E_2 = \sqrt{\frac{p}{3}} \ Y`
    `~ ~ E_3 = \sqrt{\frac{p}{3}} \ Z`

    When the number of qubits in the target is higher than the dimension, the
    noise will be applied to all possible combinations of indices of size
    ``dimension``.

    Args:
        prob: Depolarizing error probability (also called error rate).
        targets: Qubits affected by this noise. Defaults to all qubits.
        dimension: Dimension of the depolarizing channel.
        gates: Gates affected by this noise. Defaults to all gates.

    Raises:
        ValueError: When a wrong dimension (negative) or probability (outside of
            the expected interval) is input. When the size of the specified
            gates is not consistent with the number of targets or the dimension.

    Examples:
        >>> circuit = QCircuit([H(i) for i in range(3)])
        >>> d1 = Depolarizing(0.32, list(range(circuit.nb_qubits)))
        >>> d2 = Depolarizing(0.01)
        >>> d3 = Depolarizing(0.05, [0, 1], dimension=2)
        >>> d4 = Depolarizing(0.12, [2], gates=[H, Rx, Ry, Rz])
        >>> d5 = Depolarizing(0.05, [0, 1, 2], dimension=2, gates=[CNOT, CZ])
        >>> circuit.add([d1, d2, d3, d4, d5])
        >>> print(circuit)  # doctest: +NORMALIZE_WHITESPACE
             ┌───┐
        q_0: ┤ H ├
             ├───┤
        q_1: ┤ H ├
             ├───┤
        q_2: ┤ H ├
             └───┘
        NoiseModel:
            Depolarizing(0.32, [0, 1, 2])
            Depolarizing(0.01)
            Depolarizing(0.05, [0, 1], dimension=2)
            Depolarizing(0.12, [2], gates=[H, Rx, Ry, Rz])
            Depolarizing(0.05, [0, 1, 2], dimension=2, gates=[CNOT, CZ])
        >>> print(circuit.to_other_language(Language.BRAKET))  # doctest: +NORMALIZE_WHITESPACE +BRAKET
        T  : │                        0                         │
              ┌───┐ ┌────────────┐ ┌────────────┐
        q0 : ─┤ H ├─┤ DEPO(0.32) ├─┤ DEPO(0.01) ├────────────────
              └───┘ └────────────┘ └────────────┘
              ┌───┐ ┌────────────┐ ┌────────────┐
        q1 : ─┤ H ├─┤ DEPO(0.32) ├─┤ DEPO(0.01) ├────────────────
              └───┘ └────────────┘ └────────────┘
              ┌───┐ ┌────────────┐ ┌────────────┐ ┌────────────┐
        q2 : ─┤ H ├─┤ DEPO(0.32) ├─┤ DEPO(0.01) ├─┤ DEPO(0.12) ├─
              └───┘ └────────────┘ └────────────┘ └────────────┘
        T  : │                        0                         │
        >>> print(circuit.to_other_language(Language.CIRQ)) # doctest: +NORMALIZE_WHITESPACE +CIRQ
        q_0: ───I───H───D(0.32)───D(0.01)─────────────
        q_1: ───I───H───D(0.32)───D(0.01)─────────────
        q_2: ───I───H───D(0.32)───D(0.01)───D(0.12)───

    """

    def __init__(
        self,
        prob: float,
        targets: Optional[list[int]] = None,
        dimension: int = 1,
        gates: Optional[list[type[NativeGate]]] = None,
    ):
        super().__init__(targets, dimension, gates)
        self.prob = prob
        """Probability or error rate of the depolarizing noise model."""

        prob_upper_bound = 1 if dimension == 1 else 1 + 1 / (dimension**2 - 1)
        if not (0 <= prob <= prob_upper_bound):
            raise ValueError(
                f"Invalid probability: {prob} but should have been between 0 "
                f"and {prob_upper_bound}."
            )

    def to_kraus_operators(self) -> list[npt.NDArray[np.complex128]]:
        return [
            np.sqrt(1 - self.prob) * pI.matrix,
            np.sqrt(self.prob / 3) * pX.matrix,
            np.sqrt(self.prob / 3) * pY.matrix,
            np.sqrt(self.prob / 3) * pZ.matrix,
        ]

    def __repr__(self):
        target = f", {self.targets}" if not self._dynamic else ""
        dimension = f", dimension={self.dimension}" if self.dimension != 1 else ""
        gates = f", gates={self.gates}" if len(self.gates) != 0 else ""
        return f"Depolarizing({self.prob}{target}{dimension}{gates})"

    def to_other_language(
        self, language: Language = Language.QISKIT
    ) -> "BraketNoise | TwoQubitDepolarizing | QLMNoise | QuantumError | Gate":
        """See the documentation for this method in the abstract mother class :class:`NoiseModel`.

        Args:
            language: Enum representing the target language.

        Examples:
            >>> Depolarizing(0.3, [0,1], dimension=1).to_other_language(Language.BRAKET) # doctest: +BRAKET
            Depolarizing('probability': 0.3, 'qubit_count': 1)

            >>> Depolarizing(0.3, [0,1], dimension=1).to_other_language(Language.QISKIT).to_quantumchannel() # doctest: +QISKIT
            SuperOp([[0.8+0.j, 0. +0.j, 0. +0.j, 0.2+0.j],
                     [0. +0.j, 0.6+0.j, 0. +0.j, 0. +0.j],
                     [0. +0.j, 0. +0.j, 0.6+0.j, 0. +0.j],
                     [0.2+0.j, 0. +0.j, 0. +0.j, 0.8+0.j]],
                    input_dims=(2,), output_dims=(2,))

            >>> print(Depolarizing(0.3, [0,1], dimension=1).to_other_language(Language.MY_QLM))  # doctest: +NORMALIZE_WHITESPACE +MYQLM
            Depolarizing channel, p = 0.3:
            [[0.83666003 0.        ]
             [0.         0.83666003]]
            [[0.        +0.j 0.31622777+0.j]
             [0.31622777+0.j 0.        +0.j]]
            [[0.+0.j         0.-0.31622777j]
             [0.+0.31622777j 0.+0.j        ]]
            [[ 0.31622777+0.j  0.        +0.j]
             [ 0.        +0.j -0.31622777+0.j]]

            >>> Depolarizing(0.3, [0,1]).to_other_language(Language.CIRQ) # doctest: +CIRQ
            cirq.depolarize(p=0.3)

        """
        if language == Language.BRAKET:
            if self.dimension > 2:
                raise NotImplementedError(
                    f"Depolarizing channel is not implemented in Braket for more than 2 qubits."
                )
            elif self.dimension == 2:
                from braket.circuits.noises import TwoQubitDepolarizing

                return TwoQubitDepolarizing(probability=self.prob)
            else:
                from braket.circuits.noises import Depolarizing as BraketDepolarizing

                return BraketDepolarizing(probability=self.prob)

        elif language == Language.QISKIT:
            from qiskit_aer.noise.errors.standard_errors import pauli_error

            # ``depolarizing_error`` of Qiskit takes the probability of replacing the
            # state by the maximally mixed one, which is not our ``prob``.
            identity, *errors = map("".join, product("IXYZ", repeat=self.dimension))
            return pauli_error(
                [(identity, 1 - self.prob)]
                + [(error, self.prob / len(errors)) for error in errors]
            )

        elif language == Language.MY_QLM:
            if self.dimension > 2:
                raise NotImplementedError(
                    f"Depolarizing channel is not implemented in the QLM for more than 2 qubits."
                )
            elif self.dimension == 2 and len(self.gates) == 0:
                raise ValueError(
                    "Depolarizing channel of dimension 2 for idle qubits is not supported by the QLM."
                )

            from qat.quops import (
                make_depolarizing_channel,  # pyright: ignore[reportAttributeAccessIssue]
            )

            return make_depolarizing_channel(
                prob=self.prob,
                nqbits=self.dimension,
                method_2q="equal_probs",
                depol_type="pauli",
            )
        elif language == Language.CIRQ:
            from cirq.ops.common_channels import depolarize

            return depolarize(self.prob, self.dimension)

        else:
            raise NotImplementedError(f"Depolarizing is not implemented for {language}")

    def info(self) -> str:
        dimension = f" and dimension {self.dimension}" if self.dimension != 1 else ""
        return f"{super().info()} with probability {self.prob}{dimension}"


class BitFlip(NoiseModel):
    r"""Class representing the bit flip noise channel, which flips the state of
    a qubit with a certain probability. It can be applied to single and
    multi-qubit gates and depends on a single parameter (probability or error
    rate).

    We recall below the associated representation, in terms of Kraus operators,
    where we denote by `p` the bit flip probability ``prob``:

    `E_0=\sqrt{1-p} \ I`
    `~ ~ E_1 = \sqrt{p} \ X`

    Args:
        prob: Bit flip error probability or error rate (must be within
            ``[0, 0.5]``).
        targets: Qubits affected by this noise. Defaults to all qubits.
        gates: Gates affected by this noise. If multi-qubit gates is passed,
            single-qubit bitflip will be added for each qubit connected (target,
            control) with the gates. Defaults to all gates.

    Raises:
        ValueError: When the probability is outside of the expected interval
            ``[0, 0.5]``.

    Examples:
        >>> circuit = QCircuit(
        ...     [H(i) for i in range(3)]
        ...     + [
        ...         BitFlip(0.1, [0]),
        ...         BitFlip(0.3, [1, 2]),
        ...         BitFlip(0.05, [0], gates=[H]),
        ...         BitFlip(0.3),
        ...     ]
        ... )
        >>> print(circuit)
             ┌───┐
        q_0: ┤ H ├
             ├───┤
        q_1: ┤ H ├
             ├───┤
        q_2: ┤ H ├
             └───┘
        NoiseModel:
            BitFlip(0.1, [0])
            BitFlip(0.3, [1, 2])
            BitFlip(0.05, [0], gates=[H])
            BitFlip(0.3)
        >>> print(circuit.to_other_language(Language.BRAKET)) # doctest: +NORMALIZE_WHITESPACE +BRAKET
        T  : │                    0                     │
              ┌───┐ ┌─────────┐ ┌──────────┐ ┌─────────┐
        q0 : ─┤ H ├─┤ BF(0.1) ├─┤ BF(0.05) ├─┤ BF(0.3) ├─
              └───┘ └─────────┘ └──────────┘ └─────────┘
              ┌───┐ ┌─────────┐ ┌─────────┐
        q1 : ─┤ H ├─┤ BF(0.3) ├─┤ BF(0.3) ├──────────────
              └───┘ └─────────┘ └─────────┘
              ┌───┐ ┌─────────┐ ┌─────────┐
        q2 : ─┤ H ├─┤ BF(0.3) ├─┤ BF(0.3) ├──────────────
              └───┘ └─────────┘ └─────────┘
        T  : │                    0                     │
        >>> print(circuit.to_other_language(Language.CIRQ)) # doctest: +NORMALIZE_WHITESPACE +CIRQ
        q_0: ───I───H───BF(0.1)───BF(0.05)───BF(0.3)───
        q_1: ───I───H───BF(0.3)───BF(0.3)──────────────
        q_2: ───I───H───BF(0.3)───BF(0.3)──────────────

    """

    def __init__(
        self,
        prob: float,
        targets: Optional[list[int]] = None,
        gates: Optional[list[type[NativeGate]]] = None,
    ):

        if not (0 <= prob <= 0.5):
            raise ValueError(
                f"Invalid probability: {prob} but should be between 0 and 0.5"
            )

        super().__init__(targets, gates)
        self.prob = prob
        """See parameter description."""

    def to_kraus_operators(self) -> list[npt.NDArray[np.complex128]]:
        return [np.sqrt(1 - self.prob) * pI.matrix, np.sqrt(self.prob) * pX.matrix]

    def __repr__(self):
        targets = f", {self.targets}" if not self._dynamic else ""
        gates = f", gates={self.gates}" if self.gates else ""
        return f"BitFlip({self.prob}{targets}{gates})"

    def to_other_language(
        self, language: Language = Language.QISKIT
    ) -> "BraketNoise | QLMNoise | QuantumError | Gate":
        """See documentation of this method in abstract mother class :class:`NoiseModel`.

        Args:
            language: Enum representing the target language.

        Examples:
            >>> BitFlip(0.3, [0,1]).to_other_language(Language.BRAKET) # doctest: +BRAKET
            BitFlip('probability': 0.3, 'qubit_count': 1)

            >>> BitFlip(0.3, [0,1]).to_other_language(Language.QISKIT).to_quantumchannel()  # doctest: +QISKIT
            SuperOp([[0.7+0.j, 0. +0.j, 0. +0.j, 0.3+0.j],
                     [0. +0.j, 0.7+0.j, 0.3+0.j, 0. +0.j],
                     [0. +0.j, 0.3+0.j, 0.7+0.j, 0. +0.j],
                     [0.3+0.j, 0. +0.j, 0. +0.j, 0.7+0.j]],
                    input_dims=(2,), output_dims=(2,))

            >>> BitFlip(0.3, [0,1]).to_other_language(Language.CIRQ) # doctest: +CIRQ
            cirq.bit_flip(p=0.3)

        """

        if language == Language.BRAKET:
            from braket.circuits.noises import BitFlip as BraketBitFlip

            return BraketBitFlip(probability=self.prob)

        elif language == Language.QISKIT:
            from qiskit_aer.noise.errors.standard_errors import pauli_error

            return pauli_error([("X", self.prob), ("I", 1 - self.prob)])

        elif language == Language.CIRQ:
            from cirq.ops.common_channels import BitFlipChannel

            return BitFlipChannel(self.prob)

        # TODO: MY_QLM implementation

        else:
            raise NotImplementedError(f"{language.name} not yet supported.")

    def info(self) -> str:
        return f"{super().info()} with probability {self.prob}"


class AmplitudeDamping(NoiseModel):
    r"""Class representing the amplitude damping noise channel, which can model
    both the standard and generalized amplitude damping processes. It can be
    applied to a single qubit and depends on two parameters: the decay rate
    ``gamma`` and the probability of excitation ``prob``.

    We recall below the associated representation, in terms of Kraus operators,
    where we denote by `\gamma` the decay rate ``gamma``, and by `p` the
    excitation probability ``prob``:

    `E_0=\sqrt{p}\begin{pmatrix}1&0\\0&\sqrt{1-\gamma}\end{pmatrix}`,
    `~ ~ E_1=\sqrt{p}\begin{pmatrix}0&\sqrt{\gamma}\\0&0\end{pmatrix}`,
    `~ ~ E_2=\sqrt{1-p}\begin{pmatrix}\sqrt{1-\gamma}&0\\0&1\end{pmatrix}` and
    `~ E_3=\sqrt{1-p}\begin{pmatrix}0&0\\\sqrt{\gamma}&0\end{pmatrix}`.

    Args:
        gamma: Decaying rate of the amplitude damping noise channel.
        prob: Probability of excitation in the generalized amplitude damping
            noise channel. A value of 1, corresponds to the standard amplitude
            damping. It must be in the ``[0, 1]`` interval.
        targets: Qubits affected by this noise. Defaults to all qubits.
        gates: Gates affected by this noise. Defaults to all gates.

    Raises:
        ValueError: When the gamma or prob parameters are outside of the
            expected interval ``[0, 1]``.

    Examples:
        >>> circuit = QCircuit(
        ...     [H(i) for i in range(3)]
        ...     + [
        ...         AmplitudeDamping(0.2, 0, [0]),
        ...         AmplitudeDamping(0.4, 0.1, [1, 2]),
        ...         AmplitudeDamping(0.1, 1, [0, 1, 2]),
        ...         AmplitudeDamping(0.1, 1),
        ...         AmplitudeDamping(0.7, targets=[0, 1]),
        ...     ]
        ... )
        >>> print(circuit)
             ┌───┐
        q_0: ┤ H ├
             ├───┤
        q_1: ┤ H ├
             ├───┤
        q_2: ┤ H ├
             └───┘
        NoiseModel:
            AmplitudeDamping(0.2, 0, targets=[0])
            AmplitudeDamping(0.4, 0.1, targets=[1, 2])
            AmplitudeDamping(0.1, targets=[0, 1, 2])
            AmplitudeDamping(0.1)
            AmplitudeDamping(0.7, targets=[0, 1])
        >>> print(circuit.to_other_language(Language.BRAKET)) # doctest: +NORMALIZE_WHITESPACE +BRAKET
        T  : │                            0                             │
              ┌───┐  ┌────────────┐  ┌─────────┐ ┌─────────┐ ┌─────────┐
        q0 : ─┤ H ├──┤ GAD(0.2,0) ├──┤ AD(0.1) ├─┤ AD(0.1) ├─┤ AD(0.7) ├─
              └───┘  └────────────┘  └─────────┘ └─────────┘ └─────────┘
              ┌───┐ ┌──────────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
        q1 : ─┤ H ├─┤ GAD(0.4,0.1) ├─┤ AD(0.1) ├─┤ AD(0.1) ├─┤ AD(0.7) ├─
              └───┘ └──────────────┘ └─────────┘ └─────────┘ └─────────┘
              ┌───┐ ┌──────────────┐ ┌─────────┐ ┌─────────┐
        q2 : ─┤ H ├─┤ GAD(0.4,0.1) ├─┤ AD(0.1) ├─┤ AD(0.1) ├─────────────
              └───┘ └──────────────┘ └─────────┘ └─────────┘
        T  : │                            0                             │
        >>> print(circuit.to_other_language(Language.CIRQ)) # doctest: +NORMALIZE_WHITESPACE +CIRQ
        q_0: ───I───H───GAD(0,0.2)─────AD(0.1)───AD(0.1)───AD(0.7)───
        q_1: ───I───H───GAD(0.1,0.4)───AD(0.1)───AD(0.1)───AD(0.7)───
        q_2: ───I───H───GAD(0.1,0.4)───AD(0.1)───AD(0.1)─────────────

    """

    def __init__(
        self,
        gamma: float,
        prob: float = 1,
        targets: Optional[list[int]] = None,
        gates: Optional[list[type[NativeGate]]] = None,
    ):
        if not (0 <= gamma <= 1):
            raise ValueError(
                f"Invalid decaying rate: {gamma}. It should be between 0 and 1."
            )

        if not (0 <= prob <= 1):
            raise ValueError(
                f"Invalid excitation probability: {prob}. It should be between 0 and 1."
            )

        super().__init__(targets, gates)
        self.gamma = gamma
        """See parameter description."""
        self.prob = prob
        """See parameter description."""

    def to_kraus_operators(self) -> list[npt.NDArray[np.complex128]]:
        return [
            np.diag(1, np.sqrt(1 - self.prob)),
            np.array([[0, np.sqrt(self.prob)], [0, 0]]),
        ]

    def __repr__(self):
        prob = f", {self.prob}" if self.prob != 1 else ""
        targets = f", targets={self.targets}" if not self._dynamic else ""
        gates = f", gates={self.gates}" if len(self.gates) != 0 else ""
        return f"AmplitudeDamping({self.gamma}{prob}{targets}{gates})"

    def to_other_language(
        self, language: Language = Language.QISKIT
    ) -> "BraketNoise | QLMNoise | QuantumError | Gate":
        """See documentation of this method in abstract mother class :class:`NoiseModel`.

        Args:
            language: Enum representing the target language.

        Examples:
            >>> AmplitudeDamping(0.4, targets=[0, 1]).to_other_language(Language.BRAKET) # doctest: +BRAKET
            AmplitudeDamping('gamma': 0.4, 'qubit_count': 1)

            >>> AmplitudeDamping(0.4, 0.2, [1]).to_other_language(Language.BRAKET) # doctest: +BRAKET
            GeneralizedAmplitudeDamping('gamma': 0.4, 'probability': 0.2, 'qubit_count': 1)

            >>> AmplitudeDamping(0.2, 0.4, [0, 1]).to_other_language(Language.QISKIT).to_quantumchannel() # doctest: +QISKIT
            SuperOp([[0.88      +0.j, 0.        +0.j, 0.        +0.j, 0.08      +0.j],
                     [0.        +0.j, 0.89442719+0.j, 0.        +0.j, 0.        +0.j],
                     [0.        +0.j, 0.        +0.j, 0.89442719+0.j, 0.        +0.j],
                     [0.12      +0.j, 0.        +0.j, 0.        +0.j, 0.92      +0.j]],
                    input_dims=(2,), output_dims=(2,))

            >>> AmplitudeDamping(0.4, targets=[0, 1]).to_other_language(Language.CIRQ) # doctest: +CIRQ
            cirq.amplitude_damp(gamma=0.4)

            >>> AmplitudeDamping(0.4, 0.2, [1]).to_other_language(Language.CIRQ) # doctest: +CIRQ
            cirq.generalized_amplitude_damp(p=0.2,gamma=0.4)

        """
        if language == Language.BRAKET:
            if self.prob == 1:
                from braket.circuits.noises import (
                    AmplitudeDamping as BraketAmplitudeDamping,
                )

                return BraketAmplitudeDamping(self.gamma)
            else:
                from braket.circuits.noises import GeneralizedAmplitudeDamping

                return GeneralizedAmplitudeDamping(self.gamma, float(self.prob))

        elif language == Language.QISKIT:
            from qiskit_aer.noise.errors.standard_errors import amplitude_damping_error

            return amplitude_damping_error(
                self.gamma, 1 - self.prob  # pyright: ignore[reportArgumentType]
            )

        elif language == Language.CIRQ:
            if self.prob == 1:
                from cirq.ops.common_channels import amplitude_damp

                return amplitude_damp(gamma=self.gamma)
            else:
                from cirq.ops.common_channels import generalized_amplitude_damp

                return generalized_amplitude_damp(gamma=self.gamma, p=self.prob)

        # TODO: MY_QLM implementation

        else:
            raise NotImplementedError(
                f"Conversion of Amplitude Damping noise for language {language} is not supported."
            )

    def info(self) -> str:
        prob = f" and probability {self.prob}" if self.prob != 1 else ""
        return f"{super().info()} with gamma {self.gamma}{prob}"


class PhaseDamping(NoiseModel):
    r"""Class representing the phase damping noise channel. It can be applied to
    a single qubit and depends on the phase damping parameter ``gamma``. Phase
    damping happens when a quantum system loses its phase information due to
    interactions with the environment, leading to decoherence.

    We recall below the associated representation, in terms of Kraus operators,
    where we denote by `\gamma` the decay rate ``gamma``, and by `p` the
    excitation probability ``prob``:

    `E_0=\sqrt{p}\begin{pmatrix}1&0\\0&\sqrt{1-\gamma}\end{pmatrix}`,
    `~ ~ E_1=\sqrt{p}\begin{pmatrix}0&\sqrt{\gamma}\\0&0\end{pmatrix}` and
    `~ ~ E_2=\sqrt{1-p}\begin{pmatrix}1&0\\0&1\end{pmatrix}`.

    Args:
        gamma: Probability of phase damping.
        targets: Qubits affected by this noise. Defaults to all qubits.
        gates: Gates affected by this noise. Defaults to all gates.

    Raises:
        ValueError: When the gamma parameter is outside of the expected interval
            ``[0, 1]``.

    Examples:
        >>> circuit = QCircuit(
        ...     [H(i) for i in range(3)]
        ...     + [
        ...         PhaseDamping(0.32, list(range(3))),
        ...         PhaseDamping(0.01),
        ...         PhaseDamping(0.45, [0, 1]),
        ...     ]
        ... )
        >>> print(circuit)
             ┌───┐
        q_0: ┤ H ├
             ├───┤
        q_1: ┤ H ├
             ├───┤
        q_2: ┤ H ├
             └───┘
        NoiseModel:
            PhaseDamping(0.32, [0, 1, 2])
            PhaseDamping(0.01)
            PhaseDamping(0.45, [0, 1])
        >>> print(circuit.to_other_language(Language.BRAKET)) # doctest: +NORMALIZE_WHITESPACE +BRAKET
        T  : │                     0                      │
              ┌───┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
        q0 : ─┤ H ├─┤ PD(0.32) ├─┤ PD(0.01) ├─┤ PD(0.45) ├─
              └───┘ └──────────┘ └──────────┘ └──────────┘
              ┌───┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
        q1 : ─┤ H ├─┤ PD(0.32) ├─┤ PD(0.01) ├─┤ PD(0.45) ├─
              └───┘ └──────────┘ └──────────┘ └──────────┘
              ┌───┐ ┌──────────┐ ┌──────────┐
        q2 : ─┤ H ├─┤ PD(0.32) ├─┤ PD(0.01) ├──────────────
              └───┘ └──────────┘ └──────────┘
        T  : │                     0                      │
        >>> print(circuit.to_other_language(Language.CIRQ)) # doctest: +NORMALIZE_WHITESPACE +CIRQ
        q_0: ───I───H───PD(0.32)───PD(0.01)───PD(0.45)───
        q_1: ───I───H───PD(0.32)───PD(0.01)───PD(0.45)───
        q_2: ───I───H───PD(0.32)───PD(0.01)──────────────

    """

    def __init__(
        self,
        gamma: float,
        targets: Optional[list[int]] = None,
        gates: Optional[list[type[NativeGate]]] = None,
    ):
        if not (0 <= gamma <= 1):
            raise ValueError(
                f"Invalid phase damping probability: {gamma}. It should be between 0 and 1."
            )

        super().__init__(targets, gates)
        self.gamma = gamma
        """Probability of phase damping."""

    def to_kraus_operators(self) -> list[npt.NDArray[np.complex128]]:
        return [
            np.sqrt(1 - self.gamma) * pI.matrix,
            np.diag([np.sqrt(self.gamma), 0]),
            np.diag([0, np.sqrt(self.gamma)]),
        ]

    def __repr__(self):
        targets = f", {self.targets}" if not self._dynamic else ""
        gates = f", gates={self.gates}" if self.gates else ""
        return f"PhaseDamping({self.gamma}{targets}{gates})"

    def to_other_language(
        self, language: Language = Language.QISKIT
    ) -> "BraketNoise | QLMNoise | QuantumError | Gate":
        """See documentation of this method in abstract mother class :class:`NoiseModel`.

        Args:
            language: Enum representing the target language.

        Examples:
            >>> PhaseDamping(0.4, [0, 1]).to_other_language(Language.BRAKET) # doctest: +BRAKET
            PhaseDamping('gamma': 0.4, 'qubit_count': 1)

            >>> PhaseDamping(0.4, [0, 1]).to_other_language(Language.QISKIT).to_quantumchannel() # doctest: +QISKIT
            SuperOp([[1.        +0.j, 0.        +0.j, 0.        +0.j, 0.        +0.j],
                     [0.        +0.j, 0.77459667+0.j, 0.        +0.j, 0.        +0.j],
                     [0.        +0.j, 0.        +0.j, 0.77459667+0.j, 0.        +0.j],
                     [0.        +0.j, 0.        +0.j, 0.        +0.j, 1.        +0.j]],
                    input_dims=(2,), output_dims=(2,))

            >>> print(PhaseDamping(0.4, [0, 1]).to_other_language(Language.MY_QLM))  # doctest: +NORMALIZE_WHITESPACE +MYQLM
            Phase Damping channel, gamma = 0.4:
            [[1.         0.        ]
             [0.         0.77459667]]
            [[0.         0.        ]
             [0.         0.77459667]]

            >>> print(PhaseDamping(0.4, [0, 1]).to_other_language(Language.CIRQ)) # doctest: +CIRQ
            phase_damp(gamma=0.4)

        """
        if language == Language.BRAKET:
            from braket.circuits.noises import PhaseDamping as BraketPhaseDamping

            return BraketPhaseDamping(self.gamma)

        elif language == Language.QISKIT:
            from qiskit_aer.noise.errors.standard_errors import phase_damping_error

            return phase_damping_error(self.gamma)

        elif language == Language.CIRQ:
            from cirq.ops.common_channels import phase_damp

            return phase_damp(self.gamma)

        elif language == Language.MY_QLM:
            from qat.quops.quantum_channels import QuantumChannelKraus

            return QuantumChannelKraus(
                [
                    np.diag([1, np.sqrt(1 - self.gamma)]),
                    np.diag([0, np.sqrt(1 - self.gamma)]),
                ],
                "Phase Damping channel, gamma = " + str(self.gamma),
            )

        else:
            raise NotImplementedError(
                f"Conversion of Phase Damping noise for language {language} is not supported."
            )

    def info(self) -> str:
        return f"{super().info()} with gamma {self.gamma}"


class Pauli(NoiseModel):
    """3M-TODO"""

    def __init__(self):
        raise NotImplementedError(
            f"{type(self).__name__} noise model is not yet implemented."
        )


class Dephasing(NoiseModel):
    """3M-TODO"""

    def __init__(self):
        raise NotImplementedError(
            f"{type(self).__name__} noise model is not yet implemented."
        )


class PhaseFlip(NoiseModel):
    """3M-TODO"""

    def __init__(self):
        raise NotImplementedError(
            f"{type(self).__name__} noise model is not yet implemented."
        )


NOISE_MODELS = [
    cls
    for _, cls in inspect.getmembers(sys.modules[__name__], inspect.isclass)
    if issubclass(cls, NoiseModel)
    and not (
        any("ABC" in base.__name__ for base in cls.__bases__)
        or "M-TODO" in (cls.__doc__ or "")
    )
]
"""All concrete noise models."""
