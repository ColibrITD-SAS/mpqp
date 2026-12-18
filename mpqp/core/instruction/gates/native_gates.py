"""Native gates is the set of all gates natively supported in OpenQASM. Since we
rely on this standard, all of them are indeed implemented. In addition, this
module contains a few abstract classes used to factorize the behaviors common to
a lot of gates.

You will find bellow the list of available native gates:

.. container::
    :name: native-gates-list

    ``to-be-generated``
"""

from __future__ import annotations

import inspect
import sys
from abc import abstractmethod
from functools import partial
from numbers import Integral
from typing import TYPE_CHECKING, Optional, cast

import numpy as np
import numpy.typing as npt

from mpqp.core.instruction.gates.controlled_gate import ControlledGate
from mpqp.core.instruction.gates.gate import Gate, InvolutionGate, SingleQubitGate
from mpqp.core.instruction.gates.gate_definition import UnitaryMatrix
from mpqp.core.instruction.gates.parametrized_gate import ParametrizedGate
from mpqp.core.languages import Language
from mpqp.tools.generics import Matrix, SimpleClassReprABC, classproperty
from mpqp.tools.maths import (
    cos,
    exp,
    rotation_denominator,
    sin,
    symbolic_divide,
    symbolic_product,
)

if TYPE_CHECKING:
    from braket.circuits import FreeParameterExpression
    from mimiqcircuits import Gate as MimiqGate
    from qiskit._accelerate.circuit import Parameter, ParameterExpression
    from symengine import Basic as MimiqParameter
    from sympy import Expr

# pylance doesn't handle well Expr, so a lot of "type:ignore" will happen in
# this file :/


def _apply_qiskit_function(
    name: str, value: "ParameterExpression"
) -> "ParameterExpression":
    """Apply a supported symbolic function to a Qiskit expression."""
    function_names = {
        "asin": "arcsin",
        "acos": "arccos",
        "atan": "arctan",
        "Abs": "abs",
    }
    operation = getattr(value, function_names.get(name, name), None)
    if not callable(operation):
        raise ValueError(f"Qiskit parameters do not support the function `{name}`.")
    return cast("ParameterExpression", operation())


def _qiskit_parameter_adder(
    param: Expr | float, qiskit_parameters: set["Parameter"]
) -> "ParameterExpression | float":
    """To avoid having several parameters in qiskit for the same value we keep
    track of them in a set. This function takes care of this, this way you can
    directly call `QiskitGate(_qiskit_parameter_adder(<param>, <q_params_set>))`
    without having to manually take care of the de-duping.

    This process is a form of memoization.

    Args:
        param: The parameter you need for your qiskit gate.
        qiskit_parameters: The set of previously set qiskit parameters. This set
        is updated inplace.

    Returns:
        The memoized parameter
    """
    from qiskit.circuit import Parameter as ParameterConstructor
    from sympy import Expr, Function, Symbol, default_sort_key, lambdify

    if isinstance(param, Expr):
        if not param.free_symbols:
            return float(param.evalf())

        symbols = tuple(sorted(param.free_symbols, key=default_sort_key))
        parameters: list["ParameterExpression"] = []
        for symbol in symbols:
            name = str(symbol)
            matches = [item for item in qiskit_parameters if item.name == name]
            if len(matches) > 1:
                raise ReferenceError(
                    "Somehow two parameter got the same name, this shouldn't be "
                    "possible. For help on this error please contact the authors of"
                    " this library"
                )
            if matches:
                parameters.append(matches[0])
            else:
                created = cast("Parameter", ParameterConstructor(name))
                qiskit_parameters.add(created)
                parameters.append(created)

        if isinstance(param, Symbol):
            return parameters[0]

        functions = {
            function.func.__name__: partial(
                _apply_qiskit_function, function.func.__name__
            )
            for function in param.atoms(Function)
        }
        evaluator = lambdify(
            symbols,
            param,
            modules=[{"sqrt": lambda value: value**0.5}, functions, "math"],
            dummify=True,
        )
        return cast("ParameterExpression | float", evaluator(*parameters))
    return float(param)


def _sympy_to_braket_param(
    val: Expr | float,
) -> "FreeParameterExpression | float":
    from braket.circuits import FreeParameterExpression
    from sympy import Expr, Symbol

    if isinstance(val, Expr):
        if val.free_symbols:
            normalized_symbols = {
                symbol: Symbol(str(symbol)) for symbol in val.free_symbols
            }
            return FreeParameterExpression(val.xreplace(normalized_symbols))
        else:
            try:
                return float(val.evalf())
            except Exception as e:
                raise ValueError(f"Failed to evaluate sympy expression `{val}`: {e}")
    else:
        return float(val)


def _sympy_to_mimiq_param(value: Expr | float) -> MimiqParameter | float:
    """Use native SDK symbols so MIMIQ can discover and bind variables."""
    from symengine import sympify
    from sympy import Expr

    return sympify(value) if isinstance(value, Expr) else value


class NativeGate(Gate, SimpleClassReprABC):
    """The standard on which we rely, OpenQASM, comes with a set of gates
    supported by default. More complicated gates can be defined by the user.
    This abstract class represent all those gates supported by default.

    Args:
        targets: List of indices referring to the qubits on which the gate will
            be applied.
        label: Label used to identify the gate.

    Example:
        >>> H.mimiq_gate.__name__  # doctest: +MIMIQ
        'GateH'
        >>> H(0).to_other_language(Language.MIMIQ)  # doctest: +MIMIQ
        H
    """

    qlm_aqasm_keyword: str
    """Keyword(s) corresponding to the gate in ``myQLM``. This needs to be
    available at the class level and is not enforced by the type checker so be
    careful about it!"""
    qiskit_string: str
    """Keyword corresponding to the gate in ``qiskit``. This needs to be
    available at the class level and is not enforced by the type checker so be
    careful about it!"""

    @classproperty
    def qasm2_gate(cls) -> str:
        """Keyword(s) corresponding to the gate in ``QASM2``."""
        return cls.qiskit_string

    if TYPE_CHECKING:
        from braket.circuits import gates
        from cirq.ops.raw_types import Gate
        from qiskit.circuit.library import (
            CCXGate,
            CPhaseGate,
            CXGate,
            CZGate,
            HGate,
            IGate,
            PhaseGate,
            RXGate,
            RYGate,
            RZGate,
            SGate,
            SwapGate,
            TGate,
            XGate,
            YGate,
            ZGate,
        )

    @classproperty
    @abstractmethod
    def qiskit_gate(
        cls,
    ) -> type[
        XGate
        | YGate
        | ZGate
        | HGate
        | TGate
        | SGate
        | SwapGate
        | CXGate
        | CZGate
        | CCXGate
        | IGate
        | RXGate
        | RYGate
        | RZGate
        | PhaseGate
        | CPhaseGate
    ]:
        raise NotImplementedError

    @classproperty
    @abstractmethod
    def braket_gate(
        cls,
    ) -> type[
        gates.X
        | gates.Y
        | gates.Z
        | gates.H
        | gates.T
        | gates.S
        | gates.Swap
        | gates.CNot
        | gates.CZ
        | gates.CCNot
        | gates.I
        | gates.Rx
        | gates.Ry
        | gates.Rz
        | gates.PhaseShift
        | gates.CPhaseShift
    ]:
        raise NotImplementedError

    @classproperty
    @abstractmethod
    def cirq_gate(
        cls,
    ) -> type[Gate]:
        """Returns the corresponding ``cirq`` class for this gate."""
        raise NotImplementedError

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        """Return the native MIMIQ gate constructor, when available."""
        raise NotImplementedError


class RotationGate(NativeGate, ParametrizedGate, SimpleClassReprABC):
    """Many gates can be classified as a simple rotation gate, around a specific
    axis (and potentially with a control qubit). All those gates have in common
    a single parameter: ``theta``. This abstract class helps up factorize this
    behavior, and simply having to tweak the matrix semantics and qasm
    translation of the specific gate.

    Args:
        theta: Angle of the rotation.
        target: Index referring to the qubits on which the gate will be applied.
    """

    def __init__(
        self, theta: list[Expr | float] | Expr | float, targets: list[int] | int
    ):
        if not isinstance(theta, list):
            theta = [theta]
        self.parameters = theta
        definition = UnitaryMatrix(self.to_canonical_matrix())
        if isinstance(targets, int):
            targets = [targets]
        ParametrizedGate.__init__(
            self, definition, targets, self.parameters, type(self).__name__.capitalize()
        )

    @property
    def theta(self):
        """Rotation angle (in radians)."""
        return self.parameters[0]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.theta}, {self.targets[0]})"

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):

        if language == Language.MIMIQ:
            if isinstance(self, ControlledGate):
                return ControlledGate.to_other_language(
                    self, language, qiskit_parameters
                )
            return self.mimiq_gate(_sympy_to_mimiq_param(self.theta))

        try:
            theta = float(self.theta)
        except:
            theta = self.theta
        if language == Language.QISKIT:
            if qiskit_parameters is None:
                qiskit_parameters = set()
            return self.qiskit_gate(_qiskit_parameter_adder(theta, qiskit_parameters))
        elif language == Language.BRAKET:
            from copy import deepcopy

            from braket.circuits import Instruction

            connection = deepcopy(self.targets)
            if isinstance(self, ControlledGate):
                connection += self.controls
            return Instruction(
                operator=self.braket_gate(_sympy_to_braket_param(theta)),
                target=connection,
            )
        elif language == Language.CIRQ:
            return self.cirq_gate(theta)
        if language == Language.QASM2:
            from mpqp.translation.qasm.mpqp_to_qasm import float_to_qasm_str

            instruction_str = self.qasm2_gate
            instruction_str += (
                "("
                + ",".join(float_to_qasm_str(float(param)) for param in self.parameters)
                + ")"
            )

            qubits = ""
            if isinstance(self, ControlledGate):
                qubits = ",".join([f"q[{j}]" for j in self.controls]) + ","
            qubits += ",".join([f"q[{j}]" for j in self.targets])

            return instruction_str + " " + qubits + ";"
        else:
            raise NotImplementedError(f"Error: {language} is not supported")

    def inverse(self) -> Gate:
        return self.__class__(-self.parameters[0], self.targets[0])


class NoParameterGate(NativeGate, SimpleClassReprABC):
    """Abstract class describing native gates that do not depend on parameters.

    Args:
        targets: List of indices referring to the qubits on which the gate will
            be applied.
        label: Label used to identify the gate.
    """

    qlm_aqasm_keyword: str

    if TYPE_CHECKING:
        from braket.circuits import gates
        from qiskit.circuit.library import (
            CCXGate,
            CXGate,
            CZGate,
            HGate,
            IGate,
            SGate,
            SwapGate,
            TGate,
            XGate,
            YGate,
            ZGate,
        )

    @classproperty
    @abstractmethod
    def qiskit_gate(
        cls,
    ) -> type[
        XGate
        | YGate
        | ZGate
        | HGate
        | TGate
        | SGate
        | SwapGate
        | CXGate
        | CZGate
        | CCXGate
        | IGate
    ]:
        """Returns the corresponding ``qiskit`` class for this gate."""
        raise NotImplementedError

    @classproperty
    @abstractmethod
    def braket_gate(
        cls,
    ) -> type[
        gates.X
        | gates.Y
        | gates.Z
        | gates.H
        | gates.T
        | gates.S
        | gates.Swap
        | gates.CNot
        | gates.CZ
        | gates.CCNot
        | gates.I
    ]:
        """Returns the corresponding ``braket`` class for this gate."""
        raise NotImplementedError

    """Corresponding ``qiskit``'s gate class."""
    matrix: npt.NDArray[np.complex128]
    """Matricial semantics of the gate."""

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.MIMIQ:
            if isinstance(self, ControlledGate):
                return ControlledGate.to_other_language(
                    self, language, qiskit_parameters
                )
            return self.mimiq_gate()

        if language == Language.QISKIT:
            return self.qiskit_gate()
        elif language == Language.BRAKET:
            from copy import deepcopy

            from braket.circuits import Instruction

            connection = deepcopy(self.targets)
            if isinstance(self, ControlledGate):
                connection += self.controls

            return Instruction(operator=self.braket_gate(), target=connection)
        elif language == Language.CIRQ:
            return self.cirq_gate
        elif language == Language.QASM2:
            instruction_str = self.qasm2_gate

            qubits = ""
            if isinstance(self, ControlledGate):
                qubits = ",".join([f"q[{j}]" for j in reversed(self.controls)]) + ","
            qubits += ",".join([f"q[{j}]" for j in reversed(self.targets)])

            return instruction_str + " " + qubits + ";"
        else:
            raise NotImplementedError(f"Error: {language} is not supported")

    def to_canonical_matrix(self) -> Matrix:
        return self.matrix


class OneQubitNoParamGate(SingleQubitGate, NoParameterGate, SimpleClassReprABC):
    """Abstract Class describing one-qubit native gates that do not depend on
    parameters.

    Args:
        target: Index referring to the qubits on which the gate will be applied.
    """

    def __init__(self, target: int, label: Optional[str] = None):
        SingleQubitGate.__init__(
            self, target, type(self).__name__ if label is None else label
        )


class ComposedGate(NativeGate, SimpleClassReprABC):
    """Class describing gates that are composed of simpler native gates."""

    def __init__(self, targets: list[int], label: Optional[str] = None):
        NativeGate.__init__(self, targets, label)

    @abstractmethod
    def decompose(self) -> list[Gate]:
        """Method used to return the decomposed version of a ComposedGate."""
        raise NotImplementedError


class Id(OneQubitNoParamGate, InvolutionGate):
    r"""One qubit identity gate.

    `\begin{pmatrix}1&0\\0&1\end{pmatrix}`

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(Id(0).to_matrix())
        [[1, 0],
         [0, 1]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateID

        return GateID

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.I

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import IGate

        return IGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.identity import I as CirqI

        return CirqI

    qlm_aqasm_keyword = "I"
    qiskit_string = "id"

    def __init__(self, target: int, label: Optional[str] = None):
        super().__init__(target)
        self.label = label
        self.matrix = np.eye(2, dtype=np.complex128)

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.MIMIQ:
            return self.mimiq_gate()

        if language == Language.QISKIT:
            if self.label:
                return self.qiskit_gate(label=self.label)
            return self.qiskit_gate()
        elif language == Language.BRAKET:
            from braket.circuits import Instruction

            return Instruction(operator=self.braket_gate(), target=self.targets)
        elif language == Language.CIRQ:
            return self.cirq_gate
        elif language == Language.QASM2:

            instruction_str = self.qasm2_gate
            qubits = ",".join([f"q[{j}]" for j in self.targets])

            return instruction_str + " " + qubits + ";"
        else:
            raise NotImplementedError(f"Error: {language} is not supported")


class X(OneQubitNoParamGate, InvolutionGate):
    r"""One qubit X (NOT) Pauli gate.

    `\begin{pmatrix}0&1\\1&0\end{pmatrix}`

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(X(0).to_matrix())
        [[0, 1],
         [1, 0]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateX

        return GateX

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.X

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import XGate

        return XGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.pauli_gates import X as CirqX

        return CirqX

    qlm_aqasm_keyword = "X"
    qiskit_string = "x"

    def __init__(self, target: int):
        super().__init__(target)
        self.matrix = np.array([[0, 1], [1, 0]])


class Y(OneQubitNoParamGate, InvolutionGate):
    r"""One qubit Y Pauli gate.

    `\begin{pmatrix}0&-i\\i&0\end{pmatrix}`

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(Y(0).to_matrix())
        [[0 , -1j],
         [1j, 0  ]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateY

        return GateY

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.Y

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import YGate

        return YGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.pauli_gates import Y as CirqY

        return CirqY

    qlm_aqasm_keyword = "Y"
    qiskit_string = "y"

    def __init__(self, target: int):
        super().__init__(target)
        self.matrix = np.array([[0, -1j], [1j, 0]])


class Z(OneQubitNoParamGate, InvolutionGate):
    r"""One qubit Z Pauli gate.

    `\begin{pmatrix}1&0\\0&-1\end{pmatrix}`

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(Z(0).to_matrix())
        [[1, 0 ],
         [0, -1]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateZ

        return GateZ

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.Z

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import ZGate

        return ZGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.pauli_gates import Z as CirqZ

        return CirqZ

    qlm_aqasm_keyword = "Z"
    qiskit_string = "z"

    def __init__(self, target: int):
        super().__init__(target)
        self.matrix = np.array([[1, 0], [0, -1]])


class H(OneQubitNoParamGate, InvolutionGate):
    r"""One qubit Hadamard gate. `\frac{1}{\sqrt{2}}\begin{pmatrix}1&1\\1&-1\end{pmatrix}`

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(H(0).to_matrix())
        [[0.70711, 0.70711 ],
         [0.70711, -0.70711]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateH

        return GateH

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.H

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import HGate

        return HGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import H as CirqH

        return CirqH

    qlm_aqasm_keyword = "H"
    qiskit_string = "h"

    def __init__(self, target: int):
        super().__init__(target)
        self.matrix = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


class P(RotationGate, SingleQubitGate):
    r"""One qubit parametrized Phase gate. Consist in a rotation around Z axis.

    `\begin{pmatrix}1&0\\0&e^{i\theta}\end{pmatrix}`

    Args:
        theta: Parameter representing the phase to apply.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(P(np.pi/3, 1).to_matrix())
        [[1, 0           ],
         [0, 0.5+0.86603j]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateP

        return GateP

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.PhaseShift

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import PhaseGate

        return PhaseGate

    @classproperty
    def cirq_gate(cls):
        raise NotImplementedError

    qlm_aqasm_keyword = "PH"
    qiskit_string = "p"

    def __init__(self, theta: Expr | float, target: int):
        super().__init__(theta, target)

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.CIRQ:
            from cirq import MatrixGate

            return MatrixGate(
                matrix=self.to_matrix(), name=self.label, unitary_check=False
            )
        else:
            return super().to_other_language(language, qiskit_parameters)

    def to_canonical_matrix(self) -> Matrix:
        return np.array(
            [
                [1, 0],
                [
                    0,
                    exp(symbolic_product(self.parameters[0], 1j)),
                ],
            ]
        )


class CP(RotationGate, ControlledGate):
    """Two-qubit Controlled-P gate.

    Args:
        theta: Parameter representing the phase to apply.
        control: Index referring to the qubit used to control the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(CP(0.5, 0, 1).to_matrix())
        [[1, 0, 0, 0               ],
         [0, 1, 0, 0               ],
         [0, 0, 1, 0               ],
         [0, 0, 0, 0.87758+0.47943j]]

    """

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.CPhaseShift

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import CPhaseGate

        return CPhaseGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import ZPowGate
        from cirq.ops.controlled_gate import ControlledGate as CirqControlledGate

        return lambda theta: CirqControlledGate(
            ZPowGate(exponent=symbolic_divide(theta, np.pi))
        )

    # TODO: this is a special case, see if it needs to be generalized
    qlm_aqasm_keyword = "CNOT;PH"
    qiskit_string = "cp"

    def __init__(self, theta: Expr | float, control: int, target: int):
        self.parameters = [theta]
        ControlledGate.__init__(self, [control], [target], P(theta, target), "CP")
        definition = UnitaryMatrix(self.to_canonical_matrix())
        ParametrizedGate.__init__(self, definition, [target], [theta], "CP")

    def to_canonical_matrix(self):
        e = exp(symbolic_product(self.theta, 1j))
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, e]])

    def __repr__(self) -> str:
        theta = int(self.theta) if self.theta == int(self.theta) else self.theta
        return f"{type(self).__name__}({theta}, {self.controls[0]}, {self.targets[0]})"

    def inverse(self) -> Gate:
        return self.__class__(-self.parameters[0], self.controls[0], self.targets[0])

    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )


class S(OneQubitNoParamGate):
    r"""One qubit S gate. It's equivalent to ``P(pi/2)``.
    It can also be defined as the square-root of the Z (Pauli) gate.

    `\begin{pmatrix}1&0\\0&i\end{pmatrix}`

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(S(0).to_matrix())
        [[1, 0 ],
         [0, 1j]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateS

        return GateS

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.S

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import SGate

        return SGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import S as CirqS

        return CirqS

    qlm_aqasm_keyword = "S"
    qiskit_string = "s"

    def __init__(self, target: int):
        super().__init__(target)
        self.matrix = np.array([[1, 0], [0, 1j]])

    def inverse(self) -> Gate:
        return S_dagger(self.targets[0])


class S_dagger(OneQubitNoParamGate):
    r"""One qubit S adjoint gate. It's equivalent to ``P(-pi/2)``.

    `\begin{pmatrix}1&0\\0&-i\end{pmatrix}`

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(S_dagger(0).to_matrix())
        [[1, 0  ],
         [0, -1j]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateSDG

        return GateSDG

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.Si

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import SdgGate

        return SdgGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import ZPowGate

        return ZPowGate(exponent=-1 / 2)

    qlm_aqasm_keyword = "DAG(S)"
    qiskit_string = "sdg"

    def __init__(self, target: int):
        super().__init__(target, "S†")
        self.matrix = np.array([[1, 0], [0, -1j]])

    def __repr__(self):
        return f"{type(self).__name__}({self.targets[0]})"

    def inverse(self) -> Gate:
        return S(self.targets[0])


class T(OneQubitNoParamGate):
    r"""One qubit T gate. It is also referred to as the `\pi/4` gate because it
    consists in applying the phase gate with a phase of `\pi/4`.

    `\begin{pmatrix}1&0\\0&e^{i\pi/4}\end{pmatrix}`

    The T gate can also be defined as the fourth-root of the Z (Pauli) gate.

    Args:
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(T(0).to_matrix())
        [[1, 0                 ],
         [0, 1.0*exp(0.25*I*pi)]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateT

        return GateT

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.T

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import TGate

        return TGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import T as CirqT

        return CirqT

    qlm_aqasm_keyword = "T"
    qiskit_string = "t"

    def __init__(self, target: int):
        super().__init__(target)

    def to_canonical_matrix(self):
        from sympy import pi

        return np.array(
            [[1, 0], [0, exp(symbolic_product(symbolic_divide(pi, 4), 1j))]]
        )


class SWAP(InvolutionGate, NoParameterGate):
    r"""Two-qubit SWAP gate.

    `\begin{pmatrix}1&0&0&0\\0&0&1&0\\0&1&0&0\\0&0&0&1\end{pmatrix}`

    Args:
        a: First target of the swapping operation.
        b: Second target of the swapping operation.

    Example:
        >>> pprint(SWAP(0, 1).to_matrix())
        [[1, 0, 0, 0],
         [0, 0, 1, 0],
         [0, 1, 0, 0],
         [0, 0, 0, 1]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateSWAP

        return GateSWAP

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.Swap

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import SwapGate

        return SwapGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.swap_gates import SWAP as CirqSWAP

        return CirqSWAP

    qlm_aqasm_keyword = "SWAP"
    qiskit_string = "swap"

    def __init__(self, a: int, b: int):
        super().__init__([a, b], "SWAP")
        self.matrix = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.targets[0]}, {self.targets[1]})"

    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )
    """Size of the gate."""

    def to_matrix(self, desired_gate_size: int = 0) -> npt.NDArray[np.complex128]:
        """Constructs the matrix representation of a SWAP gate for two qubits.

        Args:
            nb_qubits: The total number for qubits gate representation. If not
                provided, the minimum number of qubits required to generate the
                matrix will be used.

        Returns:
            The matrix representation of the SWAP gate.
        """
        control, target = self.targets[0], self.targets[1]

        max_qubits = max(control, target) + 1
        if desired_gate_size != 0 and desired_gate_size < max_qubits:
            raise ValueError(
                f"The number of qubits in the system must be at least {max_qubits}."
            )

        nb_qubits_swap = abs(control - target) + 1
        min_nb_qubits = min(control, target)
        swap_matrix = np.eye(2**nb_qubits_swap, dtype=np.complex128)

        for i in range(2**nb_qubits_swap):
            binary_state = list(format(i, f"0{nb_qubits_swap}b"))

            (
                binary_state[nb_qubits_swap - control + min_nb_qubits - 1],
                binary_state[nb_qubits_swap - target + min_nb_qubits - 1],
            ) = (
                binary_state[nb_qubits_swap - target + min_nb_qubits - 1],
                binary_state[nb_qubits_swap - control + min_nb_qubits - 1],
            )

            swapped_index = int("".join(binary_state), 2)

            swap_matrix[i, i] = 0
            swap_matrix[swapped_index, i] = 1

        if desired_gate_size != 0:
            swap_matrix: npt.NDArray[np.complex128] = np.kron(
                np.eye(2**min_nb_qubits), swap_matrix
            ).astype(np.complex128)
            swap_matrix: npt.NDArray[np.complex128] = np.kron(
                swap_matrix,
                np.eye(2 ** (desired_gate_size - max_qubits)),
            ).astype(np.complex128)
        return swap_matrix


class U(NativeGate, ParametrizedGate, SingleQubitGate):
    r"""Generic one qubit unitary gate. It is parametrized by 3 Euler angles.

    `\begin{pmatrix}\cos(\theta/2)&-e^{i\gamma}\sin(\theta/2)\\e^{i\phi}\sin(\theta/2)&e^{i(\gamma+\phi)}\cos(\theta/2)\end{pmatrix}`

    Args:
        theta: Parameter representing the first angle of the gate U.
        phi: Parameter representing the second angle of the gate U.
        gamma: Parameter representing the third angle of the gate U.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(U(np.pi/3, 0, np.pi/4, 0).to_matrix())
        [[0.86603, -0.35355-0.35355j],
         [0.5    , 0.61237+0.61237j ]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateU

        return GateU

    @classproperty
    def braket_gate(cls):
        from braket.circuits.gates import U as braket_U

        return braket_U

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import UGate

        return UGate

    @classproperty
    def cirq_gate(cls):
        from cirq.circuits.qasm_output import QasmUGate
        from cirq.ops.common_gates import ry as cirq_ry
        from cirq.ops.common_gates import rz as cirq_rz
        from cirq.ops.global_phase_op import GlobalPhaseGate
        from cirq.ops.raw_types import Qid

        class CirqUGate(QasmUGate):  # pyright: ignore[reportUntypedBaseClass]
            # 3M-TODO: find better way to define the class outside
            def __init__(
                self, theta, phi, lmda  # pyright: ignore[reportMissingParameterType]
            ) -> None:
                self.lmda = lmda
                self.theta = theta
                self.phi = phi

            def __repr__(self) -> str:
                return (
                    f'U('
                    f'theta={self.theta!r}, '
                    f'phi={self.phi!r}, '
                    f'lmda={self.lmda})'
                )

            def _decompose_(self, qubits: tuple[Qid, ...]):
                q = qubits[0]
                return [
                    GlobalPhaseGate(
                        exp(
                            symbolic_product(
                                1j, symbolic_divide(self.lmda + self.phi, 2)
                            )
                        )
                    ).on(),
                    cirq_rz(self.lmda).on(q),
                    cirq_ry(self.theta).on(q),
                    cirq_rz(self.phi).on(q),
                ]

        return CirqUGate

    qlm_aqasm_keyword = "U"
    qiskit_string = "u3"

    @classproperty
    def qasm2_gate(cls) -> str:
        """Keyword(s) corresponding to the gate in ``QASM2``."""
        return "u3"

    def __init__(
        self,
        theta: Expr | float,
        phi: Expr | float,
        gamma: Expr | float,
        target: int,
    ):
        self.parameters = [theta, phi, gamma]
        definition = UnitaryMatrix(self.to_canonical_matrix())
        ParametrizedGate.__init__(self, definition, [target], [theta, phi, gamma], "U")

    @property
    def theta(self):
        """See corresponding argument."""
        return self.parameters[0]

    @property
    def phi(self):
        """See corresponding argument."""
        return self.parameters[1]

    @property
    def gamma(self):
        """See corresponding argument."""
        return self.parameters[2]

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.MIMIQ:
            return self.mimiq_gate(
                *(_sympy_to_mimiq_param(value) for value in self.parameters)
            )

        if language == Language.QISKIT:

            if qiskit_parameters is None:
                qiskit_parameters = set()

            return self.qiskit_gate(
                theta=_qiskit_parameter_adder(self.theta, qiskit_parameters),
                phi=_qiskit_parameter_adder(self.phi, qiskit_parameters),
                lam=_qiskit_parameter_adder(self.gamma, qiskit_parameters),
            )
        elif language == Language.BRAKET:
            from braket.circuits import Instruction

            return Instruction(
                operator=self.braket_gate(
                    _sympy_to_braket_param(self.theta),
                    _sympy_to_braket_param(self.phi),
                    _sympy_to_braket_param(self.gamma),
                ),
                target=self.targets,
            )
        elif language == Language.CIRQ:
            return self.cirq_gate(self.theta, self.phi, self.gamma)
        elif language == Language.QASM2:
            from mpqp.translation.qasm.mpqp_to_qasm import float_to_qasm_str

            instruction_str = self.qasm2_gate
            instruction_str += (
                "("
                + ",".join(float_to_qasm_str(float(param)) for param in self.parameters)
                + ")"
            )
            qubits = ",".join([f"q[{j}]" for j in self.targets])

            return instruction_str + " " + qubits + ";"
        else:
            raise NotImplementedError(f"Error: {language} is not supported")

    def to_canonical_matrix(self):
        c, s, eg, ep = (
            cos(symbolic_divide(self.theta, 2)),
            sin(symbolic_divide(self.theta, 2)),
            exp(symbolic_product(self.gamma, 1j)),
            exp(symbolic_product(self.phi, 1j)),
        )
        return np.array(
            [
                [c, -eg * s],
                [ep * s, eg * ep * c],
            ]
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.theta}, {self.phi}, {self.gamma}, {self.targets[0]})"


class Rx(RotationGate, SingleQubitGate):
    r"""One qubit rotation around the X axis.

    `\begin{pmatrix}\cos(\theta/2)&-i\sin(\theta/2)\\-i\sin(\theta/2)&\cos(\theta/2)\end{pmatrix}`

    Args:
        theta: Parameter representing the angle of the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(Rx(np.pi/5, 1).to_matrix())
        [[0.95106  , -0.30902j],
         [-0.30902j, 0.95106  ]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateRX

        return GateRX

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.Rx

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import RXGate

        return RXGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import rx as CirqRx

        return CirqRx

    qlm_aqasm_keyword = "RX"
    qiskit_string = "rx"

    def __init__(self, theta: Expr | float, target: int):
        super().__init__(theta, target)

    def to_canonical_matrix(self):
        c = cos(symbolic_divide(self.parameters[0], 2))
        s = sin(symbolic_divide(self.parameters[0], 2))
        imaginary_sine = symbolic_product(-1j, s)
        return np.array([[c, imaginary_sine], [imaginary_sine, c]])


class Ry(RotationGate, SingleQubitGate):
    r"""One qubit rotation around the Y axis.

    `\begin{pmatrix}\cos(\theta/2)&-\sin(\theta/2)\\\sin(\theta/2)&\cos(\theta/2)\end{pmatrix}`

    Args:
        theta: Parameter representing the angle of the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(Ry(np.pi/5, 1).to_matrix())
        [[0.95106, -0.30902],
         [0.30902, 0.95106 ]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateRY

        return GateRY

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.Ry

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import RYGate

        return RYGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import ry as CirqRy

        return CirqRy

    qlm_aqasm_keyword = "RY"
    qiskit_string = "ry"

    def __init__(self, theta: Expr | float, target: int):
        super().__init__(theta, target)

    def to_canonical_matrix(self):
        c = cos(symbolic_divide(self.parameters[0], 2))
        s = sin(symbolic_divide(self.parameters[0], 2))
        return np.array([[c, -s], [s, c]])


class Rz(RotationGate, SingleQubitGate):
    r"""One qubit rotation around the Z axis.

    `\begin{pmatrix}e^{i\theta/2}&0\\0&e^{-i\theta/2}\end{pmatrix}`

    Args:
        theta: Parameter representing the angle of the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(Rz(np.pi/5, 1).to_matrix())
        [[0.95106-0.30902j, 0               ],
         [0               , 0.95106+0.30902j]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateRZ

        return GateRZ

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.Rz

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import RZGate

        return RZGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import rz as CirqRz

        return CirqRz

    qlm_aqasm_keyword = "RZ"
    qiskit_string = "rz"

    def __init__(self, theta: Expr | float, target: int):
        super().__init__(theta, target)

    def to_canonical_matrix(self):
        e = exp(symbolic_product(-0.5j, self.parameters[0]))
        return np.array([[e, 0], [0, 1 / e]])


class Rxx(RotationGate, ComposedGate):
    r"""Two-qubit XX rotation gate.

    Rxx(φ) = `e^{-iφ X ⊗ X / 2}`
  
    Equivalent to a rotation of angle φ generated by the X ⊗ X interaction
    betweeen the two qubits.

    `\begin{pmatrix}
    \cos(\phi/2)&0&0&-i\sin(\phi/2)\\
    0&\cos(\phi/2)&-i\sin(\phi/2)&0\\
    0&-i\sin(\phi/2)&\cos(\phi/2)&0\\
    -i\sin(\phi/2)&0&0&\cos(\phi/2)
    \end{pmatrix}`

    Args:
        phi: Rotation angle.
        a: Index of the first qubit.
        b: Index of the second qubit.

    Example:
        >>> pprint(Rxx(np.pi, 0, 1).to_matrix())
        [[0  , 0  , 0  , -1j],
         [0  , 0  , -1j, 0  ],
         [0  , -1j, 0  , 0  ],
         [-1j, 0  , 0  , 0  ]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateRXX

        return GateRXX

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.XX

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import RXXGate

        return RXXGate

    @classproperty
    def cirq_gate(cls):
        from cirq import XXPowGate

        return XXPowGate

    qlm_aqasm_keyword = "RXX"
    qiskit_string = "rxx"
    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )

    def __init__(self, phi: Expr | float, a: int, b: int):
        super().__init__(phi, [a, b])

    def __repr__(self):
        return (
            f"{type(self).__name__}({self.theta}, {self.targets[0]}, {self.targets[1]})"
        )

    def to_canonical_matrix(self):
        phi = self.parameters[0]
        c = cos(symbolic_divide(phi, 2))
        s = sin(symbolic_divide(phi, 2))

        return np.array(
            [
                [c, 0, 0, symbolic_product(-1j, s)],
                [0, c, symbolic_product(-1j, s), 0],
                [0, symbolic_product(-1j, s), c, 0],
                [symbolic_product(-1j, s), 0, 0, c],
            ],
        )

    def decompose(self) -> list[Gate]:
        return [
            CNOT(self.targets[0], self.targets[1]),
            Rx(self.parameters[0], self.targets[0]),
            CNOT(self.targets[0], self.targets[1]),
        ]

    def inverse(self) -> Gate:
        return self.__class__(-self.parameters[0], self.targets[0], self.targets[1])

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] | None = None,
    ):
        if language == Language.CIRQ:
            import numpy as np

            return self.cirq_gate(
                exponent=symbolic_divide(self.parameters[0], np.pi), global_shift=-0.5
            )
        return super().to_other_language(language, qiskit_parameters)


class Ryy(RotationGate, ComposedGate):
    r"""Two-qubit YY rotation gate.

    Ryy(φ) = `e^{-iφ Y ⊗ Y / 2}`

    Equivalent to a rotation of angle φ generated by the Y ⊗ Y interaction
    betweeen the two qubits.

    `\begin{pmatrix}
    \cos(\phi/2)&0&0&i\sin(\phi/2)\\
    0&\cos(\phi/2)&-i\sin(\phi/2)&0\\
    0&-i\sin(\phi/2)&\cos(\phi/2)&0\\
    i\sin(\phi/2)&0&0&\cos(\phi/2)
    \end{pmatrix}`

    Args:
        phi: Rotation angle.
        a: Index of the first qubit.
        b: Index of the second qubit.

    Example:
        >>> pprint(Ryy(np.pi, 0, 1).to_matrix())
        [[0 , 0  , 0  , 1j],
         [0 , 0  , -1j, 0 ],
         [0 , -1j, 0  , 0 ],
         [1j, 0  , 0  , 0 ]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateRYY

        return GateRYY

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.YY

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import RYYGate

        return RYYGate

    @classproperty
    def cirq_gate(cls):
        from cirq import YYPowGate

        return YYPowGate

    qlm_aqasm_keyword = "RYY"
    qiskit_string = "ryy"
    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )

    def __init__(self, phi: Expr | float, a: int, b: int):
        super().__init__(phi, [a, b])

    def __repr__(self):
        return (
            f"{type(self).__name__}({self.theta}, {self.targets[0]}, {self.targets[1]})"
        )

    def to_canonical_matrix(self):
        phi = self.parameters[0]
        c = cos(symbolic_divide(phi, 2))
        s = sin(symbolic_divide(phi, 2))

        return np.array(
            [
                [c, 0, 0, symbolic_product(1j, s)],
                [0, c, symbolic_product(-1j, s), 0],
                [0, symbolic_product(-1j, s), c, 0],
                [symbolic_product(1j, s), 0, 0, c],
            ],
        )

    def decompose(self) -> list[Gate]:
        return [
            Rx(np.pi / 2, self.targets[0]),
            Rx(np.pi / 2, self.targets[1]),
            CNOT(self.targets[0], self.targets[1]),
            Rz(self.parameters[0], self.targets[1]),
            CNOT(self.targets[0], self.targets[1]),
            Rx(-np.pi / 2, self.targets[0]),
            Rx(-np.pi / 2, self.targets[1]),
        ]

    def inverse(self) -> Gate:
        return self.__class__(-self.parameters[0], self.targets[0], self.targets[1])

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] | None = None,
    ):
        if language == Language.CIRQ:

            return self.cirq_gate(
                exponent=symbolic_divide(self.parameters[0], np.pi), global_shift=-0.5
            )
        return super().to_other_language(language, qiskit_parameters)


class Rzz(RotationGate, ComposedGate):
    r"""Two-qubit ZZ rotation gate.

    Rzz(φ) = `e^{-iφ Z ⊗ Z / 2}`

    Equivalent to a rotation of angle φ generated by the Z ⊗ Z interaction
    between the two qubits.

    `\begin{pmatrix}
    e^{-i\phi/2} & 0 & 0 & 0 \\
    0 & e^{i\phi/2} & 0 & 0 \\
    0 & 0 & e^{i\phi/2} & 0 \\
    0 & 0 & 0 & e^{-i\phi/2}
    \end{pmatrix}`

    Args:
        phi: Rotation angle.
        a: Index of the first qubit.
        b: Index of the second qubit.

    Example:
        >>> pprint(Rzz(-np.pi, 0, 1).to_matrix())
        [[1j, 0  , 0  , 0 ],
         [0 , -1j, 0  , 0 ],
         [0 , 0  , -1j, 0 ],
         [0 , 0  , 0  , 1j]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateRZZ

        return GateRZZ

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.ZZ

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import RZZGate

        return RZZGate

    @classproperty
    def cirq_gate(cls):
        from cirq import ZZPowGate

        return ZZPowGate

    qlm_aqasm_keyword = "RZZ"
    qiskit_string = "rzz"
    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )

    def __init__(self, phi: Expr | float, a: int, b: int):
        super().__init__(phi, [a, b])

    def __repr__(self):
        return (
            f"{type(self).__name__}({self.theta}, {self.targets[0]}, {self.targets[1]})"
        )

    def to_canonical_matrix(self):
        phi = self.parameters[0]
        e_minus = exp(symbolic_product(-0.5j, phi))
        e_plus = exp(symbolic_product(0.5j, phi))

        return np.array(
            [
                [e_minus, 0, 0, 0],
                [0, e_plus, 0, 0],
                [0, 0, e_plus, 0],
                [0, 0, 0, e_minus],
            ],
        )

    def decompose(self) -> list[Gate]:
        return [
            CNOT(self.targets[0], self.targets[1]),
            Rz(self.parameters[0], self.targets[1]),
            CNOT(self.targets[0], self.targets[1]),
        ]

    def inverse(self) -> Gate:
        return self.__class__(-self.parameters[0], self.targets[0], self.targets[1])

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] | None = None,
    ):
        if language == Language.CIRQ:
            import numpy as np

            return self.cirq_gate(
                exponent=symbolic_divide(self.parameters[0], np.pi), global_shift=-0.5
            )

        return super().to_other_language(language, qiskit_parameters)


class PRX(RotationGate, SingleQubitGate, ComposedGate):
    r"""Parametrized rotated-X gate.

    PRX(θ, φ) = Rz(φ) Rx(θ) Rz(-φ)

    Equivalent to a rotation of angle θ around the axis 
    (cos φ, sin φ, 0) in the XY plane.

    `\begin{pmatrix}
    \cos(θ/2)&-i e^{-iφ}\sin(θ/2)\\
    -i e^{iφ}\sin(θ/2)&\cos(θ/2)
    \end{pmatrix}`

    Args:
        theta: Rotation angle.
        phi: Axis angle in the XY plane.
        target: Target qubit.

    Example:
        >>> pprint(PRX(np.pi, 0, 0).to_matrix())
        [[0  , -1j],
         [-1j, 0  ]]

    """

    qlm_aqasm_keyword = "PRX"
    qiskit_string = "prx"

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateR

        return GateR

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import RGate

        return RGate

    @classproperty
    def cirq_gate(cls):
        from cirq import PhasedXPowGate

        return PhasedXPowGate

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.PRx

    def __init__(self, theta: Expr | float, phi: Expr | float, target: int):
        self.targets = [target]
        super().__init__([theta, phi], self.targets)

    def to_canonical_matrix(self):
        theta, phi = self.parameters
        c = cos(symbolic_divide(theta, 2))
        s = sin(symbolic_divide(theta, 2))
        e_minus = exp(symbolic_product(-1j, phi))
        e_plus = exp(symbolic_product(1j, phi))

        return np.array(
            [
                [c, symbolic_product(-1j, e_minus, s)],
                [symbolic_product(-1j, e_plus, s), c],
            ],
        )

    def to_matrix(self, desired_gate_size: int = 0):
        return super().to_matrix(desired_gate_size)

    def decompose(self) -> list[Gate]:
        return [
            Rz(-self.parameters[1], self.targets[0]),
            Rx(self.parameters[0], self.targets[0]),
            Rz(self.parameters[1], self.targets[0]),
        ]

    def inverse(self) -> Gate:
        return self.__class__(-self.parameters[0], self.parameters[1], self.targets[0])

    def __repr__(self):
        return f"PRX({self.parameters[0]}, {self.parameters[1]}, {self.targets[0]})"

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):

        if language == Language.MIMIQ:
            return self.mimiq_gate(
                *(_sympy_to_mimiq_param(value) for value in self.parameters)
            )

        theta, phi = self.parameters[0], self.parameters[1]
        try:
            theta = float(theta)
        except:
            pass
        try:
            phi = float(phi)
        except:
            pass

        if language == Language.QISKIT:
            if qiskit_parameters is None:
                qiskit_parameters = set()

            return self.qiskit_gate(
                _qiskit_parameter_adder(theta, qiskit_parameters),
                _qiskit_parameter_adder(phi, qiskit_parameters),
            )
        elif language == Language.BRAKET:
            from braket.circuits import Instruction

            connection = self.targets
            if isinstance(self, ControlledGate):
                connection += self.controls
            return Instruction(
                operator=self.braket_gate(
                    _sympy_to_braket_param(theta), _sympy_to_braket_param(phi)
                ),
                target=connection,
            )
        elif language == Language.CIRQ:
            return self.cirq_gate(
                phase_exponent=symbolic_divide(self.parameters[1], np.pi),
                exponent=symbolic_divide(self.parameters[0], np.pi),
                global_shift=-0.5,
            )
        elif language == Language.QASM2:
            target = self.targets[0]

            return (
                f"rz({-self.parameters[1]}) q[{target}];\n"
                f"rx({self.parameters[0]}) q[{target}];\n"
                f"rz({self.parameters[1]}) q[{target}];"
            )
        else:
            raise NotImplementedError(f"Error: {language} is not supported")


class Rk(RotationGate, SingleQubitGate):
    r"""One qubit Phase gate of angle `\frac{2i\pi}{2^k}`.

    `\begin{pmatrix}1&0\\0&e^{i\pi/2^{k-1}}\end{pmatrix}`

    Args:
        k: Parameter used in the definition of the phase to apply.
        target: Index referring to the qubit on which the gate will be applied.

    Examples:
        >>> pprint(Rk(5, 0).to_matrix())
        [[1, 0               ],
         [0, 0.98079+0.19509j]]

        >>> pprint(Rk(k, 0).to_matrix())
        [[1, 0                     ],
         [0, 1.0*exp(2.0*I*pi/2**k)]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateP

        return GateP

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.PhaseShift

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import PhaseGate

        return PhaseGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import ZPowGate

        return lambda theta: ZPowGate(exponent=symbolic_divide(theta, np.pi))

    qlm_aqasm_keyword = "PH"
    qiskit_string = "p"

    def __init__(self, k: Expr | int, target: int):
        self.parameters = [k]
        definition = UnitaryMatrix(self.to_canonical_matrix())
        ParametrizedGate.__init__(self, definition, [target], [self.k], "Rk")

    @property
    def theta(self) -> Expr | float:
        r"""Value of the rotation angle, parametrized by ``k`` with the relation
        `\theta = \frac{\pi}{2^{k-1}}`."""
        from sympy import pi

        p = np.pi if isinstance(self.k, Integral) else pi
        return symbolic_divide(p, rotation_denominator(self.k))

    @property
    def k(self) -> Expr | int:
        """See corresponding argument."""
        return self.parameters[0]

    def to_canonical_matrix(self):
        e = exp(symbolic_product(self.theta, 1j))
        return np.array([[1, 0], [0, e]])

    def __repr__(self):
        return f"{type(self).__name__}({self.k}, {self.targets[0]})"

    def inverse(self) -> Gate:
        return Rk_dagger(self.k, self.targets[0])

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.QASM2:
            from mpqp.translation.qasm.mpqp_to_qasm import float_to_qasm_str

            instruction_str = self.qasm2_gate
            instruction_str += (
                f"({float_to_qasm_str(2 * np.pi / (2 ** float(self.k)))})"
            )

            qubits = ",".join([f"q[{j}]" for j in self.targets])

            return instruction_str + " " + qubits + ";"
        else:
            return super().to_other_language(language, qiskit_parameters)


class Rk_dagger(RotationGate, SingleQubitGate):
    r"""One qubit Phase gate of angle `-\frac{2i\pi}{2^k}`.

    `\begin{pmatrix}1&0\\0&e^{-i\pi/2^{k-1}}\end{pmatrix}`

    Args:
        k: Parameter used in the definition of the phase to apply.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(Rk_dagger(5, 0).to_matrix())
        [[1, 0               ],
         [0, 0.98079-0.19509j]]

    """

    @classproperty
    def mimiq_gate(cls) -> type[MimiqGate]:
        from mimiqcircuits import GateP

        return GateP

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.PhaseShift

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import PhaseGate

        return PhaseGate

    @classproperty
    def cirq_gate(cls):
        raise NotImplementedError

    qlm_aqasm_keyword = "PH"
    qiskit_string = "p"

    def __init__(self, k: Expr | int, target: int):
        self.parameters = [k]
        definition = UnitaryMatrix(self.to_canonical_matrix())
        ParametrizedGate.__init__(self, definition, [target], [self.k], "Rk†")

    @property
    def theta(self) -> Expr | float:
        r"""Value of the rotation angle, parametrized by ``k`` with the relation
        `\theta = -\frac{\pi}{2^{k-1}}`."""
        from sympy import pi

        # TODO study the relevance of having pi from sympy
        p = np.pi if isinstance(self.k, Integral) else pi
        return -symbolic_divide(p, rotation_denominator(self.k))

    @property
    def k(self) -> Expr | float:
        """See corresponding argument."""
        return self.parameters[0]

    def to_canonical_matrix(self):
        e = exp(symbolic_product(self.theta, 1j))
        return np.array([[1, 0], [0, e]])

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.CIRQ:
            from cirq import MatrixGate

            return MatrixGate(
                matrix=self.to_matrix(), name=self.label, unitary_check=False
            )
        elif language == Language.QASM2:
            from mpqp.translation.qasm.mpqp_to_qasm import float_to_qasm_str

            instruction_str = self.qasm2_gate
            instruction_str += (
                f"({float_to_qasm_str(-2 * np.pi / (2 ** float(self.k)))})"
            )

            qubits = ",".join([f"q[{j}]" for j in self.targets])

            return instruction_str + " " + qubits + ";"
        else:
            return super().to_other_language(language, qiskit_parameters)

    def __repr__(self):
        return f"{type(self).__name__}({self.k}, {self.targets[0]})"

    def inverse(self) -> Gate:
        return Rk(self.parameters[0], self.targets[0])


class CNOT(InvolutionGate, ControlledGate, NoParameterGate):
    r"""Two-qubit Controlled-NOT gate.

    `\begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&0&1\\0&0&1&0\end{pmatrix}`

    Args:
        control: index referring to the qubit used to control the gate
        target: index referring to the qubit on which the gate will be applied

    Example:
        >>> pprint(CNOT(0, 1).to_matrix())
        [[1, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 0, 1],
         [0, 0, 1, 0]]

    """

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.CNot

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import CXGate

        return CXGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import CNOT as CirqCNOT

        return CirqCNOT

    qlm_aqasm_keyword = "CNOT"
    qiskit_string = "cx"

    def __init__(self, control: int, target: int):
        ControlledGate.__init__(self, [control], [target], X(target), "CNOT")

    def to_canonical_matrix(self):
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])

    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )
    """Size of the gate."""


class CZ(InvolutionGate, ControlledGate, NoParameterGate):
    r"""Two-qubit Controlled-Z gate.

    `\begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&1&0\\0&0&0&-1\end{pmatrix}`

    Args:
        k: Parameter used in the definition of the phase to apply.
        control: Index referring to the qubit used to control the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Examples:
        >>> pprint(CZ(0, 1).to_matrix())
        [[1, 0, 0, 0 ],
         [0, 1, 0, 0 ],
         [0, 0, 1, 0 ],
         [0, 0, 0, -1]]

    """

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.CZ

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import CZGate

        return CZGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import CZ as CirqCZ

        return CirqCZ

    qiskit_string = "cz"
    qlm_aqasm_keyword = "CSIGN"

    def __init__(self, control: int, target: int):
        ControlledGate.__init__(self, [control], [target], Z(target), "CZ")

    def to_canonical_matrix(self):
        m = np.eye(4, dtype=complex)
        m[-1, -1] = -1
        return m

    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )
    """Size of the gate."""


class CRk(RotationGate, ControlledGate):
    r"""Two-qubit Controlled-Rk gate.

    `\begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&1&0\\0&0&0&e^{i\pi/2^{k-1}}\end{pmatrix}`

    Args:
        k: Parameter used in the definition of the phase to apply.
        control: Index referring to the qubit used to control the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Examples:
        >>> pprint(CRk(4, 0, 1).to_matrix())
        [[1, 0, 0, 0               ],
         [0, 1, 0, 0               ],
         [0, 0, 1, 0               ],
         [0, 0, 0, 0.92388+0.38268j]]

        >>> k = symbols("k")
        >>> pprint(CRk(k, 0, 1).to_matrix())
        [[1, 0, 0, 0                     ],
         [0, 1, 0, 0                     ],
         [0, 0, 1, 0                     ],
         [0, 0, 0, 1.0*exp(2.0*I*pi/2**k)]]

    """

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.CPhaseShift

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import CPhaseGate

        return CPhaseGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import ZPowGate
        from cirq.ops.controlled_gate import ControlledGate as CirqControlledGate

        return lambda theta: CirqControlledGate(
            ZPowGate(exponent=symbolic_divide(theta, np.pi))
        )

    # TODO: this is a special case, see if it needs to be generalized
    qlm_aqasm_keyword = "CNOT;PH"
    qiskit_string = "cp"

    def __init__(self, k: Expr | int, control: int, target: int):
        self.parameters = [k]
        ControlledGate.__init__(self, [control], [target], Rk(k, target), "CRk")
        definition = UnitaryMatrix(self.to_canonical_matrix())
        ParametrizedGate.__init__(self, definition, [target], [k], "CRk")

    @property
    def theta(self) -> Expr | float:
        r"""Value of the rotation angle, parametrized by ``k`` with the relation
        `\theta = \frac{\pi}{2^{k-1}}`."""
        from sympy import pi

        p = np.pi if isinstance(self.k, Integral) else pi
        return symbolic_divide(p, rotation_denominator(self.k))

    @property
    def k(self) -> Expr | float:
        """See corresponding argument."""
        return self.parameters[0]

    def to_canonical_matrix(self):
        e = exp(symbolic_product(self.theta, 1j))
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, e]])

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.QASM2:
            from mpqp.translation.qasm.mpqp_to_qasm import float_to_qasm_str

            instruction_str = self.qasm2_gate
            instruction_str += (
                f"({float_to_qasm_str(2 * np.pi / (2 ** float(self.k)))})"
            )

            qubits = ",".join([f"q[{j}]" for j in self.controls]) + ","
            qubits += ",".join([f"q[{j}]" for j in self.targets])

            return instruction_str + " " + qubits + ";"
        else:
            return super().to_other_language(language, qiskit_parameters)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.k}, {self.controls[0]}, {self.targets[0]})"

    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )
    """Size of the gate."""

    def inverse(self) -> Gate:
        return CRk_dagger(self.parameters[0], self.controls[0], self.targets[0])


class CRk_dagger(RotationGate, ControlledGate):
    r"""Two-qubit Controlled-Rk-dagger gate.

    `\begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&1&0\\0&0&0&e^{-i\pi/2^{k-1}}\end{pmatrix}`

    Args:
        k: Parameter used in the definition of the phase to apply.
        control: Index referring to the qubit used to control the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Example:
        >>> pprint(CRk_dagger(4, 0, 1).to_matrix())
        [[1, 0, 0, 0               ],
         [0, 1, 0, 0               ],
         [0, 0, 1, 0               ],
         [0, 0, 0, 0.92388-0.38268j]]

    """

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.CPhaseShift

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import CPhaseGate

        return CPhaseGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.common_gates import ZPowGate
        from cirq.ops.controlled_gate import ControlledGate as CirqControlledGate

        return lambda theta: CirqControlledGate(
            ZPowGate(exponent=symbolic_divide(theta, np.pi))
        )

    # TODO: this is a special case, see if it needs to be generalized
    qlm_aqasm_keyword = "CNOT;PH"
    qiskit_string = "cp"

    def __init__(self, k: Expr | int, control: int, target: int):
        self.parameters = [k]
        ControlledGate.__init__(self, [control], [target], Rk_dagger(k, target), "CRk†")
        definition = UnitaryMatrix(self.to_canonical_matrix())
        ParametrizedGate.__init__(self, definition, [target], [k], "CRk†")

    @property
    def theta(self) -> Expr | float:
        r"""Value of the rotation angle, parametrized by ``k`` with the relation
        `\theta = -\frac{\pi}{2^{k-1}}`."""
        from sympy import pi

        p = np.pi if isinstance(self.k, Integral) else pi
        return -symbolic_divide(p, rotation_denominator(self.k))

    @property
    def k(self) -> Expr | int:
        """See corresponding argument."""
        return self.parameters[0]

    def to_canonical_matrix(self):
        e = exp(symbolic_product(self.theta, 1j))
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, e]])

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.k}, {self.controls[0]}, {self.targets[0]})"

    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        2
    )
    """Size of the gate."""

    def inverse(self) -> Gate:
        return CRk(self.k, self.controls[0], self.targets[0])

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        qiskit_parameters: Optional[set["Parameter"]] = None,
    ):
        if language == Language.QASM2:
            from mpqp.translation.qasm.mpqp_to_qasm import float_to_qasm_str

            instruction_str = self.qasm2_gate
            instruction_str += (
                f"({float_to_qasm_str(-2 * np.pi / (2 ** float(self.k)))})"
            )

            qubits = ",".join([f"q[{j}]" for j in self.controls]) + ","
            qubits += ",".join([f"q[{j}]" for j in self.targets])

            return instruction_str + " " + qubits + ";"
        else:
            return super().to_other_language(language, qiskit_parameters)


class TOF(InvolutionGate, ControlledGate, NoParameterGate):
    r"""Three-qubit Controlled-Controlled-NOT gate, also known as Toffoli Gate.

    `\begin{pmatrix}1&0&0&0&0&0&0&0\\0&1&0&0&0&0&0&0\\0&0&1&0&0&0&0&0\\0&0&0&1&0&0&0&0\\0&0&0&0&1&0&0&0\\0&0&0&0&0&1&0&0\\0&0&0&0&0&0&0&1\\0&0&0&0&0&0&1&0\end{pmatrix}`

    Args:
        control: List of indices referring to the qubits used to control the gate.
        target: Index referring to the qubit on which the gate will be applied.

    Examples:
        >>> pprint(TOF([0, 1], 2).to_matrix())
        [[1, 0, 0, 0, 0, 0, 0, 0],
         [0, 1, 0, 0, 0, 0, 0, 0],
         [0, 0, 1, 0, 0, 0, 0, 0],
         [0, 0, 0, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 1, 0, 0, 0],
         [0, 0, 0, 0, 0, 1, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 1],
         [0, 0, 0, 0, 0, 0, 1, 0]]

    """

    @classproperty
    def braket_gate(cls):
        from braket.circuits import gates

        return gates.CCNot

    @classproperty
    def qiskit_gate(cls):
        from qiskit.circuit.library import CCXGate

        return CCXGate

    @classproperty
    def cirq_gate(cls):
        from cirq.ops.three_qubit_gates import CCNOT as CirqCCNOT

        return CirqCCNOT

    qlm_aqasm_keyword = "CCNOT"
    qiskit_string = "ccx"

    def __init__(self, control: list[int], target: int):
        if len(control) != 2:
            raise ValueError("A Toffoli gate must have exactly 2 control qubits.")
        ControlledGate.__init__(self, control, [target], X(target), "TOF")

    def to_canonical_matrix(self):
        m = np.identity(8, dtype=complex)
        m[-2:, -2:] = np.ones(2) - np.identity(2)
        return m

    nb_qubits = (  # pyright: ignore[reportAssignmentType,reportIncompatibleMethodOverride]
        3
    )
    """Size of the gate."""


NATIVE_GATES = [
    cls
    for _, cls in inspect.getmembers(sys.modules[__name__], inspect.isclass)
    if issubclass(cls, NativeGate)
    and not any("ABC" in base.__name__ for base in cls.__bases__)
]
"""All concrete native gates."""
