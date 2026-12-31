"""MPQP is focused on gate-based quantum computing. As such, the main element of
a script using MPQP is the quantum circuit, or :class:`QCircuit`. The
:class:`QCircuit` contains the data for all gates, measurements, and noise models you
want to apply to your qubits.

The qubits are only referred to by their indices, so one could keep track of
specific registers using Python features, for instance

.. code-block:: python

    >>> circ = QCircuit(6)
    >>> targets = range(3)
    >>> ancillas = range(3,6)
    >>> for i in range(3):
    ...     circ.add(CNOT(targets[i], ancillas[i]))
    >>> print(circ)  # doctest: +NORMALIZE_WHITESPACE
    q_0: ──■────────────
           │
    q_1: ──┼────■───────
           │    │
    q_2: ──┼────┼────■──
         ┌─┴─┐  │    │
    q_3: ┤ X ├──┼────┼──
         └───┘┌─┴─┐  │
    q_4: ─────┤ X ├──┼──
              └───┘┌─┴─┐
    q_5: ──────────┤ X ├
                   └───┘

could be used to add CNOT gates to your circuit, using the two registers
``targets`` and ``ancillas``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Literal,
    Optional,
    Sequence,
    Type,
    Union,
    overload,
)
from warnings import warn

import numpy as np
import numpy.typing as npt

from mpqp.core._types import BindingParameters, SubstitutionParameters
from mpqp.core.instruction import Instruction
from mpqp.core.instruction.barrier import Barrier
from mpqp.core.instruction.breakpoint import Breakpoint
from mpqp.core.instruction.gates import ControlledGate, Gate
from mpqp.core.instruction.gates.custom_controlled_gate import CustomControlledGate
from mpqp.core.instruction.gates.custom_gate import CustomGate
from mpqp.core.instruction.gates.parametrized_gate import ParametrizedGate
from mpqp.core.instruction.measurement import BasisMeasure, Measure
from mpqp.core.instruction.measurement.expectation_value import ExpectationMeasure
from mpqp.core.languages import Language
from mpqp.noise.noise_model import DimensionalNoiseModel, NoiseModel
from mpqp.tools.errors import (
    DeviceJobIncompatibleError,
    InstructionParsingError,
    NonReversibleWarning,
    NumberQubitsError,
    UnsupportedGateError,
)
from mpqp.tools.generics import OneOrMany, Shared
from mpqp.tools.maths import matrix_eq

if TYPE_CHECKING:
    from braket.circuits import Circuit as braket_Circuit
    from cirq.circuits.circuit import Circuit as cirq_Circuit
    from mimiqcircuits import Circuit as MimiqCircuit
    from pytket import Circuit as tket_Circuit
    from qat.core.wrappers.circuit import Circuit as myQLM_Circuit
    from qiskit.circuit import QuantumCircuit
    from qiskit.providers.backend import BackendV2
    from qiskit_aer import AerSimulator
    from sympy import Expr

    from mpqp.core._keys import ObjectKey
    from mpqp.execution.devices import (
        ATOSDevice,
        AvailableDevice,
        AWSDevice,
        AZUREDevice,
        GOOGLEDevice,
        IBMDevice,
        QUANTINUUMDevice,
    )
    from mpqp.execution.job import JobType
    from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice


class QCircuit:
    """This class models a quantum circuit.

    A circuit is composed of instructions and noise models applied to
    quantum and/or classical bits. These elements (instructions and noise
    models) will be called ``components`` hereafter.

    Args:
        data: Number of qubits or list of ``components`` to initialize the
            circuit with. If the number of qubits is passed, it should be a
            positive integer.
        nb_qubits: Optional number of qubits, in case you input the sequence of
            instructions and want to hardcode the number of qubits.
        nb_cbits: Number of classical bits. It should be positive.
        label: Name of the circuit.

    Raises:
        ValueError: If a negative number of qubits is passed to the circuit.

    Examples:
        >>> circuit = QCircuit(2)
        >>> circuit.pretty_print()  # doctest: +NORMALIZE_WHITESPACE
        QCircuit : Size (Qubits, Cbits) = (2, 0), Nb instructions = 0
        q_0:
        q_1:

        >>> circuit = QCircuit([Rx(1.23, 2)], nb_qubits=4, nb_cbits=2, label="Circuit 1")
        >>> circuit.pretty_print()  # doctest: +NORMALIZE_WHITESPACE
        QCircuit Circuit 1: Size (Qubits, Cbits) = (4, 2), Nb instructions = 1
        q_0: ────────────
        q_1: ────────────
             ┌──────────┐
        q_2: ┤ Rx(1.23) ├
             └──────────┘
        q_3: ────────────
        c: 2/════════════

        >>> circuit = QCircuit(3, label="NoiseExample")
        >>> circuit.add([H(0), T(1), CNOT(0,1), S(2)])
        >>> circuit.add(BasisMeasure(shots=2345))
        >>> circuit.add(Depolarizing(prob=0.50, targets=[0, 1]))
        >>> circuit.pretty_print()  # doctest: +NORMALIZE_WHITESPACE
        QCircuit NoiseExample: Size (Qubits, Cbits) = (3, 3), Nb instructions = 5
        Depolarizing noise: on qubits [0, 1] with probability 0.5
             ┌───┐     ┌─┐
        q_0: ┤ H ├──■──┤M├───
             ├───┤┌─┴─┐└╥┘┌─┐
        q_1: ┤ T ├┤ X ├─╫─┤M├
             ├───┤└┬─┬┘ ║ └╥┘
        q_2: ┤ S ├─┤M├──╫──╫─
             └───┘ └╥┘  ║  ║
        c: 3/═══════╩═══╩══╩═
                    2   0  1

    """

    def __init__(
        self,
        data: Optional[int | Sequence[Instruction | NoiseModel]] = None,
        *,
        nb_qubits: Optional[int] = None,
        nb_cbits: Optional[int] = None,
        label: Optional[str] = None,
    ):
        if data is None:
            data = []

        if not isinstance(
            data, (int, Sequence)
        ):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(
                f"Unsupported input data type: {data} is of type {type(data)}, "
                "check documentation for more information"
            )

        self.label = label
        """See parameter description."""
        self._instructions: list[Instruction] = []
        """Private list of instructions with positions in the circuit."""
        self._instruction_revision = Shared(0)
        """Counter incremented when instructions are added, removed, or replaced.
        Shallow clones sharing instruction storage share this counter, so edits
        through either circuit invalidate both circuits' cached gate lists.
        Independent instruction storage gets an independent counter.
        """
        self._measurement_indexes: list[int] = []
        """Indexes of the measurements in ``_instructions``."""
        self._variable_gates: list[ParametrizedGate] = []
        """References to parameterized gates at ``_variable_revision``.
        Rebuilt lazily by :meth:`variables` after instruction storage changes.
        Keeping gate references lets parameter checks see mutations made through
        a gate shared with another circuit or retained by the caller.
        """
        self._variable_revision = -1
        """Instruction revision used to build ``_variable_gates``.
        The initial value forces the first :meth:`variables` call to build it.
        """
        self._variable_parameters: Optional[tuple[Expr | float, ...]] = None
        """Parameter-value snapshot used to compute ``_variables``.
        Every :meth:`variables` call compares current gate parameters with this
        snapshot, because editing a parameter does not change the instruction
        revision. ``None`` forces the initial symbol extraction.
        """
        self._variables: set[Expr] = set()
        """Cached free symbols of ``_variable_parameters``.
        May be stale until :meth:`variables` checks the gates and their parameters.
        That method returns a copy so callers cannot modify the cached set.
        """
        self.noises: list[NoiseModel] = []
        """List of noise models attached to the circuit."""
        self._user_nb_cbits: Optional[int] = None
        self._nb_cbits: int

        self._user_nb_qubits: Optional[int] = None
        self._nb_qubits: int

        self.transpiled_circuit: dict[
            AvailableDevice,
            Union[
                braket_Circuit,
                cirq_Circuit,
                myQLM_Circuit,
                QuantumCircuit,
                tket_Circuit,
                MimiqCircuit,
            ],
        ] = {}
        """Provider circuits cached for each device to avoid translating and
        transpiling the same circuit again.
        """
        self._transpilation_templates = self.transpiled_circuit.copy()
        """Original provider circuits retained when a cached circuit is bound."""
        self._transpilation_key: Optional[ObjectKey] = None
        """Structural snapshot of the MPQP inputs used by provider caches."""
        self.transpiled_noise_model = None
        """A pre-transpiled noise model that skips repeated transpilation when
        running the circuit. Currently, it is only useful in Qiskit when working
        with a symbolic circuit that needs to be executed with different
        parameters."""

        self.input_g_phase: float = 0
        """Stores the global phase (angle) arising from the Qiskit conversion of
        :class:`~mpqp.core.instruction.gates.custom_gate.CustomGates` to 
        OpenQASM2. It is used to correct the global phase when the job type is 
        `STATE_VECTOR`, and when this circuit contains 
        :class:`~mpqp.core.instruction.gates.custom_gate.CustomGates`."""
        self._generated_g_phase: float = 0
        """Store the temporary global phase (angle) that cannot be preserved 
        when converting from MPQP to Cirq or QASM2. This value is reset to 0 
        each time the circuit is transpiled."""

        if nb_cbits is None:
            self._nb_cbits = 0
        else:
            self._user_nb_cbits = nb_cbits
        if isinstance(data, int):
            if data < 0:
                raise ValueError(
                    f"The data passed to QCircuit is a negative int ({data}), "
                    "this does not make sense."
                )
            self._user_nb_qubits = data
        else:
            if nb_qubits is None:
                if len(data) == 0:
                    self._nb_qubits = 0
                else:
                    connections: set[int] = set.union(
                        *(instruction.connections() for instruction in data)
                    )
                    self._nb_qubits = max(connections, default=-1) + 1
            else:
                if nb_qubits < 0:
                    raise ValueError(
                        "The number of qubits passed to QCircuit is negative "
                        f"({nb_qubits}), this does not make sense."
                    )
                self._user_nb_qubits = nb_qubits
            self.add(data)

    @property
    def instructions(self) -> list[Instruction]:
        """All instructions in circuit order, measurements included.

        A copy is returned so the circuit cannot be modified by mutating this
        list directly. Use :meth:`add` to add instructions to the circuit, and
        :attr:`measurements` to get only the measurements.
        """
        return self._instructions.copy()

    @property
    def measurements(self) -> list[Measure]:
        """Measurements in the circuit, ordered by their instruction index.

        A copy is returned so the circuit cannot be modified by mutating this
        list directly. Use :meth:`add` to add Measure to the circuit.
        """
        return [
            self._instructions[index] for index in self._measurement_indexes
        ]  # pyright: ignore[reportReturnType]

    def __eq__(self, value: object) -> bool:
        return isinstance(value, type(self)) and self.to_dict() == value.to_dict()

    def add(self, components: OneOrMany[Instruction | NoiseModel]):
        """Adds a ``component`` or a list of ``component`` at the end of the
        circuit.

        Args:
            components : Instruction(s) or noise model(s) to append to the
                circuit.

        Examples:
            >>> circuit = QCircuit(2)
            >>> circuit.add(X(0))
            >>> circuit.add([CNOT(0, 1), BasisMeasure(shots=100)])
            >>> circuit.pretty_print()  # doctest: +NORMALIZE_WHITESPACE
            QCircuit : Size (Qubits, Cbits) = (2, 2), Nb instructions = 3
                 ┌───┐     ┌─┐
            q_0: ┤ X ├──■──┤M├───
                 └───┘┌─┴─┐└╥┘┌─┐
            q_1: ─────┤ X ├─╫─┤M├
                      └───┘ ║ └╥┘
            c: 2/═══════════╩══╩═
                            0  1

            >>> circuit.add(Depolarizing(0.3, dimension=2, gates=[CNOT]))
            >>> circuit.add([Depolarizing(0.02, [0])])
            >>> circuit.pretty_print()  # doctest: +NORMALIZE_WHITESPACE
            QCircuit : Size (Qubits, Cbits) = (2, 2), Nb instructions = 3
            Depolarizing noise: for gate CNOT with probability 0.3 and dimension 2
            Depolarizing noise: on qubit 0 with probability 0.02
                 ┌───┐     ┌─┐
            q_0: ┤ X ├──■──┤M├───
                 └───┘┌─┴─┐└╥┘┌─┐
            q_1: ─────┤ X ├─╫─┤M├
                      └───┘ ║ └╥┘
            c: 2/═══════════╩══╩═
                            0  1

        """

        if not isinstance(components, (Instruction, NoiseModel)):
            for comp in components:
                self.add(comp)
            return

        if self._user_nb_qubits is not None:
            if any(conn >= self._user_nb_qubits for conn in components.connections()):
                component_type = (
                    "Instruction"
                    if isinstance(components, Instruction)
                    else "Noise model"
                )
                raise NumberQubitsError(
                    f"{component_type} {type(components)}'s connections "
                    f"({components.connections()}) are not compatible with circuit"
                    f" size ({self.nb_qubits})."
                )
        else:
            required_qubits = (
                0
                if components._dynamic  # pyright: ignore[reportPrivateUsage]
                else max(components.connections(), default=-1) + 1
            )
            if isinstance(components, NoiseModel) and (
                components._dynamic  # pyright: ignore[reportPrivateUsage]
                or len(components.targets) > 0
            ):
                required_qubits = max(required_qubits, components.min_nb_qubits)
            self._set_nb_qubits_dynamic(max(self.nb_qubits, required_qubits))

        if components._dynamic:  # pyright: ignore[reportPrivateUsage]
            components = self._update_targets_components(components)

        self._check_components_targets(components)
        if isinstance(components, BasisMeasure):
            if components.c_targets is None:
                components.c_targets = [
                    self.nb_cbits + i for i in range(len(components.targets))
                ]
            self._update_cbits(
                max(components.c_targets) + 1 if len(components.c_targets) != 0 else 0
            )

        if isinstance(components, NoiseModel):
            self.noises.append(components)
        else:
            self._instructions.append(components)
            self._instruction_revision.value += 1
            instruction_index = len(self._instructions) - 1
            if isinstance(components, Measure):
                self._measurement_indexes.append(instruction_index)

        self._invalidate_transpilation()

    def pop(self, index: int = -1, recompute_dimensions: bool = True) -> Instruction:
        """Remove and return the instruction at ``index`` (the last one by
        default).

        Unlike :meth:`remove`, which looks for an instruction equal to the one
        given, this targets a position in :attr:`instructions`. It is useful
        when several equal instructions are present in the circuit.

        Dynamically sized circuits retain enough qubits for the remaining
        instructions and noise models. Explicitly set register sizes are
        preserved.

        Args:
            index: Position of the instruction in :attr:`instructions`.
                Negative indexes are supported.
            recompute_dimensions: Whether to shrink the dynamically sized
                registers to what the remaining components need. This walks
                the whole circuit, so set it to ``False`` when popping many
                instructions in a loop: the registers then keep their current
                size until the next removal made with ``True``.

        Returns:
            The removed instruction.

        Raises:
            IndexError: If the circuit is empty or ``index`` is out of range.

        Examples:
            >>> circuit = QCircuit([H(0), X(1), H(0), BasisMeasure([0, 1])])
            >>> circuit.pop(2)
            H(0)
            >>> circuit.instructions
            [H(0), X(1), BasisMeasure([0, 1])]
            >>> circuit.pop()
            BasisMeasure([0, 1])
            >>> circuit.instructions
            [H(0), X(1)]
            >>> circuit.pop(recompute_dimensions=False)
            X(1)
            >>> circuit.nb_qubits
            2
            >>> circuit.pop()
            H(0)
            >>> circuit.nb_qubits
            0
        """
        normalized_index = index if index >= 0 else len(self._instructions) + index
        instruction = self._instructions.pop(index)
        self._instruction_revision.value += 1
        self._measurement_indexes = [
            (
                measurement_index - 1
                if measurement_index > normalized_index
                else measurement_index
            )
            for measurement_index in self._measurement_indexes
            if measurement_index != normalized_index
        ]
        if recompute_dimensions:
            self._recompute_dynamic_dimensions()
        self._invalidate_transpilation()
        return instruction

    def remove(self, instructions: OneOrMany[Instruction]) -> None:
        """Remove one or several instructions from the circuit.

        When several equal instructions are present, only the first matching
        instruction is removed for each instruction provided.

        Dynamically sized circuits retain enough qubits for the remaining
        instructions and noise models. Explicitly set register sizes are
        preserved.

        Args:
            instructions: Instruction(s) to remove from the circuit.

        Raises:
            ValueError: If an instruction is not present in the circuit.

        See Also:
            :meth:`pop` to remove an instruction by its index.

        Examples:
            >>> circuit = QCircuit([X(0), H(1), CNOT(0, 1)])
            >>> circuit.remove(H(1))
            >>> circuit.instructions
            [X(0), CNOT(0, 1)]
            >>> circuit.remove([X(0), CNOT(0, 1)])
            >>> circuit.instructions
            []
        """
        if isinstance(instructions, Instruction):
            index = self._instructions.index(instructions)
            self.pop(index)
            return

        try:
            for instruction in instructions:
                index = self._instructions.index(instruction)
                self.pop(index, recompute_dimensions=False)
        finally:
            self._recompute_dynamic_dimensions()

    def _insert_instruction(self, index: int, instruction: Instruction) -> None:
        """Insert an instruction while keeping instruction storage encapsulated."""
        if isinstance(instruction, Measure):
            raise ValueError("Measurements cannot be inserted among instructions.")

        self.add(instruction)
        inserted_instruction = self.pop(recompute_dimensions=False)
        normalized_index = (
            min(index, len(self._instructions))
            if index >= 0
            else max(0, len(self._instructions) + index)
        )
        self._measurement_indexes = [
            (
                measurement_index + 1
                if measurement_index >= normalized_index
                else measurement_index
            )
            for measurement_index in self._measurement_indexes
        ]
        self._instructions.insert(index, inserted_instruction)
        self._instruction_revision.value += 1

    def _recompute_dynamic_dimensions(self) -> None:
        """Recompute dimensions that were not explicitly set by the user."""
        if self._user_nb_qubits is None:
            static_components = [
                component
                for component in [*self._instructions, *self.noises]
                if not component._dynamic  # pyright: ignore[reportPrivateUsage]
            ]
            connections = {
                connection
                for component in static_components
                for connection in component.connections()
            }
            min_noise_qubits = max(
                (noise.min_nb_qubits for noise in self.noises), default=0
            )
            self._set_nb_qubits_dynamic(
                max(max(connections, default=-1) + 1, min_noise_qubits)
            )

        if self._user_nb_cbits is None:
            classical_targets = {
                target
                for measurement in self.measurements
                if isinstance(measurement, BasisMeasure)
                and measurement.c_targets is not None
                for target in measurement.c_targets
            }
            self._nb_cbits = max(classical_targets, default=-1) + 1

    def _check_components_targets(self, components: Instruction | NoiseModel):
        if isinstance(components, BasisMeasure):
            if self.noises and len(components.targets) != self.nb_qubits:
                raise ValueError(
                    "In noisy circuits, BasisMeasure must span all qubits in the circuit."
                )
        if isinstance(components, NoiseModel):
            if (
                isinstance(components, DimensionalNoiseModel)
                and 0 < len(components.targets) < components.dimension
            ):
                raise ValueError(
                    f"Number of target qubits {len(components.targets)} should be higher than "
                    f"the dimension {components.dimension}."
                )
            if any(len(meas.targets) != self.nb_qubits for meas in self.measurements):
                raise ValueError(
                    "In noisy circuits, BasisMeasure must span all qubits in the circuit."
                )

    def _update_cbits(self, cbits: int):
        if self._user_nb_cbits is not None:
            if cbits > self._user_nb_cbits:
                raise ValueError(
                    f"nb_cbits in the circuit is static ({self._user_nb_cbits}), but the nb_cbits of the components overflow ({cbits})."
                )
        else:
            self._nb_cbits = max(self.nb_cbits, cbits)

    def _update_targets_components(self, component: Instruction | NoiseModel):
        """Update the targets of the component with the number of qubits in the circuit.

        Args:
            component: Instruction or NoiseModel for which we want to update the `targets` attribute.

        Raises:
            ValueError: If the number of target qubits for a NoiseModel is
                smaller than its dimension, or if BasisMeasure does not span
                all qubits in a noisy circuit.

        Examples:
            >>> circuit = QCircuit(2)
            >>> depolarization = Depolarizing(0.01)
            >>> basis_measure = BasisMeasure()
            >>> print(depolarization.targets)
            []
            >>> print(circuit._update_targets_components(depolarization).targets)
            [0, 1]
            >>> print(basis_measure.targets)
            []
            >>> print(circuit._update_targets_components(basis_measure).targets)
            [0, 1]
            >>> circuit.nb_qubits = 3
            >>> print(circuit._update_targets_components(depolarization).targets)
            [0, 1, 2]
            >>> print(circuit._update_targets_components(basis_measure).targets)
            [0, 1, 2]

        """
        targets = list(range(self.nb_qubits))

        component.targets = targets
        self._check_components_targets(component)

        if isinstance(component, Barrier):
            component.size = self.nb_qubits
            component.targets = list(range(self.nb_qubits))
        elif isinstance(component, DimensionalNoiseModel):
            component.check_dimension()
        elif isinstance(component, BasisMeasure):
            from mpqp.core.instruction.measurement.basis import VariableSizeBasis

            if not isinstance(component.basis, VariableSizeBasis):
                raise ValueError(
                    "A `BasisMeasure` with a non variable sized basis cannot be"
                    " dynamic."
                )

            component.basis.set_size(self.nb_qubits)

            unique_cbits = set()
            for instruction in self.measurements:
                if instruction != component and isinstance(instruction, BasisMeasure):
                    if instruction.c_targets:
                        unique_cbits.update(instruction.c_targets)
            c_targets: list[int] = []
            i = 0
            for _ in range(len(component.targets)):
                while i in unique_cbits:
                    warn(
                        "Dynamic measurements don't play well with static measurements: "
                        "order of classic bits might be unexpected"
                    )
                    i += 1
                c_targets.append(i)
                i += 1
            component.c_targets = c_targets

            self._update_cbits(
                max(max(c_targets, default=0) + 1, max(unique_cbits, default=0) + 1)
            )
        return component

    @property
    def nb_qubits(self) -> int:
        """Number of qubits of the circuit."""
        return self._nb_qubits if self._user_nb_qubits is None else self._user_nb_qubits

    @property
    def nb_cbits(self) -> int:
        """Number of cbits of the circuit."""
        return self._nb_cbits if self._user_nb_cbits is None else self._user_nb_cbits

    @nb_qubits.setter
    def nb_qubits(self, nb_qubits: int):
        if self._user_nb_qubits is None or self._user_nb_qubits != nb_qubits:
            self._user_nb_qubits = nb_qubits
            self._set_nb_qubits_dynamic(nb_qubits)

    @nb_cbits.setter
    def nb_cbits(self, nb_cbits: int):
        if self._user_nb_cbits is None or self._user_nb_cbits != nb_cbits:
            for measure in self.measurements:
                if (
                    isinstance(measure, BasisMeasure)
                    and measure.c_targets is not None
                    and any(target >= nb_cbits for target in measure.c_targets)
                ):
                    raise ValueError(
                        f"Targets of the measure {repr(measure)} are not "
                        "compatible with the classical bits register size "
                        f"requested {nb_cbits}."
                    )
            self._user_nb_cbits = nb_cbits
            self._invalidate_transpilation()

    def _set_nb_qubits_dynamic(self, nb_qubits: int):
        if not hasattr(self, "_nb_qubits") or nb_qubits != self._nb_qubits:
            self._invalidate_transpilation()
            self._nb_qubits = nb_qubits

            for instruction in self._instructions:
                if instruction._dynamic:  # pyright: ignore[reportPrivateUsage]
                    self._update_targets_components(instruction)
            # Noise validation requires measurements to already span the new width.
            for noise in self.noises:
                if noise._dynamic:  # pyright: ignore[reportPrivateUsage]
                    self._update_targets_components(noise)

    def append(self, other: QCircuit, qubits_offset: int = 0) -> None:
        """Appends the circuit at the end (right side) of this circuit, inplace.

        If the size of the ``other`` is smaller than this circuit,
        the parameter ``qubits_offset`` can be used to indicate at which qubit
        the ``other`` circuit must be added.

        This method can be shorthanded with the ``+=`` operator (while ``+``
        performs the same operation without the *inplace* factor.)

        Args:
            other: The circuit to append at the end of this circuit.
            qubits_offset: If the circuit in parameter is smaller, this
                parameter determines at which qubit (vertically) the circuit will
                be added.

        Raises:
            NumberQubitsError: If the circuit in parameter is larger than this
                circuit or if the ``qubits_offset`` is too big, such that the
                ``other`` circuit would "stick out".

        Examples:
            >>> c1 = QCircuit([CNOT(0,1),CNOT(1,2)])
            >>> c2 = QCircuit([X(1),CNOT(1,2)])
            >>> c1.append(c2)
            >>> print(c1)  # doctest: +NORMALIZE_WHITESPACE
            q_0: ──■─────────────────
                 ┌─┴─┐     ┌───┐
            q_1: ┤ X ├──■──┤ X ├──■──
                 └───┘┌─┴─┐└───┘┌─┴─┐
            q_2: ─────┤ X ├─────┤ X ├
                      └───┘     └───┘

            >>> c1 = QCircuit([CNOT(0,1),CNOT(1,2)])
            >>> c2 = QCircuit([X(1),CNOT(1,2)])
            >>> c1 += c2
            >>> print(c1)  # doctest: +NORMALIZE_WHITESPACE
            q_0: ──■─────────────────
                 ┌─┴─┐     ┌───┐
            q_1: ┤ X ├──■──┤ X ├──■──
                 └───┘┌─┴─┐└───┘┌─┴─┐
            q_2: ─────┤ X ├─────┤ X ├
                      └───┘     └───┘

            >>> c1 = QCircuit([CNOT(0,1),CNOT(1,2)])
            >>> c2 = QCircuit([X(1),CNOT(1,2)])
            >>> print(c1 + c2)  # doctest: +NORMALIZE_WHITESPACE
            q_0: ──■─────────────────
                 ┌─┴─┐     ┌───┐
            q_1: ┤ X ├──■──┤ X ├──■──
                 └───┘┌─┴─┐└───┘┌─┴─┐
            q_2: ─────┤ X ├─────┤ X ├
                      └───┘     └───┘

        """

        if self._user_nb_qubits is not None and self.nb_qubits < other.nb_qubits:
            raise NumberQubitsError(
                "Size of the circuit to be appended is greater than the size of"
                " this circuit"
            )
        if (
            self._user_nb_qubits is not None
            and qubits_offset + other.nb_qubits > self.nb_qubits
        ):
            raise NumberQubitsError(
                "Size of the circuit to be appended is too large given the"
                " index and the size of this circuit"
            )

        for inst in deepcopy(other._instructions):
            inst.targets = [qubit + qubits_offset for qubit in inst.targets]
            if isinstance(inst, ControlledGate):
                inst.controls = [qubit + qubits_offset for qubit in inst.controls]
            if isinstance(inst, BasisMeasure):
                if not inst._user_set_c_targets:  # pyright: ignore[reportPrivateUsage]
                    inst.c_targets = None

            self.add(inst)
        self.noises.extend(other.noises)
        if other.noises:
            self._invalidate_transpilation()

    def to_dict(self) -> dict[str, int | str | list[str] | float | None]:
        """
        Serialize the quantum circuit to a dictionary.
        Returns:
            dict: A dictionary representation of the circuit.
        """

        return {
            attr_name: getattr(self, attr_name)
            for attr_name in dir(self)
            if attr_name
            not in {
                '_nb_qubits',
                '_instruction_revision',
                '_variable_gates',
                '_variable_revision',
                '_variable_parameters',
                '_variables',
                'transpiled_circuit',
                '_transpilation_templates',
                '_transpilation_key',
                'transpiled_noise_model',
                '_generated_g_phase',
            }
            and not attr_name.startswith("__")
            and not callable(getattr(self, attr_name))
        }

    def __iadd__(self, other: QCircuit):
        self.append(other)
        return self

    def __add__(self, other: QCircuit) -> QCircuit:
        res = deepcopy(self)
        res += other
        return res

    def tensor(self, other: QCircuit) -> QCircuit:
        """Computes the tensor product of this circuit with that in parameter.

        In the circuit notation, the upper part of the output circuit will
        correspond to the first circuit, while the bottom part corresponds to that in parameter.

        This method can be shorthanded with the ``@`` operator.

        Args:
            other: QCircuit being the second operand of the tensor product with
                this circuit.

        Returns:
            The QCircuit resulting from the tensor product of this circuit with
            that in parameter.

        Args:
            other: QCircuit being the second operand of the tensor product with
                this circuit.

        Returns:
            The QCircuit resulting from the tensor product of this circuit with
            that in parameter.

        Examples:
            >>> c1 = QCircuit([CNOT(0,1),CNOT(1,2)])
            >>> c2 = QCircuit([X(1),CNOT(1,2)])
            >>> print(c1.tensor(c2))  # doctest: +NORMALIZE_WHITESPACE
            q_0: ──■───────
                 ┌─┴─┐
            q_1: ┤ X ├──■──
                 └───┘┌─┴─┐
            q_2: ─────┤ X ├
                      └───┘
            q_3: ──────────
                 ┌───┐
            q_4: ┤ X ├──■──
                 └───┘┌─┴─┐
            q_5: ─────┤ X ├
                      └───┘

            >>> c1 = QCircuit([CNOT(0,1),CNOT(1,2)])
            >>> c2 = QCircuit([X(1),CNOT(1,2)])
            >>> print(c1 @ c2)  # doctest: +NORMALIZE_WHITESPACE
            q_0: ──■───────
                 ┌─┴─┐
            q_1: ┤ X ├──■──
                 └───┘┌─┴─┐
            q_2: ─────┤ X ├
                      └───┘
            q_3: ──────────
                 ┌───┐
            q_4: ┤ X ├──■──
                 └───┘┌─┴─┐
            q_5: ─────┤ X ├
                      └───┘

        """
        res = deepcopy(self)
        if res._user_nb_qubits is not None and other._user_nb_qubits is not None:
            res.nb_qubits += other.nb_qubits
        else:
            res._set_nb_qubits_dynamic(res.nb_qubits + other.nb_qubits)
        res.append(other, qubits_offset=self.nb_qubits)
        return res

    def __matmul__(self, other: QCircuit) -> QCircuit:
        return self.tensor(other)

    def display(self, output: str = "mpl", warn: bool = True):
        r"""Displays the circuit in the desired output format.

        For now, this uses the qiskit circuit drawer, so all formats supported
        by qiskit are supported.
            
        Args:
            output: Format of the output, see
                `docs.quantum.ibm.com/build/circuit-visualization <https://docs.quantum.ibm.com/build/circuit-visualization#alternative-renderers>`_
                for more information.
            warn: Enable/Disable warnings for matplotlib figure. If `True` and we are not running headless 
                (i.e. on Linux with an unset DISPLAY), issue warning when called on a non-GUI backend.
        
        Examples:
            >>> theta = symbols("θ")
            >>> circ = QCircuit([P(theta, 0)])
            >>> circ.display("text")
               ┌──────┐
            q: ┤ P(θ) ├
               └──────┘
            >>> print(circ.display("latex_source"))  # doctest: +NORMALIZE_WHITESPACE
            \documentclass[border=2px]{standalone}
            \usepackage[braket, qm]{qcircuit}
            \usepackage{graphicx}
            \begin{document}
            \scalebox{1.0}{
            \Qcircuit @C=1.0em @R=0.2em @!R { \\
                \nghost{{q} :  } & \lstick{{q} :  } & \gate{\mathrm{P}\,(\mathrm{{\ensuremath{\theta}}})} & \qw & \qw\\
            \\ }}
            \end{document}

        """
        from matplotlib.figure import Figure
        from qiskit.visualization import circuit_drawer

        qc = self.to_other_language(language=Language.QISKIT)
        if TYPE_CHECKING:
            assert isinstance(qc, QuantumCircuit)
        fig = circuit_drawer(qc, output=output, style={"backgroundcolor": "#EEEEEE"})

        if isinstance(fig, Figure):
            fig.show(warn=warn)
        return fig

    def size(self) -> tuple[int, int]:
        """Provides the size of the circuit, in terms of the number of quantum and
        classical bits.

        Returns:
            A couple ``(q, c)`` of integers, with ``q`` the number of qubits,
            and ``c`` the number of cbits of this circuit.

        Examples:
            >>> c1 = QCircuit([CNOT(0,1),CNOT(1,2)])
            >>> c1.size()
            (3, 0)
            >>> c2 = QCircuit(3,nb_cbits=2)
            >>> c2.size()
            (3, 2)
            >>> c3 = QCircuit([CNOT(0,1),CNOT(1,2), BasisMeasure(shots=200)])
            >>> c3.size()
            (3, 3)

        """
        return self.nb_qubits, (self.nb_cbits or 0)

    def depth(self) -> int:
        """Computes the depth of the circuit.

        Returns:
            Depth of the circuit.

        Examples:
            >>> QCircuit([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1), X(2)]).depth()
            3
            >>> QCircuit([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1), Barrier(), X(2)]).depth()
            4

        """
        if len(self) == 0:
            return 0

        nb_qubits = self.nb_qubits
        layers = np.zeros((nb_qubits, self.count_gates()), dtype=bool)

        current_layer = 0
        last_barrier = 0
        for instr in self._instructions:
            if isinstance(instr, Measure):
                continue
            if isinstance(instr, Barrier):
                last_barrier = current_layer
                current_layer += 1
                continue
            conns = list(instr.connections())
            if any(layers[conns, current_layer]):
                current_layer += 1
            fitting_layer_index = current_layer
            for index in range(current_layer, last_barrier - 1, -1):
                if any(layers[conns, index]):
                    fitting_layer_index = index + 1
                    break
            layers[conns, fitting_layer_index] = [True] * len(conns)

        return current_layer + 1

    def __len__(self) -> int:
        """Returns the number of instructions added to this circuit.

        Returns:
            An integer representing the number of instructions in this circuit.

        Example:
            >>> c1 = QCircuit([CNOT(0,1), CNOT(1,2), X(1), CNOT(1,2)])
            >>> len(c1)
            4

        """
        return len(self._instructions)

    def is_equivalent(self, circuit: QCircuit) -> bool:
        """Whether the circuit in parameter is equivalent to this circuit, in
        terms of gates, but not measurements.

        Depending on the definition of the gates of the circuit, several methods
        could be used to do it in an optimized way.

        Args:
            circuit: The circuit for which we want to know if it is equivalent
                to this circuit.

        Returns:
            ``True`` if the circuit in parameter is equivalent to this circuit

        Example:
            >>> c1 = QCircuit([H(0), H(0)])
            >>> c2 = QCircuit([Rx(0, 0)])
            >>> c1.is_equivalent(c2)
            True

        3M-TODO: do we want to approximate ? Also take into account Noise
            in the equivalence verification
        """
        return matrix_eq(self.to_matrix(), circuit.to_matrix())

    def optimize(self, criteria: Optional[OneOrMany[str]] = None) -> QCircuit:
        """Optimize the circuit to satisfy some criteria (depth, number of
        qubits, gate restriction) in parameter.

        Args:
            criteria: String, or list of strings, regrouping the criteria of
            optimization of the circuit.

        Returns:
            the optimized QCircuit

        Examples:
            >>>
            >>>
            >>>

        # 6M-TODO implement, example and test
        """
        # ideas: a circuit can be optimized
        # - to reduce the depth of the circuit (combine gates, simplify some sequences)
        # - according to a given topology or qubits connectivity map
        # - to avoid the use of some gates (imperfect or more noisy)
        # - to avoid multi-qubit gates
        ...

    def to_matrix(self) -> npt.NDArray[np.complex128]:
        """Compute the unitary matrix associated to this circuit.

        Returns:
            a unitary matrix representing this circuit

        Examples:
            >>> c = QCircuit([H(0), CNOT(0,1)])
            >>> pprint(c.to_matrix())
            [[0.70711, 0      , 0.70711 , 0       ],
             [0      , 0.70711, 0       , 0.70711 ],
             [0      , 0.70711, 0       , -0.70711],
             [0.70711, 0      , -0.70711, 0       ]]

        """
        from qiskit.quantum_info.operators import Operator

        qiskit_circuit = self.to_other_language(Language.QISKIT).reverse_bits()
        if TYPE_CHECKING:
            assert isinstance(qiskit_circuit, QuantumCircuit)
        matrix = Operator.from_circuit(qiskit_circuit).to_matrix()
        if TYPE_CHECKING:
            assert isinstance(matrix, np.ndarray)
        return matrix

    def inverse(self) -> QCircuit:
        """Generate the inverse (dagger) of this circuit.

        Returns:
            The inverse circuit.

        Examples:
            >>> c1 = QCircuit([T(0), CZ(0,1), H(1), Ry(4.56, 1)])
            >>> print(c1)  # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐
            q_0: ┤ T ├─■──────────────────
                 └───┘ │ ┌───┐┌──────────┐
            q_1: ──────■─┤ H ├┤ Ry(4.56) ├
                         └───┘└──────────┘
            >>> print(c1.inverse())  # doctest: +NORMALIZE_WHITESPACE
                                      ┌────┐
            q_0: ───────────────────■─┤ T† ├
                 ┌───────────┐┌───┐ │ └────┘
            q_1: ┤ Ry(-4.56) ├┤ H ├─■───────
                 └───────────┘└───┘
             >>> c2 = QCircuit([T(0), CRk(2, 0, 1), Barrier(), H(1), Ry(4.56, 1)])
            >>> print(c2)  # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐          ░
            q_0: ┤ T ├─■────────░──────────────────
                 └───┘ │P(π/2)  ░ ┌───┐┌──────────┐
            q_1: ──────■────────░─┤ H ├┤ Ry(4.56) ├
                                ░ └───┘└──────────┘
            >>> print(c2.inverse())  # doctest: +NORMALIZE_WHITESPACE
                                    ░           ┌────┐
            q_0: ───────────────────░──■────────┤ T† ├
                 ┌───────────┐┌───┐ ░  │P(-π/2) └────┘
            q_1: ┤ Ry(-4.56) ├┤ H ├─░──■──────────────
                 └───────────┘└───┘ ░

        """
        dagger = self._clone_without(
            ["instructions", "measurements"],
            deep_copy=True,
        )

        for instr in reversed(self._instructions):
            if isinstance(instr, Gate):
                dagger.add(instr.inverse())
            elif not isinstance(instr, Measure):
                dagger.add(instr)
            else:
                warn(
                    f"{type(instr).__name__} is not invertible and has been added at the end of the circuit.",
                    NonReversibleWarning,
                )

        dagger.add(self.measurements)
        return dagger

    def to_gate(self) -> Gate:
        """Generate a gate from this entire circuit.

        Returns:
            A gate representing this circuit.

        Examples:
            >>> c = QCircuit([CNOT(0, 1), CNOT(1, 2), CNOT(0, 1), CNOT(2, 3)])
            >>> pprint(c.to_gate().definition.matrix) # doctest: +NORMALIZE_WHITESPACE
                [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]]

        """
        gate_def = self.to_matrix()
        return CustomGate(gate_def, list(range(self.nb_qubits)), label=self.label)

    @classmethod
    def initializer(cls, state: npt.NDArray[np.complex128]) -> QCircuit:
        """Initialize this circuit at a given state, given in parameter.
        This will imply adding gates at the beginning of the circuit.

        Args:
            state: StateVector modeling the state for initializing the circuit.

        Returns:
            A copy of the input circuit with additional instructions added
            before-hand to generate the right initial state.

        Examples:
            >>> qc = QCircuit.initializer(np.array([1, 0, 0 ,1])/np.sqrt(2))
            >>> print(qc)  # doctest: +SKIP
                   ┌────────────┐
            q_0: ──┤ U(π/2,0,0) ├────■──────────────────────────
                 ┌─┴────────────┴─┐┌─┴─┐┌──────────────────────┐
            q_1: ┤ U(0,-π/4,-π/4) ├┤ X ├┤ U(0,-6.8934,0.61023) ├
                 └────────────────┘└───┘└──────────────────────┘
            >>> pprint(run(qc, IBMDevice.AER_SIMULATOR_STATEVECTOR).amplitudes)
            [0.70711, 0, 0, 0.70711]
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import StatePreparation
        from qiskit.quantum_info import Statevector

        from mpqp.tools.circuit import replace_custom_gate
        from mpqp.tools.maths import normalize

        size = int(np.log2(len(state)))
        if 2**size != len(state):
            raise ValueError(f"Input state {state} should have a power of 2 size")

        qiskit_circuit = QuantumCircuit(size)
        qiskit_circuit.append(
            StatePreparation(Statevector(normalize(state))), range(size)
        )
        circ, phase = replace_custom_gate(qiskit_circuit, size, list(range(size)))
        cls = QCircuit.from_other_language(circ.reverse_bits())
        cls.input_g_phase = phase
        return cls

    def count_gates(self, gate: Optional[Type[Gate]] = None) -> int:
        """Returns the number of gates contained in the circuit. If a specific
        gate is given in the ``gate`` arg, it returns the number of occurrences
        of this gate.

        Args:
            gate: The gate whose occurrence we want to determine in this circuit.

        Returns:
            The number of gates (of a specific type) contained in the
            circuit.

        Examples:
            >>> circuit = QCircuit(
            ...     [X(0), Y(1), Z(2), CNOT(0, 1), SWAP(0, 1), CZ(1, 2), X(2), X(1), X(0)]
            ... )
            >>> circuit.count_gates()
            9
            >>> circuit.count_gates(X)
            4
            >>> circuit.count_gates(Ry)
            0

        """
        filter2 = Gate if gate is None else gate
        return len([inst for inst in self._instructions if isinstance(inst, filter2)])

    @property
    def breakpoints(self) -> list[Breakpoint]:
        """Returns the breakpoints of the circuit in order."""
        return [inst for inst in self._instructions if isinstance(inst, Breakpoint)]

    def _clone_without(
        self, exclude_attrs: Optional[list[str] | str] = None, deep_copy: bool = True
    ):
        """Creates a clone of the current QCircuit object, excluding specified attributes.

        Args:
            exclude_attrs : Attribute name(s) to exclude from the clone.
            deep_copy : If True, performs a deep copy of attribute values; otherwise, performs a shallow copy.

        Returns:
            A new QCircuit instance with all attributes copied except those specified in exclude_attrs.

        """
        if exclude_attrs is None:
            exclude_attrs = []
        if isinstance(exclude_attrs, str):
            exclude_attrs = [exclude_attrs]
        # Rebuild derived caches against the clone's own instruction objects.
        excluded_attrs = set(exclude_attrs) | {
            "_variable_gates",
            "_variable_revision",
            "_variable_parameters",
            "_variables",
        }
        if {"instructions", "measurements"} & excluded_attrs:
            excluded_attrs.update(
                {"_instructions", "_instruction_revision", "_measurement_indexes"}
            )
        if "transpiled_circuit" in excluded_attrs:
            excluded_attrs.update(
                {
                    "_transpilation_templates",
                    "transpiled_noise_model",
                    "_transpilation_key",
                }
            )
        new_obj = QCircuit()
        for attr, val in self.__dict__.items():
            if attr not in excluded_attrs:
                if attr == "_transpilation_key":
                    # Structural keys are immutable, even for deep clones.
                    setattr(new_obj, attr, val)
                elif deep_copy is True:
                    setattr(new_obj, attr, deepcopy(val))
                elif attr in (
                    "transpiled_circuit",
                    "_transpilation_templates",
                ):
                    setattr(new_obj, attr, val.copy())
                else:
                    setattr(new_obj, attr, val)
        return new_obj

    @property
    def gates(self) -> list[Gate]:
        """Returns a list of all gates in the circuit, ordered by their index.

        Returns:
            Ordered list of gates in the circuit.

        """
        gates: list[Gate] = []
        for g in self._instructions:
            if isinstance(g, Gate):
                gates.append(g)

        return gates

    def without_measurements(self, deep_copy: bool = True) -> QCircuit:
        """Provides a shallow copy of this circuit with all the measurements removed.

        Args:
            deep_copy : If True, performs a deep copy of attribute values; otherwise, performs a shallow copy.

        Returns:
            A QCircuit with all the measurements removed.

        Example:
            >>> circuit = QCircuit([X(0), CNOT(0, 1), BasisMeasure(shots=100)])
            >>> print(circuit)  # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐     ┌─┐
            q_0: ┤ X ├──■──┤M├───
                 └───┘┌─┴─┐└╥┘┌─┐
            q_1: ─────┤ X ├─╫─┤M├
                      └───┘ ║ └╥┘
            c: 2/═══════════╩══╩═
                            0  1
            >>> print(circuit.without_measurements())  # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐
            q_0: ┤ X ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘

        """
        excluded_attrs = ["instructions", "measurements", "_nb_cbits"]
        if self.measurements:
            excluded_attrs.append("transpiled_circuit")
        new_circuit = self._clone_without(excluded_attrs, deep_copy=deep_copy)
        instructions = self._non_measurement_instructions()
        new_circuit._instructions = (
            deepcopy(instructions) if deep_copy else instructions
        )

        return new_circuit

    def _non_measurement_instructions(self) -> list[Instruction]:
        """Return the instructions that are not measurements, in circuit order."""
        measurement_indexes = set(self._measurement_indexes)
        return [
            instruction
            for index, instruction in enumerate(self._instructions)
            if index not in measurement_indexes
        ]

    def with_measurement(self, deep_copy: bool = True) -> list[Instruction]:
        """Returns the instructions with the measurements added at the back.

        The non-measurement instructions and the measurements each keep their
        relative order. This is meant for languages that only support terminal
        measurements: a gate placed after a measurement on the same qubit is
        then applied before it. Use :attr:`instructions` to get all
        instructions in circuit order.

        Args:
            deep_copy: If True, returns a deep copy of the resulting list;
                otherwise, returns a shallow copy.

        Examples:
            >>> circuit = QCircuit([X(0), BasisMeasure([0], shots=100), H(0)])
            >>> circuit.instructions
            [X(0), BasisMeasure([0], shots=100), H(0)]
            >>> circuit.with_measurement()
            [X(0), H(0), BasisMeasure([0], shots=100)]
        """
        instructions = self._non_measurement_instructions() + self.measurements
        return deepcopy(instructions) if deep_copy else instructions

    def without_noises(self, deep_copy: bool = True) -> QCircuit:
        """Provides a shallow copy of this circuit with all the noise models removed.

        Args:
            deep_copy : If True, performs a deep copy of attribute values; otherwise, performs a shallow copy.

        Returns:
            A QCircuit with all the noise models removed.

        Example:
            >>> circuit = QCircuit(2)
            >>> circuit.add([CNOT(0, 1), Depolarizing(prob=0.4, targets=[0, 1]), BasisMeasure(shots=100)])
            >>> print(circuit)  # doctest: +NORMALIZE_WHITESPACE
                      ┌─┐
            q_0: ──■──┤M├───
                 ┌─┴─┐└╥┘┌─┐
            q_1: ┤ X ├─╫─┤M├
                 └───┘ ║ └╥┘
            c: 2/══════╩══╩═
                       0  1
            NoiseModel: Depolarizing(0.4, [0, 1])
            >>> print(circuit.without_noises())  # doctest: +NORMALIZE_WHITESPACE
                      ┌─┐
            q_0: ──■──┤M├───
                 ┌─┴─┐└╥┘┌─┐
            q_1: ┤ X ├─╫─┤M├
                 └───┘ ║ └╥┘
            c: 2/══════╩══╩═
                       0  1

        """
        excluded_attrs = ["noises"]
        if self.noises:
            excluded_attrs.append("transpiled_circuit")
        new_circuit = self._clone_without(excluded_attrs, deep_copy=deep_copy)
        return new_circuit

    @overload
    def to_other_language(
        self,
        language: Literal[Language.QASM2, Language.QASM3],
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> str: ...

    @overload
    def to_other_language(
        self,
        language: Literal[Language.CIRQ],
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> cirq_Circuit: ...

    @overload
    def to_other_language(
        self,
        language: Literal[Language.BRAKET],
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> braket_Circuit: ...
    @overload
    def to_other_language(
        self,
        language: Literal[Language.MY_QLM],
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> myQLM_Circuit: ...

    @overload
    def to_other_language(
        self,
        language: Literal[Language.QISKIT],
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> QuantumCircuit: ...
    @overload
    def to_other_language(
        self,
        language: Literal[Language.TKET],
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> tket_Circuit: ...
    @overload
    def to_other_language(
        self,
        language: Literal[Language.MIMIQ],
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> MimiqCircuit: ...

    @overload
    def to_other_language(
        self,
        language: Language,
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> (
        QuantumCircuit
        | myQLM_Circuit
        | braket_Circuit
        | cirq_Circuit
        | tket_Circuit
        | MimiqCircuit
        | str
    ): ...

    def to_other_language(
        self,
        language: Language = Language.QISKIT,
        skip_pre_measure: bool = False,
        skip_measurements: bool = False,
        printing: bool = False,
    ) -> (
        QuantumCircuit
        | myQLM_Circuit
        | braket_Circuit
        | cirq_Circuit
        | tket_Circuit
        | MimiqCircuit
        | str
    ):
        """Transforms this circuit into the corresponding circuit in the language
        specified in the ``language`` arg.

        Some measurements require some adaptation between the user defined
        circuit and the measure. For instance if the targets are not given in a
        contiguous ordered list or if the basis measurement is in a basis other
        than the computational basis. We automatically add this adaptation as an
        intermediate circuit called ``pre_measure``.

        By default, the circuit is translated to the corresponding
        ``QuantumCircuit`` in Qiskit since this is the interface we use to
        generate the OpenQASM code.

        In the future, we will generate the OpenQASM code on our own, and this
        method will be used only for complex objects that are not tractable with
        OpenQASM (like hybrid structures).

        Args:
            language: Enum representing the target language.
            skip_pre_measure: If true, the ``pre_measure`` will not be
                added to the output.
            skip_measurements: If true, the ``measurements`` will not be
                added to the output.
            printing: If ``True`` dummy gates will replace custom gates (because
                qiskit's ``Operators`` cannot have ``Parameters`` in their
                definition.)

        Returns:
            The corresponding circuit in the target language.

        Examples:
            >>> circuit = QCircuit([X(0), CNOT(0, 1)])
            >>> qc = circuit.to_other_language()
            >>> type(qc)
            <class 'qiskit.circuit.quantumcircuit.QuantumCircuit'>
            >>> circuit2 = QCircuit([H(0), CZ(0,1), Depolarizing(0.6, [0]), BasisMeasure()])
            >>> print(circuit2.to_other_language(Language.BRAKET))  # doctest: +NORMALIZE_WHITESPACE, +BRAKET
            T  : │         0         │         1         │
                  ┌───┐ ┌───────────┐       ┌───────────┐
            q0 : ─┤ H ├─┤ DEPO(0.6) ├───●───┤ DEPO(0.6) ├─
                  └───┘ └───────────┘   │   └───────────┘
                                      ┌─┴─┐
            q1 : ─────────────────────┤ Z ├───────────────
                                      └───┘
            T  : │         0         │         1         │
            >>> print(circuit2.to_other_language(Language.QASM2))  # doctest: +NORMALIZE_WHITESPACE
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[2];
            creg c[2];
            h q[0];
            cz q[0],q[1];
            measure q[0] -> c[0];
            measure q[1] -> c[1];
            >>> print(circuit2.to_other_language(Language.QASM3))  # doctest: +NORMALIZE_WHITESPACE
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            bit[2] c;
            h q[0];
            cz q[0],q[1];
            c[0] = measure q[0];
            c[1] = measure q[1];

        Note:
            Most providers take noise into account at the job level. A notable
            exception is Braket, where the noise is contained in the circuit
            object. For this reason, you will find the noise included in the Braket
            circuits.

        """
        self._generated_g_phase = 0
        if language == Language.QISKIT:
            from mpqp.translation.qiskit import mpqp_to_qiskit

            return mpqp_to_qiskit(self, skip_pre_measure, skip_measurements, printing)

        elif language == Language.MIMIQ:
            from mpqp.translation.mimiq import mpqp_to_mimiq

            return mpqp_to_mimiq(self, skip_pre_measure, skip_measurements)

        elif language == Language.MY_QLM:
            qasm2_code = self.to_other_language(
                Language.QASM2,
                skip_pre_measure=skip_pre_measure,
                skip_measurements=True,
            )
            from mpqp.translation.qasm.qasm_to_myqlm import qasm2_to_myqlm_Circuit

            myqlm_circuit = qasm2_to_myqlm_Circuit(qasm2_code)
            return myqlm_circuit

        elif language == Language.BRAKET:
            from mpqp.translation.braket import mpqp_to_braket

            return mpqp_to_braket(self, skip_pre_measure, skip_measurements)

        elif language == Language.CIRQ:
            from mpqp.translation.cirq import mpqp_to_cirq

            return mpqp_to_cirq(self, skip_pre_measure, skip_measurements)

        elif language == Language.QASM2:
            from mpqp.translation.qasm.mpqp_to_qasm import mpqp_to_qasm2

            qasm_str, gphase = mpqp_to_qasm2(
                self,
                skip_pre_measure=skip_pre_measure,
                skip_measurements=skip_measurements,
            )
            self._generated_g_phase = gphase
            return qasm_str
        elif language == Language.QASM3:
            qasm2_code = self.to_other_language(
                Language.QASM2,
                skip_pre_measure=skip_pre_measure,
                skip_measurements=skip_measurements,
            )
            from mpqp.translation.qasm.open_qasm_2_and_3 import open_qasm_2_to_3

            qasm3_code = open_qasm_2_to_3(qasm2_code, self._generated_g_phase)
            self._generated_g_phase = 0
            return qasm3_code
        elif language == Language.TKET:
            from mpqp.translation.tket import mpqp_to_tket

            return mpqp_to_tket(
                self,
                skip_pre_measure=skip_pre_measure,
                skip_measurements=skip_measurements,
            )
        else:
            raise NotImplementedError(f"Error: {language} is not supported")

    @overload
    def to_other_device(
        self,
        device: ATOSDevice,
        skip_pre_measure: bool = False,
        native_gate_set: bool = False,
        backend_sim: Optional["BackendV2"] = None,
    ) -> myQLM_Circuit: ...

    @overload
    def to_other_device(
        self,
        device: AWSDevice,
        skip_pre_measure: bool = False,
        native_gate_set: bool = False,
        backend_sim: Optional["BackendV2"] = None,
    ) -> braket_Circuit: ...

    @overload
    def to_other_device(
        self,
        device: GOOGLEDevice,
        skip_pre_measure: bool = False,
        native_gate_set: bool = False,
        backend_sim: Optional["BackendV2"] = None,
    ) -> cirq_Circuit: ...

    @overload
    def to_other_device(
        self,
        device: QUANTINUUMDevice,
        skip_pre_measure: bool = False,
        native_gate_set: bool = False,
        backend_sim: Optional["BackendV2"] = None,
    ) -> tket_Circuit: ...

    @overload
    def to_other_device(
        self,
        device: Union[IBMDevice, StaticIBMSimulatedDevice, AZUREDevice],
        skip_pre_measure: bool = False,
        native_gate_set: bool = False,
        backend_sim: Optional["BackendV2"] = None,
    ) -> QuantumCircuit: ...

    @overload
    def to_other_device(
        self,
        device: AvailableDevice,
        skip_pre_measure: bool = False,
        native_gate_set: bool = False,
        backend_sim: Optional["BackendV2"] = None,
    ) -> (
        QuantumCircuit | myQLM_Circuit | braket_Circuit | cirq_Circuit | tket_Circuit
    ): ...

    def to_other_device(
        self,
        device: AvailableDevice,
        skip_pre_measure: bool = False,
        native_gate_set: bool = False,
        backend_sim: Optional["BackendV2"] = None,
    ) -> QuantumCircuit | myQLM_Circuit | braket_Circuit | cirq_Circuit | tket_Circuit:
        """Transforms this circuit into the corresponding device specified
        in the ``device`` arg.

        Some measurements require some adaptation between the user defined
        circuit and the measure. For instance if the targets are not given in a
        contiguous ordered list or if the basis measurement is in a basis other
        than the computational basis. We automatically add this adaptation as an
        intermediate circuit called ``pre_measure``.

        Args:
            device: representing the target device.
            skip_pre_measure: If ``True``, the ``pre_measure`` circuit will not be
                added to the output.
            native_gate_set: If ``True``, checks if every gates in the circuits are natively supported by the device.
                For IBM's Stabilizer simulators this variable is defaulted to ``True`` since they only support a limited set of gates. For other devices, it is defaulted to ``False``.
            backend_sim: Qiskit backend used for transpilation. Remote execution
                passes its selected backend to avoid a second device lookup.

        Returns:
            The corresponding circuit in the target device.

        Examples:
            >>> circuit = QCircuit([H(0), BasisMeasure()])
            >>> qc = circuit.to_other_device(IBMDevice.AER_SIMULATOR)
            >>> type(qc)
            <class 'qiskit.circuit.quantumcircuit.QuantumCircuit'>
            >>> print(qc) # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐┌─┐
              q: ┤ H ├┤M├
                 └───┘└╥┘
            c: 1/══════╩═
                       0
            >>> print(circuit.to_other_device(IBMDevice.IBM_BRISBANE))  # doctest: +SKIP
            global phase: π/4
                               ┌─────────┐┌────┐┌─────────┐┌─┐
                      q_0 -> 0 ┤ Rz(π/2) ├┤ √X ├┤ Rz(π/2) ├┤M├
                               └─────────┘└────┘└─────────┘└╥┘
                ancilla_0 -> 1 ─────────────────────────────╫─ ...
                                                            ║
            ancilla_125 -> 126 ─────────────────────────────╫─
                                                            ║
                          c: 1/═════════════════════════════╩═
                                                            0

        Note:
            Most providers take noise into account at the job level. A notable
            exception is Braket, where the noise is contained in the circuit
            object. For this reason, you will find the noise included in the Braket
            circuits.

        """
        from mpqp.execution.devices import (
            ATOSDevice,
            AWSDevice,
            AZUREDevice,
            GOOGLEDevice,
            IBMDevice,
            QUANTINUUMDevice,
        )
        from mpqp.execution.providers.ibm import JobType
        from mpqp.execution.simulated_devices import (
            StaticIBMSimulatedDevice,
            _fake_backend_cache,  # pyright: ignore[reportPrivateUsage]
        )

        if isinstance(device, AZUREDevice):
            return self.to_other_device(
                IBMDevice.AER_SIMULATOR,
                skip_pre_measure=skip_pre_measure,
                native_gate_set=native_gate_set,
                backend_sim=backend_sim,
            )

        nb_meas = len(self.measurements)

        job_type = JobType.SAMPLE

        if nb_meas == 0:
            job_type = JobType.STATE_VECTOR
        elif nb_meas == 1:
            measurement = self.measurements[0]
            if isinstance(measurement, BasisMeasure):
                if measurement.shots <= 0:
                    job_type = JobType.STATE_VECTOR
                else:
                    job_type = JobType.SAMPLE
            elif isinstance(measurement, ExpectationMeasure):
                job_type = JobType.OBSERVABLE

        skip_measurements = False

        # Checks if all the gates or its direct decomposition are available on the device.
        from copy import deepcopy

        from mpqp.core.instruction.gates.gate_decomposition import (
            resolve_instructions,
        )

        translated_circuit = deepcopy(self)
        native_gates = device.compatible_gates(native_set=native_gate_set)

        if native_gates:
            measurement_indexes = set(translated_circuit._measurement_indexes)
            resolved_instructions: list[Instruction] = []
            resolved_measurement_indexes: list[int] = []

            for index, instruction in enumerate(translated_circuit._instructions):
                if index in measurement_indexes:
                    resolved_measurement_indexes.append(len(resolved_instructions))
                    resolved_instructions.append(instruction)
                else:
                    resolved_instructions.extend(
                        resolve_instructions([instruction], native_gates)
                    )

            translated_circuit._instructions = resolved_instructions
            translated_circuit._instruction_revision.value += 1
            translated_circuit._measurement_indexes = resolved_measurement_indexes

            unsupported_gates = [
                gate
                for gate in translated_circuit.gates
                if type(gate) not in native_gates
            ]
            if unsupported_gates:
                raise UnsupportedGateError(unsupported_gates[0], native_gates)

        if isinstance(device, (IBMDevice, StaticIBMSimulatedDevice)):
            if job_type == JobType.STATE_VECTOR:
                skip_measurements = True
            fake_backend = (
                _fake_backend_cache.get(device)
                if isinstance(device, StaticIBMSimulatedDevice)
                else None
            )
            if fake_backend is not None and fake_backend.num_qubits < self.nb_qubits:
                raise DeviceJobIncompatibleError(
                    f"Number of qubits of the circuit ({self.nb_qubits}) is higher "
                    f"than the one of the IBMSimulatedDevice ({fake_backend.num_qubits})."
                )
            from mpqp.translation.qiskit import mpqp_to_qiskit

            qiskit_circuit = mpqp_to_qiskit(
                translated_circuit, skip_pre_measure, skip_measurements
            )
            if TYPE_CHECKING:
                assert isinstance(qiskit_circuit, QuantumCircuit)

            if not device.is_remote():
                if len(self.measurements) == 1:
                    if job_type == JobType.SAMPLE:

                        if backend_sim is None:
                            if isinstance(device, StaticIBMSimulatedDevice):
                                if self.is_noisy:
                                    warn(
                                        "NoiseModel are ignored when running the circuit on a "
                                        "SimulatedDevice"
                                    )
                                    # 3M-TODO: handle case when we put NoiseModel + IBMSimulatedDevice
                                    # (grab qiskit NoiseModel from AerSimulator generated below, and add
                                    # to it directly)
                                backend_sim = device.to_noisy_simulator()
                            elif self.is_noisy:
                                from qiskit_aer import AerSimulator

                                if self.transpiled_noise_model is None:
                                    raise InstructionParsingError(
                                        "transpiled_noise_model is not initialized"
                                    )
                                backend_sim = AerSimulator(
                                    method=device.value,
                                    noise_model=self.transpiled_noise_model,
                                )
                            else:
                                from qiskit_aer import AerSimulator

                                backend_sim = AerSimulator(method=device.value)

                        from qiskit import transpile

                        noise_model = getattr(backend_sim.options, "noise_model", None)
                        try:
                            if len(self.noises) != 0 and noise_model is not None:
                                qiskit_circuit = transpile(
                                    qiskit_circuit,
                                    basis_gates=noise_model.basis_gates,
                                    optimization_level=0,
                                )
                            else:
                                qiskit_circuit = transpile(qiskit_circuit, backend_sim)

                        except Exception as e:
                            if (
                                'HighLevelSynthesis is unable to synthesize "measure"'
                                in str(e)
                            ):
                                # TODO: We use this workaround for old backend that do not support measure in their synthesis.
                                # ['FakeAlmadenV2','FakeArmonkV2','FakeBurlingtonV2','FakeCambridgeV2',
                                # 'FakeEssexV2','FakeJohannesburgV2','FakeLondonV2','FakePoughkeepsieV2',
                                # 'FakeRochesterV2','FakeSingaporeV2']

                                from qiskit import ClassicalRegister

                                qc = qiskit_circuit.remove_final_measurements(
                                    inplace=False
                                )
                                if TYPE_CHECKING:
                                    assert qc is not None
                                qc = transpile(qc, backend_sim)
                                if qiskit_circuit.num_clbits > 0:
                                    qc.add_register(
                                        ClassicalRegister(qiskit_circuit.num_clbits)
                                    )
                                for instr, qargs, cargs in qiskit_circuit.data:
                                    if instr.name == "measure":
                                        q_index = qiskit_circuit.find_bit(
                                            qargs[0]
                                        ).index
                                        c_index = qiskit_circuit.find_bit(
                                            cargs[0]
                                        ).index
                                        qc.measure(q_index, c_index)
                                qiskit_circuit = qc
                            else:
                                raise e

                    elif job_type == JobType.OBSERVABLE and fake_backend is not None:
                        from qiskit.transpiler.preset_passmanagers import (
                            generate_preset_pass_manager,
                        )

                        pm = generate_preset_pass_manager(
                            optimization_level=0, backend=fake_backend
                        )
                        qiskit_circuit = pm.run(qiskit_circuit)
            else:
                from qiskit.transpiler.preset_passmanagers import (
                    generate_preset_pass_manager,
                )

                from mpqp.execution.connection.ibm_connection import get_backend

                if TYPE_CHECKING:
                    assert isinstance(device, IBMDevice)

                backend = (
                    backend_sim if backend_sim is not None else get_backend(device)
                )
                pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
                qiskit_circuit = pm.run(qiskit_circuit)
            # TODO: removed with PR - Circuit Handling and PauliString Utilities #154
            if any(
                isinstance(gate, CustomControlledGate) for gate in self._instructions
            ):
                from qiskit import transpile

                if TYPE_CHECKING:
                    assert isinstance(qiskit_circuit, QuantumCircuit)
                qiskit_circuit = transpile(qiskit_circuit, backend_sim)
            return qiskit_circuit
        elif isinstance(device, GOOGLEDevice):
            from cirq.circuits.circuit import Circuit as CirqCircuit

            if job_type == JobType.STATE_VECTOR:
                skip_measurements = True

            cirq_circuit = self.to_other_language(
                Language.CIRQ, skip_pre_measure, skip_measurements
            )

            if TYPE_CHECKING:
                assert isinstance(cirq_circuit, CirqCircuit)

            if device.is_remote() and device.is_ionq():
                from cirq.devices.line_qubit import LineQubit
                from cirq.transformers.optimize_for_target_gateset import (
                    optimize_for_target_gateset,
                )
                from cirq_ionq.ionq_gateset import IonQTargetGateset

                cirq_circuit = optimize_for_target_gateset(
                    cirq_circuit, gateset=IonQTargetGateset()
                )
                cirq_circuit = cirq_circuit.transform_qubits(
                    {qb: LineQubit(i) for i, qb in enumerate(cirq_circuit.all_qubits())}
                )
            elif device.is_processor():
                from cirq.transformers.optimize_for_target_gateset import (
                    optimize_for_target_gateset,
                )
                from cirq.transformers.routing.route_circuit_cqc import RouteCQC
                from cirq.transformers.target_gatesets.sqrt_iswap_gateset import (
                    SqrtIswapTargetGateset,
                )
                from cirq_google.engine.virtual_engine_factory import (
                    create_device_from_processor_id,
                )

                from mpqp.translation.cirq import FinalQubitOrder

                cirq_device = create_device_from_processor_id(device.value)
                if cirq_device.metadata is None:
                    raise ValueError(
                        f"Device {device} does not have metadata for processor {device.value}"
                    )

                # For some processors, the circuits need to be optimized for the
                # architecture. This is done here.
                router = RouteCQC(cirq_device.metadata.nx_graph)
                route_circ, initial, final = router.route_circuit(cirq_circuit)
                order = FinalQubitOrder(
                    tuple(final[initial[q]] for q in sorted(initial))
                )
                cirq_circuit = optimize_for_target_gateset(
                    route_circ, gateset=SqrtIswapTargetGateset()
                )

                cirq_device.validate_circuit(cirq_circuit)
                cirq_circuit = cirq_circuit.with_tags(order)
            return cirq_circuit
        elif isinstance(device, AWSDevice):
            if job_type == JobType.STATE_VECTOR:
                skip_measurements = True

            aws_circuit = translated_circuit.to_other_language(
                Language.BRAKET,
                skip_pre_measure,
                skip_measurements,
            )

            return aws_circuit
        elif isinstance(device, ATOSDevice):
            circuit = self.to_other_language(
                Language.MY_QLM,
                skip_pre_measure,
                skip_measurements,
            )
            return circuit
        elif isinstance(device, QUANTINUUMDevice):
            if job_type == JobType.STATE_VECTOR:
                skip_measurements = True

            from mpqp.translation.tket import mpqp_to_tket

            return mpqp_to_tket(
                translated_circuit,
                skip_pre_measure=skip_pre_measure,
                skip_measurements=skip_measurements,
            )
        else:
            raise NotImplementedError(f"Error: {device} is not supported")

    @classmethod
    def from_other_language(
        cls,
        qcircuit: QuantumCircuit | cirq_Circuit | braket_Circuit | myQLM_Circuit | str,
    ) -> QCircuit:
        """Transforms a quantum circuit from an external representation (Qiskit, Cirq, Braket, MyQLM, QASM2 or QASM3) into
        the corresponding internal ``QCircuit`` format.

        Args:
            qcircuit: The input quantum circuit which can be one of the following types:
                - ``QuantumCircuit`` : A Qiskit QuantumCircuit object.
                - ``cirq_Circuit`` : A Cirq Circuit object.
                - ``braket_Circuit``: A Braket Circuit object.
                - ``myQLM_Circuit``: A MyQLM Circuit object.
                - ``str``: A string representing an OpenQASM 2.0 or OpenQASM3 circuit.

        Returns:
            The mpqp ``QCircuit`` corresponding to the external circuit in parameter.

        Raises:
            NotImplementedError: If the input circuit is from an other provider or a string but not in OpenQASM 2.0 or 3.0 format.

        Examples:
            >>> from qiskit.circuit import QuantumCircuit
            >>> qiskit_circuit = QuantumCircuit(2)
            >>> _ = qiskit_circuit.h(0)
            >>> _ = qiskit_circuit.cx(0, 1)
            >>> qcircuit1 = QCircuit.from_other_language(qiskit_circuit)
            >>> print(qcircuit1) # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘

            >>> import cirq # doctest: +CIRQ
            >>> q0, q1 = cirq.LineQubit.range(2) # doctest: +CIRQ
            >>> cirq_circuit = cirq.Circuit() # doctest: +CIRQ
            >>> cirq_circuit.append(cirq.H(q0)) # doctest: +CIRQ
            >>> cirq_circuit.append(cirq.CNOT(q0, q1)) # doctest: +CIRQ
            >>> qcircuit2 = QCircuit.from_other_language(cirq_circuit) # doctest: +CIRQ
            >>> print(qcircuit2) # doctest: +NORMALIZE_WHITESPACE, +CIRQ
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘

            >>> from braket.circuits import Circuit # doctest: +BRAKET
            >>> braket_circuit = Circuit().h(0).cnot(0, 1) # doctest: +BRAKET
            >>> qcircuit3 = QCircuit.from_other_language(braket_circuit) # doctest: +BRAKET
            >>> print(qcircuit3) # doctest: +NORMALIZE_WHITESPACE, +BRAKET
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘
            c: 2/══════════

            >>> from qat.lang.AQASM import Program, H, CNOT # doctest: +MYQLM
            >>> prog = Program() # doctest: +MYQLM
            >>> qbits = prog.qalloc(2) # doctest: +MYQLM
            >>> _ = H(qbits[0]) # doctest: +MYQLM
            >>> _ = CNOT(qbits[0], qbits[1]) # doctest: +MYQLM
            >>> myqlm_circuit = prog.to_circ() # doctest: +MYQLM
            >>> qcircuit4 = QCircuit.from_other_language(myqlm_circuit) # doctest: +MYQLM
            >>> print(qcircuit4) # doctest: +NORMALIZE_WHITESPACE, +MYQLM
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘

            >>> qasm2_code = '''
            ... OPENQASM 2.0;
            ... qreg q[2];
            ... h q[0];
            ... cx q[0], q[1];
            ... '''
            >>> qcircuit5 = QCircuit.from_other_language(qasm2_code)
            >>> print(qcircuit5) # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘
            >>> qasm3_code = '''
            ... OPENQASM 3.0;
            ... qubit[2] q;
            ... h q[0];
            ... cx q[0], q[1];
            ... '''
            >>> qcircuit6 = QCircuit.from_other_language(qasm3_code)
            >>> print(qcircuit6) # doctest: +NORMALIZE_WHITESPACE
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘
        """
        from mpqp.environment.var_cache import (
            _INSTALLED_MPQP_PROVIDERS,  # pyright: ignore[reportPrivateUsage]
        )
        from mpqp.environment.var_cache import (
            InstalledProviders,
        )

        if InstalledProviders.QISKIT in _INSTALLED_MPQP_PROVIDERS:
            from qiskit import QuantumCircuit

            from mpqp.translation.qiskit import qiskit_to_mpqp

            if isinstance(qcircuit, QuantumCircuit):
                return qiskit_to_mpqp(qcircuit)
        if InstalledProviders.CIRQ in _INSTALLED_MPQP_PROVIDERS:
            from cirq.circuits.circuit import Circuit as cirq_Circuit
            from cirq.circuits.moment import Moment

            from mpqp.translation import cirq_to_mpqp

            if isinstance(qcircuit, Moment | cirq_Circuit):
                return cirq_to_mpqp(qcircuit)

        if InstalledProviders.BRAKET in _INSTALLED_MPQP_PROVIDERS:
            from braket.circuits import Circuit as braket_Circuit

            from mpqp.translation.braket import braket_to_mpqp

            if isinstance(qcircuit, braket_Circuit):
                return braket_to_mpqp(qcircuit)

        if InstalledProviders.MY_QLM in _INSTALLED_MPQP_PROVIDERS:
            from qat.core.wrappers.circuit import Circuit as myQLM_Circuit

            if isinstance(qcircuit, myQLM_Circuit):
                from mpqp.translation.qasm.myqlm_to_mpqp import from_myqlm_to_mpqp

                return from_myqlm_to_mpqp(qcircuit)

        if isinstance(qcircuit, str):
            from mpqp.translation.qasm.qasm_to_mpqp import qasm2_parse

            for line in qcircuit.split('\n'):
                if not line.startswith("//") and line != '':
                    OPENQASM_VERSIONS = ("OPENQASM 2.0", "OPENQASM 3.0")
                    if not any(
                        line.startswith(version) for version in OPENQASM_VERSIONS
                    ):
                        raise NotImplementedError(
                            f"Error: only OpenQASM2 and OpenQASM3 are supported for qasm external description of the circuit"
                        )
                    elif line.startswith("OPENQASM 2.0"):
                        from mpqp.translation.qasm.qasm_to_mpqp import parse_qasm2_gates

                        qasm2_code, gphase = parse_qasm2_gates(qcircuit)
                        qc = qasm2_parse(qasm2_code)
                        qc.input_g_phase += gphase

                        return qc

                    elif line.startswith("OPENQASM 3.0"):
                        from mpqp.translation.qasm import open_qasm_3_to_2

                        qasm2_code = open_qasm_3_to_2(qcircuit)
                        qc = qasm2_parse(qasm2_code)

                        return qc
                    break
            return qasm2_parse(qcircuit)

        raise NotImplementedError(
            f"Error: {type(qcircuit)} is not supported, or sdk not installed."
        )

    @property
    def job_type(self) -> "JobType":
        """
        Returns the type of job associated with the circuit based on its measurements.
        """
        from mpqp.execution.job import JobType

        for measurement in self.measurements:
            if isinstance(measurement, BasisMeasure):
                if measurement.shots <= 0:
                    return JobType.STATE_VECTOR
                else:
                    return JobType.SAMPLE
            elif isinstance(measurement, ExpectationMeasure):
                return JobType.OBSERVABLE
        return JobType.STATE_VECTOR

    @property
    def is_noisy(self) -> bool:
        """
        Returns `True` if the circuit has any noise instructions, `False` otherwise.
        """
        return len(self.noises) > 0

    def subs(self, values: SubstitutionParameters) -> QCircuit:
        """Return a circuit with substituted parameters using SymPy.

        Args:
            values: Numeric or symbolic replacements keyed by expressions or names.

        Returns:
            The circuit with the replaced parameters.

        Examples:
            >>> theta, k = symbols("θ k")
            >>> c = QCircuit(
            ...     [Rx(theta, 0), CNOT(1,0), CNOT(1,2), X(2), Rk(2,1), H(0), CRk(k, 0, 1),
            ...      BasisMeasure(shots=1000)]
            ... )
            >>> print(c)  # doctest: +NORMALIZE_WHITESPACE
                 ┌───────┐┌───┐┌───┐                            ┌─┐
            q_0: ┤ Rx(θ) ├┤ X ├┤ H ├───────────■────────────────┤M├───
                 └───────┘└─┬─┘└───┘┌────────┐ │P(2**(1 - k)*π) └╥┘┌─┐
            q_1: ───────────■────■──┤ P(π/2) ├─■─────────────────╫─┤M├
                               ┌─┴─┐└─┬───┬──┘       ┌─┐         ║ └╥┘
            q_2: ──────────────┤ X ├──┤ X ├──────────┤M├─────────╫──╫─
                               └───┘  └───┘          └╥┘         ║  ║
            c: 3/═════════════════════════════════════╩══════════╩══╩═
                                                    2          0  1
            >>> print(c.subs({theta: np.pi, k: 1}))  # doctest: +NORMALIZE_WHITESPACE
                 ┌───────┐┌───┐┌───┐                 ┌─┐
            q_0: ┤ Rx(π) ├┤ X ├┤ H ├───────────■─────┤M├───
                 └───────┘└─┬─┘└───┘┌────────┐ │P(π) └╥┘┌─┐
            q_1: ───────────■────■──┤ P(π/2) ├─■──────╫─┤M├
                               ┌─┴─┐└─┬───┬──┘  ┌─┐   ║ └╥┘
            q_2: ──────────────┤ X ├──┤ X ├─────┤M├───╫──╫─
                               └───┘  └───┘     └╥┘   ║  ║
            c: 3/════════════════════════════════╩════╩══╩═
                                                 2    0  1

        """
        new_circuit = self._clone_without(["instructions", "transpiled_circuit"])
        new_circuit._instructions = [inst.subs(values) for inst in self._instructions]
        new_circuit._measurement_indexes = self._measurement_indexes.copy()
        new_circuit._instruction_revision.value += 1
        return new_circuit

    def pretty_print(self):
        """Provides a pretty print of the QCircuit.

        Examples:
            >>> c = QCircuit([H(0), CNOT(0,1)])
            >>> c.pretty_print()  # doctest: +NORMALIZE_WHITESPACE
            QCircuit : Size (Qubits, Cbits) = (2, 0), Nb instructions = 2
                 ┌───┐
            q_0: ┤ H ├──■──
                 └───┘┌─┴─┐
            q_1: ─────┤ X ├
                      └───┘

        """
        print(
            f"QCircuit {self.label or ''}: Size (Qubits, Cbits) = {self.size()},"
            f" Nb instructions = {len(self)}"
        )

        for noise in self.noises:
            print(noise.info())

        qiskit_circuit = self.to_other_language(Language.QISKIT)
        if TYPE_CHECKING:
            assert isinstance(qiskit_circuit, QuantumCircuit)
        print(qiskit_circuit.draw(output="text", fold=0))

    def __str__(self) -> str:
        qiskit_circ = self.to_other_language(Language.QISKIT, printing=True)
        if TYPE_CHECKING:
            from qiskit import QuantumCircuit

            assert isinstance(qiskit_circ, QuantumCircuit)
        output = str(qiskit_circ.draw(output="text", fold=0))
        if self.is_noisy:
            noises = "\n    ".join(str(noise) for noise in self.noises)
            output += f"\nNoiseModel:\n    {noises}"
        return output

    def __repr__(self) -> str:
        args = []
        components: list[Instruction | NoiseModel] = self._instructions + self.noises
        if len(components) != 0:
            args.append(f"[{', '.join(repr(component) for component in components)}]")
        if self._user_nb_qubits is not None:
            if len(components) == 0:
                args.append(f"{self.nb_qubits}")
            else:
                args.append(f"nb_qubits={self.nb_qubits}")
        if self._user_nb_cbits is not None:
            args.append(f"nb_cbits={self.nb_cbits}")
        if self.label is not None:
            args.append(f'label="{self.label}"')
        args_repr = ', '.join(args)

        return f'QCircuit({args_repr})'

    def _invalidate_transpilation(self) -> None:
        """Discard provider circuits and noise prepared for an earlier circuit."""
        self.transpiled_circuit.clear()
        self._transpilation_templates.clear()
        self._transpilation_key = None
        self.transpiled_noise_model = None

    def _validate_transpilation(self) -> None:
        """Detect edits to shared instructions, measurements and noise models."""
        from mpqp.core._keys import object_key

        if not self.transpiled_circuit:
            return
        try:
            key = object_key(self)
        except (TypeError, ValueError):
            # Objects without a structural key remain executable without caching.
            self._invalidate_transpilation()
            return
        if self._transpilation_key is not None and key != self._transpilation_key:
            self._invalidate_transpilation()
        self._transpilation_key = key

    def _transpilation_template_for_device(self, device: AvailableDevice):
        """Return the unbound provider circuit for parameter sweeps."""
        prepared = self.transpiled_for_device(device)
        return self._transpilation_templates.get(device, prepared)

    def _transpile_noisy_aer(
        self, device: IBMDevice, backend: Optional["AerSimulator"] = None
    ) -> tuple["QuantumCircuit", "AerSimulator"]:
        """Return the prepared circuit and a simulator with its noise model."""
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator

        from mpqp.execution.providers.ibm import generate_qiskit_noise_model

        self._validate_transpilation()
        prepared = self.transpiled_circuit.get(device)
        circuit = self
        if prepared is not None:
            noise_model = self.transpiled_noise_model
            if noise_model is None:
                raise InstructionParsingError(
                    "transpiled_noise_model is not initialized"
                )
        else:
            if any(
                isinstance(measurement, ExpectationMeasure)
                for measurement in self.measurements
            ):
                from mpqp.execution.runner import generate_job

                adjusted = generate_job(self, device).circuit
                assert isinstance(adjusted, QCircuit)
                circuit = adjusted
            noise_model, circuit = generate_qiskit_noise_model(circuit)

        if backend is None:
            backend = AerSimulator(method=device.value, noise_model=noise_model)
        else:
            backend.set_options(noise_model=noise_model)

        if prepared is None:
            prepared = circuit.to_other_device(device, backend_sim=backend)
            self.transpiled_circuit[device] = prepared
            self.transpiled_noise_model = noise_model
            self._validate_transpilation()
        assert isinstance(prepared, QuantumCircuit)
        return prepared, backend

    def transpiled_for_device(
        self,
        device: AvailableDevice,
        backend_sim: Optional["BackendV2"] = None,
        values: Optional[BindingParameters] = None,
    ):
        """Return the circuit prepared for ``device``, reusing it when available.

        Changes to the circuit's instructions, measurements or noise models
        discard previously prepared circuits, including direct bindings.
        Observable targets are prepared using the same convention as execution.
        A prepared observable circuit is executed directly; ``optim_diagonal``
        does not replace it with a newly translated sampling circuit.

        Args:
            device: Device for which the circuit is prepared.
            backend_sim: Optional Qiskit backend to use when preparing an
                uncached circuit. Existing cached circuits are returned unchanged.
            values: Optional parameter values applied to the original provider
                template without modifying the cached circuit or MPQP instructions.
                ``None`` returns the cached circuit, including any values previously
                set with :meth:`bind_parameters`.

        Returns:
            The provider-native circuit for the device, bound to ``values`` when
            supplied.
        """
        if values is not None:
            self.transpiled_for_device(device, backend_sim=backend_sim)
            return self._bound_transpiled_circuit(
                device, values, backend_sim=backend_sim
            )
        self._validate_transpilation()
        if device in self.transpiled_circuit:
            return self.transpiled_circuit[device]
        from mpqp.execution.devices import AWSDevice, IBMDevice

        if self.is_noisy and isinstance(device, IBMDevice) and not device.is_remote():
            return self._transpile_noisy_aer(device)[0]

        circuit = self
        has_observable = any(
            isinstance(measurement, ExpectationMeasure)
            for measurement in self.measurements
        )
        if has_observable:
            from mpqp.execution.runner import generate_job

            prepared_job = generate_job(self, device)
            assert isinstance(prepared_job.circuit, QCircuit)
            circuit = prepared_job.circuit

        self.transpiled_circuit[device] = circuit.to_other_device(
            device,
            skip_pre_measure=has_observable and isinstance(device, AWSDevice),
            backend_sim=backend_sim,
        )
        prepared = self.transpiled_circuit[device]
        self._validate_transpilation()
        return prepared

    def variables(self) -> set[Expr]:
        """Returns all the symbolic parameters involved in this circuit.

        The returned set reflects the current gate parameters, including changes
        made through a gate shared with another circuit.

        Returns:
            All the parameters of the circuit.

        Example:
            >>> circ = QCircuit([
            ...     Rx(theta, 0), CNOT(1,0), CNOT(1,2), X(2), Rk(2,1),
            ...     H(0), CRk(k, 0, 1), ExpectationMeasure(obs, [1])
            ... ])
            >>> circ.variables()  # doctest: +SKIP
            {θ, k}

        Note:
            Be careful when calling this in a loop, as it may be computationally
            expensive. Create a GitHub issue if you are bottlenecked by this
            function and see no way out of it.

        """
        from sympy import Expr

        if self._variable_revision != self._instruction_revision.value:
            self._variable_gates = [
                instruction
                for instruction in self._instructions
                if isinstance(instruction, ParametrizedGate)
            ]
            self._variable_revision = self._instruction_revision.value

        parameters = tuple(
            parameter for gate in self._variable_gates for parameter in gate.parameters
        )
        if parameters != self._variable_parameters:
            self._variables = {
                symbol
                for parameter in parameters
                if isinstance(parameter, Expr)
                for symbol in parameter.free_symbols
                if isinstance(symbol, Expr)
            }
            self._variable_parameters = parameters
        return self._variables.copy()

    def bind_parameters(
        self, device: AvailableDevice, values: BindingParameters
    ) -> None:
        """Bind values in the provider circuit cached for ``device``.

        The MPQP instructions are left unchanged. If no provider circuit is
        cached yet, it is prepared first. Each call replaces the previous
        binding with values applied to the original circuit, so the same
        circuit can be bound repeatedly to different values.

        A subsequent :func:`~mpqp.execution.runner.run` uses these values unless
        explicit values are supplied. A :class:`~mpqp.core.binding.CircuitBinding`
        uses the original symbolic template for its own parameter sets.

        Args:
            device: Device identifying the cached provider representation.
            values: Values indexed by MPQP expressions or parameter names.
        """
        self._transpilation_templates.setdefault(
            device, self.transpiled_for_device(device)
        )
        self.transpiled_circuit[device] = self._bound_transpiled_circuit(device, values)

    def _bound_transpiled_circuit(
        self,
        device: AvailableDevice,
        values: BindingParameters,
        backend_sim: Optional["BackendV2"] = None,
    ):
        """Bind a provider template without modifying it or the MPQP circuit."""
        from sympy import Expr, Symbol

        if any(not isinstance(key, (str, Symbol)) for key in values) or any(
            isinstance(value, Expr) and value.free_symbols for value in values.values()
        ):
            return self.subs(values).transpiled_for_device(
                device, backend_sim=backend_sim
            )

        transpiled = self._transpilation_template_for_device(device)

        param_values = {str(k): v for k, v in values.items()}

        from mpqp.execution.devices import (
            AWSDevice,
            AZUREDevice,
            IBMDevice,
            QUANTINUUMDevice,
        )
        from mpqp.execution.simulated_devices import StaticIBMSimulatedDevice

        if isinstance(device, (IBMDevice, StaticIBMSimulatedDevice, AZUREDevice)):
            from qiskit import QuantumCircuit

            assert isinstance(transpiled, QuantumCircuit)
            qiskit_param_map = {
                p: param_values[p.name]
                for p in transpiled.parameters
                if p.name in param_values
            }
            return (
                transpiled.assign_parameters(qiskit_param_map, inplace=False)
                if qiskit_param_map
                else transpiled
            )

        elif isinstance(device, AWSDevice):
            from braket.circuits import Circuit as braket_Circuit

            assert isinstance(transpiled, braket_Circuit)
            return transpiled.make_bound_circuit(
                param_values  # pyright: ignore[reportArgumentType]
            )

        elif isinstance(device, QUANTINUUMDevice):
            from pytket import Circuit as tket_Circuit

            assert isinstance(transpiled, tket_Circuit)
            from mpqp.translation.tket import bind_tket_parameters

            return bind_tket_parameters(
                transpiled,
                param_values,
            )
        else:
            return self.subs(values).transpiled_for_device(
                device, backend_sim=backend_sim
            )
