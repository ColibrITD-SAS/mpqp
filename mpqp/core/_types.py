"""Shared type aliases for MPQP core objects."""

from numbers import Complex
from typing import Mapping, Union

from sympy import Expr, Symbol

BindingParameters = Union[
    Mapping[str, Complex | float],
    Mapping[Expr, Complex | float],
    Mapping[Expr | str, Complex | float],
]
"""Parameter values keyed by symbolic expressions or parameter names."""

SubstitutionValue = Expr | Complex | float
SubstitutionParameters = Union[
    Mapping[str, SubstitutionValue],
    Mapping[Symbol, SubstitutionValue],
    Mapping[Expr, SubstitutionValue],
    Mapping[Expr | str, SubstitutionValue],
]
"""Numeric or symbolic replacements for circuit parameters."""
