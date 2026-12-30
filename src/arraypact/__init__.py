"""Compile schema declarations and match them to one xarray Dataset or DataTree node."""

from .compatibility import Compatibility
from .conversion import ConversionPlan, ConversionStep
from .declare import Array, ArrayOf, Axis, Dim, Key, Source, dataset
from .dtypes import DTypeExpr, DTypeRule, DTypeVar
from .inference import Inference
from .matcher import DimRef, PackRef, SizeRef
from .metadata import ValueRule, ValueVar
from .predicates import (
    CeilDiv,
    Decreasing,
    DivisibleBy,
    Eq,
    ExactDiv,
    Expr,
    Increasing,
    OneOf,
    Refs,
)
from .relations import ArrayLink, DTypeRelation
from .roles import Attr, Bound, Coord, FromAttr, Report, Schema, Var
from .units import Unit, UnitExpr, UnitRule, UnitVar
from .values import Order, Values

__all__ = (
    "Array",
    "ArrayLink",
    "ArrayOf",
    "Attr",
    "Axis",
    "Bound",
    "CeilDiv",
    "Compatibility",
    "ConversionPlan",
    "ConversionStep",
    "Coord",
    "DTypeExpr",
    "DTypeRelation",
    "DTypeRule",
    "DTypeVar",
    "Decreasing",
    "Dim",
    "DimRef",
    "DivisibleBy",
    "Eq",
    "ExactDiv",
    "Expr",
    "FromAttr",
    "Increasing",
    "Inference",
    "Key",
    "OneOf",
    "Order",
    "PackRef",
    "Refs",
    "Report",
    "Schema",
    "SizeRef",
    "Source",
    "Unit",
    "UnitExpr",
    "UnitRule",
    "UnitVar",
    "ValueRule",
    "ValueVar",
    "Values",
    "Var",
    "dataset",
)
