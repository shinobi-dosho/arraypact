"""Compile schema declarations and match them to one xarray Dataset or DataTree node."""

from .conversion import ConversionPlan, ConversionStep
from .declare import Array, ArrayOf, Axis, Dim, Key, Source, dataset
from .dtypes import DTypeExpr, DTypeRule, DTypeVar
from .matcher import DimRef, PackRef, SizeRef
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
    "ConversionPlan",
    "ConversionStep",
    "Coord",
    "DTypeExpr",
    "DTypeRelation",
    "DTypeRule",
    "DTypeVar",
    "Dim",
    "DimRef",
    "FromAttr",
    "Key",
    "Order",
    "PackRef",
    "Report",
    "Schema",
    "SizeRef",
    "Source",
    "Unit",
    "UnitExpr",
    "UnitRule",
    "UnitVar",
    "Values",
    "Var",
    "dataset",
)
