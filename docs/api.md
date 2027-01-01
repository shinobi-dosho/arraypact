# Core API reference

Use `import arraypact as ap`. Start with `ap.dataset` or `ap.table` for Python
declarations, or `ap.Schema.from_json` for a portable contract. Use
`ap.Schema.match` to check inputs or `ap.Schema.plan` to plan dataset conversions.

## Author a schema

```{eval-rst}
.. autofunction:: arraypact.dataset

.. autofunction:: arraypact.table

.. autoclass:: arraypact.Column

.. autoclass:: arraypact.Dim
   :members:

.. autoclass:: arraypact.CoordinateSystem
   :members:

.. autoclass:: arraypact.Grid

.. autoclass:: arraypact.Axis
   :members:

.. autoclass:: arraypact.Auxiliary

.. autoclass:: arraypact.Key

.. autoclass:: arraypact.ValueVar

.. autoclass:: arraypact.Array
   :members:

.. autofunction:: arraypact.ArrayOf

.. autoclass:: arraypact.Values
   :members:

.. autoclass:: arraypact.DTypeVar
   :members:

.. autoclass:: arraypact.UnitVar
   :members:

.. autoclass:: arraypact.FromAttr
```

## Refine a contract

```{eval-rst}
.. autoclass:: arraypact.Refs
   :members:

.. autoclass:: arraypact.Expr
   :members:

.. autofunction:: arraypact.Eq
.. autofunction:: arraypact.OneOf
.. autofunction:: arraypact.CeilDiv
.. autofunction:: arraypact.ExactDiv
.. autofunction:: arraypact.DivisibleBy
.. autofunction:: arraypact.Increasing
.. autofunction:: arraypact.Decreasing

.. autoclass:: arraypact.Inference

.. autoclass:: arraypact.Compatibility
```

## Combine contracts

```{eval-rst}
.. autofunction:: arraypact.bundle

.. autoclass:: arraypact.Bundle
   :members:

.. autofunction:: arraypact.Aligned

.. autofunction:: arraypact.Keyed

.. autoclass:: arraypact.BundleReport
   :members:

.. autoclass:: arraypact.BundleBound
```

## Match and convert

```{eval-rst}
.. autoclass:: arraypact.Schema
   :members:

.. autoclass:: arraypact.Report
   :members:

.. autoclass:: arraypact.Bound
   :members:

.. autoclass:: arraypact.GridPair

.. autoclass:: arraypact.GridView

.. autoclass:: arraypact.GridResult

.. autoclass:: arraypact.Unit
   :members:

.. autoclass:: arraypact.ConversionPlan
   :members:

.. autoclass:: arraypact.ConversionStep
   :members:
```

## Compiled declarations

```{eval-rst}
.. autoclass:: arraypact.Var

.. autoclass:: arraypact.Coord

.. autoclass:: arraypact.Attr

.. autoclass:: arraypact.ValueRule

.. autoclass:: arraypact.System

.. autoclass:: arraypact.DimRef

.. autoclass:: arraypact.PackRef

.. autoclass:: arraypact.SizeRef

.. autoclass:: arraypact.ArrayLink

.. autoclass:: arraypact.DTypeExpr

.. autoclass:: arraypact.DTypeRule

.. autoclass:: arraypact.UnitExpr

.. autoclass:: arraypact.UnitRule

.. autodata:: arraypact.DTypeRelation

.. autodata:: arraypact.Order

.. autodata:: arraypact.Source
```
