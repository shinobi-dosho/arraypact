# Core API reference

Import these names from `ArrayPact`. Start with `dataset` for Python
declarations, `Schema.from_json` for a portable contract, and `Schema.match`
or `Schema.plan` to use the resulting schema.

## Author a schema

```{eval-rst}
.. autofunction:: ArrayPact.dataset

.. autoclass:: ArrayPact.Dim
   :members:

.. autoclass:: ArrayPact.Axis
   :members:

.. autoclass:: ArrayPact.Key

.. autoclass:: ArrayPact.Array
   :members:

.. autofunction:: ArrayPact.ArrayOf

.. autoclass:: ArrayPact.Values
   :members:

.. autoclass:: ArrayPact.DTypeVar
   :members:

.. autoclass:: ArrayPact.UnitVar
   :members:

.. autoclass:: ArrayPact.FromAttr
```

## Refine a contract

```{eval-rst}
.. autoclass:: ArrayPact.Refs
   :members:

.. autoclass:: ArrayPact.Expr
   :members:

.. autofunction:: ArrayPact.Eq
.. autofunction:: ArrayPact.OneOf
.. autofunction:: ArrayPact.CeilDiv
.. autofunction:: ArrayPact.ExactDiv
.. autofunction:: ArrayPact.DivisibleBy
.. autofunction:: ArrayPact.Increasing
.. autofunction:: ArrayPact.Decreasing

.. autoclass:: ArrayPact.Inference

.. autoclass:: ArrayPact.Compatibility
```

## Match and convert

```{eval-rst}
.. autoclass:: ArrayPact.Schema
   :members:

.. autoclass:: ArrayPact.Report
   :members:

.. autoclass:: ArrayPact.Bound
   :members:

.. autoclass:: ArrayPact.Unit
   :members:

.. autoclass:: ArrayPact.ConversionPlan
   :members:

.. autoclass:: ArrayPact.ConversionStep
   :members:
```

## Compiled declarations

```{eval-rst}
.. autoclass:: ArrayPact.Var

.. autoclass:: ArrayPact.Coord

.. autoclass:: ArrayPact.Attr

.. autoclass:: ArrayPact.DimRef

.. autoclass:: ArrayPact.PackRef

.. autoclass:: ArrayPact.SizeRef

.. autoclass:: ArrayPact.ArrayLink

.. autoclass:: ArrayPact.DTypeExpr

.. autoclass:: ArrayPact.DTypeRule

.. autoclass:: ArrayPact.UnitExpr

.. autoclass:: ArrayPact.UnitRule

.. autodata:: ArrayPact.DTypeRelation

.. autodata:: ArrayPact.Order

.. autodata:: ArrayPact.Source
```
