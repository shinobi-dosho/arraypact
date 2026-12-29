# How contracts work

## Declarations and matching

The `@dataset` decorator compiles a class namespace into a frozen `Schema`.
Each `Dim` or `Axis` instance has a fresh identity. Refer to the same instance
from all roles that share the axis. Use `Dim(name="time", size=32)` when a
concrete name or length is part of the contract. An `Axis` adds a coordinate
requirement and can also carry `Values` checks. `Axis.on(dim)` attaches an
auxiliary coordinate to a dimension already declared in the class.

A data role's `source` can be a physical name, a tuple of allowed names, or a
`FromAttr` path to a name in the dataset's attributes. A role with no source
selector searches compatible arrays in the node. Give roles more specific
selectors when several assignments fit or the dataset has many variables.
`Schema.with_sources()` changes physical selectors while retaining shared
constraints.

1. `match(node)` inspects metadata and records viable bindings and diagnostics.
2. `check_coordinates()` reads the requested coordinate vectors and narrows the
   report by applying the declared value checks. It materializes each requested
   vector in memory. Payloads such as visibility samples remain unread.
3. `bind()` requires agreement on which source satisfies each returned role.
   Inspect `explain()` when discovery leaves alternatives. `project()` limits
   the returned roles while retaining every obligation in the original schema.

The bound view exposes read-only mappings of logical dimensions, physical
sources, concrete unit spellings and symbolic dtype bindings. Access a role by
subscript to obtain its xarray array or scalar attribute. Bound arrays may
share storage with the original node. Run a fresh match after editing the data.

Each related array owns a physical source. Within a connected family of
`ArrayOf` declarations, every role needs a distinct variable. Use an ordinary
`Array` with explicit axis symbols for reordered axes, independent roles or
intentional aliases. Shared axes describe stored dimensions with no implicit
averaging, broadcasting or reshape.

## Dtypes and units

A `DTypeVar("T", kinds="c")` binds one concrete complex dtype, including its
precision and byte order. Reusing it in multiple roles requires the same
observed dtype. `T.real` requires the real component dtype. A related array
can instead use `dtype="same"` or `dtype="real"` to check its immediate
parent's observed dtype directly.

`UnitVar("U")` reads the xarray `units` attribute. A direct use of `U` binds
dimension and scale, so equivalent spellings, such as `V` and `W/A`, agree.
`U.dimension` permits different scales of the same physical dimension.
`U**2` and `U**-2` can describe variance and inverse-variance units already
stored in a dataset. Unit bindings describe representations. Sample-level
relationships between signal, weights and RMS values belong in the consumer.

The optional Pint-backed `spectral-si/v1` profile admits a small vocabulary of
multiplicative units, prefixes, products, divisions and integer powers. It
treats angle as a separate dimension. Set `allowed=(...)` on a unit variable
to serialize a closed table of spellings, dimensions and scales. Include each
allowed spelling for powers as well as the base units. Compiling the table
uses Pint. Reading the exported table only needs the core package.

## Conversion plans

Pass explicit target `dtypes` and `units` to `Schema.plan()`. A plan requires
one metadata interpretation and keeps strict requirements for untargeted
symbols. It records the source names, shape, axes, observed and target
representations, and scale factors. `plan.steps` lists the changes.
`plan.pending_coordinates` lists checks deferred until the consumer reads
coordinate values.

The default cast requires a NumPy safe cast within the same dtype kind.
`casting="same_kind"` opts into narrowing within a kind and marks narrowing
steps. Unit rescaling supports floating-point and complex arrays and can
round, overflow or underflow independently of the cast policy. Conversion is
limited to multiplicative scales and numeric casts. Unit offsets, new
coordinates, interpolation and reference-frame transforms belong in producer
or consumer code.

Apply a plan explicitly to get a detached Dataset. NumPy conversion runs on
application and Dask conversion builds a lazy graph. Unchanged arrays may
share storage with the input. Changed variables retain their attributes with
updated unit labels, and their storage encodings are cleared to avoid reusing
packed representations. Review producer-supplied value-dependent metadata
such as valid ranges when changing numeric representations.

JSON replay rebuilds the plan against the supplied node and checks that it
matches the saved description. A dataset with matching metadata can contain
different values. Ordinary dimension and auxiliary coordinates are supported.
Compound and custom indexes need conversion outside ArrayPact.

## Portable documents

`Schema.to_json()` writes declarations as data and `Schema.from_json()` reads
them without the original authoring module. Wire tags are lowercase
`arraypact/v1` through `arraypact/v4`, covering structural rules, unit
variables, related arrays and symbolic dtypes. Plans use `arraypact/plan/v1`.
The reader also accepts the corresponding supported legacy `xrroles/` tags.
Older documents retain the constraints they originally encoded.

Run the portable consumer with the core package to match the exported radio
and generic examples and replay the committed plan.

```bash
uv run --locked --no-default-groups python examples/portable.py
```

Regenerate the nine tracked JSON artifacts from their declarations with
`uv run --locked python -m examples.export`. This command uses both workspace
packages and the `units` extra.
