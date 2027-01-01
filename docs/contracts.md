# How contracts work

The examples below use `import arraypact as ap`.

## Declarations and matching

The `@ap.dataset` decorator compiles a class namespace into a frozen `ap.Schema`.
Each `ap.Dim` or `ap.Axis` instance has a fresh identity. Refer to the same
instance from all roles that share the axis. Use `ap.Dim(name="time", size=32)`
when a concrete name or length is part of the contract. Fixed lengths accept
nonnegative Python and NumPy integers, excluding booleans. An `ap.Axis` adds a
coordinate requirement and can also carry `ap.Values` checks.
`ap.Axis().on(dim)` attaches an auxiliary coordinate to a dimension already
declared in the class.

A data role's `source` can be a physical name, a tuple of allowed names, or a
`ap.FromAttr` path to a name in the dataset's attributes. A role with no source
selector searches compatible arrays in the node. Give roles more specific
selectors when several assignments fit or the dataset has many variables.
`ap.Schema.with_sources()` changes physical selectors while retaining shared
constraints.

1. `match(node)` inspects metadata and records viable bindings and diagnostics.
2. `check_coordinates()` reads the requested coordinate vectors and narrows the
   report by applying the declared value checks. It materializes each requested
   vector in memory. Payloads such as visibility samples remain unread.
3. `check_grids(compare)` requests reader evidence when several views must
   have matching grid mappings. Coordinate and grid checks can run in either
   order. Each returns a new report.
4. `bind()` requires agreement on which source satisfies each returned role.
   Inspect `explain()` when discovery leaves alternatives. `project()` limits
   the returned roles while retaining every obligation in the original schema.

One fully checked candidate makes `report.validation` valid. Suppose a
second candidate needs a coordinate read to confirm its frequency grid.
If both select the same data variable, `report.project("data").bind()`
can return that variable immediately. Resolving different grids still
requires `check_coordinates()`. When every candidate needs a check,
even a shared binding stays incomplete until one candidate passes.

The bound view exposes read-only mappings of logical dimensions, physical
sources, concrete unit spellings and symbolic dtype bindings. Its `sizes`
mapping contains observed lengths of the selected fixed axes by dimension
key and any shared `ap.SizeRef` key. Access a role by
subscript to obtain its xarray array or scalar attribute. Bound arrays may
share storage with the original node. Run a fresh match after editing the data.

Each related array owns a physical source. Within a connected family of
`ap.ArrayOf` declarations, every role needs a distinct variable. Use an ordinary
`ap.Array` with explicit axis symbols for reordered axes, independent roles or
intentional aliases. Shared axes describe stored dimensions with no implicit
averaging, broadcasting or reshape.

## Native tables

`@ap.table` compiles requirements for one already-open pandas DataFrame or
PyArrow Table. Use `ap.Column` for payload columns and `ap.Axis` for coordinate
columns on the implicit `row` dimension. Inspect its length with
`ap.Refs(schema).dim("row").size`. Source selectors, scalar keys, dtype
symbols and unit rules work as they do for dataset roles. Table contracts
have their own input model. Conversion plans apply to datasets.

Set `key=True` on one column to require unique, non-null row identifiers
of a single integer or text type. An empty column satisfies the key check.
The DataFrame index has no role in matching. Key checks run in
`check_coordinates()`; projecting away the key keeps its check pending.
Use pandas `StringDtype` and Arrow string types for portable `kinds="U"`.
A pandas object column can serve as a key with `kinds=""` or `kinds="O"`
when the explicit check verifies homogeneous integer or text identifiers.
In a bundle, a `Keyed` requirement can request that check for a column
without a table-wide `key=True` declaration.
Nullable primitive dtypes retain their logical kinds in metadata and native
columns retain their original nulls. Supported kinds include booleans,
integers, floats, strings, timezone-free timestamps and durations, plus
pandas NumPy complex columns. Unsupported types such as nested Arrow
columns can appear as extra fields. Each table needs unique column labels.

For pandas, set table attributes in `DataFrame.attrs` and supply per-column
attributes as a mapping under `DataFrame.attrs["columns"][column_name]`. For
PyArrow, use UTF-8 string metadata on the schema or the individual field.
Provide units and scientific reference frames explicitly. Match reports use
source paths such as `("columns", "centre")`. Bound columns are pandas
Series or PyArrow ChunkedArrays in the stored row order.

## Shared scalar metadata

Use `ap.Key` to require an attribute and `bind=` to relate its value to
other attributes. For example, a catalogue may record a frame once on the
dataset and again on each coordinate. Each location is required, and all
three values must agree.

```python
import arraypact as ap
import xarray as xr


@ap.dataset
class Catalogue:
    frame = ap.ValueVar(kind="celestial_frame", allowed=("ICRS", "FK5"))
    system = ap.Key("reference_frame", bind=frame)
    source = ap.Dim()
    ra = ap.Axis(source="ra", attrs=(ap.Key("frame", bind=frame),)).on(source)
    dec = ap.Axis(source="dec", attrs=(ap.Key("frame", bind=frame),)).on(source)


ds = xr.Dataset(
    coords={
        "ra": ("row", [12.5, 14.2], {"frame": "ICRS"}),
        "dec": ("row", [-30.0, -31.2], {"frame": "ICRS"}),
    },
    attrs={"reference_frame": "ICRS"},
)
view = Catalogue.match(ds).bind()
assert view.symbols["frame"] == view["system"] == view["ra.frame"] == "ICRS"
assert view.sources["dec.frame"] == ("coords", "dec", "attrs", "frame")

ds.dec.attrs["frame"] = "FK5"
assert Catalogue.match(ds).validation == "invalid"
```

A class-level `Key` reads dataset attributes. The `attrs=` argument on
`Axis`, `Array` and `ArrayOf` checks attributes of the selected coordinate or
data variable. Each related array declares its own keys. Matching reads no
coordinate or payload values for these checks. Each candidate and each call
to `match()` starts with fresh bindings. A projection exposes a symbol in the
read-only `Bound.symbols` mapping only if it includes a key binding that symbol.
Hidden keys still constrain the match.

The class field names the variable. For a declaration outside the class,
give it an explicit name such as `ap.ValueVar("frame", kind="celestial_frame")`.
Reuse the same object to share its value. The `kind` is a domain label for
compatibility checks. ArrayPact does not interpret frame names or transform
coordinates. Use `allowed=` for a closed vocabulary. Restrictions on a key
and its variable both apply, and incompatible restrictions on one symbol
fail at schema construction.

Bindings compare strings, booleans, integers and finite floats by type and
value. For example, `True`, `1` and `1.0` are distinct. Plain keys retain
their existing literal membership checks. For `feeds()`, two independent
attributes with the same allowed strings could still disagree. A shared
symbol or an identical fixed string on both attributes can prove equality.

## Coordinate systems

An `ap.CoordinateSystem` associates a tuple of input dimensions with named
coordinate components. The dimension count and the component count can
differ. The compiler stores this information in immutable `ap.System`
records on `Schema.systems`.

- `ap.Grid` supplies an ordered domain that can appear in an array shape.
  A string in `dims` introduces a fresh logical dimension. Pass existing
  dimension objects to reuse them. Use `ap.Dim(name=...)` for a required
  physical dimension name.
- `ap.Axis` is a one-dimensional grid and its own dimension. It requires
  a coordinate array. Its `source` may differ from the dimension name.
  Reuse the same axis object to share a dimension. A copy introduces a
  separate dimension symbol.
- `ap.Auxiliary` locates samples on existing dimensions. A pair of angles
  can describe one direction on the scalar domain `()`, or many directions
  on `(source,)`. A component with a fixed dimension name or size requires a
  single domain dimension with the same constraint, just as for `Axis.on()`.
  Index a multicomponent bound role by component to retrieve its arrays.

Component names participate in system comparisons even for a single
component. For example, `ap.Axis(components=("distance",))` cannot share
an axis with `ap.Axis(components=("time",))`.

```python
@ap.dataset
class Products:
    frame = ap.ValueVar(kind="celestial_frame", allowed=("ICRS",))
    reference = ap.Key("RADESYS", bind=frame)
    sky = ap.Grid(dims=("y", "x"), components=("longitude", "latitude"), frame=frame)
    channel = ap.Dim()
    restored = ap.Array((channel, sky), source="image")
    residual = ap.Array((channel, sky.y, sky.x), source="residual")
    mask = ap.ArrayOf(restored, shared_over=(channel,), source="mask", kinds="b")
```

Both array spellings associate their views with `sky`. The array keeps its
declared axes, so `dataclasses.replace(restored, source="other")` retains
the same grid. The mask inherits
that relationship because both sky dimensions survive. A row obtained by
omitting one of the sky dimensions loses the full-grid requirement. Two
different grids can share physical dimensions. Using bare dimensions in an
array declares only the shape relationship.

For a grid, a dataset-level key can bind `frame` as above. Without such a
key, the compiler requires the dataset attribute `frame`. Pass `frame_key=`
to specify the exact key to check. For an axis the attribute belongs to the
selected coordinate.

## Grid evidence

One view on a grid needs no pairwise comparison. With multiple views,
`report.pending_grids` lists the required pairs. A reader implements
`compare(pair)` and passes it to `report.check_grids(compare)`. Each
`ap.GridView` identifies the bundle member, node path, grid, role, selected
source, ordered physical dimensions and shape. The reader retains the
mapping from the selected view to the original pixels, including any
offsets, strides, reversals and transposes.

For a sky grid, compare corresponding pixel centres by spherical separation
in a common, verified frame. Use the whole domain in the declared order.
If a mapping depends on another axis, include that dependence in the proof
or report `unknown`. The reader can work in blocks and return a failure
as soon as it has a counterexample.

| Reader result | Consequence |
| --- | --- |
| `ap.GridResult("aligned", checked=n, maximum=delta, worst=index)` | Accept if coverage is complete and the maximum fits `pair.atol`. |
| `ap.GridResult("aligned", reason="identical pixel mapping")` | The reader attests a sufficient proof without enumerating centres. |
| `ap.GridResult("misaligned", reason="shifted crop")` | Reject each candidate that requires this pair. |
| `ap.GridResult("unknown", reason="mapping unavailable")` | Keep the obligation pending for another check. |

A partial count cannot establish agreement. One separation above tolerance
establishes a mismatch even with partial coverage. The caller is responsible
for the reader's evidence, including the meaning of a proof without a count.
`grid_results` retains each response. A shared exact grid has zero tolerance.
ArrayPact performs no reprojection, interpolation or frame transformation.

## Bundles of existing contracts

`ap.bundle(a=A, b=B)` retains both local scopes. Use `ap.Refs(bundle)` to
select member roles, system properties and scalar symbols. Subscript syntax
handles names that collide with methods, for example `refs["role"]`.
Give a value symbol a different name from a role or coordinate system in
the same member. An ambiguous reference such as `refs.a.frequency` raises
an error. A qualified property such as `refs.a.frequency.frame` still
selects the frame. The property names `unit`, `dtype` and `size` are reserved
for the native unit, data type and dimension length. Choose a distinct
logical name for custom metadata, even when the attribute key is `unit`.

`bundle.share(...)` links only the references in each named group.
Share a multicomponent system as a whole, for example `refs.a.positions`.
Individual components such as `refs.a["positions.ra"]` cannot serve as
standalone axes. When one member omits a property binding, the shared
context must compare the attribute that supplies that property. For
example, `apr.Frequency()` and `apr.Frequency(frame=apr.LSRK())` both
compare the `observer` attribute when sharing their channel centres.

`bundle.refine(ap.Eq(...))` can fix a shared value or length.
`ap.Aligned(..., atol=...)` compares a pair in its common unit. For axis
alignment and unit scaling, the axis and dtype restrictions together must
allow only real numeric kinds. Approximate agreement cannot establish an
equality shared by a third member.

Exact sharing compares stored coordinate values at their declared scales.
ArrayPact preserves differences that could disappear if both vectors were
rounded to a common floating-point representation. Use `Aligned` with an
explicit tolerance in the common unit when the inputs were rounded independently.
Time intervals and integer counts are distinct. A temporal comparison that
overflows its common unit rejects only that candidate.

`bundle.refine(ap.Keyed(left, right, by=(left_key, right_key)))` compares two
one-dimensional roles in distinct members by their row identifiers. Each
key is a distinct role on its local value axis. Domain lengths and coordinate
metadata can rule out a match immediately. The explicit coordinate check
requires unique, non-null identifiers and exact coverage on both sides,
then compares each pair of non-null values at the declared scales. The matched
objects keep their row order and layout. See the [cube and channel-noise
tutorial](tutorials/tables.md) for a mixed bundle.

Pass the opened object for each member's schema to `match()`: an xarray
Dataset or DataTree node, a pandas DataFrame, or a PyArrow Table. The matcher
retains only jointly possible bindings. For independent members with all
checks complete, two alternatives suffice to establish ambiguity. Restrict
selectors for large searches involving shared or pending checks.
`check_coordinates()` reads the selected vectors in native order. A keyed
check reads both the identifier and coordinate vectors and uses identifiers
to pair values for comparison. A unique proven combination yields a bound
view with `members` and `symbols`. A shared axis returns its native
coordinates in declaration order. See the [three-member example](tutorials/bundle.md).

## Dtypes and units

`ap.DTypeVar("T", kinds="c")` binds `T` to one concrete complex dtype, including
its precision and byte order. Reusing it in multiple roles requires the same
observed dtype. `T.real` requires the real component dtype. A related array
can instead use `dtype="same"` or `dtype="real"` to check its immediate
parent's observed dtype directly.

`ap.UnitVar("U")` reads the xarray `units` attribute. A direct use of `U` binds
dimension and scale, so equivalent spellings, such as `V` and `W/A`, agree.
`U.dimension` permits different scales of the same physical dimension.
`U**2` and `U**-2` can describe variance and inverse-variance units already
stored in a dataset. Unit bindings describe representations. Sample-level
relationships between signal, weights and RMS values belong in the consumer.

The optional Pint-backed `spectral-si/v1` profile admits a small vocabulary of
multiplicative units, prefixes, products, divisions and integer powers. It
treats angle as a separate dimension. Compiling a closed table uses Pint.
Reading the exported table only needs the core package.

(unit-prefixes)=
### Choosing a base unit and prefixes

Use `base` and `prefixes` to specify the exact scales a contract accepts.

```python
U = ap.UnitVar("U", base="V", prefixes=("u", "m", "", "k", "M"))
```

This accepts `uV`, `mV`, `V`, `kV` and `MV`. Prefixes are case-sensitive.
One megavolt (`MV`) equals one billion millivolts (`mV`). The supported
symbols are `p`, `n`, `u`, `µ`, `m`, `c`, `k`, `M`, `G` and `T`. Include `""`
for the unprefixed unit. With `base="V"` alone, only `V` is accepted.
For a compound spelling the prefix goes at the start, so `base="m/s"`
with `prefixes=("", "k")` accepts `m/s` and `km/s`.

Ask whether the two unit labels alone determine a constant scale factor.
One MHz always equals a million Hz. A frequency in MHz alone cannot tell
you a source's redshift or velocity.

| Stored quantities | One base with prefixes? | Why? |
| --- | --- | --- |
| Frequency in Hz, MHz and GHz | Yes | Each prefix scales Hz by a fixed factor. |
| Velocity in m/s and km/s | Yes | 1 km/s always equals 1,000 m/s. |
| Frequency, redshift and velocity on the same channels | No | They describe different quantities. Redshift is dimensionless. |
| A projected baseline in m and km | Yes | Both express length. |
| A projected baseline in m and wavelengths (λ) | No | The number of wavelengths depends on the observing frequency. |

See the radio examples for [spectral coordinates](radio.md#spectral-coordinates-and-unit-prefixes)
and [UVW in wavelengths](radio.md#uvw-in-metres-and-wavelengths).

#### Exact spellings and shared scales

The voltage example accepts `uV` but excludes the equivalent spelling
`µV` because only `"u"` was listed. For irregular spellings use
`ap.UnitVar("U", allowed=("V", "W/A"))`. Supply either `allowed` or
`base` with optional `prefixes`. Omitting both keeps the vocabulary open.

Listing `mV` and `V` allows either to bind `U`. Once the signal binds `U`
to `mV`, another role using `U` must also have that scale. A role using
`U.dimension` may supply `V`. Matching leaves the stored values unchanged.
To rescale them, request a [conversion plan](#conversion-plans) and apply it.

#### Powers describe related roles

Declare the base and prefixes once. The compiler includes the powers
that the roles use, even when a powered role appears first.

```python
@ap.dataset
class Measurements:
    U = ap.UnitVar("U", base="V", prefixes=("m", ""))
    row = ap.Dim()
    signal = ap.Array((row,), "f", source="signal", units=U)
    variance = ap.ArrayOf(signal, source="variance", units=U**2)
    weight = ap.ArrayOf(signal, source="weight", units=U**-2)
```

The three roles share one table containing `mV`, `V`, `mV**2`, `V**2`,
`mV**-2` and `V**-2`. A direct `U` can bind any entry in that table.
Related roles constrain which bindings work together. If the signal binds
`U` to `mV`, the variance must use `mV**2` and the weight must use `mV**-2`.
With an explicit `allowed` tuple, include all powered spellings yourself.

The power applies to the scale too. One `mV**2` equals one millionth of
a `V**2`. A conversion plan can rescale an existing variance. Computing
the variance from samples is a separate scientific operation.

## Refinement and symbolic expressions

`r = ap.Refs(schema)` gives a local view of logical names. Use `r.signal.dtype`,
`r.frequency.size` or `r.dim("channel").size`. A role's size is defined for
one fixed axis. Use `r.role(name)` for names that collide with methods.
Use the same view for both operands of an expression. New schemas loaded
from JSON have independent scopes.

`schema.refine(*predicates)` returns a frozen schema with every new predicate
required on the **same candidate** as the original declarations. The original
schema stays unchanged. The compiler rejects type errors and size conflicts
it can prove. More involved contradictions can remain for inference or matching.

| Requirement | Example |
| --- | --- |
| Half-open interval | `(n >= 4) & (n < 64)` |
| Alternative shapes | `ap.Eq(n, 1) \| ((n >= 64) & ap.DivisibleBy(n, 8))` |
| Finite lengths | `ap.OneOf(n, (1, 2, 4))` |
| Retain, discard or forbid a short group | `ap.CeilDiv(n, 8)`, `n // 8`, `ap.ExactDiv(n, 8)` |
| Rectangular row count | `ap.Eq(rows, times * baselines)` |
| Dtype projection | `ap.Eq(r.sigma.dtype, r.signal.dtype.real)` |
| Inverse variance unit | `ap.Eq(r.weight.unit, r.signal.unit ** -2)` |
| Scale-independent units | `ap.Eq(r.a.unit.dimension, r.b.unit.dimension)` |
| Strict coordinate order | `ap.Increasing(r.frequency)` or `ap.Decreasing(r.frequency)` |

Python equality compares expression structure. Use `ap.Eq` to build a predicate
and parenthesize comparisons before combining them with `&` or `|`. An
expression cannot be used as a Python truth value. Integer arithmetic uses
exact addition, subtraction and multiplication, including signed intermediate
results. All divisors are positive integer literals. An inexact `ap.ExactDiv`
fails the comparison containing it, even inside a product with zero.
The same rule applies when a dtype has no NumPy real component.
Other alternatives can still succeed.

Unit operands need a unit declaration. The original vocabulary, dimension
and scale rules apply. Ordering needs a one-dimensional coordinate with
declared real numeric kinds. Only `check_coordinates()` reads its values.
Projection retains hidden obligations. Conversion plans evaluate constraints
on the requested representation and keep coordinate checks pending.

### Inference and compatibility

The [channel example](tutorials/refinement.md) uses
`schema.infer(n, given={edges: 5})`. The result projects the integer
constraints onto the requested axis lengths. `witnesses` contains at most
two distinct tuples in argument order. `unique` means all solutions agree on
that tuple, `multiple` means two solutions disagree, and `impossible` means
there is no solution. `unknown` preserves uncertainty when the search budget
is exhausted, even if one solution has been found.

Propagation uses shared dimensions and sizes, declared lengths, coordinate
cardinalities and integer predicates. For fixed-rank arrays, roles that
select the same array by name or by the same `ap.FromAttr` path share lengths
at corresponding positions. If two roles require opposite strict orders on
the same coordinate, only a single element can satisfy both.

A disjunction involving metadata or coordinate values stays with the
matcher. Inference does not check the
existence of the physical roles, their values or the contents of a grid.
An inferred length can reject incompatible metadata. A required length
that Dask has yet to determine remains pending.

`producer.feeds(consumer)` checks directed acceptance at corresponding
locations. Roles correspond by logical name unless overridden with
`roles={"consumer_name": "producer_name"}`. This mapping preserves physical
selectors. The check assumes the producer's guarantees hold and does not
promise unique discovery on the actual node.

| Status | Meaning |
| --- | --- |
| `guaranteed` | The aligned requirements follow from the producer. |
| `disjoint` | A required property conflicts with the producer. |
| `conditional` | The aligned size constraints admit both passing and failing assignments. |
| `unknown` | The supported proofs cannot settle acceptance. Inspect `reason`. |

Both methods operate without a dataset. They use bounds, divisibility,
finite choices and a bounded search (default 256 states per search).
Compatibility can return `unknown` for dynamic selectors, variadic axes,
unmapped requirements or differing metadata relations. It also reports
`unknown` when two members of an `ap.ArrayOf` family are pinned to the same
source, since no producer can satisfy that selection. Always match
unverified input data before using it.

## Conversion plans

Pass explicit target `dtypes` and `units` to `ap.Schema.plan()`. A plan requires
one metadata interpretation and keeps strict requirements for untargeted
symbols. It records the source names, shape, axes, observed and target
representations, and scale factors. `plan.steps` lists the changes.
`plan.pending_coordinates` lists checks deferred until the consumer reads
coordinate values. `plan.pending_grids` names the grids that still need
reader evidence. Match the converted view and discharge both sets of checks
before binding. If `n` is unknown, `(n >= 4) & ap.Increasing(r.frequency)`
blocks planning because the length is required even if the coordinate passes.
With `(n >= 4) | ap.Increasing(r.frequency)`, the coordinate alone can satisfy
the requirement and planning can proceed with that check pending.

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

`ap.Schema.to_json()` writes declarations as data and `ap.Schema.from_json()`
reads them without the original authoring module. Wire tags are lowercase
`arraypact/v1` through `arraypact/v4` for structural rules, unit variables,
related arrays and symbolic dtypes. Schemas with predicates use
`arraypact/v5`. Schemas with bound metadata use `arraypact/v6`, with each
symbol defined once in `value_variables` and referenced by name from its
attribute roles. Schemas with coordinate systems use `arraypact/v7`, including
the comparison rules, coordinate roles and grid membership. The most recent
required format takes precedence. Loading rechecks the inert operation tags,
operand types and local references. Plans use `arraypact/plan/v1`.
`ap.Bundle.to_json()` and `ap.Bundle.from_json()` use `arraypact/bundle/v1`
with embedded member schemas and explicit sharing paths. Reader callbacks and
runtime evidence stay outside these documents.
The reader also accepts the legacy `xrroles/v1` through `xrroles/v4` schema tags.
Older documents retain the constraints they originally encoded.

Run the portable consumer with the core package to match the exported radio
and generic examples and replay the committed plan.

```bash
uv run --locked --no-default-groups python examples/portable.py
```

Regenerate the nine tracked JSON artifacts from their declarations with
`uv run --locked python -m examples.export`. This command uses both workspace
packages and the `units` extra.
