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
3. `bind()` requires agreement on which source satisfies each returned role.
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
treats angle as a separate dimension. Set `allowed=(...)` on a unit variable
to serialize a closed table of spellings, dimensions and scales. Include each
allowed spelling for powers as well as the base units. Compiling the table
uses Pint. Reading the exported table only needs the core package.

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
coordinate values. If `n` is unknown, `(n >= 4) & ap.Increasing(r.frequency)`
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
attribute roles. Loading rechecks the inert operation tags, operand types
and local references. Plans use `arraypact/plan/v1`.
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
