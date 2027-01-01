"""Plan explicit symbol substitutions against metadata, then apply to a fresh Dataset."""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from numbers import Integral

import numpy as np
import xarray as xr

from .dtypes import real_dtype
from .roles import Schema, Var
from .units import Unit, UnitRule, _power_spelling


def _numeric(value):
    if not isinstance(value, (str, type, np.dtype)):
        raise TypeError("a dtype target must be a NumPy dtype, type or name")
    try:
        dt = np.dtype(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported dtype target {value!r}") from exc
    if dt.kind not in "biufc" or dt.metadata or dt.fields or dt.subdtype:
        raise ValueError("conversion targets must be plain numeric or boolean dtypes")
    return dt


def _unit_target(rule: UnitRule, text: str) -> Unit:
    """Select the requested base unit raised to this role's declared power."""
    base = rule.read(text)
    if rule.power == 1:
        return base
    spelling = _power_spelling(text, rule.power)
    expected = Unit(
        spelling, tuple((k, n * rule.power) for k, n in base.dimension), base.scale**rule.power
    )
    if rule.table:
        candidates = [
            u for u in rule.table if u.dimension == expected.dimension and u.scale == expected.scale
        ]
        if len(candidates) == 1:
            return candidates[0]
    actual = rule.read(spelling)
    if actual != expected:
        raise ValueError(f"inconsistent unit target {spelling!r}")
    return actual


@dataclass(frozen=True, slots=True)
class ConversionStep:
    """One variable, including preconditions. Identity entries are omitted by plan.steps."""

    roles: tuple[str, ...]
    source: str
    coordinate: bool
    dims: tuple[str, ...]
    shape: tuple[int | None, ...]
    input_dtype: str
    output_dtype: str
    input_unit: str | None
    output_unit: str | None
    factor: float

    @property
    def changed(self) -> bool:
        return self.input_dtype != self.output_dtype or self.input_unit != self.output_unit

    @property
    def narrowing(self) -> bool:
        return self.input_dtype != self.output_dtype and not np.can_cast(
            self.input_dtype, self.output_dtype, casting="safe"
        )

    def explain(self) -> str:
        pieces = []
        if self.input_dtype != self.output_dtype:
            pieces.append(f"{np.dtype(self.input_dtype)} → {np.dtype(self.output_dtype)}")
        if self.input_unit != self.output_unit:
            pieces.append(f"{self.input_unit} → {self.output_unit} (×{self.factor!r})")
        if self.narrowing:
            pieces.append("narrowing")
        return f"{self.source}   " + "   ".join(pieces)

    def transform(self, var: xr.Variable) -> xr.Variable:
        """Cast before scaling when widening and round to the result dtype last."""
        data = var.data
        result_dtype = np.dtype(self.output_dtype)
        if self.factor != 1.0:
            work = np.result_type(var.dtype, result_dtype, np.float64)
            if data.dtype != work:
                data = data.astype(work)
            data = data * self.factor
        if data.dtype != result_dtype:
            data = data.astype(result_dtype)
        attrs = dict(var.attrs)
        if self.output_unit is not None:
            attrs["units"] = self.output_unit
        # Encoding can refer to a previous storage dtype or scale. The consumer
        # chooses the encoding of the changed data when writing a new store.
        return xr.Variable(var.dims, data, attrs=attrs)


def _options(values, symbols, kind):
    if values is None:
        return {}
    if not isinstance(values, Mapping) or not all(isinstance(k, str) for k in values):
        raise TypeError(f"{kind} targets must map symbol names to values")
    if extra := values.keys() - symbols:
        raise ValueError(f"unknown {kind} symbols {sorted(extra)}")
    return dict(values)


class _Targets:
    """Expand symbolic targets once. Selected sources are still candidate-local."""

    def __init__(self, schema, dtypes, units, casting):
        if casting not in ("safe", "same_kind"):
            raise ValueError("casting must be 'safe' or 'same_kind'")
        self.casting = casting
        arrays = [r for r in schema.roles if isinstance(r, Var)]
        type_names = {s.dtype.symbol for s in arrays if s.dtype}
        unit_names = {s.units.symbol for s in arrays if s.units}
        types = _options(dtypes, type_names, "dtype")
        types = {k: _numeric(v) for k, v in types.items()}
        units = _options(units, unit_names, "unit")
        if any(not isinstance(v, str) or not v for v in units.values()):
            raise ValueError("unit targets must be nonempty spellings")
        self.dtype_request = tuple(sorted((k, v.str) for k, v in types.items()))
        self.unit_request = tuple(sorted(units.items()))
        self.dtypes, self.units = {}, {}
        followers = {}
        for spec in arrays:
            if spec.dtype and spec.dtype.symbol in types:
                self.dtypes[spec.role] = spec.dtype.resolve(types[spec.dtype.symbol])
            if spec.units and spec.units.symbol in units:
                self.units[spec.role] = _unit_target(spec.units, units[spec.units.symbol])
            if spec.of and spec.of.dtype:
                followers.setdefault(spec.of.parent, []).append(spec)
        # Parent and child need not be declared in topological order.
        pending = list(self.dtypes)
        while pending:
            role = pending.pop()
            for child in followers.get(role, ()):
                target = self.dtypes[role]
                self.dtypes[child.role] = real_dtype(target) if child.of.dtype == "real" else target
                pending.append(child.role)

    def describe(self, arrays, ds, locations):
        """Check every proposed conversion on this branch and coalesce shared sources."""
        from dataclasses import replace

        by_source = {}
        for spec in arrays:
            space, name = locations[spec.role]
            var = ds.variables[name]
            src = var.dtype
            dst = self.dtypes.get(spec.role, src)
            if dst != src:
                if src.kind != dst.kind:
                    raise ValueError(
                        f"{spec.role} ({name}): kind change {src} → {dst} is not supported"
                    )
                if not np.can_cast(src, dst, casting=self.casting):
                    raise ValueError(
                        f"{spec.role} ({name}): {src} → {dst} fails {self.casting} casting"
                    )
            text = var.attrs.get("units")
            before = after = str(text) if isinstance(text, str) else None
            factor = 1.0
            if spec.role in self.units:
                target = self.units[spec.role]
                try:
                    factor = spec.units.read(text).factor_to(target)
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"{spec.role} ({name}): {exc}") from exc
                after = target.spelling
                if factor != 1.0 and src.kind not in "fc":
                    raise ValueError(
                        f"{spec.role} ({name}): rescaling requires float or complex data"
                    )
            step = ConversionStep(
                (spec.role,),
                name,
                space == "coords",
                tuple(var.dims),
                tuple(int(n) if isinstance(n, Integral) else None for n in var.shape),
                src.str,
                dst.str,
                before,
                after,
                factor,
            )
            if step.changed and name in ds.xindexes:
                index = ds.xindexes[name]
                if (
                    type(index).__name__ != "PandasIndex"
                    or sum(item is index for item in ds.xindexes.values()) != 1
                ):
                    raise ValueError(
                        f"{name}: conversion of a compound or custom index is unsupported"
                    )
            if name in by_source:
                existing = by_source[name]
                if existing != replace(step, roles=existing.roles):
                    raise ValueError(f"conflicting conversion targets for shared source {name!r}")
                step = replace(existing, roles=(*existing.roles, spec.role))
            by_source[name] = step
        return tuple(by_source.values())


@dataclass(frozen=True, slots=True)
class ConversionPlan:
    """An immutable plan with metadata and no attached Dataset, arrays or callbacks."""

    schema: Schema = field(repr=False)
    path: str
    dtypes: tuple[tuple[str, str], ...]
    units: tuple[tuple[str, str], ...]
    casting: str
    variables: tuple[ConversionStep, ...]
    pending_coordinates: tuple[str, ...]

    @property
    def pending_grids(self) -> tuple[str, ...]:
        """Grid relationships still needing reader evidence on the converted view."""
        return tuple(
            system.name
            for system in self.schema.systems
            if system.external
            and sum(bool(set(step.roles).intersection(system.members)) for step in self.variables)
            > 1
        )

    @property
    def steps(self):
        return tuple(s for s in self.variables if s.changed)

    def explain(self) -> str:
        lines = [f"{self.path}   {len(self.steps)} changes   casting={self.casting}"]
        lines.extend(step.explain() for step in self.steps)
        if self.pending_coordinates:
            lines.append("Coordinate values pending for " + ", ".join(self.pending_coordinates))
        if self.pending_grids:
            lines.append("Reader evidence pending for " + ", ".join(self.pending_grids))
        return "\n".join(lines)

    def apply(self, node: xr.Dataset | xr.DataTree) -> xr.Dataset:
        """Revalidate metadata, return a new Dataset and leave Dask execution deferred."""
        current = self.schema.plan(
            node, dtypes=dict(self.dtypes), units=dict(self.units), casting=self.casting
        )
        if current != self:
            raise ValueError("stale plan: input metadata or source selection has changed")
        source = node.to_dataset() if isinstance(node, xr.DataTree) else node
        out = source.copy(deep=False)
        for step in self.steps:
            var = step.transform(source.variables[step.source])
            if step.coordinate:
                out.coords[step.source] = var
            else:
                out[step.source] = var
        post = self.schema.match(out)
        if post.choice.resolution != "unique":
            raise ValueError("converted metadata does not match uniquely\n" + post.explain())
        chosen = dict(
            zip((s.role for s in self.schema.roles), next(iter(post.choice.confirmed)), strict=True)
        )
        for entry in self.variables:
            if any(chosen[role][1] != entry.source for role in entry.roles):
                raise ValueError("conversion changed the resolved roles")
        return out

    def to_json(self) -> str:
        doc = {
            "format": "arraypact/plan/v1",
            "schema": json.loads(self.schema.to_json()),
            "path": self.path,
            "dtypes": dict(self.dtypes),
            "units": dict(self.units),
            "casting": self.casting,
            "variables": [asdict(v) for v in self.variables],
            "pending_coordinates": self.pending_coordinates,
        }
        return json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, document: str, node: xr.Dataset | xr.DataTree) -> "ConversionPlan":
        """Rebuild against the supplied metadata. Never execute serialized steps."""
        from .codec import _canonical_format, _members, _unexpected, _unique

        doc = json.loads(document, object_pairs_hook=_unique, parse_constant=_unexpected)
        _members(
            doc,
            (
                "format",
                "schema",
                "path",
                "dtypes",
                "units",
                "casting",
                "variables",
                "pending_coordinates",
            ),
        )
        doc["format"] = _canonical_format(doc["format"])
        if doc["format"] != "arraypact/plan/v1":
            raise ValueError("unsupported plan format")
        schema = Schema.from_json(json.dumps(doc["schema"], allow_nan=False))
        # Compare the reconstructed plan after normalizing only the two format tags.
        doc["schema"]["format"] = _canonical_format(doc["schema"]["format"])
        plan = schema.plan(node, dtypes=doc["dtypes"], units=doc["units"], casting=doc["casting"])
        if plan.to_json() != json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n":
            raise ValueError("saved plan differs from the rebuilt plan")
        return plan


def make_plan(schema, node, *, dtypes, units, casting):
    if schema.model != "dataset":
        raise ValueError("conversion plans require a dataset schema")
    targets = _Targets(schema, dtypes, units, casting)
    result = schema._search(node, targets)
    if result.choice.resolution != "unique":
        raise ValueError("conversion requires a unique metadata match\n" + result.explain())
    locations = dict(
        zip((s.role for s in schema.roles), next(iter(result.choice.confirmed)), strict=True)
    )
    arrays = [s for s in schema.roles if isinstance(s, Var)]
    steps = targets.describe(arrays, result._ds, locations)
    return ConversionPlan(
        schema,
        result.path,
        targets.dtype_request,
        targets.unit_request,
        casting,
        steps,
        result.pending_coordinates,
    )
