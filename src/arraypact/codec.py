"""A versioned data-only interchange format for compiled roles and shared dimensions."""

import json
from dataclasses import asdict
from decimal import Decimal, InvalidOperation

from .dtypes import DTypeRule
from .matcher import DimRef, PackRef, SizeRef
from .metadata import ValueRule
from .relations import ArrayLink
from .roles import Attr, Coord, FromAttr, Schema, Var
from .systems import System
from .units import Unit, UnitRule
from .values import Values

FORMAT = "arraypact/v1"
WITH_UNITS = "arraypact/v2"
WITH_LINKS = "arraypact/v3"
WITH_DTYPES = "arraypact/v4"
WITH_CONSTRAINTS = "arraypact/v5"
WITH_VALUES = "arraypact/v6"
WITH_SYSTEMS = "arraypact/v7"
TABLE = "arraypact/table/v1"
REGISTRY = "spectral-si/v1"


def _canonical_format(value):
    """Translate the original prototype prefix only in a document's format field."""
    if isinstance(value, str) and value.startswith("xrroles/"):
        return "arraypact/" + value.removeprefix("xrroles/")
    return value


def _unit_table(table):
    if not table:
        return {"registry": REGISTRY}
    return {
        "units": {
            u.spelling: {"dimension": dict(u.dimension), "scale": str(u.scale)} for u in table
        }
    }


def _read_table(spec):
    if isinstance(spec, dict) and spec.get("registry") == REGISTRY:
        _members(spec, ("registry",))
        return ()
    _members(spec, ("units",))
    if not isinstance(spec["units"], dict) or not spec["units"]:
        raise ValueError("expected a nonempty unit vocabulary")
    result = []
    for spelling, definition in sorted(spec["units"].items()):
        _members(definition, ("dimension", "scale"))
        dim = definition["dimension"]
        if not isinstance(dim, dict):
            raise TypeError("invalid unit dimensions")
        try:
            scale = Decimal(_str(definition["scale"]))
        except InvalidOperation as exc:
            raise ValueError("invalid unit scale") from exc
        result.append(Unit(_str(spelling), tuple(sorted(dim.items())), scale))
    return tuple(result)


def dumps(schema: Schema) -> str:
    """Preserve declaration order and symbolic sharing. No module names enter the wire format."""
    dimensions, roles, tables, types = {}, [], {}, {}
    values = {}
    for role in schema.roles:
        if isinstance(role, Attr):
            record = {
                "kind": "attr",
                "role": role.role,
                "keys": role.keys,
                "owner": role.owner,
                "allowed": role.allowed,
            }
            if (binding := role.bind) is not None:
                values[binding.symbol] = {"kind": binding.kind, "allowed": binding.allowed}
                record["bind"] = binding.symbol
            roles.append(record)
            continue
        source = (
            {"attr_path": role.source.path} if isinstance(role.source, FromAttr) else role.source
        )
        record = {
            "kind": "coord" if isinstance(role, Coord) else "var",
            "role": role.role,
            "dims": [d.key for d in role.dims],
            "kinds": role.kinds,
            "source": source,
        }
        if (dt := role.dtype) is not None:
            types[dt.symbol] = {"kinds": dt.kinds}
            record["dtype"] = {"symbol": dt.symbol, "part": dt.part}
        if role.of is not None:
            record["of"] = asdict(role.of)
        if (rule := role.units) is not None:
            if rule.symbol not in tables:
                tables[rule.symbol] = _unit_table(rule.table)
            record["units"] = {"symbol": rule.symbol, "mode": rule.mode, "power": rule.power}
        if isinstance(role, Coord) and role.values is not None:
            record["checks"] = {
                k: v for k, v in asdict(role.values).items() if v is not None and v is not False
            }
        roles.append(record)
        for ref in role.dims:
            if isinstance(ref, PackRef):
                dimensions[ref.key] = {"pack": True}
            else:
                size = {"symbol": ref.size.key} if isinstance(ref.size, SizeRef) else ref.size
                dimensions[ref.key] = {
                    k: v for k, v in (("name", ref.name), ("size", size)) if v is not None
                }
    doc = {"format": FORMAT, "dimensions": dimensions, "roles": roles}
    if schema.constraints or values or schema.systems:
        doc.update(
            format=WITH_CONSTRAINTS,
            unit_variables=tables,
            dtype_variables=types,
            constraints=schema.constraints,
        )
        if values or schema.systems:
            doc.update(format=WITH_VALUES, value_variables=values)
        if schema.systems:
            doc.update(format=WITH_SYSTEMS, systems=[asdict(s) for s in schema.systems])
    elif types:
        doc.update(format=WITH_DTYPES, unit_variables=tables, dtype_variables=types)
    elif any("of" in record for record in roles):
        doc.update(format=WITH_LINKS, unit_variables=tables)
    elif tables:
        doc.update(format=WITH_UNITS, unit_variables=tables)
    if schema.model == "table":
        doc.update(
            format=TABLE,
            row_key=schema.row_key,
            unit_variables=tables,
            dtype_variables=types,
            value_variables=values,
            constraints=schema.constraints,
            systems=[asdict(s) for s in schema.systems],
        )
    return (
        json.dumps(
            doc,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON key")
    return value


def _unexpected(value):
    raise ValueError(f"invalid JSON number {value!r}")


def _str(value):
    if not isinstance(value, str) or not value:
        raise ValueError("expected a nonempty string")
    return value


def _tuple(value):
    if not isinstance(value, list):
        raise TypeError("expected a list")
    return tuple(value)


def _keys(value):
    return _tuple(value) if isinstance(value, list) else _str(value)


def _members(record, required, optional=()):
    if not isinstance(record, dict) or not set(required) <= record.keys() <= set(required).union(
        optional
    ):
        raise ValueError(f"expected {required!r} and optional {optional!r}")


def loads(document: str) -> Schema:
    """Decode only the known constructors. Missing and unknown fields are errors."""
    doc = json.loads(document, object_pairs_hook=_unique, parse_constant=_unexpected)
    version = _canonical_format(doc.get("format")) if isinstance(doc, dict) else None
    tabular = version == TABLE and doc["format"] == TABLE
    with_systems = tabular or (version == WITH_SYSTEMS and doc["format"] == WITH_SYSTEMS)
    with_values = with_systems or (version == WITH_VALUES and doc["format"] == WITH_VALUES)
    constraints = with_values or (version == WITH_CONSTRAINTS and doc["format"] == WITH_CONSTRAINTS)
    if version not in (FORMAT, WITH_UNITS, WITH_LINKS, WITH_DTYPES) and not constraints:
        raise ValueError("unsupported schema format")
    with_types = version == WITH_DTYPES or constraints
    with_links = version == WITH_LINKS or with_types
    with_units = version != FORMAT
    keys = ("format", "dimensions", "roles")
    if with_units:
        keys += ("unit_variables",)
    if with_types:
        keys += ("dtype_variables",)
    if constraints:
        keys += ("constraints",)
    if with_values:
        keys += ("value_variables",)
    if with_systems:
        keys += ("systems",)
    if tabular:
        keys += ("row_key",)
    _members(doc, keys)
    if not isinstance(doc["dimensions"], dict):
        raise TypeError("expected dimensions object")
    tables, types = {}, {}
    if with_units:
        if not isinstance(doc["unit_variables"], dict) or (
            not with_links and not doc["unit_variables"]
        ):
            raise ValueError("expected unit variables")
        tables = {_str(k): _read_table(t) for k, t in doc["unit_variables"].items()}
    if with_types:
        if not isinstance(doc["dtype_variables"], dict) or (
            not constraints and not doc["dtype_variables"]
        ):
            raise ValueError("expected dtype variables")
        for name, spec in doc["dtype_variables"].items():
            _members(spec, ("kinds",))
            types[_str(name)] = spec["kinds"]
    values = {}
    if with_values:
        if not isinstance(doc["value_variables"], dict) or (
            not with_systems and not doc["value_variables"]
        ):
            raise ValueError("expected value variables")
        for name, spec in doc["value_variables"].items():
            _members(spec, ("kind", "allowed"))
            values[name] = ValueRule(_str(name), _str(spec["kind"]), _tuple(spec["allowed"]))
    dims, sizes, roles = {}, {}, []
    for key, spec in doc["dimensions"].items():
        _str(key)
        if isinstance(spec, dict) and spec.get("pack") is True:
            _members(spec, ("pack",))
            dims[key] = PackRef(key)
            continue
        _members(spec, (), ("name", "size"))
        size = spec.get("size")
        if isinstance(size, dict):
            _members(size, ("symbol",))
            name = _str(size["symbol"])
            size = sizes.setdefault(name, SizeRef(name))
        elif size is not None and (type(size) is not int or size < 0):
            raise ValueError("expected a nonnegative dimension size")
        dims[key] = DimRef(key, _str(spec["name"]) if "name" in spec else None, size)

    for item in _tuple(doc["roles"]):
        if not isinstance(item, dict) or item.get("kind") not in ("attr", "var", "coord"):
            raise ValueError("unknown role kind")
        if item["kind"] == "attr":
            _members(
                item, ("role", "kind", "keys", "owner", "allowed"), ("bind",) if with_values else ()
            )
            binding = None
            if "bind" in item:
                symbol = _str(item["bind"])
                if symbol not in values:
                    raise ValueError(f"unknown value variable {symbol!r}")
                binding = values[symbol]
            owner = item["owner"]
            roles.append(
                Attr(
                    _str(item["role"]),
                    _keys(item["keys"]),
                    None if owner is None else _str(owner),
                    _tuple(item["allowed"]),
                    bind=binding,
                )
            )
            continue
        coord = item["kind"] == "coord"
        optional = (("checks",) if coord else ()) + (("units",) if with_units else ())
        if with_types:
            optional += ("dtype",)
        if with_links and not coord and not tabular:
            optional += ("of",)
        _members(item, ("kind", "role", "dims", "kinds", "source"), optional)
        dtype = None
        if "dtype" in item:
            expr = item["dtype"]
            _members(expr, ("symbol", "part"))
            symbol = _str(expr["symbol"])
            if symbol not in types:
                raise ValueError(f"unknown dtype variable {symbol!r}")
            dtype = DTypeRule(symbol, types[symbol], expr["part"])
        link = None
        if "of" in item:
            relation = item["of"]
            _members(relation, ("parent", "dtype"))
            link = ArrayLink(_str(relation["parent"]), relation["dtype"])
        rule = None
        if "units" in item:
            spec = item["units"]
            _members(spec, ("symbol", "mode", "power"))
            symbol = _str(spec["symbol"])
            if symbol not in tables:
                raise ValueError(f"unknown unit variable {symbol!r}")
            rule = UnitRule(symbol, spec["mode"], spec["power"], tables[symbol])
        source = item["source"]
        if isinstance(source, dict):
            _members(source, ("attr_path",))
            source = FromAttr(_tuple(source["attr_path"]))
        elif source is not None:
            source = _keys(source)
        axes = _tuple(item["dims"])
        if any(_str(d) not in dims for d in axes):
            raise ValueError(f"unknown dimension in {axes!r}")
        if not isinstance(item["kinds"], str):
            raise TypeError("expected dtype kinds string")
        args = (_str(item["role"]), tuple(dims[d] for d in axes), item["kinds"], source)
        if not coord:
            roles.append(Var(*args, units=rule, of=link, dtype=dtype))
            continue
        rules = None
        if "checks" in item:
            checks = item["checks"]
            _members(checks, (), ("finite", "positive", "order", "unique", "labels"))
            if "labels" in checks:
                checks["labels"] = _tuple(checks["labels"])
            rules = Values(**checks)
        roles.append(Coord(*args, values=rules, units=rule, dtype=dtype))
    if dims.keys() != {d.key for role in roles if isinstance(role, Var) for d in role.dims}:
        raise ValueError("unused dimension definitions")
    if tables.keys() != {
        r.units.symbol for r in roles if isinstance(r, Var) and r.units is not None
    }:
        raise ValueError("unused unit variables")
    if types.keys() != {
        r.dtype.symbol for r in roles if isinstance(r, Var) and r.dtype is not None
    }:
        raise ValueError("unused dtype variables")
    if values.keys() != {
        r.bind.symbol for r in roles if isinstance(r, Attr) and r.bind is not None
    }:
        raise ValueError("unused value variables")
    if version == WITH_LINKS and not any(isinstance(r, Var) and r.of for r in roles):
        raise ValueError("expected at least one array link")

    def tree(value):
        return tuple(map(tree, value)) if isinstance(value, list) else value

    terms = tuple(map(tree, _tuple(doc["constraints"]))) if constraints else ()
    if version == WITH_CONSTRAINTS and not terms:
        raise ValueError("expected at least one predicate")
    systems = []
    if with_systems:
        for record in _tuple(doc["systems"]):
            _members(
                record,
                (
                    "name",
                    "family",
                    "dims",
                    "components",
                    "coordinates",
                    "properties",
                    "scales",
                    "context",
                    "vocabularies",
                    "members",
                ),
            )
            systems.append(System(**{k: tree(v) for k, v in record.items()}))
        if not systems and not tabular:
            raise ValueError("expected at least one coordinate system")
    row_key = doc["row_key"] if tabular else None
    return Schema(
        tuple(roles),
        terms,
        systems=tuple(systems),
        model="table" if tabular else "dataset",
        row_key=_str(row_key) if row_key is not None else None,
    )
