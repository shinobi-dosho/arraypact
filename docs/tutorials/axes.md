# Bind symbolic axes

Use one `ap.Dim()` wherever two roles must share a concrete xarray axis. Here a
signal and its mask share the schema's `channel`, which the matcher binds to
`bin`. `source` selects the input variable, while callers access the result
through role names such as `view["signal"]`.

```bash
uv run --locked --no-default-groups python examples/quickstart.py
```

```{literalinclude} ../../examples/quickstart.py
:language: python
```

The script prints `channel -> bin` and verifies that one sample is unflagged.
The second dataset has a mask on `other_bin`. That axis has the same length
as `bin`, so the diagnostic identifies the actual issue of conflicting
dimension bindings. Change the mask back to `bin` to satisfy the contract.

Try [related arrays](related.md) to reuse an existing signal's axes and add
dtype and unit requirements.
