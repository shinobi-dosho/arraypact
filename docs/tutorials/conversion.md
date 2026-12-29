# Plan and replay a conversion

The signal binds `T` to a complex dtype and the uncertainty requires `T.real`.
The input signal is `complex64` but the RMS already uses `float64`, so the
strict match fails. Requesting `complex128` brings both roles into agreement
and requesting `V` scales both from `mV`.

```bash
uv run --locked python examples/tutorial_conversion.py
```

```{literalinclude} ../../examples/tutorial_conversion.py
:language: python
```

The plan lists `complex64` to `complex128` for the signal and a factor of
`0.001` for both arrays. Replaying its JSON rebuilds the plan against the
input's metadata before applying it. The output signal is
`0.002 + 0.003j` V, and the input keeps its original arrays and metadata.
See [conversion rules](../contracts.md#conversion-plans) for cast policy,
lazy arrays and what replay checks.
