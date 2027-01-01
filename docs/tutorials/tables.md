# Validate a cube and its channel-noise table

An image cube stores increasing channel centres in Hz. A noise table stores
one RMS estimate per channel and records the corresponding centres in MHz.
The table arrives in a different row order, so matching centres by their
positions would misidentify channels. A keyed bundle verifies the centres
by channel ID and lets each producer keep its native representation.

Install the `tables` extra, then run the example from a checkout.

```bash
uv run --locked python examples/tutorial_tables.py
```

```{literalinclude} ../../examples/tutorial_tables.py
:language: python
```

The same bundle accepts the pandas DataFrame and the multi-chunk PyArrow
Table. Each report lists the outstanding coordinate and key checks.
`check_coordinates()` reads those vectors and proves one-to-one coverage
before comparing centres at their declared scales. Both inputs explicitly
record the same spectral frame. The RMS role binds to a pandas Series or
PyArrow ChunkedArray with values `[0.3, 0.1, 0.2]` in table order.
