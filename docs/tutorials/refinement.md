# Infer channel counts and refine a contract

Suppose an adapter exposes the input and averaged coordinates in a single
dataset. Each group contains eight input channels, except for a possible
short final group. The adapter stores one more boundary than group.

```bash
uv run --locked --no-default-groups python examples/tutorial_refinement.py
```

```{literalinclude} ../../examples/tutorial_refinement.py
:language: python
```

Five boundaries imply four groups. With a short final group, the input can
have 25 through 32 channels. Requiring a multiple of four leaves 28 and 32.
Both candidates match that requirement. Requiring full groups leaves only
32, so the coordinate check reads just `freq_b`.

The count requirement is `guaranteed` for this layout. A fit still needs enough
usable samples in each spectrum. The consumer owns that check. The grouping
equations describe this adapter's output and do not run an averaging operation.

See [contract refinement](../contracts.md#refinement-and-symbolic-expressions)
for the supported operations and limits of inference.
