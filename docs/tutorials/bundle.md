# Share a frame and channel centres

A source catalogue lists a direction for each source. A visibility dataset
has one phase centre. An image samples a patch of sky. These coordinates
can share a celestial frame even though the three datasets have different
shapes, angle units and locations.

Declare each contract independently. Compose them with `ap.bundle`, select
local symbols through `ap.Refs` and give each shared requirement a name.
The same contracts remain usable separately.

```bash
uv run --locked python examples/tutorial_bundle.py
```

```{literalinclude} ../../examples/tutorial_bundle.py
:language: python
```

The first match finds a common frame of `ICRS`. The image frequencies
`[100, 101]` MHz agree with the visibility frequencies
`[100000000, 101000000]` Hz. Both have observer label `LSRK`.
`check_coordinates()` verifies the ordered centres and the correlation
products. The bound view retains both original arrays and units.
Changing one centre by 0.01 MHz leaves the channel count and order intact.
The second check rejects the difference of 10 kHz.

## Choose the required agreement

Use the narrowest requirement that the consumer needs. The references below
come from `r = ap.Refs(inputs)` in the example.

| Requirement | Expression |
| --- | --- |
| Equal counts | `inputs.share(n=(r.image.frequency.size, r.visibility.frequency.size))` |
| Identical ordered centres in common units | `inputs.share(frequency=(r.image.frequency, r.visibility.frequency))` |
| Same stored units | `inputs.share(unit=(r.image.frequency.unit, r.visibility.frequency.unit))` |
| Same stored dtype | `inputs.share(dtype=(r.image.frequency.dtype, r.visibility.frequency.dtype))` |
| At most 1 Hz apart | `inputs.refine(apr.Aligned(r.image.frequency, r.visibility.frequency, atol=1.0))` |

Sharing the celestial frame leaves pixel sampling independent. To compare
two images with a tolerance, declare a pairwise requirement and supply
the reader's comparison function.

```python
pair = ap.bundle(first=Image, second=Image)
refs = ap.Refs(pair)
nearby = pair.refine(apr.Aligned(refs.first.sky, refs.second.sky, atol=0.05))
report = nearby.match(first=image_a, second=image_b).check_coordinates()
checked = report.check_grids(compare)
```

Here `compare` receives an `ap.GridPair` with a tolerance of 0.05 arcseconds.
The [grid evidence protocol](../contracts.md#grid-evidence) describes what
the reader must verify. With three images, two offsets of 0.04 arcseconds
in opposite directions both pass against a reference. The other pair is
0.08 arcseconds apart. Declare each required pair explicitly for a
tolerance. Sharing a grid exactly checks all pairs automatically.
