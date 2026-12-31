# Radio astronomy profiles

The radio package supplies reusable definitions for time, baseline,
polarization, frequency, velocity, visibility and gain arrays. Its factories
compile through the same core declarations as any other schema. Exported
schemas can be used with the core `arraypact` package alone.

Use `import arraypact as ap` for the core and `import arraypact_radio as apr`
for radio declarations.

Run the synthetic profile demonstrations from the repository root.

```bash
uv run --locked python -m examples.science
uv run --locked python -m examples.uncertainties
```

## Frames and sky coordinates

The radio factories return ordinary core declarations. Each call to
`apr.ICRS()` creates a fresh `ap.ValueVar` restricted to the string `ICRS`.
Reuse the same instance to share it, or supply `frame="ICRS"` to pin a local
frame. `apr.CelestialFrame()` admits `ICRS`, `Galactic`, `FK5` and `FK5(J2000)`.
Use `allowed=` for a reader's normalized vocabulary. `apr.FK5(equinox="J2000")`
requires the single label `FK5(J2000)`. A bare `FK5` label carries no equinox
evidence. Producers choose the normalization of the original metadata.

```python
@ap.dataset
class Field:
    frame = apr.ICRS()
    reference = ap.Key("RADESYS", bind=frame)
    source = ap.Dim()
    positions = apr.Direction((source,), frame=frame)
    phase = apr.Direction((), frame=frame, ra="phase_ra", dec="phase_dec", units="rad")
    sky = apr.CelestialGrid(frame=frame)
    pixels = ap.Array((sky,), source="image", kinds="f")
```

`apr.Direction` requires two floating-point coordinates carrying `frame`
and `units` attributes. The sources default to `ra` and `dec`, with units
`deg`. `apr.Position` uses `x`, `y`, `z` with a terrestrial frame
(`apr.ITRF()` by default). `apr.UVW` uses `u`, `v`, `w` with a celestial
frame. Both use metres by default. The grid uses the dataset frame key and
orders the pixel domain as `(y, x)`. The reader retains the sky mapping.

`apr.FrequencyCube` accepts a normalized floating-point `image(chan, y, x)`
and a positive finite `frequency(chan)` coordinate in Hz, strictly ordered
in either direction. `apr.frequency_cube(bunit="Jy/beam", frame=apr.ICRS())`
adds dataset attributes `BUNIT` and `frame` and associates the image with
`sky`. A FITS adapter is responsible for the original header and pixel order.

## Polarization

Use `apr.PolarizationBasis()`, `apr.Linear()` or `apr.Circular()` to share
a receptor basis. The symbols have a different kind from celestial and
spectral frames. Metadata is matched first. `check_coordinates()` verifies
the actual ordered labels, uniqueness and consistency with the observed basis.

| Axis | Metadata | Permitted labels |
| --- | --- | --- |
| `apr.Receptor()` | `basis` | Both `X`, `Y` or both `R`, `L` |
| `apr.Correlation()` | `basis` | A subset of `XX XY YX YY` or `RR RL LR LL` |
| `apr.Correlation(basis=(apr.Linear(), apr.Circular()))` | `basis_left`, `basis_right` | A subset of `XR XL YR YL` |
| `apr.Stokes()` | None | A subset of `I Q U V` |

The basis labels are `linear` and `circular`. Use `labels=("XX", "YY")`
to require a particular sequence. Sharing `r.visibility.corr.basis`
with a Jones receptor basis permits different products. Sharing two whole
correlation axes requires identical ordered products. The older
`apr.Polarization()` remains available for general string labels.

## Visibility and gains

`apr.visibility_group("base", observer="TOPO")` selects the signal, flags and
weights using a shared key in XRADIO-style `data_groups` metadata.
`apr.QuartiCalBlock` matches a labelled gain solution block with a flattened
correlation axis. `apr.JonesMatrix` declares explicit size-two input and output
receptor axes. The example chooses exact receptor label order.

`apr.same_channel_centres(left, right, atol_hz=...)` compares channel vectors in
their observed order. Both views must have equal explicit observer labels.
Pass an absolute tolerance in Hz as needed. The result describes centre
agreement. Channel widths, observing times and reference-frame alignment
require separate evidence before applying calibration.

## Frequencies and velocities

Frequencies use case-sensitive Hz, kHz, MHz or GHz. Velocities use m/s or km/s
and accept signed values, including zero. `apr.Velocity()` accepts either
strictly increasing or strictly decreasing values by default. Set
`order=None` to omit the ordering test. Use `observer` and `doppler_type` for
literal metadata requirements.

Use `frame=apr.SpectralFrame()` to bind the coordinate's `observer`
attribute. `apr.TOPO()`, `apr.BARY()` and `apr.LSRK()` select a fixed
label. `apr.Time(scale=apr.TimeScale())` binds `scale` to UTC or TAI.
Use `apr.UTC()` or `apr.TAI()` to fix the time scale.

Sharing frequency axes across contracts requires matching explicit
observer labels and compares ordered centres in Hz. Shared velocities
also require the same explicit `doppler_type` and are compared in m/s.
Shared times require the same explicit scale. `apr.Aligned` takes an
absolute tolerance in Hz, m/s or arcseconds for frequency, velocity or
celestial grids respectively. It also accepts quantities with a compatible
`to_value` method. See the [bundle tutorial](tutorials/bundle.md).

Declare velocity as an independent axis or attach it to an existing frequency
axis with `.on(frequency)`. `apr.frequency_hz()` and `apr.velocity_mps()` read
values in normalized units and return NumPy arrays. The declarations check
the supplied vectors. Doppler equations and reference-frame transformations
belong with the producer.

## Flags, weights and uncertainties

`apr.FlagsOf`, `apr.WeightsOf` and `apr.UncertaintiesOf` use the core
`ap.ArrayOf`. Supply `shared_over` when a stored role omits one or more of
the signal's dimensions. A row-based view can use one `SIGMA` per row and correlation,
while `SIGMA_SPECTRUM` also includes the channel axis. Define the columns your
consumer needs. A successful match checks the stored shape, dtype and any
declared units. The choice of flag values, numerical relationship between
weights and RMS, and fitness of the data for calibration remain consumer
policies.
