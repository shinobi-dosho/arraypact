# Radio astronomy profiles

The `arraypact_radio` package supplies reusable definitions for time, baseline,
polarization, frequency, velocity, visibility and gain arrays. Its factories
compile through the same core declarations as any other schema. Exported
schemas can be used with `ArrayPact` alone.

Run the synthetic profile demonstrations from the repository root.

```bash
uv run --locked python -m examples.science
uv run --locked python -m examples.uncertainties
```

## Visibility and gains

`visibility_group("base", observer="TOPO")` selects the signal, flags and
weights using a shared key in XRADIO-style `data_groups` metadata.
`QuartiCalBlock` matches a labelled gain solution block with a flattened
correlation axis. `JonesMatrix` declares explicit size-two input and output
receptor axes. The example chooses exact receptor label order.

`same_channel_centres(left, right, atol_hz=...)` compares channel vectors in
their observed order. Both views must have equal explicit observer labels.
Pass an absolute tolerance in Hz as needed. The result describes centre
agreement. Channel widths, observing times and reference-frame alignment
require separate evidence before applying calibration.

## Frequencies and velocities

Frequencies use case-sensitive Hz, kHz, MHz or GHz. Velocities use m/s or km/s
and accept signed values, including zero. `Velocity()` accepts either
strictly increasing or strictly decreasing values by default. Set
`order=None` to omit the ordering test. Use `observer` and `doppler_type` for
literal metadata requirements.

Declare velocity as an independent axis or attach it to an existing frequency
axis with `.on(frequency)`. `frequency_hz()` and `velocity_mps()` read values
in normalized units and return NumPy arrays. The declarations check the
supplied vectors. Doppler equations and reference-frame transformations
belong with the producer.

## Flags, weights and uncertainties

`FlagsOf`, `WeightsOf` and `UncertaintiesOf` use `ArrayOf` under the hood.
Supply `shared_over` when a stored role omits one or more of the signal's
dimensions. A row-based view can use one `SIGMA` per row and correlation,
while `SIGMA_SPECTRUM` also includes the channel axis. Define the columns your
consumer needs. A successful match checks the stored shape, dtype and any
declared units. The choice of flag values, numerical relationship between
weights and RMS, and fitness of the data for calibration remain consumer
policies.
