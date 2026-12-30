# Check signed velocities

Declare a frequency axis and attach supplied radio velocities with
`apr.Velocity(...).on(frequency)`. Both coordinates use the same channel
dimension. This tutorial matches a single DataTree node and then explicitly
checks its coordinate values.

```bash
uv run --locked python examples/tutorial_velocity.py
```

```{literalinclude} ../../examples/tutorial_velocity.py
:language: python
```

The first report lists both pending coordinate checks at `/scan/0`. After
checking, the velocity in m/s is approximately `[29979.2458, 0, -29979.2458]`.
Zero and negative velocities are accepted. Repeating the zero for the last
channel fails the strict ordering check. The example supplies synthetic
coordinates and a radio Doppler label. The schema validates the supplied
coordinates individually and their common axis.
