# Motion Profiles

Process simulation, cycle time estimation, and event series export all require the toolpath as a function of time. A G-code file supplies the geometry and a commanded feed rate for each move, and the machine controller supplies everything else: the acceleration applied to reach a commanded feed, the speed carried through each corner, and the number of segments considered ahead of the current one. `MotionProfile` models that controller behavior and produces the time axis the file omits.

## Planning parameters and their sources

Acceleration limits, jerk limits, corner tolerance, and the rapid traverse rate are properties of the machine controller and are typically absent from the G-code. Desktop firmware and slicers publish their planning rules, so the parameters governing the executed trajectory can be read from documentation and configuration exports. Industrial controllers typically run proprietary firmware for which the equivalent rules are often unpublished, and two machines executing the same file may not produce the same trajectory.

These values are supplied to the library as settings rather than inferred from the file. An unset limit does not raise an error. It changes the model as described in the sections below. Limits are best taken from hardware documentation or established by comparison against recorded machine motion. [Machine Settings](machine_settings.md) covers how they are supplied and how a calibration is kept out of version control.

## Access to planned motion

`Machine.process` runs the planner, so an operation returned by `gcode_to_operation` already carries timing.

```python
import gcode_emulator as gr

operation = gr.gcode_to_operation("part.nc", machine="ingersoll")
total_seconds = sum(entry.elapsed_time for entry in operation.process_data)
```

The planner writes `elapsed_time` onto each `ProcessData` entry and stores the segment objects on `operation.motion_profile`. That list runs parallel to `process_data` and holds `None` at every index whose command produced no movement, which includes configuration words, dwells, and repeated coordinates.

Each segment defines position, velocity, acceleration, and jerk as continuous functions of time, evaluated at any instant within the segment duration.

```python
segment = next(s for s in operation.motion_profile if s is not None)
segment.elapsed_time      # duration of this move, seconds
segment.position(0.25)    # (x, y, z) a quarter second in
segment.velocity(0.25)    # speed along the segment, units/s
```

Evaluation outside `[0, elapsed_time]` raises `ValueError`.

## Feed rates and kinematic limits

A feed rate is expressed in units per minute, matching the interpretation of an `F` word by the controller. A kinematic limit is expressed in units per second, matching the planner. `MotionProfile.feed_rate_time_base_s` performs the conversion and defaults to 60. Velocities in the remainder of this page are units per second.

A commanded feed rate is an upper bound on the achieved velocity. The planner reduces it wherever the machine cannot reach it, and the magnitude of that reduction depends on the segment model in use.

## Axis limits

`max_velocity` and `max_acceleration` bound the path of the tool. A machine also bounds each axis, and a Z axis on a gantry can be an order of magnitude slower than X and Y. `MotionProfile` accepts `max_velocity_x`, `max_velocity_y`, and `max_velocity_z`, together with the matching acceleration limits, and reduces them to one path limit per segment.

```
v_max = min(max_velocity, V_x / |u_x|, V_y / |u_y|, V_z / |u_z|)
```

`u` is the unit direction of the segment. The planner treats every segment as straight, so each axis carries a fixed fraction `|u_k|` of the path velocity for the whole move, and the reduction holds each axis within its limit exactly. An axis absent from a segment imposes nothing, and an unset limit imposes nothing. Acceleration reduces the same way and shapes the ramps of each segment. At a corner the axis acceleration limits apply along `u_out − u_in`, the direction in which velocity changes.

Axis limits apply to X, Y, and Z. The planner holds no extruder or auxiliary axis, so an E limit and the Cincinnati BAAM W-table limit do not constrain a planned segment. `BAAMMotionProfile` withholds the Z velocity limit from this reduction and applies `max_velocity_z` to pure vertical moves alone.

## Arc moves

A `G2` or `G3` move is a circular arc in the XY plane. The `I` and `J` words give the center relative to the start point, an omitted word counts as zero, and endpoints that coincide in XY command a full circle. A change in Z along the arc makes it helical. The machine records the length of the arc, including any helical Z travel, in `ProcessData.distance`, so bead areas and length-based volumes follow the arc.

`MotionProfile.from_operation` reads each arc from its command and replaces it with chords whose sagitta equals `junction_deviation`. The chords are planned as ordinary segments, so axis limits and ramps apply along the curve. The junction deviation model treats each corner as an arc with that same deviation, so the speed at each chord junction reduces to the centripetal limit `√(a·r)`. The chord count is rounded up, which can leave each sagitta slightly below `junction_deviation` and the junction speeds slightly above the limit. Each chord spans at most a quarter turn, and the chords are scaled so that their total length equals the arc length.

The planned arc is one `ArcSegment` per command. `ArcSegment.chords` holds the chord segments, and `position`, `velocity`, and `acceleration` evaluate the chord active at the requested time, so the position follows the arc. `MotionProfile.from_process_data` receives no commands and plans an arc as the straight line between its endpoints.

The machine plans an arc as a straight line and logs one warning per reason when the command states a radius (`R`), has no `I` or `J` word, as in the `G18` and `G19` planes, or omits `G2` or `G3` from its line. Absolute center offsets (`G90.1`) are not detected. `AdditivePart` builds its geometry from the endpoints of each move, so a deposited arc is drawn as a straight bead with the volume of the arc.

`gcode_file_to_dataframe` with `fast=True` measures each arc with the same geometry and writes the arc length to its `distance` column, so its `time` column is the arc length divided by the feed rate. The fast path carries `G2` and `G3` forward to later lines, so it measures a line that inherits the arc mode and carries `I` or `J`, while the full emulation plans that line as a straight line. A `G2` or `G3` row without `I` or `J` keeps its straight-line distance, and the fast path logs one warning that counts those rows.

## Segment models

Three segment models are defined in `gcode_emulator.emulate.motion`. Each assigns position, velocity, and acceleration as piecewise functions of time along one straight move.

| Model | Shape | Reads |
|---|---|---|
| `ConstantVelocity` | one phase at the target velocity | `target_velocity` |
| `Trapezoid` | ramp, cruise, ramp | `max_acceleration` |
| `SCurve` | three-phase ramp, cruise, three-phase ramp | `max_jerk`, `max_acceleration` |

`Trapezoid` is the default. `ConstantVelocity` applies the target velocity over the whole move and ignores `max_acceleration` and `max_jerk`. `SCurve` bounds jerk, which yields continuous acceleration.

![Distance, speed, and acceleration for one move planned by each segment model](images/motion_segment_models.svg)

The figure covers a single 200 unit move commanded at 100 units/s under an acceleration limit of 500 units/s² and a jerk limit of 3000 units/s³. `ConstantVelocity` predicts 2.000 s, `Trapezoid` predicts 2.200 s, and `SCurve` predicts 2.387 s. The models are distinguished in panel (c), where `Trapezoid` steps acceleration between a constant value and zero while `SCurve` ramps it through a bounded rate of change.

## Acceleration-limited and distance-limited modes

Both ramped models operate in one of two modes.

`Trapezoid` is acceleration-limited when `max_acceleration` is supplied. In its absence the model is distance-limited: each ramp is assigned one third of the move distance and the acceleration follows from that geometry. The resulting curve is governed by the length of the move rather than by any property of the machine, and is best treated as a placeholder for an uncalibrated limit.

`SCurve` is jerk-limited when `max_jerk` is supplied, deriving peak acceleration from the velocity change as `a = sqrt(j · Δv / 2)`, with `max_acceleration` applied as a ceiling on that result. Without `max_jerk` it is distance-limited under the same one-third rule.

## Short moves

A move can be too short to reach its commanded feed rate, in which case the ramps meet at a peak below the target and no cruise phase occurs.

![Speed against time for three move lengths under the same commanded feed rate](images/motion_short_move.svg)

Under an acceleration limit of 500 units/s², reaching 100 units/s from rest requires 10 units of travel, so a move requires 20 units to accelerate and decelerate again. The 200 unit move cruises, the 20 unit move attains the target at a single instant, and the 6 unit move peaks at 54.6 units/s. The planner logs a warning naming the reduced velocity whenever it applies such a reduction.

The choice of segment model has the greatest effect on a path composed of short segments, since the machine spends the whole of its time ramping and does not reach the commanded feed rate.

## Cornering

A change of direction at a segment boundary is instantaneous in the commanded path and unachievable by the machine, so the speed at each junction is bounded. `MotionProfile` applies a junction deviation model, treating the corner as an arc of a circle whose radius is defined by the turn angle and a configurable chord deviation δ. The radius is set such that the centripetal acceleration required to follow the arc equals `max_acceleration`.

```
v_junction = sqrt(a_max · δ · sin(α) / (1 − sin(α)))    α = (π − θ) / 2
```

θ is the turn angle, so a straight-through joint imposes no limit and a full reversal reduces the junction speed to zero. `junction_deviation` sets δ, and larger values permit higher velocities through a given corner.

![Speed along a path whose turns get progressively sharper, for three junction deviation values](images/motion_cornering.svg)

The path turns 20°, 50°, 90°, and 140°. At δ = 1.0 the 20° corner imposes no reduction and the 140° corner reduces speed to approximately 16 units/s. At δ = 0.05, the base class default, the 20° corner reduces speed to approximately 40 units/s. The final junction of a sequence is always zero, since the machine comes to rest at the end of the file, and a dwell forces the junction preceding it to zero.

Corner limiting requires `max_acceleration`. The junction velocity is undefined without it, and every corner is planned at the full commanded speed. Machine subclasses supply the limit from their firmware configuration where one is available. For an unrecognized machine, or a file carrying no firmware metadata, `max_acceleration` defaults to `None` and cornering is disabled.

## Look-ahead

Corner limits considered in isolation would require instantaneous velocity changes at each junction, so the limits are propagated across the sequence in two passes, following the velocity planning used in GRBL-style firmware.

The forward pass traverses the segments in order and caps each exit velocity at the lowest of the commanded target, the junction limit at the end of that segment, and the velocity reachable from the entry velocity, `sqrt(v_entry² + 2 · a_max · d)`. The backward pass traverses the sequence in reverse and tightens each entry velocity to `sqrt(v_exit² + 2 · a_max · d)`, the velocity from which the machine can still decelerate to its constrained exit. `SCurve` with `max_jerk` replaces both formulas with the velocity reachable under its own jerk-limited ramp, which requires more distance for the same velocity change. The two passes together produce a velocity assignment that is continuous across every junction and reachable in both directions.

![Speed along a two segment path, planned with and without an acceleration limit](images/motion_lookahead.svg)

Deceleration ahead of a corner the machine has not yet reached is a consequence of the backward pass. The acceleration-limited trace in the figure begins decelerating approximately 10 units before the 90° corner, while still on the first segment. The unlimited trace holds the commanded speed through the corner and reverses direction instantaneously.

## Selecting a model

`MotionProfile.profile_type` selects the segment model and accepts any `MotionSegment` subclass. Other values raise `ValueError`.

An operation can be re-planned without running the machine a second time. `from_operation` mutates the operation in place, replacing `motion_profile` and rewriting every `elapsed_time`.

```python
import gcode_emulator as gr
from gcode_emulator.emulate.motion import MotionProfile, SCurve

operation = gr.gcode_to_operation("part.nc", machine="ingersoll")

planner = MotionProfile(max_acceleration=500.0, max_jerk=3000.0)
planner.profile_type = SCurve
planner.from_operation(operation)

total_seconds = sum(entry.elapsed_time for entry in operation.process_data)
```

Planning this way from the outset requires assigning the planner to `machine.motion_profile` before the machine processes anything. `Machine.process` emits a warning when it re-processes an operation another machine has already handled, which makes re-planning through the planner the preferred route when comparing models.

The limits themselves are supplied through machine settings. [Machine Settings](machine_settings.md) documents `max_velocity`, `max_acceleration`, `max_jerk`, `junction_deviation`, and the per-axis limits.

## Sampling a planned operation

`Operation.sample_motion_profile` resamples the segment list at a fixed rate, in the form required for plotting and export.

```python
samples = operation.sample_motion_profile(rate_hz=10.0)
# columns: t, x, y, z, v, vx, vy, vz, a, ax, ay, az, j, jx, jy, jz
```

Columns for quantities a segment model does not define are filled with `NaN`, so the four jerk columns are `NaN` for every model except `SCurve`.

## Machine-specific planners

A machine can subclass `MotionProfile` to represent controller behavior the generic planner does not implement. `MasterPrintMotionProfile` carries a default rapid rate and a junction deviation an order of magnitude looser than the base class. `BAAMMotionProfile` overrides `_apply_machine_constraints`, the hook invoked after corner limiting and before the two passes, and applies a separate vertical velocity limit to pure Z moves.

## Extending the planner

Machine-specific rules beyond the standard corner model, such as forced stops before layer changes, axis-specific speed caps, and mandatory dwells, are applied by overriding `_apply_machine_constraints` in a `MotionProfile` subclass. The method receives the target velocity and junction velocity arrays immediately before the forward and backward passes, so a constraint imposed there propagates through the whole toolpath. The target velocities it receives already carry `max_velocity` and the per-axis velocity limits.

```python
from gcode_emulator.emulate.motion import MotionProfile
import numpy as np


class MyMachineProfile(MotionProfile):

    def _apply_machine_constraints(
        self, initial_positions, final_positions, target_velocities, junction_velocities
    ):
        # Force a full stop before every pure-Z move, such as a layer change.
        dxyz = final_positions - initial_positions
        is_vertical = (np.abs(dxyz[:, 0]) < 1e-9) & (np.abs(dxyz[:, 1]) < 1e-9)

        junction_velocities = junction_velocities.copy()
        for idx in np.where(is_vertical)[0]:
            if idx > 0:
                junction_velocities[idx - 1] = 0.0  # decelerate into the vertical move
            junction_velocities[idx] = 0.0          # stop at the end of it

        return target_velocities, junction_velocities
```

`BAAMMotionProfile` uses this hook for the Cincinnati BAAM layer-change stop and its per-axis velocity caps, and serves as a working reference.

## Limitations

Each segment is solved independently, so acceleration returns to zero at every commanded segment boundary. A controller with look-ahead planning would be expected to blend acceleration across consecutive short segments, and the difference appears on any path composed of many short moves. An arc is planned as a run of short chords, so the same applies at every chord boundary within an arc.

The planner models motion alone. Process response is not represented, so an extruder coming up to speed, pressure developing in a melt chamber, and any controller pause without a counterpart in the G-code are treated as instantaneous or are absent entirely. To the extent that such effects are present, a predicted time is a lower bound.

Selection among the three segment models is an empirical question. Each is an approximation of a planning algorithm the controller does not expose, and the model that best represents a given machine is established by comparing predicted motion against motion recorded on that machine.
