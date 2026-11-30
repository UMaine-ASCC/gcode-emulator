# Machine Settings

The `MachineSettings` class provides generic defaults for each machine in the
library. Rapid traverse, acceleration limits, and cornering behavior are
hardware specific and can require model calibration from your own experiments.
This page is a guide for applying private settings to calibrate the emulation
model for your hardware.

## Quick start

Settings are read from a JSON file, which can be kept out of version control and
passed to any entry point.

```json
{
  "machine": "ingersoll",
  "travel_velocity": 250.0,
  "max_acceleration": 500.0,
  "junction_deviation": 0.02
}
```

```python
import gcode_emulator as gr

operation = gr.gcode_to_operation(
    "part.nc", machine="ingersoll", settings="my_shop.machine.json"
)
```

The values above are illustrative and should be replaced with your own
measurements.

## Units

| Setting | Units |
|---|---|
| `travel_velocity` | units/second |
| `max_velocity` | units/second |
| `max_velocity_x`, `max_velocity_y`, `max_velocity_z` | units/second |
| `max_acceleration` | units/second² |
| `max_acceleration_x`, `max_acceleration_y`, `max_acceleration_z` | units/second² |
| `max_jerk` | units/second³ |
| `junction_deviation` | length units |

The library distinguishes a feed rate from a kinematic limit. A feed rate is
stated in units per minute, matching the interpretation of an `F` word by the
controller. A kinematic limit is stated in units per second, matching the motion
planner. Every field above is a kinematic limit, and the vendor spellings that
state one of these limits as a feed rate are converted to kinematic limits.

Length units follow the units of the G-code being emulated. The library is unit
agnostic and does not assume millimeters or inches.

## Primary trajectory settings

- `travel_velocity` sets the rate of a `G0` rapid movement. This will over-ride the most recently supplied `F` word in the command set.
- `max_velocity` sets the ceiling applied to the path speed of every segment. Each commanded feed rate is converted to units/second and then clipped to this value, so a feed rate above the ceiling is planned at the ceiling.
- `max_velocity_x`, `max_velocity_y`, and `max_velocity_z` limit the speed of each axis. The planner divides each limit by the magnitude of that axis's direction cosine in a segment and caps the segment at the smallest result and at `max_velocity`. A move along Z alone is capped at `max_velocity_z`, and a 45° move in X and Y under equal X and Y limits is capped at √2 times that limit. An unset axis imposes no limit and inherits nothing from `max_velocity`.
- `max_acceleration` sets the acceleration limit used both to shape each motion segment and to derive corner velocities. When it is unset, segment shape is limited by distance alone and no corner constraint is applied.
- `max_acceleration_x`, `max_acceleration_y`, and `max_acceleration_z` limit the acceleration of each axis in the same manner. The reduced value shapes each segment, and at a corner the limits apply along the change in direction between the two segments. An axis limit constrains corners even while `max_acceleration` is unset.
- `max_jerk` sets the limit on the rate of change of acceleration. Only `SCurve` segments read it; the default segment type is `Trapezoid`, which plans at constant acceleration and ignores it.
- `junction_deviation` sets the maximum arc-chord deviation permitted at a corner. Corner velocity is derived from it together with `max_acceleration`, and a larger value carries more speed through a corner. The corner limit has no effect while `max_acceleration` is unset. `junction_deviation` also sets the largest gap between a `G2` or `G3` arc and the chords it is planned as, so a smaller value plans an arc as more, shorter chords. [Motion Profiles](motion_profiles.md) describes the arc model.

## Applying settings

Settings are resolved from five sources, listed here in order of increasing
precedence. Each source overrides the values supplied by those above it.

**1. Machine defaults.** The values defined by the machine class.

**2. `GCODE_EMULATOR_SETTINGS`.** A path to a JSON file that every call reads
without a code change, which suits a shared workstation or a CI runner.

```bash
export GCODE_EMULATOR_SETTINGS=/etc/gcode-emulator/my_shop.machine.json
```

**3. `config=` on the machine.** Accepts a user defined `.json` file, a slicer
export (`.ini`, `.config`, `.s2c`, `.3mf`), or a G-code file header. Keyword arguments take precedence over the file.

**4. `settings=`.** Available on `gcode_to_operation`, `gcode_to_additive_part`,
`gcode_file_to_dataframe`, and `export_event_series_from_gcode`. Accepts a
mapping, a path, or a `MachineSettings` instance, and supplies only the keys it
names.

**5. Constructor keywords.**

```python
from gcode_emulator.emulate.machines.masterprint import MasterPrint

machine = MasterPrint(config="my_folder/Masterprint.json")
machine = MasterPrint(travel_velocity=250.0, max_acceleration=500.0)
```

A PrusaSlicer footer ranks below all five sources. `PrusaSlicerAM` reads the
per-axis limits from the footer of each file it processes and applies a limit
only when the settings leave it unset, since the footer records the printer
profile of the slicer, which can differ from the machine. Footer values reach the
motion planner and do not enter `machine.settings`.

## Unknown setting names

Each machine declares the settings it accepts. An unrecognized name raises
`UnknownSettingError`, which reports the accepted names.

```python
>>> gr.gcode_to_operation("part.nc", settings={"max_accel": 500})
UnknownSettingError: MachineSettings does not accept ['max_accel'].
Accepted settings: ['extrusion_type', 'flavor', 'junction_deviation',
'max_acceleration', 'max_acceleration_x', 'max_acceleration_y',
'max_acceleration_z', 'max_jerk', 'max_velocity', 'max_velocity_x',
'max_velocity_y', 'max_velocity_z', 'offset', 'travel_velocity', 'units'] ...
```

The accepted names can be listed before a file is written, and the resolved
settings can be inspected after one is applied.

```python
from gcode_emulator.emulate.machines.baam import BAAMSettings

print(BAAMSettings.field_names())

machine = MasterPrint()
machine.apply_settings("my_shop.machine.json")
print(machine.settings)
```

## Machine-specific settings

A machine can declare settings beyond the shared set. The Cincinnati BAAM adds
per-axis velocity limits and a purge location, the latter because an `M69` sends
the head to a position that the G-code does not state.

The BAAM limits its two vertical axes separately. `max_velocity_z` limits a move
of the Z toolhead alone and is not applied to a segment that also moves in X or
Y. `max_velocity_w` limits a move of the W build table. When `max_velocity_w` is
unset, a table move falls back to `max_velocity_z` and then to `max_velocity`,
and a table move with none of the three set is left untimed with a warning.
`z_speed` and `w_table_speed` are aliases of `max_velocity_z` and
`max_velocity_w`, and only the BAAM recognizes them.

```json
{
  "machine": "cincinnati",
  "max_velocity_z": 50.0,
  "max_velocity_w": 0.12,
  "purge_location": [10.0, 10.0, 0.0]
}
```

### Juggerbot bead area and screw speed

In bead area mode, the G-code states the bead area `A` that the slicer requests, and the
Juggerbot controller converts that request into a screw speed. The `screw_calibration`
setting supplies that conversion as a polynomial `RPM = P(q)`, where the designed flow `q`
is `A` multiplied by the feed speed. [Screw Calibration](screw_calibration.md) describes
the calibration, how its coefficients are fitted, and which machines accept it. Without a
calibration, the Juggerbot reports the commanded area as the area deposited.

With a calibration and no override, the Juggerbot deposits the commanded volume and
records the calibrated speed in the `screw_rpm` column. An operator can force a
different speed. Setting `machine.rpm_override` to an RPM value scales the deposited
volume by `rpm_override / P(q)`, which leaves `bead_area` holding the area deposited and
`commanded_bead_area` holding the area the G-code requested. The override is machine
state rather than a setting, so it persists through `clear_history()`, and assigning it
without a `screw_calibration` raises a `ValueError`.

## Legacy and vendor spellings

The following names resolve to the fields above. An alias that states a velocity
as a feed rate is read in units/minute and divided by 60. The Marlin
`machine_max_feedrate_*` keys retain "feedrate" in the name while being stated in
units/second, so they are passed through unconverted.

| Alias | Units | Resolves to | Converted |
|---|---|---|---|
| `max_feedrate` | units/minute | `max_velocity` | ÷ 60 |
| `max_xy_speed` | units/second | `max_velocity` | no |
| `machine_max_feedrate_x` | units/second | `max_velocity_x` | no |
| `machine_max_feedrate_y` | units/second | `max_velocity_y` | no |
| `machine_max_feedrate_z` | units/second | `max_velocity_z` | no |
| `default_acceleration` | units/second² | `max_acceleration` | no |
| `machine_max_acceleration_x` | units/second² | `max_acceleration_x` | no |
| `machine_max_acceleration_y` | units/second² | `max_acceleration_y` | no |
| `machine_max_acceleration_z` | units/second² | `max_acceleration_z` | no |
| `travel_speed` | units/second | `travel_velocity` | no |
| `travel_feed_rate` | units/minute | `travel_velocity` | ÷ 60 |
| `traverse_feed_rate` | units/minute | `travel_velocity` | ÷ 60 |
| `z_speed` | units/second | `max_velocity_z` | no |
| `w_table_speed` | units/second | `max_velocity_w` | no |

`travel_velocity=150` and `traverse_feed_rate=9000` produce the same rapid rate.

The unit of each alias belongs to the key in the settings file and does not depend on
the G-code dialect. The library reads every `F` word in units per minute and does not
model inverse-time (`G93`) or per-revolution (`G95`) feed modes.

**A Marlin axis limit sets an axis field.** The `machine_max_feedrate_*` and
`machine_max_acceleration_*` keys set the matching per-axis field and leave
`max_velocity` and `max_acceleration` unset. A slicer export therefore plans with
the per-axis limits alone unless a path ceiling is also supplied.

**`machine_max_feedrate_e` is not read.** The motion planner models the X, Y, and
Z axes and holds no extruder axis to which an E limit could apply.

**No alias resolves to `max_jerk`.** A firmware jerk setting, including the
Marlin `machine_max_jerk_x` key, states an instantaneous step in velocity in
units/second. `max_jerk` holds a units/second³ limit. Set `max_jerk` directly
when a measured jerk limit is available.

## Seeding a file from a slicer configuration

```python
from gcode_emulator.emulate.machines.baam import BAAMSettings

settings = BAAMSettings.from_file("LFAM_Settings.s2c")
settings.to_file("my_shop.machine.json", machine="cincinnati")
```

`from_file` retains the keys that the machine declares and discards the rest,
logging the discarded keys at DEBUG level. `config_files.read_config_file`
returns the raw mapping when the full contents of a file are needed.

:::{warning}
Inference cannot determine the units used by a slicer configuration. A file
storing lengths in microns yields speeds on the order of a million, and a slicer
limit can differ from the limit enforced by the controller. Print the resolved
settings and verify each value before saving them.
:::

## Keeping calibration data private

The repository ignores `*.machine.json` and the `machine_settings/` directory, so
a file named to either pattern remains local.

A JSON file holds scalar values. Calibration expressed as code, such as a screw
throughput curve, a custom acceleration profile, or machine-specific command
handling, belongs in a machine subclass. Define the subclass in a private package
and register it through the `gcode_emulator.machines` entry-point group. The
calibration then remains in your own repository, and
`machine="myshop_masterprint"` resolves anywhere a machine name is accepted. See
[Custom Machines and Plugins](user_guide.md#custom-machines-and-plugins).

Additional settings are declared by subclassing the settings class and assigning
`settings_type` on the machine, which makes `preheat_time` a validated and
exportable key.

```python
import dataclasses
from gcode_emulator.emulate.settings import MachineSettings


@dataclasses.dataclass(frozen=True)
class ShopSettings(MachineSettings):
    flavor: str = "ingersoll"
    preheat_time: float | None = None
```

## Immutability

`MachineSettings` is a frozen dataclass, so modifying an instance in place
raises. A modified copy is produced by `replace`, and assigning it to
`machine.settings` re-pushes every derived limit onto the motion profile.
`machine.options` remains an alias for `machine.settings`, though new code should
use `settings`.

```python
machine.settings = machine.settings.replace(max_acceleration=500.0)
```
