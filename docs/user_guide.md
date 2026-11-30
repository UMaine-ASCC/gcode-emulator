# User Guide

## Core Concepts

### G-code Flavors

Different machines use different G-code dialects. G-code Emulator uses *flavor* definitions (in `gcode_emulator.syntax`) to map machine-specific command names and parameters to a normalized internal representation. You can select a flavor explicitly or let a machine class handle it automatically.

### The Emulation Pipeline

Parsing a G-code file and emulating the process it describes follows a pipeline that goes through the following stages:

1. **Pre-processing** (`gcode_emulator.preprocess`) — resolves variables, calculations, and macros in the raw G-code text.
2. **Reading** (`gcode_emulator.read`) — tokenizes pre-processed lines into raw command strings.
3. **Parsing** (`GcodeParser`) — converts raw strings into typed `Command` objects (moves, config changes, dwells, etc.) which describe the instruction sent to the machine.
4. **Machine emulation** (`Machine`) — emulates commands against a machine model, tracking state (position, feed rate, active tool) and applying motion profiles.
5. **Output** — produces an `Operation` (or specialized subclass) containing commands and resulting process data.

### Command Objects

Every G-code instruction maps to a `Command` subclass:

| Class | Description |
|-------|-------------|
| `Move` | Linear movement to a location at a feed rate |
| `Arc` | Arc movement to a location about a center point |
| `Extrude` | Specifies a deposit volume or extrusion rate for a toolhead |
| `MoveExtrude` | Linear movement combined with extrusion (typical FFF/LFAM deposition move) |
| `ArcExtrude` | Arc movement combined with extrusion |
| `Mill` | Specifies a spindle rate for a milling toolhead |
| `MoveMill` | Linear movement combined with a milling spindle rate |
| `ArcMill` | Arc movement combined with a milling spindle rate |
| `Dwell` | Pause at the current location for a specified duration (G4) |
| `Purge` | Dwell while extruding (stationary deposition) |
| `FeedRate` | Feed-rate-only configuration update |
| `Config` | Generic machine configuration command (G/M-code with no dedicated subclass) |
| `G` | A G-code configuration command |
| `M` | An M-code configuration command |
| `AbsolutePosition` | Switch to absolute positioning mode (G90) |
| `IncrementalPosition` | Switch to incremental positioning mode (G91) |
| `SetPosition` | Preset the extruder position without motion (G92). Parsed for the `default` flavor; axis words are read and not applied |
| `WorkCoordinates` | Set work coordinate system origin (G54) |
| `MachineCoordinates` | Move in machine coordinate space (G53) |
| `Comment` | A comment-only line with no machine instruction |

Every command parsed from a file carries a `source_line`: the 1-based line of the file it came from, stamped by the reader as it goes.

```python
for command in operation.commands:
    print(command.source_line, command.raw)
```

You cannot compute this yourself from a command's position in the list. The reader expands a modal-group line such as `N12 G54 G90` into two commands that share one source line, and it drops parameter declarations (CEAD `DEF` lines) without emitting anything at all, so no fixed offset relates command index to line number. Since `commands` and `process_data` stay 1:1, `operation.commands[i].source_line` tells you which line produced `process_data[i]` — enough to link a toolpath segment back to the text that generated it.

Commands not parsed from a file report `None`: hand-built ones, and those from `GcodeParser.gcode_line_to_command()`, which receives a bare string with no file position. The dataframe from `gcode_file_to_dataframe()` carries the same values in a `source_line` column.

### Operations

An `Operation` is the central output of the emulation pipeline. It pairs every input `Command` with a corresponding `ProcessData` record. It contains data for what the machine was told to do alongside what the machine model predicted at that step. Together, these two parallel lists form a complete record of the manufacturing process: toolpath geometry, timing, feed rate, tool orientation, and (for additive processes) deposited volume.

The relationship is one-to-one: `commands[i]` and `process_data[i]` always describe the same step. `ProcessData` is only populated after a `Machine` has processed a `Operation`; before that, `process_data` is empty and methods like `get_bounds()` and `get_statistics()` will warn and return `None`.

Specialized subclasses extend the base process data for different process types:

| Class | Process data type | Additional fields |
|-------|-------------------|-------------------|
| `Operation` | `ProcessData` | location, feed rate, elapsed time, distance |
| `AdditiveOperation` | `AdditiveProcessData` | deposited volume, bead area, extruder type |
| `SubtractiveOperation` | `SubtractiveProcessData` | spindle speed, removed volume |

### AdditivePart and Beads

`AdditivePart` is a geometric query layer on top of the process data from an `AdditiveOperation`. Its core is a summary DataFrame where each row represents one continuous move segment (deposition or travel), with `start`/`end` indices that index back into `operation.process_data`. A `layer_normal` vector partitions those segments into discrete layers.

This structure lets you ask spatial and temporal questions without scanning the full process data list:

```python
# Iterate over continuous deposition paths as coordinate lists
for path in part.generate_deposition_paths():
    print(path)  # [(x, y, z), ...]

# Scalar properties derived from the bead cross-section model
print(part.n_layers, part.deposition_length, part.volume, part.mass)
```

A `Bead` defines a constant cross-sectional geometry of the extruded material (width, height, shape, density) and is used to compute volume and mass from path length.

You rarely have to guess at that geometry — the G-code already implies it. `calc_bead_areas` returns the bead cross-sectional area of every process data entry, and `Bead.from_area` solves the remaining dimension from a known layer height:

```python
areas = gr.emulate.calc_bead_areas(operation)  # one area per process data entry
bead = gr.emulate.Bead.from_area(np.nanmean(areas), layer_height=2.5)
```

Machines that encode bead area directly (ElectroImpact's `J` word, JuggerBot's bead-area mode, MasterPrint) are reported verbatim; everywhere else the area is derived as `deposited_volume / distance`. Entries with no bead — travels, retractions, dwells, and primes — come back as `NaN` rather than `0.0`, so a `nanmean` over the result is not dragged toward zero.

No aggregate is provided on purpose. Bead width varies within a print on modern hardware, so reducing those areas to a single nominal value is a modeling decision left to you — take the mean, the median, or weight by segment length as the part demands. To keep the derived values on the process data itself (so exporters carry them), call `fill_missing_bead_areas(operation)`, which writes derived areas only where none was reported and returns how many entries it filled.

#### Two ways to count a layer

The dataframe carries two layer columns, and they answer different questions:

| Column | Meaning |
|--------|---------|
| `layer_index` | The **deposition layer** ordinal — a dense `0..n_layers-1` sequence over the layers that actually contain material. This is what `n_layers`, `generate_layers()`, `layer_range`, and `layer_times` all speak. |
| `geometric_layer_index` | The **raw height plane** ordinal, one per distinct height found along `layer_normal`, travel-only planes included. |

The two diverge on any file that z-hops or retracts at a height where nothing is printed. A part with 25 printed layers can easily span 56 height planes, so `geometric_layer_index` runs to 55 while `layer_index` stops at 24. Reach for `layer_index` when you mean "the layers of the part" and `geometric_layer_index` when you are debugging the layer detection itself — a non-monotonic `geometric_layer_index` points at a misaligned `layer_normal`, which `diagnostics.check_additive_part` will flag for you.

Rows that deposit nothing are attributed to the nearest deposition layer at or below them, so a z-hop counts against the layer just printed and per-layer times still sum to the whole print.

### Motion Profiles

A G-code file supplies geometry and a commanded feed rate. The velocity actually achieved along each move, and therefore the time the move takes, is determined by the machine controller. `MotionProfile` models that behavior: it converts a sequence of programmed moves into a timed trajectory using two-pass velocity planning with a junction deviation corner model, and assigns each move a `ConstantVelocity`, `Trapezoid`, or `SCurve` segment. A `G2` or `G3` arc is planned as chords of that model, grouped into one `ArcSegment`.

```python
from gcode_emulator.emulate.motion import MotionProfile, SCurve

planner = MotionProfile(
    max_acceleration=500.0,   # units/s^2, required for corner limiting
    max_velocity=100.0,       # units/s, ceiling on every move
    junction_deviation=0.05,  # length units, smaller means slower corners
)
planner.profile_type = SCurve  # Trapezoid is the default

machine.motion_profile = planner
```

[Motion Profiles](motion_profiles.md) covers the segment models, cornering, look-ahead planning, sampling a planned operation, and the `_apply_machine_constraints` hook for machine-specific rules. Calibrating these limits for a specific machine is covered in [Machine Settings](machine_settings.md).

## Custom Machines and Plugins

Machine classes live in a dynamic registry rather than a static map. A machine
self-registers by applying the `register` decorator, which takes a primary name
and any number of aliases:

```python
from gcode_emulator.emulate.machine import Machine
from gcode_emulator.emulate.registry import register

@register("acme", aliases=["acme_v2"])
class AcmePrinter(Machine):
    ...
```

Once the class has been imported, its name and aliases resolve anywhere a
machine string is accepted, and it appears in `list_supported_machines()`:

```python
import gcode_emulator as gr

operation = gr.gcode_to_operation("my_part.gcode", machine="acme")
```

Lookup is case-insensitive and ignores spaces and underscores, so `"Acme V2"`,
`"acme_v2"`, and `"acmev2"` are equivalent.

### Shipping a machine from a separate package

Third-party packages can contribute machines without `gcode-emulator` knowing
about them, by advertising the class through the `gcode_emulator.machines`
entry-point group:

```toml
# acme-gcode/pyproject.toml
[project.entry-points."gcode_emulator.machines"]
acme = "acme_gcode:AcmePrinter"
```

`gcode_emulator` calls `load_entry_points()` at import time, which loads every
class advertised in that group — so simply installing your package alongside
`gcode-emulator` makes the machine available. The entry-point value must point
at a class that is already decorated with `@register`; loading it is what
executes the decorator.

:::{note}
In 1.x this group was named `gcode_reader.machines`. The plugin registry never
shipped in a 1.x release, so no published plugin is affected by the rename.
:::

## Working with DataFrames

The DataFrame interface is the fastest path for data analysis. It returns a flat Pandas DataFrame where each row is a waypoint in the toolpath:

```python
import gcode_emulator as gr

df = gr.gcode_file_to_dataframe("my_part.gcode")
# Typical columns: x, y, z, feedrate, time, extrusion, ...
print(df.dtypes)
```

For additive-specific analysis (event series, layer data), use:

```python
event_series = gr.gcode_dataframe_to_event_series(df)
```

Or export directly from a G-code file:

```python
gr.export_event_series_from_gcode("my_part.gcode", output_path="events.csv")
```

## Exporters

Two exporters are available:

**`GcodeExporter`** converts parsed `Command` objects back to G-code strings or into a flat dict/DataFrame row. It uses the same syntax flavor system as the parser, so round-tripping between machines is straightforward. Custom exporters can be passed to any `Machine` at construction time.

**`VTKExporter`** is the most information-dense export option for additive parts. It converts an `AdditivePart` into a PyVista line-segment mesh where each cell is one deposition segment. All `ProcessData` scalars (feed rate, elapsed time, deposited volume, etc.) plus bead geometry and layer time are embedded as cell data, making the output directly usable in ParaView or any VTK-based pipeline for spatial analysis.

```python
from gcode_emulator.emulate.exporters import VTKExporter

# Export to a .vtk file
VTKExporter.additive_part_to_vtk(part, "output.vtk")

# Or get a PyVista PolyData object directly
mesh = VTKExporter.additive_part_to_polydata(part)
print(mesh.cell_data.keys())  # feed_rate, elapsed_time, deposited_volume, layer_time, ...

# Attach custom scalar data (e.g. measured temperature) per segment
mesh = VTKExporter.additive_part_to_polydata(part, custom_scalars={"temperature": temp_array})
```

### Verifying a write-out

`diff_gcode()` answers whether an operation still says what its source file said. Use it after modifying an operation to confirm you changed only what you meant to, and before writing a file you intend to run.

```python
import gcode_emulator as gr

operation = gr.gcode_to_operation("part.gcode", machine="desktop")

# ... modify the operation ...

for record in gr.diff_gcode("part.gcode", operation):
    print(record)      # line 412: value_changed (F 1800.0 -> 999.0)
```

The comparison is on **parsed words, not text**. A line and its write-out are equal when they would instruct the machine identically, so reordered words and numeric formatting (`S215` against `S215.0`) are not reported. Those are classified `formatting` and excluded unless you pass `include_unchanged=True`.

Each record carries the `source_line` it came from, the words on both sides, and a `change` of `value_changed`, `word_added`, `word_removed`, `line_added`, `line_removed`, `comment_changed`, `formatting`, or `unchanged`. `record.is_semantic` is True for the changes that would reach the machine.

Alignment is by source line, never by position — the reader drops parameter declarations and expands a modal group into several commands, so a command's index is not its line number.

An empty result means a clean round trip. A non-empty result on an *unmodified* operation means the exporter is not writing back what it read, which is worth investigating before running the file.

## Cost Estimates

`gcode_emulator.costing` turns a processed part into a first-order cost breakdown of part material, purged material, machine time, and overhead.

```python
import gcode_emulator as gr

bead = gr.emulate.additive_part.Bead(width=8.0, height=2.0, density=1.2e-6)
part = gr.gcode_to_additive_part("part.gcode", bead, machine="cincinnati")

model = gr.AdditiveCostModel(
    material_cost_per_mass=4.50,     # currency per mass_unit
    machine_cost_per_hour=95.0,
    fixed_overhead=250.0,            # once per job
    overhead_cost_per_hour=60.0,     # while the job holds the cell
)

estimate = gr.estimate_cost(part, model)
print(estimate.breakdown())   # {'part_material': ..., 'purged_material': ..., 'machine': ..., 'overhead': ..., 'total': ...}
```

### Overhead

Overhead has a flat part and an hourly part, and they add. `fixed_overhead` covers what a job costs once regardless of length — build sheet, program setup. `overhead_cost_per_hour` covers burden that accrues while the job occupies the cell.

Both default to zero. `AdditiveCostEstimate` reports `fixed_overhead` and `hourly_overhead` separately alongside their sum in `overhead_cost`, so a quote can be read back apart. Reach for the hourly part whenever a process decision changes build time: a flat fee cannot respond to it, and the estimate will not move when it should.

**Material is billed on what the emulator computed**, not on the bead cross-section you supplied. `deposited_volume` follows from the instruction set; a bead-derived volume would only be as good as the bead, and a default `Bead` carries a nominal area. Deposition is summed net of retractions, since filament pulled back is extruded again later.

**Purged material is billed too**, and reported apart from the part as `purged_mass` and `purged_material_cost`. It is bought and consumed even though it never reaches the part.

### Time by activity

`AdditiveCostEstimate.hours_by_activity` divides machine time among the activities in `gcode_emulator.costing.ACTIVITIES`, and the values sum to `hours`. Each process-data entry takes the first activity that applies:

| Activity | Entry |
|---|---|
| `purge` | purges material |
| `deposit` | moves and deposits material |
| `travel` | moves without depositing |
| `other` | retracts or primes without moving |
| `dwell` | takes time without moving or moving material |

`deposit` is the time spent extruding. `AdditiveCostEstimate.activity_costs()` prices each activity at the machine rate plus the hourly overhead rate, and its values sum to `machine_cost + hourly_overhead`.

```python
estimate.hours_by_activity   # {'deposit': ..., 'travel': ..., 'purge': ..., 'dwell': ..., 'other': ...}
estimate.activity_costs()    # the same keys, in currency
```

A `dwell` is a pause that the G-code states, such as `G4`.

### Cost per entry

`gr.cost_by_entry(part, model)` returns a DataFrame with one row per process-data entry. Its columns are `layer_index`, `activity`, `hours`, `machine_cost`, `overhead_cost`, `part_material_cost`, `purged_material_cost`, and `total`. The function reports entries and leaves grouping to the caller:

```python
entries = gr.cost_by_entry(part, model)
entries.groupby("layer_index")["total"].sum()                  # cost per layer
entries.groupby(["layer_index", "activity"])["hours"].sum()     # where each layer's time went
```

A material cost is `NaN` where an entry moves no material, and a retraction carries a negative part material cost because the material is extruded again later. `overhead_cost` holds the hourly overhead alone. The fixed overhead belongs to the job, so the entry totals plus `fixed_overhead` equal `estimate.total`.

An entry belongs to the layer at its end point, so the moves of a layer change count toward the layer they arrive at. `AdditivePart.layer_times` assigns a whole travel run to the layer it starts in, so the two can differ at the first and last layers while agreeing on the total.

### Declaring the mass unit

The library is unit-agnostic everywhere else, and costing is where that has to be resolved — a rate in currency per kilogram means nothing until something states what one unit of the part's computed mass is. Nothing is inferred:

```python
# Lengths in mm and density in kg/mm³ — mass already lands in kg
gr.AdditiveCostModel(material_cost_per_mass=4.50, machine_cost_per_hour=95.0)

# Mass lands in grams; price is per kg
gr.AdditiveCostModel(
    material_cost_per_mass=4.50,
    machine_cost_per_hour=95.0,
    mass_conversion=0.001,
)

# Priced per pound
gr.AdditiveCostModel(
    material_cost_per_mass=2.04,
    machine_cost_per_hour=95.0,
    mass_unit="lb",
    mass_conversion=2.2046,   # from kg
)
```

`AdditiveCostEstimate` carries every input beside every output — masses, volumes, hours, density, and the unit label — so an estimate can be checked by hand without re-deriving it.

This is a first-order estimate. It does not model scrap from failed builds, support removal, post-processing, or setup labor.

## Visualization

The `gcode_emulator.visualize` module provides helpers for 3D toolpath visualization using [Plotly](https://plotly.com/python/):

```python
import gcode_emulator as gr

operation = gr.gcode_to_operation("my_part.gcode", machine="cead")
gr.visualize.plot_operation(operation)
```

`plot_toolpath` and `plot_layer_times` draw static matplotlib figures. `plot_toolpath` colors each depositing move by its bead area by default, and `color_by` accepts the name of a process data field or one value per command:

```python
part = gr.gcode_to_additive_part("my_part.gcode", bead, machine="cead")
gr.visualize.plot_toolpath(part.operation)
gr.visualize.plot_layer_times(part)
```

## Analysis

The `gcode_emulator.analysis` module contains functions for computing statistics and event series from G-code data:

```python
from gcode_emulator import analysis

stats = analysis.gcode_dataframe_to_event_series(df)
```