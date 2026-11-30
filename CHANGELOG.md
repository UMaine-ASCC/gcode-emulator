# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- Append ONE bullet per change to the flat list below, prefixed with Added:,
     Changed:, Fixed:, or Removed:. The release author groups them into Keep a
     Changelog sections when cutting the release.

     There are deliberately no ### subsection headings here. CHANGELOG.md uses
     git's union merge driver (.gitattributes) so parallel branches never
     conflict, but union aligns by line position: branches adding different
     numbers of bullets push a following heading out of alignment and it gets
     duplicated. A flat list has nothing to misalign.

     Never rewrite an existing bullet — union silently keeps both copies of any
     line two branches edit, instead of conflicting. See AGENTS.md. -->

## [Unreleased]

## [2.3.0] - 2026-11-30

> **Migration note:** `machine_max_jerk_x` no longer sets a jerk limit (a
> firmware "jerk" and `max_jerk` are different physical quantities; see
> Removed, below). `traverse_feed_rate` is renamed `travel_velocity`;
> `travel_feed_rate`/`traverse_feed_rate` still work as feed-rate spellings
> of the same limit. `machine="desktopam"` now resolves to the generic
> Marlin base with no PrusaSlicer footer scan — `machine="desktop"` and
> `"reprap"` are unchanged and still get that scan via the new
> `PrusaSlicerAM`. `MachineOptions` is gone; `machine.options` remains as a
> documented alias for `machine.settings`, and an unrecognized settings key
> now raises instead of being silently absorbed.
>
> `Machine.feed_rate_time_base_s` is removed;
> `machine.motion_profile.feed_rate_time_base_s` is the single feed-rate time
> base. `machine_max_feedrate_*` and `machine_max_acceleration_*` now set the
> per-axis limits instead of the path limits. `gcode_file_to_dataframe(fast=True)`
> tags comment, mode-change, dwell, and rapid rows differently (see Fixed,
> below), which can move the `#START`, `#END`, and `#POST_PRINT` rows. On
> `DesktopAM` and its subclasses, `G90` and `G91` now switch the extruder axis
> too, until an `M82` or `M83` overrides it.

### Added

- A Motion Profiles documentation page covering segment models, cornering,
  and look-ahead planning.
- A Screw Calibration documentation page covering what a screw calibration
  holds, how its coefficients are fitted from bead trials, and which machines
  use it (#135).
- `MachineSettings.from_file()` reads a hand-written `.json`, a slicer
  export (`.ini`, `.config`, `.s2c`, `.3mf`), or a G-code header, keeping the
  keys the machine declares and logging the rest at DEBUG.
- `config=` on any machine constructor, so
  `MasterPrint(config="my_folder/Masterprint.json")` configures a machine
  from a file. Explicit keyword arguments override the file.
- `docs/machine_settings.md` covers calibrating a machine locally, the unit
  convention, precedence, and the entry-point route for keeping proprietary
  physics in a private package. `*.machine.json` is gitignored.
- `settings=` on `gcode_to_operation`, `gcode_to_additive_part`,
  `gcode_file_to_dataframe`, and `export_event_series_from_gcode` accepts a
  mapping, a JSON file path, or a `MachineSettings`. A
  `GCODE_EMULATOR_SETTINGS` environment variable configures a machine with
  no code change at all.
- `MachineSettings` declares what a machine accepts as validated fields.
- `PrusaSlicerAM` holds the PrusaSlicer footer scan that `DesktopAM` used to
  carry, so a Marlin machine whose G-code has no such footer no longer
  inherits a scan that cannot match. `"prusa"` / `"prusaslicer"` are new
  aliases for it.
- `diff_gcode()` compares a source G-code file against what would be written
  back out, reporting each difference against the source line it came from.
  Also available as `Machine.diff_gcode_file()`.
- `gcode_emulator.costing` estimates what an `AdditivePart` costs with
  `estimate_cost` and an `AdditiveCostModel`, billed on emulated
  `deposited_volume` rather than the nominal bead model.
  `AdditiveCostEstimate.breakdown()` reports part material, purged material,
  machine time, and overhead, which sum to the total.
- `AdditiveCostModel.overhead_cost_per_hour` charges overhead against machine
  time on top of `fixed_overhead`, so an estimate responds to a process change
  that lengthens the build.
- `AdditiveCostEstimate.hours_by_activity` and `activity_costs()` divide
  machine time and its cost among deposit, travel, purge, dwell, and other.
  `cost_by_entry` costs each process-data entry with its layer index and
  activity, and leaves grouping to the caller (#134).
- `ScrewCalibration` maps a designed flow to the screw speed the controller
  sets, through a `screw_calibration` setting that the Juggerbot, Cincinnati
  BAAM, and CEAD AM Flexbot accept. `screw_rpm` and `commanded_bead_area` join
  `AdditiveProcessData`; `bead_area` holds the area deposited. The Juggerbot
  models the deposited bead area under an operator `rpm_override` (#135).
- `visualize.plot_toolpath` and `visualize.plot_layer_times` draw static
  matplotlib figures, the toolpath colored by bead area or any per-command value.
- `SetPosition` command for `G92` on the `default` flavor. `G92 E<n>` presets the stepper extruder position, so an extrusion after a layer-change `G92 E0` no longer deposits a negative volume. Axis words are parsed and not yet applied. `DesktopAM` and its subclasses now follow Marlin's rule for the extruder axis: `G91` makes `E` relative and `G90` makes it absolute, until an `M82` or `M83` overrides it.
- A project logo and wordmark in `assets/branding`, shown in the README
  header (light and dark) and as the docs sidebar logo and favicon.

### Changed

- Releases are published from https://github.com/UMaine-ASCC/gcode-emulator,
  with docs on GitHub Pages and wheels on PyPI; project URLs point there.
- `Tool.settings` raises `TypeError` unless given a `MachineSettings`, and
  `Config.settings` raises `TypeError` unless given a mutable mapping or
  `None`.
- The BAAM example notebook reads its Slicer2 config through
  `infer_settings` and converts a traverse rate as a per-minute feed rate.
  Treating it as per-second put the emulated build time 11% over the
  slicer's estimate; per-minute lands within 0.5%.
- The `MotionProfile` acceleration keyword is spelled `max_acceleration`, on
  the BAAM and MasterPrint profiles as well. `MasterPrintMotionProfile`
  takes `junction_deviation` in place of `angle_factor`.
- `max_feedrate` is read as a feed rate. It states the same ceiling as
  `max_velocity` but in units/min, so it is divided by 60 on the way in
  rather than taken at face value; a limit given as a feed rate used to be
  applied 60x too high. Marlin's `machine_max_feedrate_*` is already
  units/s and is unchanged.
- The rapid rate is `travel_velocity`, in units/s, replacing the
  `traverse_feed_rate` field. `travel_speed`, `travel_feed_rate`, and
  `traverse_feed_rate` all state or convert to the same limit now.
- `MotionProfile` and `MachineSettings` accept per-axis limits
  `max_velocity_x/y/z` and `max_acceleration_x/y/z`, enforced along each
  segment's direction alongside the path limits. `machine_max_feedrate_*` and
  `machine_max_acceleration_*` set these instead of `max_velocity` and
  `max_acceleration`, and `machine_max_feedrate_e` is no longer read.

### Fixed

- G2/G3 arcs are planned and measured along the arc. `ProcessData.distance`
  holds the arc length, the planner splits each arc into chords within
  `junction_deviation` and returns one `ArcSegment` per move, and
  `gcode_file_to_dataframe(fast=True)` measures the same length. `R`-form and
  out-of-plane arcs warn and keep the straight-line plan (#133).
- `Operation.sample_motion_profile` returned the acceleration and jerk
  columns shifted one position left, dropping both magnitudes and leaving
  the last two columns as uninitialized values.
- A BAAM purge location follows reassigned settings instead of being
  resolved once at construction, so settings applied after a machine is
  built no longer leave an M69 purging at a stale point.
- A machine name or alias containing a space or underscore is reachable.
  `register` stored keys verbatim while `get` normalised them, so a plugin
  registering `acme_v2` could never be selected.
- `traverse_feed_rate` and `junction_deviation` reach the motion planner.
  Both were accepted and stored but never read back, so a calibrated rapid
  rate ran at the class default and cornering never changed.
- `ScrewExtruder` reports relative extrusion immediately after
  construction. It set the mode on the shared options after the base class
  had already read them, so a new tool reported absolute until its history
  reset.
- MasterPrint volumetric (`CA`) mode billed 1000x the material it should.
  The bead cross-section was converted from mm^2/1000 twice, once by the
  machine reading the word and again by the screw model, so every
  deposited volume, mass, cost and flow rate in that mode was wrong by
  three orders of magnitude.
- Volumetric deposition is billed by the distance travelled rather than
  commanded feed rate times elapsed time. A move ramping from rest takes
  longer than `distance / feed`, so every bead start was charged material
  the geometry never received. Stationary extrusion, a bead-start dwell
  among it, still bills against the commanded rate.
- `VTKExporter` builds deposition segments as lines. Connectivity was
  passed to `pv.PolyData` positionally, landing in the faces slot, so every
  segment became a degenerate polygon and PyVista drew nothing.
- Fractional G and M codes parse instead of raising. A flavor declares its
  codes as `int`, so `M862.3` and `G38.2` aborted the read of the whole
  file. A code keeps its fraction where it has one and stays an `int`
  where it does not.
- A non-depositing row taller than every printed layer (a pre-print park,
  for instance) had its time billed to the last layer instead of the
  first. Row position now breaks the tie that height alone could not.
- `M82`/`M83` wrote back with no M code at all, because
  `Config.from_words()` never populated `code`. Built via the constructor
  instead, matching how every other `M`-code command already round-trips.
- A `Config` built via `from_words()` could reach callers with
  `settings = None` instead of `{}`, a public attribute every other
  command guarantees is a dict. `Config.settings` is now a property that
  coerces `None` to `{}`.
- `T0` wrote back as an empty line on the `default` and `cead` flavors,
  which had no `tool` word_map entry. Both now declare `tool` and format
  it as an integer, matching `hendrick`.
- A dwell was written with every dwell word a flavor declares (`G4 P500`
  wrote back as `G4 P500.0 S0.5`) instead of the one it was read with.
- `Machine.clear_history()` now also resets position mode, coordinate
  system, and work offset, matching what `__init__` establishes. A caller
  who reprocesses more than one operation on the same `Machine` should
  call it between runs, documented now on `process_operation` itself.
- `MotionProfile` planning with `SCurve` and `max_jerk` now sizes speed changes with the jerk-limited ramp, so short segments no longer run position backward or overstate `elapsed_time`.
- `MotionProfile` decelerates into a slower following segment instead of
  cruising to its end and dropping speed instantly, which undercounted time on
  every feed-rate drop.
- each `Machine` builds its own default parser and exporter, so constructing a machine of another dialect no longer changes how existing machines parse and write G-code.
- `gcode_file_to_dataframe(fast=True)` no longer tags a rapid (`G0`) row `#MOVE_EXTRUDE` or `#PRIME_NOZZLE` from a forward-filled extrusion word, matching full emulation's classification of travel moves.
- fast-path tag exclusions now apply, so a comment row is tagged `#COMMENT` alone, a stationary mode-change or dwell row no longer carries `#PRIME_NOZZLE` or `#MOVE_EXTRUDE`, and no row repeats a tag. `StepperExtruder` keeps a running E position across `M82`/`M83` and `G90`/`G91` switches, so the first absolute extrusion after a relative block deposits the correct volume.

### Removed

- `MachineOptions` and its seven per-flavor subclasses. Its only remaining
  caller was config-file parsing, which now lives in
  `emulate/config_files.py` as plain functions and a per-flavor pattern
  table.
- The `machine_max_jerk_x` alias. A firmware "jerk" is an instantaneous
  velocity step in units/s, not the units/s^3 quantity `max_jerk` means, so
  a slicer footer or config no longer sets a jerk limit. `max_jerk` is
  unchanged and still settable directly.
- `DesktopAM._config`'s dead M82/M83 branch. `AbsoluteExtrusion`/
  `RelativeExtrusion` are `Config` subclasses, not `M` subclasses, so
  `isinstance(command, commands.M)` never matched it; the mode is set via
  `extruders.py`'s dispatch on the command classes directly.
- `Machine.feed_rate_time_base_s`. It was never read and contradicted the motion profile on Marlin machines; `machine.motion_profile.feed_rate_time_base_s` is the single feed-rate time base.

## [2.2.0] - 2026-08-26

> **Migration note (Cincinnati BAAM):** every `CincinnatiBAAM` speed option
> (`max_xy_speed`, `z_speed`, `w_table_speed`, `travel_speed`) is now G-code
> length units per **second**. `max_xy_speed` used to be divided by 60; a
> config that passed it in units per minute will now emulate 60× faster
> motion until the value is converted. An unconfigured `w_table_speed` no
> longer defaults to 50 units/s.

### Added

- `Encoding` names the codecs a G-code file is likely to arrive in.
  Members are `str`, so they are interchangeable with plain codec names and any
  codec Python knows is still accepted.

### Changed

- American spelling throughout names, comments, docstrings, and docs.
- AGENTS.md caps an explanatory comment at 30 words and bars pasting
  measurements, filenames, or G-code from real production files into source
  comments. Google docstrings stay complete; only the explanatory body is capped.
- The motion profile is the single store for motion limits. `Machine`
  gains `max_velocity` / `max_acceleration` / `max_jerk` properties that proxy
  straight onto it, so `machine.max_acceleration = 1000` sets it on the model;
  option-derived limits are pushed onto the profile via the new
  `Machine.apply_option_limits()` whenever options or the profile are assigned;
  and `get_motion_limits()` now reports the profile without mutating it. Limits
  previously lived in two places and were reconciled by falling back between
  them, so which one was in force depended on what had been touched first.

### Fixed

- An invalid `encoding` argument raises where it was passed. The readers
  are generators, so an unknown codec previously surfaced as a `LookupError` on
  the caller's first iteration, far from the call that caused it.
- Config commands export their G-code word rather than the abstract
  word_map concept, so a BAAM `M69 F200 P45 S3` purge round-trips instead of
  becoming `F200.0 CONFIG69.0 S3.0`, and `Purge.code` now reports its M number
  like every other config command.
- BAAM axis limits and their unit convention. Every `CincinnatiBAAM` speed
  option is now G-code units per second (`max_xy_speed` was being divided by 60
  while `z_speed` and `w_table_speed` were not); a vertical move is limited by
  `z_speed` rather than the much slower `w_table_speed`, which could never apply
  to a Z-axis move; an unconfigured W-table speed leaves table moves untimed and
  warns instead of inventing 50 units/s; `get_motion_limits` no longer overwrites
  limits a machine subclass configured itself; and an optional `travel_speed`
  runs G0 rapids at the traverse rate instead of the modal print feed.
- BAAM `M69` purges are modeled as timed, off-part waste. Dwell duration
  now comes from a per-flavor `units.dwell_time` table instead of being implied
  by the `time_s`/`time_ms` word-map name, so Cincinnati `P` reads as seconds;
  purged material is reported in a new `AdditiveProcessData.purged_volume` rather
  than counting as part deposition; `ScrewExtruder` honors `Tool.on` so a purge
  no longer leaves the screw "running" through every following travel; and an
  optional `purge_location` (or `purge_x`/`purge_y`/`purge_z`) models the move
  off the part that the G-code never states.
- G-code files that are not valid UTF-8 no longer fail to load. Decoding
  falls back UTF-8 → cp1252 → UTF-8 with replacement and warns which it used, and
  an `encoding` argument is now threaded through `gcode_to_operation`,
  `gcode_to_additive_part`, `gcode_file_to_dataframe`,
  `export_event_series_from_gcode`, and `Machine.gcode_file_to_operation` for
  callers that want to choose. ORNL Slicer 2's copyright banner made every file
  it emits unloadable.
- `MotionProfile` now forces the junction velocity to zero on both sides of a dwell,
  instead of treating it as a straight-through corner and carrying the pre-dwell velocity
  through the following segment.
- `SCurve` caps target/final velocity when a segment can't reach its required exit
  velocity within its own distance under the jerk limit, instead of silently overshooting
  `final_position`.
- `MotionProfile.from_process_data` now carries a segment's actual final_velocity
  forward as the next segment's entry velocity, so a local velocity reduction (e.g. the
  `SCurve` case above) no longer produces an unphysical velocity jump between segments.

## [2.1.0] - 2026-08-03

### Added

- **`geometric_layer_index`** column on `AdditivePart.dataframe`, appended last,
  preserving the raw per-height-plane ordinals that `layer_index` used to hold.
  The pure geometric layering stays available for debugging without re-running
  the clustering.
- `_dataframe.insert_deposition_layer_indices_gcode_dataframe()` performs the
  renumbering. `insert_layer_indices_gcode_dataframe()` is unchanged and remains
  a pure geometric utility.
- `check_additive_part` reports `n_geometric_planes` and `n_travel_only_planes`,
  and `format_additive_part_report` prints them when they differ from
  `n_layers`. The gap between the two counts is expected on z-hop files.
- **`emulate.calc_bead_areas(source)`** returns the bead cross-sectional area of
  every process data entry, accepting an `AdditiveOperation`, a
  `ProcessDataArrays`, or a list of `AdditiveProcessData`. Machines that encode
  bead area in the G-code (ElectroImpact `J`, JuggerBot bead-area mode,
  MasterPrint) are reported verbatim; everywhere else the area is derived as
  `deposited_volume / distance`. Entries with no bead — travels, retractions,
  and zero-distance commands such as dwells and primes — are `NaN` rather than
  `0.0`. No aggregate is returned: bead width varies within a print, so
  reducing the result to a single number is left to the caller.
- **`emulate.fill_missing_bead_areas(source)`** writes those derived areas back
  onto process data entries whose `bead_area` is `None`, leaving
  machine-reported values untouched, and returns the number of entries filled.
- **`Bead.from_area` accepts `layer_height` and `shape`.** Passing
  `layer_height` solves for the bead width from a known height, which is the
  usual LFAM case; it takes precedence over `aspect_ratio` when both are given.
- `Bead`, `BeadShape`, `AdditivePart`, and the two functions above are now
  importable from the `gcode_emulator.emulate` namespace directly.
- **`Command.source_line`** — every command parsed from a file now names the
  1-based line it came from, stamped by `read.read_gcode_file` as it enumerates
  the file (#114). Commands split out of one modal-group line all report that
  line; a command not parsed from a file (built by hand, or via
  `GcodeParser.gcode_line_to_command`, which is handed a bare string) reports
  `None`.

  Only the reader can supply this. It expands modal groups into several
  commands and drops parameter declarations entirely, so command index and line
  number are related by no fixed offset — a 9-line CEAD file with two `DEF`
  lines and one modal group yields 8 commands stamped `2, 3, 4, 5, 6, 6, 7, 9`.
  Parsed commands retain no handle to align against after the fact.

  `commands` → `process_data` is already 1:1, so a consumer can read the source
  line straight off `operation.commands[i]`. Enables source-panel ↔ toolpath
  cross-highlighting in gcode-visualizer and strata.
- **`source_line` column** on the dataframe from
  `_dataframe.gcode_file_to_dataframe()`, carrying the same values.
- **`AGENTS.md`** — contract for AI coding agents, stating the conventions
  already practised in the source and naming an exemplar for each. Tool-agnostic;
  `.claude/CLAUDE.md` imports it and `.github/copilot-instructions.md` points at
  it. Agents must not push or open merge requests without human approval.
- **`AGENTS.local.md`** — gitignored, for machine-specific setup that must not
  ship to other contributors.
- **`.gitlab/merge_request_templates/Agent.md`** — What / Why / How / Review
  focus, under ~200 words, written for a reviewer rather than as a record.
- `CHANGELOG.md` is merged with git's union driver so parallel branches stop
  conflicting on the `[Unreleased]` section.
- **`.claude/settings.json`** — Claude Code permission grants, replacing an
  untracked local config that had accreted ~60 permission entries, many naming
  the pre-2.0 `gcode_reader` package and a Python 3.10 virtualenv that no
  longer exists, and encoded no project conventions at all.

### Changed

- **Behavioral:** `layer_index` on `AdditivePart.dataframe` and the internal
  layer dataframe changes meaning from *raw height-plane ordinal* to
  *deposition-layer ordinal*, and `layer_times` keys change with it. Code that
  worked around the old mismatch by feeding raw plane ordinals into
  `layer_range`, `visualize.plot_layers(layer_index=...)`, or the VTK exporter
  will now select different layers. Use `geometric_layer_index` where the old
  meaning is wanted.
- `diagnostics.check_additive_part` runs its layer-grouping checks against
  `geometric_layer_index` when present. Those checks exist to catch a misaligned
  `layer_normal`, which is a question about the geometry rather than about the
  deposition indexing.

### Fixed

- **Layers past a travel-only plane were unreachable.**
  `insert_layer_indices_gcode_dataframe` indexes every height plane, travel-only
  planes included, while `AdditivePart.n_layers` counts only the planes that
  deposit. Any file that z-hops left gaps in `layer_index`, so
  `generate_layers()` — which walks `range(0, n_layers)` — yielded travel-only
  planes as empty layers and never reached the printed layers above them.
  `box_reprap.gcode` lost its top 2 layers of 200; the Juggerbot thermometer
  fixture lost 13 of 25. `visualize.plot_layers`, `VTKExporter` layer ranges,
  and `layer_times` all inherited the truncation.

  `layer_index` is now renumbered over the layers that actually contain
  deposition, so it is a dense `0..n_layers-1` sequence that agrees with
  `n_layers` and `generate_layers()`. Rows that deposit nothing are attributed
  to the nearest deposition layer at or below their height, which keeps
  per-layer elapsed times summing to the whole print.
- **`Bead.from_area` inverted the wrong area equation.** It solved a plain
  rectangle regardless of shape while constructing a bead with the default
  `ROUNDED_RECTANGLE`, so `Bead.from_area(4.0).area` returned `4.71`. It now
  inverts the equation of the requested shape, and
  `Bead.from_area(a, shape=s).area == a` holds. Behavioral: callers that relied
  on the old math with a rounded-rectangle bead will get different (correct)
  dimensions.
- **`Bead.from_area(area)` raised `TypeError`.** `density` was annotated
  (`density: 1000.0`) rather than defaulted, making it a required positional
  argument. It now defaults to `1000.0`.
- `Bead.from_area` raises `ValueError` on degenerate input (non-positive area,
  aspect ratio, or layer height; a rounded rectangle narrower than it is tall)
  instead of silently returning an impossible bead.

## [2.0.0] - 2026-07-28

The project is renamed from **G-code Reader** (`gcode-reader`) to
**G-code Emulator** (`gcode-emulator`). See the migration guide below.

### Breaking changes

- **Package renamed.** The distribution is now `gcode-emulator` and the import
  package is `gcode_emulator`. A compatibility shim keeps `import gcode_reader`
  working with a `DeprecationWarning`; the shim will be removed in a future
  major release.
- **Plugin entry-point group renamed** from `gcode_reader.machines` to
  `gcode_emulator.machines`. (The plugin registry never shipped in a 1.x
  release, so no released plugin is affected.)
- **Fast-path time estimates are now in seconds for all flavors.** The
  dataframe path treated `F` as units/second for the `cead`, `juggerbot`,
  `cincinnati`, `ingersoll`, `hendrick`, and `electroimpact` flavors, while
  full machine emulation has always treated `F` as units/minute. Times from
  the fast path for these flavors are now 60× larger (correct) than in 1.x.
- **`Operation.process_data_to_numpy` renamed** to
  `Operation.process_data_to_numpy_dict` (it returns a dict of arrays keyed by
  attribute name). No alias is provided.
- **Static `MACHINE_TYPE_MAP` removed** from the interface module. Machines
  self-register via the `@register` decorator; third-party machines register
  through the `gcode_emulator.machines` entry-point group.
- **`WorkCoordinates` and `MachineCoordinates` are no longer `isinstance` of
  `Move`.** They now derive from the new `CoordinateSystemChange` base class.
- **`BAAMMotionProfile.max_veloicty_w` renamed** to `max_velocity_w`, correcting
  a misspelling. The constructor keyword was already spelled `max_velocity_w`,
  so only code reading the attribute directly is affected.
- **Python ≥ 3.11 required** (3.10 reaches end-of-life in October 2026).
- **numpy ≥ 1.26, < 3** — numpy 2.x is now supported and is the locked
  version.
- **Visualization dependencies are optional.** `pyvista`, `plotly`, and
  `matplotlib` moved to the `viz` extra: `pip install gcode-emulator[viz]`.

### Added

- `diagnostics` module: extrusion, geometry, layer-grouping, and
  cross-cutting sanity checks for `AdditivePart`.
- Electroimpact machine support; Juggerbot support updates; BAAM maintenance.
- Third-party machine plugins via the `gcode_emulator.machines` entry-point
  group.
- Point-to-point motion support and motion-profile updates.
- Scalar process data in `VTKExporter`.
- `register_process_data` / `make_process_data` for extensible
  operation → ProcessData dispatch.
- Sphinx documentation site (built in CI, published via GitLab Pages).
- Faster dataframe aggregation of process data and commands.
- `__version__` is derived from installed distribution metadata; the version
  is defined once, in `pyproject.toml`.

### Fixed

- Non-Extrude commands no longer inherit the previous Extrude's
  `deposited_volume`.
- Extruders honor the M82/M83 absolute/relative extrusion modes;
  deposition volumes are now correct for relative-E (M83) G-code.
- Distance-limited trapezoid ramp phases no longer take zero time at zero
  delta-v (#113).
- CEAD layer ramp bug; melt-pump cumulative extrusion was treated as
  absolute extrusion.
- Layer grouping for non-axis-aligned layer normals.
- MasterPrint parsing and emulation bugs.
- `interface` docstrings no longer reference the removed `MACHINE_TYPE_MAP`;
  they point at `list_supported_machines()` and the machine registry instead.
- Malformed reStructuredText in the `CincinnatiBAAM`, `MasterPrint`, `Trapezoid`,
  and `SCurve` docstrings (lists with no preceding blank line) that rendered as
  block quotes in the published API documentation.

### Documentation

- README and docs site document the rename, the compatibility shim, and the
  1.x → 2.0 migration path.
- New guide for registering custom machines with `@register` and shipping them
  from a separate package via the `gcode_emulator.machines` entry-point group.
- Getting Started corrected: it advertised Python 3.10+ and a clone URL that
  does not exist.
- Sphinx version is read from the installed distribution instead of being
  regex-scraped out of `pyproject.toml`.

### Packaging

- Project metadata migrated to the PEP 621 `[project]` table, adding the
  Apache-2.0 license declaration, trove classifiers, keywords, and project
  URLs. Dependency constraints are unchanged.
- Build backend switched from `poetry-core` to `hatchling`. `poetry-core`
  emits only the first author into distribution metadata regardless of
  configuration, so released artifacts credited a single author; `hatchling`
  implements the PEP 621 mapping and preserves both authors and their order.
  Poetry still manages the dependency groups and the lock file, and
  `poetry build` delegates to the declared backend.
- CI verifies the committed `poetry.lock` instead of regenerating it, tests on
  Python 3.11/3.12/3.13, runs `pylint`, builds the distribution, and smoke-tests
  the built wheel to confirm it ships both `gcode_emulator` and the deprecated
  `gcode_reader` shim.

### Migration guide (1.x → 2.0)

| 1.x | 2.0 |
| --- | --- |
| `import gcode_reader as gr` | `import gcode_emulator as gr` (old name works but warns) |
| `pip install gcode-reader` | `pip install gcode-emulator` (add `[viz]` for plotting/VTK export) |
| `Operation.process_data_to_numpy(...)` | `Operation.process_data_to_numpy_dict(...)` |
| `interface.MACHINE_TYPE_MAP` | `@register` decorator / `gcode_emulator.machines` entry point |
| `isinstance(cmd, Move)` matching coordinate-system changes | also check `isinstance(cmd, CoordinateSystemChange)` |
| Fast-path `time` column (six flavors above) | values are now real seconds (60× larger) |

## [1.1.1] and earlier

See the git tag history (`v1.1.1`, `v1.1.0`, `1.0.0-beta`, `0.1_Alpha`) for
changes before this changelog was introduced.
