<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/UMaine-ASCC/gcode-emulator/main/assets/branding/banner-dark.png">
    <img alt="G-code Emulator" src="https://raw.githubusercontent.com/UMaine-ASCC/gcode-emulator/main/assets/branding/banner-light.png" width="600">
  </picture>
</p>

A Python library for parsing, analyzing, and emulating G-code for CNC and additive manufacturing workflows.

`gcode-emulator` is designed for engineers, analysts, researchers, and developers who need to transform raw G-code into structured data, machine state simulation, and process event series.

# Features
* **Customizable G-code Flavors** — Define and switch between G-code dialects for different machines.
* **Advanced Pre-processing** — Resolve G-code parameters, variables, and calculations before parsing.
* **Versatile Output** — Parse to Python objects or Pandas DataFrames. Export to G-code or VTK.
* **Process Emulation** — Simulate machine state (position, feed rate, deposited volume) with two-pass velocity planning: junction-deviation corner limiting followed by forward and backward kinematic propagation, with trapezoidal or S-curve segment profiles.
* **Additive Part Queries** — Layer and segment-level geometric access to deposition process data via `AdditivePart`.
* **Export Abaqus-compatible process event series** — timestamped points with per-step process data for additive manufacturing analysis.

> **Renamed in 2.0.0.** This project was previously published as
> **G-code Reader** (`gcode-reader` / `import gcode_reader`). The old import
> name still works but emits a `DeprecationWarning` and will be removed in a
> future major release. See [Migrating from gcode-reader 1.x](#migrating-from-gcode-reader-1x).

## Installation

```bash
pip install gcode-emulator          # core
pip install "gcode-emulator[viz]"   # + PyVista / Plotly / Matplotlib for plotting and VTK export
```

Requires Python 3.11 or newer.

## Quick Start

The following script writes a small toolpath, parses it, and emulates a desktop printer. It requires no files from this repository.

```python
from pathlib import Path

import gcode_emulator as gr

Path("square.gcode").write_text(
    "G90\nM82\nG92 E0\n"
    "G0 X0 Y0 Z0.2 F6000\n"
    "G1 X50 Y0 E2 F1800\nG1 X50 Y50 E4\nG1 X0 Y50 E6\nG1 X0 Y0 E8\n"
    "G0 X0 Y0 Z0.4 F6000\n"
    "G1 X50 Y0 E10 F1800\nG1 X50 Y50 E12\nG1 X0 Y50 E14\nG1 X0 Y0 E16\n"
)

# Parse without emulation.
print(gr.gcode_file_to_dataframe_simple("square.gcode").head())

# Emulate a machine and report the time spent on each layer.
bead = gr.emulate.Bead(width=0.4, height=0.2)
part = gr.gcode_to_additive_part(
    "square.gcode", bead, machine="desktopam", layer_normal=(0, 0, 1)
)
print(part.layer_times)
print(f"{part.operation.get_total_elapsed_time():.1f} s in total")
```

## Core API

- `gcode_emulator.gcode_file_to_dataframe_simple(filepath, flavor="default")`
  - Parse G-code to a `pandas.DataFrame` without emulation.
- `gcode_emulator.gcode_file_to_dataframe(filepath, machine="default")`
  - Parse and emulate G-code through a machine model.
- `gcode_emulator.gcode_to_operation(filepath, machine="default")`
  - Load a G-code file as an `Operation` object.
- `gcode_emulator.export_event_series_from_gcode(filepath, machine="default")`
  - Export a process event series from G-code.
- `gcode_emulator.list_supported_machines()`
  - List available machine types and aliases.
- `gcode_emulator.read_gcode_file(filepath, flavor="default")`
  - Yield parsed G-code lines from a file.
- `gcode_emulator.read_gcode_line(line, flavor="default")`
  - Parse a single G-code line.


## Examples

The [examples/](examples/) directory holds one end-to-end notebook per machine family. Each notebook uses a G-code file tracked in this repository and draws the emulated toolpath.

| Notebook | Machine | G-code | Timing compared against |
|---|---|---|---|
| [Additive_MasterPrint](examples/Additive_MasterPrint.ipynb) | Ingersoll MasterPrint | hexagon and half-moon walls | slicer estimate |
| [Additive_BAAM](examples/Additive_BAAM.ipynb) | Cincinnati BAAM | 1000 mm thermometer | slicer estimate |
| [Additive_Flexbot](examples/Additive_Flexbot.ipynb) | CEAD AM Flexbot | 15-layer ramped wall | post-processor estimate |
| [Additive_Juggerbot](examples/Additive_Juggerbot.ipynb) | JuggerBot Tradesman | thermometer | slicer layer time |
| [Additive_ElectroImpact](examples/Additive_ElectroImpact.ipynb) | ElectroImpact | quarter tube | none |
| [Additive_Desktop](examples/Additive_Desktop.ipynb) | Desktop printer (PrusaSlicer) | drone | slicer estimate |
| [Subtractive_Hendrick5Axis](examples/Subtractive_Hendrick5Axis.ipynb) | Hendrick 5-axis CNC | NACA 2412 wing surface | none |
| [Custom_Machine](examples/Custom_Machine.ipynb) | A registered toy machine | generated hexagon | none |

The notebooks run from a clone of the repository:

```bash
git clone https://github.com/UMaine-ASCC/gcode-emulator.git
cd gcode-emulator
pip install ".[viz]" jupyter
jupyter lab examples/
```

[MotionProfile_P2PComparison.ipynb](examples/MotionProfile_P2PComparison.ipynb) compares point-to-point motion profiles.

## Supported Machines

| Class | Alias | Description |
|-------|-------|-------------|
| `CincinnatiBAAM` | `cincinnati`, `baam` | Cincinnati BAAM large-scale additive manufacturing machine |
| `CEADAMFlexbot` | `cead`, `flexbot` | CEAD AM Flexbot 5-axis robotic additive manufacturing system |
| `Hendrick` | `hendrick` | Hendrick 5-axis CNC |
| `Juggerbot` | `juggerbot` | JuggerBot Tradesman |
| `MasterPrint` | `ingersoll`, `masterprint` | Ingersoll MasterPrint large-scale additive manufacturing system |
| `ElectroImpact` | `electroimpact` | ElectroImpact 5-axis advanced manufacturing robot configured for large-scale additive manufacturing |
| `PrusaSlicerAM` | `desktop`, `prusa`, `prusaslicer` | Marlin desktop machine whose G-code was written by PrusaSlicer; reads machine limits from the slicer footer |
| `DesktopAM` | `desktopam` | Generic desktop AM machines with Marlin firmware |

Use `gcode_emulator.list_supported_machines()` to view the current runtime machine registry.

### Adding your own machine

A machine self-registers with the `@register` decorator. A `MachineSettings` subclass declares the constants the machine stores. The following script registers a machine and emulates the `square.gcode` file from the [Quick Start](#quick-start):

```python
import dataclasses

import gcode_emulator as gr
from gcode_emulator.emulate.extruders import StepperExtruder
from gcode_emulator.emulate.machine import Machine
from gcode_emulator.emulate.registry import register
from gcode_emulator.emulate.settings import MachineSettings


@dataclasses.dataclass(frozen=True)
class AcmeSettings(MachineSettings):
    max_acceleration: float = 800.0
    max_jerk: float = 5000.0
    junction_deviation: float = 0.05


@register("acme", aliases=["acme_v2"])
class AcmePrinter(Machine):
    settings_type = AcmeSettings

    def __init__(self, **options):
        super().__init__(tools=(StepperExtruder()), **options)


bead = gr.emulate.Bead(width=0.4, height=0.2)
part = gr.gcode_to_additive_part(
    "square.gcode", bead, machine="acme", layer_normal=(0, 0, 1)
)
print(part.layer_times)
```

[Custom_Machine.ipynb](examples/Custom_Machine.ipynb) works through the same steps with a plot.

To ship a machine from a *separate* package, advertise it through the
`gcode_emulator.machines` entry-point group in your `pyproject.toml`. It is then
discovered automatically whenever your package is installed alongside
`gcode-emulator`:

```toml
[project.entry-points."gcode_emulator.machines"]
acme = "acme_gcode:AcmePrinter"
```

## Migrating from gcode-reader 1.x

`gcode-reader` 1.x is now `gcode-emulator` 2.0. `import gcode_reader` continues to
work through a compatibility shim that emits a `DeprecationWarning` and resolves to
the very same module objects, so `isinstance` checks stay valid across both import
paths. The shim will be removed in a future major release.

| 1.x | 2.0 |
| --- | --- |
| `import gcode_reader as gr` | `import gcode_emulator as gr` |
| `pip install gcode-reader` | `pip install gcode-emulator` (add `[viz]` for plotting/VTK export) |
| `Operation.process_data_to_numpy(...)` | `Operation.process_data_to_numpy_dict(...)` |
| `interface.MACHINE_TYPE_MAP` | `list_supported_machines()` / `@register` / the `gcode_emulator.machines` entry point |
| `isinstance(cmd, Move)` matching coordinate-system changes | also check `isinstance(cmd, CoordinateSystemChange)` |

Two changes are silent — they will not raise, but results differ:

- **Fast-path time estimates are now in seconds for all flavors.** The dataframe
  path previously treated `F` as units/second for the `cead`, `juggerbot`,
  `cincinnati`, `ingersoll`, `hendrick`, and `electroimpact` flavors. Times from
  the fast path for those flavors are now 60× larger (and correct).
- **Visualization dependencies are optional.** If you relied on `pyvista`,
  `plotly`, or `matplotlib` arriving with the package, install the `viz` extra.

The full list of breaking changes is in [CHANGELOG.md](CHANGELOG.md).

## Development

Run the test suite with Poetry:

```bash
poetry run pytest
```

The test suite also runs from a clone with pip alone:

```bash
pip install ".[viz]" pytest
pytest
```

Format code with Black:

```bash
poetry run black .
```

Lint with Pylint:

```bash
poetry run pylint gcode_emulator
```

### Working with AI coding agents

If you are using an AI coding agent on this repository — Claude Code, Codex,
Copilot, or anything else — point it at [AGENTS.md](AGENTS.md). It states the
project's conventions, the verification steps, and the changes that need a human
decision rather than an agent's judgement. Agents must not push or open merge
requests without your approval.

### Contributing

Bug reports, questions, and pull requests are welcome on
[GitHub](https://github.com/UMaine-ASCC/gcode-emulator). This repository is
published from an internal one at each release, so pull requests are not merged
here; a maintainer may apply a change internally and then close the pull request.
[CONTRIBUTING.md](CONTRIBUTING.md) describes the development setup and the
license terms for contributions.

---

## Documentation

Install the docs dependencies and build the HTML output:

```bash
poetry install --with docs
cd docs
poetry run sphinx-build -M html . _build
```

Open `docs/_build/html/index.html` in a browser to view the result. This is the
same invocation CI uses to publish the site to GitHub Pages.

---

## Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17645205.svg)](https://doi.org/10.5281/zenodo.17645205)

```bib
@software{garfield_2026_17645205,
  author       = {Garfield, Nick and
                  Helten, Britt},
  title        = {G-code Emulator},
  month        = nov,
  year         = 2026,
  publisher    = {University of Maine},
  version      = {2.3.0},
  doi          = {10.5281/zenodo.17645205},
  url          = {https://doi.org/10.5281/zenodo.17645205},
}
```

Please cite the version you actually used. The DOI above resolves to the project's
Zenodo record; each tagged release is archived under its own version DOI.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

---

## Acknowledgments

This project was funded in part by the Accelerating Rapid Prototyping Phase 4 project: Polymer Naval Vessel and Army Shelter Prototypes that are Large Scale Additive Manufactured. Other Transaction Agreement Number: W15QKN-17-9-5555, Sub-Agreement Number: C5-23-1003.

Portions of this project — including code, documentation, and boilerplate — were developed with the assistance of generative AI tools. All AI-assisted contributions were reviewed, tested, and approved by the team prior to inclusion.
