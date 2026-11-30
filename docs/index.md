# G-code Emulator

A Python library to parse, interpret, and emulate G-code programs for CNC machines and 3D printers. Designed for engineers, researchers, analysts, and developers.

:::{note}
**Renamed in 2.0.0.** This project was previously published as **G-code Reader**
(`gcode-reader` / `import gcode_reader`). The old import name still works but emits a
`DeprecationWarning` and will be removed in a future major release. See
[Migrating from gcode-reader 1.x](getting_started.md#migrating-from-gcode-reader-1x).
:::

## Installation

```bash
pip install gcode-emulator          # core
pip install "gcode-emulator[viz]"   # + PyVista / Plotly / Matplotlib
```

Requires Python 3.11 or newer.

**Key Features**

- **Customizable G-code Flavors** — Define and switch between G-code dialects.
- **Advanced Pre-processing** — Resolve G-code parameters, variables, and calculations.
- **Versatile Output** — Parse to Python objects or Pandas DataFrames. Export analysis files.
- **Process Emulation** — Simulate machine state (position, feed rate) for analysis.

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

```{toctree}
:maxdepth: 2
:caption: Documentation

getting_started
user_guide
motion_profiles
machine_settings
screw_calibration
autoapi/index
```

## Quick Example

```python
import gcode_emulator as gr

# Simplest: parse to a DataFrame
df = gr.gcode_file_to_dataframe("my_part.gcode")
print(df[["x", "y", "z", "time"]].head())

# Full emulation: parse to an Operation object
operation = gr.gcode_to_operation("my_part.gcode", machine="cead")
```

## Citation

If you use G-code Emulator in your research, please cite:

```bibtex
@software{garfield_2026_17645205,
  author    = {Garfield, Nick and Helten, Britt},
  title     = {G-code Emulator},
  month     = jul,
  year      = 2026,
  publisher = {University of Maine},
  version   = {2.0.0},
  doi       = {10.5281/zenodo.17645205},
  url       = {https://doi.org/10.5281/zenodo.17645205},
}
```

Please cite the version you actually used. The DOI above resolves to the project's
Zenodo record; each tagged release is archived under its own version DOI.
