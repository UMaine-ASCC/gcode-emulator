# Getting Started

## Installation

G-code Emulator requires Python 3.11 or newer.

```bash
pip install gcode-emulator          # core
pip install "gcode-emulator[viz]"   # + PyVista / Plotly / Matplotlib for plotting and VTK export
```

### From source

Development from a checkout uses [Poetry](https://python-poetry.org/):

```bash
git clone https://github.com/UMaine-ASCC/gcode-emulator.git
cd gcode-emulator
poetry install --extras viz
```

To also install the notebook tooling (JupyterLab, ipykernel):

```bash
poetry install --with extras
```

## Migrating from gcode-reader 1.x

This project was previously published as **G-code Reader** (`gcode-reader`). In
2.0.0 the distribution became `gcode-emulator` and the import package became
`gcode_emulator`.

```python
import gcode_emulator as gr   # 2.0
```

`import gcode_reader` still works through a compatibility shim that emits a
`DeprecationWarning` and resolves to the very same module objects, so
`isinstance` checks remain valid across both import paths. The shim will be
removed in a future major release.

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

The full list of breaking changes is in the project changelog.

## Basic Usage

### Parse to a DataFrame

The simplest way to extract G-code data is via a Pandas DataFrame:

```python
import gcode_emulator as gr

df = gr.gcode_file_to_dataframe("my_part.gcode")
print(df[["x", "y", "z", "time"]].head())
```

### Parse to an Operation Object

For machine-aware emulation, use `gcode_to_operation`:

```python
import gcode_emulator as gr

operation = gr.gcode_to_operation("my_part.gcode", machine="cead")

# Iterate over individual commands
for cmd in operation.commands:
    print(cmd)
```

### Specify a Machine Type

Pass a machine alias to select machine-specific process emulation:

```python
operation = gr.gcode_to_operation("my_part.gcode", machine="cincinnati")
```

List all supported aliases at runtime:

```python
machines = gr.list_supported_machines()
print(list(machines.keys()))
```

### Use a Machine Class Directly

For more control, instantiate a machine class directly:

```python
from gcode_emulator.emulate.machines import CEADAMFlexbot

machine = CEADAMFlexbot()
operation = machine.gcode_file_to_operation("my_part.gcode")
```

### Parse an Additive Part

For additive manufacturing workflows, parse directly to an `AdditivePart`:

```python
import gcode_emulator as gr

part = gr.gcode_to_additive_part("my_part.gcode", machine="juggerbot")
```

## Reading Individual Lines

```python
from gcode_emulator import read_gcode_line, read_gcode_file

# Parse a single line
cmd = read_gcode_line("G1 X10.5 Y20.3 F3000")

# Read an entire file into a list of raw lines
lines = read_gcode_file("my_part.gcode")
```
