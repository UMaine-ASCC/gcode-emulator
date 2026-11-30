"""
A Python library for reading, analyzing, and processing G-code files.

Quick Start:
    >>> import gcode_emulator as gr
    
    # Fast parsing (10-50ms, recommended for most use cases)
    >>> df = gr.gcode_file_to_dataframe('file.gcode', fast=True)
    >>> print(df[['x', 'y', 'z', 'time']].head())

    # Full machine emulation (slower but includes kinematics)
    >>> df = gr.gcode_file_to_dataframe('file.gcode', machine='cead', fast=False)

    # Or access the Operation object intermediate representation
    >>> operation = gr.gcode_to_operation('file.gcode', machine='cead')


    # List all supported machines
    >>> gr.list_supported_machines()
"""

from importlib.metadata import PackageNotFoundError, version as _dist_version

try:
    __version__ = _dist_version("gcode-emulator")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"

from . import read
from . import emulate
from . import analysis
from . import costing
from . import visualize
from . import interface

# Convenient machine access
from .emulate import machines

# Main entry points (high-level interface)
from .interface import (
    gcode_to_operation,
    gcode_to_additive_part,
    export_event_series_from_gcode,
    list_supported_machines,
    gcode_file_to_dataframe,
    gcode_file_to_dataframe_simple,
    operation_to_dataframe,
    diff_gcode,
)

# Costing
from .costing import (
    AdditiveCostModel,
    AdditiveCostEstimate,
    cost_by_entry,
    estimate_cost,
)

# Parsing functions
from .read import Encoding, read_gcode_file, read_gcode_line

# Analysis functions
from .analysis import gcode_dataframe_to_event_series

# Syntax support
from .syntax import flavors

__all__ = [
    # Version
    "__version__",
    # Submodules
    "read",
    "emulate",
    "analysis",
    "costing",
    "visualize",
    "interface",
    "machines",
    # Main entry points
    "gcode_to_operation",
    "gcode_to_additive_part",
    "export_event_series_from_gcode",
    "gcode_file_to_dataframe",
    "gcode_file_to_dataframe_simple",
    "operation_to_dataframe",
    "diff_gcode",
    "list_supported_machines",
    # Costing
    "AdditiveCostModel",
    "AdditiveCostEstimate",
    "estimate_cost",
    "cost_by_entry",
    # Parsing
    "read_gcode_file",
    "read_gcode_line",
    "Encoding",
    # Analysis
    "gcode_dataframe_to_event_series",
    # Syntax support
    "flavors",
]
