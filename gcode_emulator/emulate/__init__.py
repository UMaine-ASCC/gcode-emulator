"""
The `emulate` submodule provides tools to parse, process, and simulate G-code.

It translates raw G-code into structured data formats like pandas DataFrames 
and high-level `Operation` objects, enabling detailed analysis, modification,
and simulation of manufacturing processes.
"""

from . import _dataframe
from . import diagnostics
from . import commands
from . import operations
from . import motion
from . import statistics
from . import machines
from . import extruders
from . import config_files
from . import additive_part
from . import parsers
from . import exporters
from . import registry

# Explicit imports for heavily-used types to avoid verbose namespacing
# (e.g., operations.AdditiveProcessData everywhere)

from .tag_literals import *
from ._dataframe import insert_layer_indices_gcode_dataframe
from .diagnostics import (
    check_layer_grouping,
    check_extrusion,
    check_geometry,
    check_additive_part,
    format_layer_grouping_report,
    format_additive_part_report,
)
from .operations import (
    Operation,
    AdditiveOperation,
    SubtractiveOperation,
    ProcessData,
    AdditiveProcessData,
    SubtractiveProcessData,
)
from .additive_part import (
    AdditivePart,
    Bead,
    BeadShape,
    calc_bead_areas,
    fill_missing_bead_areas,
)
