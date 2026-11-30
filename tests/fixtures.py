import pytest
import os
import pandas as pd
import gcode_emulator as gr
import numpy as np
from gcode_emulator.emulate.tag_literals import *
from gcode_emulator.emulate.machine import Machine


@pytest.fixture
def default_syntax_minimal_line():
    return "G1 X0.0 Y0.0 Z0.5 F1800 E20 ;my comments"


@pytest.fixture
def default_syntax_line_parameters():
    return "G1 X#<_x_offset> Y20 F100", {"_x_offset": 10}


@pytest.fixture
def default_syntax_line_expresssion():
    return "G1 X[10 + [2*3 + [1+1]]]"


@pytest.fixture
def default_syntax_line_parameterized_fn_expression():
    return "G1 X10 A[#<a_offset> + COS[180]]", {"a_offset": 1}


@pytest.fixture
def gcode_test_filepath():
    path = os.path.join(os.path.dirname(__file__), r"gcode")
    files = [os.path.join(path, file) for file in os.listdir(path)]
    return {os.path.splitext(os.path.basename(x))[0]: x for x in files}


# NOTE: This is the model that the fixtures need to transition to over time
@pytest.fixture
def marlin_one_layer_square(tmp_path):
    gcode = f"""G1 X0.0 Y0.0 Z0.5 F1800.0
G1 X1.0 Y0.0 Z0.5 E1.5
G1 X1.0 Y1.0 Z0.5 E1.5 F2200.0
G1 X0.0 Y1.0 Z0.5 E1.5
G1 X0.0 Y0.0 Z0.5 E1.5
"""
    gcode_file = tmp_path / "marlin_square.gcode"
    with open(gcode_file, mode="w") as file:
        file.write(gcode)
    return gcode_file


@pytest.fixture
def baam_thermometer_fragment(tmp_path):
    gcode = f"""(BEGINNING LAYER: 1)
G0 W-3.958 (MOVE W - LAYER CHANGE)
M13 (INSET SPINDLE ADJUSTMENT)
M66 L0.1991 (SET ACCELERATION)
G0 X91.6958 Y2.0 (TRAVEL)
G0 X91.6958 Y31.9434 Z-3.4325 (TRAVEL LOWER Z)
M3 S50.0 (TURN EXTRUDER ON)
G4 P0.05 (DWELL)
G1 F49.2126 S36.0 X91.3948 Y34.0902 (INSET)
M5 (TURN EXTRUDER OFF)
"""
    gcode_file = tmp_path / "baam_thermometer_fragment.gcode"
    with open(gcode_file, mode="w") as file:
        file.write(gcode)
    return gcode_file


# cead testing
@pytest.fixture
def cead_source_line_sampler(tmp_path):
    """A CEAD file holding every case that breaks command-index arithmetic.

    Line 1 declares a parameter and is dropped by the reader, lines 2-4 are a
    comment/blank/comment run, line 6 is a modal group that expands into two
    commands, and line 8 declares another parameter. So the file's 9 lines
    produce 8 commands, and no offset maps one to the other.
    """
    gcode = """DEF REAL Z_COMP=0
;a leading comment

;another comment
N10 G1 X10 Y0 F500
N12 G54 G90
N14 G1 X20 Y0
DEF REAL X_COMP=0
N16 G1 X30 Y0
"""
    gcode_file = tmp_path / "cead_source_lines.mpf"
    gcode_file.write_text(gcode, encoding="utf-8")
    return gcode_file


@pytest.fixture
def cead_interlayer_ramp(gcode_test_filepath):
    return gcode_test_filepath["cead_interlayer_ramp"]


@pytest.fixture
def cead_syntax_minimal_line():
    return "N0 G1 X0.0 Y0.0 Z0.5 A180 B-180 C90 E0.000 ELX=0.5 F1800 ;my comments"


@pytest.fixture
def cead_syntax_line_parameters():
    return "G1 X10 Y20 F=(f_param)", {"f_param": 10}


@pytest.fixture
def test_CEAD_IC_line():
    return (
        "N56 X-25. Y274.377 Z3. A=0.0 B=0.0 C=0.0 ELX=2243.376850 E=IC(0.242 * ENGAGE_E_MULTIPLIER)",
        {"ENGAGE_E_MULTIPLIER": 1.2},
    )


@pytest.fixture
def adaone_small(gcode_test_filepath):
    return gcode_test_filepath["adaone_small"]


@pytest.fixture
def siemens_box_layer_1(gcode_test_filepath):
    return gcode_test_filepath["siemens_box_layer1"]


# Juggerbot testing
@pytest.fixture
def juggerbot_syntax_minimal_line():
    return "G1 F1500 X0.0 Y0.0 Z0.5 S20.0 ;my comments"


@pytest.fixture
def juggerbot_thermometer(gcode_test_filepath):
    return gcode_test_filepath["Juggerbot_Thermometer_L500_Mid_V2_1"]


# Cincinnati testing
@pytest.fixture
def cincinnati_syntax_minimal_line():
    return "G1 F1500 X0.0 Y0.0 Z0.5 S20.0 (my comments)"


@pytest.fixture
def cincinnati_syntax_bed_move_line():
    return "G0 W-0.2000 (SET INITIAL W HEIGHT)"


@pytest.fixture
def cincinnati_test_case(gcode_test_filepath):
    return gcode_test_filepath["Test_Cases_Box_1m_45deg"]


# Ingersoll testing
@pytest.fixture
def ingersoll_syntax_minimal_line():
    return "G1 X0.0 Y0.0 Z0.5 F1800 ;my comments"


@pytest.fixture
def ingersoll_extruder_line():
    return "EXTRUDER(100)"


@pytest.fixture
def ingersoll_test_hexagon(gcode_test_filepath):
    return gcode_test_filepath["Test_Cases_Test_Print_Hexagon_24x24"]


@pytest.fixture
def box_reprap(gcode_test_filepath):
    return gcode_test_filepath["box_reprap"]


@pytest.fixture
def hendrick_test_case(gcode_test_filepath):
    return gcode_test_filepath["hendrick_5axis"]


@pytest.fixture
def square_gcode_dataframe():
    return pd.DataFrame(
        data={
            "G": [0, 1, 1, 1, 1],
            "X": [0, 1, 1, 0, 0],
            "Y": [0, 0, 1, 1, 0],
            "Z": [0, 0, 0, 0, 0],
            "E": [0, 1, 2, 3, 4],
            "F": [1000, 1000, 1000, 1000, 1000],
            "tags": [
                START,
                MOVE_EXTRUDE,
                MOVE_EXTRUDE,
                MOVE_EXTRUDE,
                f"{MOVE_EXTRUDE}{END}",
            ],
        }
    )


@pytest.fixture
def config_test_filepath():
    path = os.path.join(os.path.dirname(__file__), r"config")
    files = [os.path.join(path, file) for file in os.listdir(path)]
    return {os.path.splitext(os.path.basename(x))[0]: x for x in files}


@pytest.fixture
def s2c_config_file(config_test_filepath):
    return config_test_filepath["slicer2_LFAM"]


@pytest.fixture
def ini_config_file(config_test_filepath):
    return config_test_filepath["PrusaMini"]


@pytest.fixture
def config_config_file(config_test_filepath):
    return config_test_filepath["Slic3r_PE"]


@pytest.fixture
def config_3mf_file(config_test_filepath):
    return config_test_filepath["boxes"]


@pytest.fixture
def cincinnati_cp1252_banner(tmp_path):
    """A Cincinnati fragment whose copyright banner is cp1252, not UTF-8.

    Written as bytes so the encoding is deliberate rather than an accident of
    the test runner's locale.
    """
    gcode = (
        "(Copyright \xa9 2024 Example Co)\r\n"
        "(G-Code Syntax: Cincinnati)\r\n"
        "G0 W-0.1575 (MOVE W - LAYER CHANGE)\r\n"
        "M3 S300 (TURN EXTRUDER ON)\r\n"
        "G1 F147.0 S179 X137.7550 Y19.9780 (PERIMETER)\r\n"
        "M5 (TURN EXTRUDER OFF)\r\n"
    )
    gcode_file = tmp_path / "cincinnati_cp1252_banner.nc"
    gcode_file.write_bytes(gcode.encode("cp1252"))
    return gcode_file


@pytest.fixture
def undecodable_gcode(tmp_path):
    """A file that is valid in neither UTF-8 nor cp1252.

    0x81 and 0x8D are unassigned in cp1252 and illegal in UTF-8, exercising the
    final errors="replace" rung.
    """
    gcode_file = tmp_path / "undecodable.gcode"
    gcode_file.write_bytes(b"(banner \x81\x8d)\nG1 X1.0 Y2.0 F1200\n")
    return gcode_file


@pytest.fixture
def baam_purge_fragment(tmp_path):
    """A BAAM layer that purges between two printed passes.

    The extruder stops, an M69 runs the screw off the part, and the file then
    travels back. Synthetic and small enough to reason about by hand.
    """
    gcode = """M3 S300 (TURN EXTRUDER ON)
G1 F60 X100 Y0 Z0 (PERIMETER)
M5 (TURN EXTRUDER OFF)
M69 F60 P30 S1 (PURGE ROUTINE)
G0 X100 Y0 Z0 (TRAVEL-GO BACK)
G0 X100 Y10 Z0 (TRAVEL)
M3 S300 (TURN EXTRUDER ON)
G1 X0 Y10 Z0 (PERIMETER)
M5 (TURN EXTRUDER OFF)
"""
    gcode_file = tmp_path / "baam_purge_fragment.nc"
    gcode_file.write_text(gcode)
    return gcode_file


@pytest.fixture
def baam_axis_fragment(tmp_path):
    """A BAAM fragment exercising each axis separately.

    One XY rapid, one pure Z-axis toolhead move, and two pure W table moves, so
    a test can pin down which limit governs which axis.
    """
    gcode = """G0 W-1.0 (MOVE W - LAYER CHANGE)
G1 F60 X10 Y0 Z0 (PERIMETER)
G0 X40 Y0 Z0 (TRAVEL)
G0 X40 Y0 Z-10 (TRAVEL LOWER Z)
G0 W-3.0 (MOVE W - LAYER CHANGE)
"""
    gcode_file = tmp_path / "baam_axis_fragment.nc"
    gcode_file.write_text(gcode)
    return gcode_file
