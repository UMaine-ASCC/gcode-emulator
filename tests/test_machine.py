import dataclasses

import pytest
from unittest.mock import patch, call

import numpy as np
import pandas as pd

from gcode_emulator.emulate import motion
from gcode_emulator.emulate.machine import Machine
from gcode_emulator.emulate.machines import (
    CincinnatiBAAM,
    MasterPrint,
    Juggerbot,
    Hendrick,
    DesktopAM,
    PrusaSlicerAM,
    RepRap,
)
from gcode_emulator.emulate.exporters import GcodeExporter
from gcode_emulator.emulate.parsers import GcodeParser
from gcode_emulator.emulate.settings import MachineSettings, UnknownSettingError
from gcode_emulator.emulate.tools import Tool
from gcode_emulator.emulate.extruders import ScrewExtruder
from gcode_emulator.emulate.commands import (
    Command,
    Move,
    Dwell,
    M,
    MoveExtrude,
    Extrude,
)
from gcode_emulator.emulate.operations import (
    ProcessData,
    Operation,
    AdditiveOperation,
    AdditiveProcessData,
)

from .fixtures import (
    marlin_one_layer_square,
    baam_thermometer_fragment,
    gcode_test_filepath,
)


def test_machine_init_all():
    machine = Machine()
    machine = CincinnatiBAAM()
    machine = MasterPrint()
    machine = Juggerbot()
    machine = Hendrick()
    machine = DesktopAM()
    machine = PrusaSlicerAM()
    machine = RepRap()


def test_machine_initialization_defaults():
    """Tests that the machine initializes with default values."""
    machine = Machine()
    assert machine.tools == ()
    assert machine.home == (0, 0, 0)
    assert isinstance(machine.parser, GcodeParser)
    assert isinstance(machine.exporter, GcodeExporter)


def test_machine_initialization_with_options():
    """Tests that kwargs in __init__ are correctly converted to settings."""
    machine = Machine(max_feedrate=3000, max_acceleration=100)
    assert isinstance(machine.settings, MachineSettings)
    # max_feedrate states the velocity ceiling as a feed rate, so units/min.
    assert machine.settings.max_velocity == 50
    assert machine.settings.max_acceleration == 100


def test_options_is_an_alias_for_settings():
    """``options`` is retained as a documented alias after the rename."""
    machine = Machine(max_acceleration=100)
    assert machine.options is machine.settings

    machine.options = {"max_acceleration": 250}
    assert machine.settings.max_acceleration == 250


def test_unknown_setting_is_rejected():
    """A key the machine does not declare must not be silently absorbed.

    Bug: options accepted any keyword into a catch-all dict that almost nothing
    read back. Cause: **kwargs with no declared schema. Consequence: a mistyped
    or unsupported calibration silently did nothing.
    """
    with pytest.raises(UnknownSettingError) as excinfo:
        Machine(max_accel=500)

    assert "max_accel" in str(excinfo.value)
    assert "max_acceleration" in str(excinfo.value)


def test_machine_initialization_with_tools():
    """Tests initialization with tools and ensures settings are propagated."""
    tool1 = Tool()
    machine = Machine(tools=(tool1,), max_feedrate=1000)
    assert machine.tools == (tool1,)
    assert isinstance(machine.tools[0].settings, MachineSettings)
    assert machine.tools[0].settings.max_velocity == pytest.approx(1000 / 60.0)


def test_home_setter():
    """Tests the home property setter."""
    machine = Machine()
    machine.home = [10, 20, 30]  # should convert to tuple
    assert machine.home == (10, 20, 30)


## State Management
# ==============================================================================
def test_clear_history():
    """Tests that clear_history resets the machine's state."""
    tool = Tool()
    machine = Machine(tools=(tool,))
    machine.home = (1, 1, 1)  # Set a non-default home

    # Simulate a processed command
    machine._last_location = (10, 10, 10)
    machine._last_feed_rate = 1500
    machine._history.append(Command())

    machine.clear_history()

    assert machine._history == []
    assert machine._last_location == machine.home
    assert machine._last_feed_rate == 0.0


def test_clear_history_resets_positioning_state():
    """clear_history must reset position mode, coordinate system, and work offset.

    These carried modal state across process_operation calls with no reset
    path, so a second run on the same machine could inherit relative
    positioning or a work offset the first run left set.
    """
    machine = Machine()
    machine.absolute_position = False
    machine.coordinate_system = "work"
    machine.work_offset = (5.0, 5.0, 5.0)

    machine.clear_history()

    assert machine.absolute_position is True
    assert machine.coordinate_system == "machine"
    assert machine.work_offset == (0.0, 0.0, 0.0)


def _total_elapsed_time(operation):
    return sum(pd.elapsed_time for pd in operation.process_data if pd is not None)


def test_clear_history_restores_a_reprocessed_operations_timing(gcode_test_filepath):
    """clear_history() lets a reused machine reproduce a fresh machine's timing."""
    path = gcode_test_filepath["marlin"]

    fresh_time = _total_elapsed_time(DesktopAM().gcode_file_to_operation(path))

    reused = DesktopAM()
    reused.gcode_file_to_operation(path)
    reused.clear_history()
    reused_time = _total_elapsed_time(reused.gcode_file_to_operation(path))

    assert reused_time == pytest.approx(fresh_time)


## Command Processing
# ==============================================================================
def test_move_command_from_home():
    """Tests processing a single move from the default home position."""
    machine = Machine()
    move = Move(location=(10, 0, 0), feed_rate=1200)

    # Directly test the private _move method for isolation

    process_data = machine._move(move, ProcessData())

    assert process_data.location == (10, 0, 0)
    assert process_data.feed_rate == 1200
    assert process_data.relative_movement == (10, 0, 0)
    assert process_data.distance == pytest.approx(10.0)


def test_subsequent_move_command():
    """Tests a second move to ensure state is correctly maintained."""
    machine = Machine()
    move1 = Move(location=(10, 0, 0), feed_rate=1200)

    # Process first move to set the machine's state
    pd1 = machine._move(move1, ProcessData())
    machine._last_location = pd1.location
    machine._last_feed_rate = pd1.feed_rate

    # Second move
    move2 = Move(location=(10, 25, 0))  # No feed rate specified
    pd2 = machine._move(move2, ProcessData())

    assert pd2.location == (10, 25, 0)
    assert pd2.feed_rate == 1200  # Should preserve last feed rate
    assert pd2.relative_movement == (0, 25, 0)
    assert pd2.distance == pytest.approx(25)


def test_move_command_preserves_axes():
    """Tests that unspecified axes in a Move command retain their last position."""
    machine = Machine()
    machine._last_location = (10, 20, 30)
    move = Move(location=(15, None, 35))

    process_data = machine._move(move, ProcessData())

    assert process_data.location == (15, 20, 35)


def test_dwell_command():
    """
    Tests that a Dwell command is processed correctly.
    """
    machine = Machine()
    dwell = Dwell(time_s=5.5)
    process_data = machine.process_command(dwell)
    assert process_data.elapsed_time == 5.5


def test_baam_extrude_sequence():
    machine = CincinnatiBAAM()
    extruder = machine.tools[0]

    # NOTE: Typical sequence generated by Slicer2
    # M3 S300 (TURN EXTRUDER ON)
    # G4 P0.0500 (DWELL)
    # M10 (TURN ON EXTRUDER SERVOING)
    # G1 F141.0763 S85.5008 X125.0980 Y44.0097 (PERIMETER)
    # G1 X134.9020 Y44.0097 (PERIMETER)

    # We can create a parser and use the word map to manually create commandss
    parser = GcodeParser(syntax_name="cincinnati")
    word_map = parser.word_map

    # TURN EXTRUDER ON
    command = M.from_words(word_map, M=3, S=300)
    process_data = machine.process_command(command, AdditiveProcessData())
    assert extruder.last_extrusion_rate == 300.0
    assert extruder.last_deposited_volume == 0.0

    # DWELL (Waits for pressure to build up in the extruder)
    command = Dwell.from_words(word_map, G=4, P=0.05)
    process_data.elapsed_time = command.time_ms * 1000.0
    process_data = machine.process_command(command, AdditiveProcessData())
    assert extruder.last_extrusion_rate == 300.0
    assert extruder.last_deposited_volume == 0.0

    # TURN ON EXTRUDER SERVOING
    process_data = machine.process_command(M.from_words(word_map, M=10))
    assert extruder.last_extrusion_rate == 300.0
    assert extruder.last_deposited_volume == 0.0

    # PERIMETER
    process_data = machine.process_command(
        MoveExtrude.from_words(
            word_map, G=1, F=141.0763, S=85.5008, X=125.0980, Y=44.0097
        )
    )
    assert extruder.last_extrusion_rate == 85.5008

    # Movement only command. Need to verify that it is is still depositing
    command = Move.from_words(word_map, G=1, X=134.9020, Y=44.0097)
    process_data = machine.process_command(command)
    assert extruder.last_extrusion_rate == 85.5008

    # TURN EXTRUDER OFF
    command = M.from_words(word_map, M=5)
    process_data = machine.process_command(command)
    assert extruder.last_deposited_volume == 0.0
    assert extruder.last_extrusion_rate == 0.0


def test_baam_w_read_from_location():
    """W correction must read W from command.location[3], not command._words.
    A programmatically constructed Move has no _words["W"], so the old
    command._words.get("W") path would silently fall back to _last_w.
    W correction now happens in pass 3 of process_operation."""
    machine = CincinnatiBAAM()
    prev_z = machine._last_location[2]

    cmd = Move()
    cmd.location = (None, None, None, -3.958)  # W at index 3, no _words["W"]

    op = AdditiveOperation(commands=[cmd])
    op = machine.process_operation(op)

    assert op.process_data[0].location[2] == pytest.approx(prev_z - (-3.958))


def test_baam_w_axis_abs_z_calculation():
    """After a W layer-change move the subsequent Z-commanded move must
    produce abs_z = Z_cmd - W. W correction now happens in pass 3 of
    process_operation."""
    machine = CincinnatiBAAM()
    parser = GcodeParser(syntax_name="cincinnati")
    word_map = parser.word_map

    op = AdditiveOperation(
        commands=[
            Move.from_words(word_map, G=0, W=-3.958),
            Move.from_words(word_map, G=0, X=91.6958, Y=31.9434, Z=-3.4325),
        ]
    )
    op = machine.process_operation(op)

    assert op.process_data[1].location[2] == pytest.approx(-3.4325 - (-3.958))


def test_baam_w_only_move_roundtrip(tmp_path):
    """A pure W-axis line must survive parse → write unchanged."""
    line = "G0 W-3.958 (MOVE W - LAYER CHANGE)\n"
    gcode_file = tmp_path / "w_move.nc"
    gcode_file.write_text(line)

    machine = CincinnatiBAAM()
    machine.exporter.write_order = ("G", "F", "S", "W", "X", "Y", "Z", "L")
    operation = machine.gcode_file_to_operation(gcode_file)

    out_file = tmp_path / "w_move_out.nc"
    machine.write_gcode_file(out_file, operation)

    assert out_file.read_text() == line


def test_baam_extruder_initial_state():
    """Extruder must start off; a layer-change G0 W move before M3 deposits nothing."""
    machine = CincinnatiBAAM()
    assert machine.tools[0].on is False

    parser = GcodeParser(syntax_name="cincinnati")
    word_map = parser.word_map
    process_data = machine.process_command(
        Move.from_words(word_map, G=0, W=-3.958), AdditiveOperation
    )

    assert process_data.deposited_volume == 0.0


## Operation Processing and Motion Profile
# ==============================================================================
def test_process_operation_full():
    """Tests the main process_operation method."""
    machine = Machine(max_acceleration=100)

    commands = [
        Move(location=(10, 0, 0), feed_rate=600),
        Move(location=(10, 10, 0), feed_rate=1200),
    ]
    operation = Operation(commands=commands)

    processed_op = machine.process_operation(operation)

    assert len(processed_op.process_data) == 2
    assert processed_op.processed_by_machine == type(machine)

    # Check that motion profile was applied
    assert processed_op.process_data[0].elapsed_time > 0
    assert processed_op.process_data[1].elapsed_time > 0


def test_process_operation_caching():
    """Tests that an operation is not re-processed unless forced."""
    machine = Machine()
    operation = Operation(commands=[Move(location=(1, 1, 1))])

    # Mock the core processing logic to see if it's called
    with patch.object(
        machine,
        "apply_motion_profile_to_operation",
        wraps=machine.apply_motion_profile_to_operation,
    ) as mock_apply:
        # First call should run processing
        processed_op1 = machine.process_operation(operation)
        mock_apply.assert_called_once()

        # Second call should be cached and not run processing
        processed_op2 = machine.process_operation(processed_op1)
        mock_apply.assert_called_once()  # Still only called once

        # Third call with force=True should run processing again
        processed_op3 = machine.process_operation(processed_op2, force=True)
        assert mock_apply.call_count == 2


def test_process_data_velocity_profile_logic():
    """Tests cornering and velocity logic using the junction-deviation model."""

    machine = Machine(max_acceleration=100)
    commands = [
        Move(location=(10, 0, 0), feed_rate=600),  # 10 mm/s
        Move(location=(10, 10, 0), feed_rate=600),  # 10 mm/s
        Move(location=(20, 10, 0), feed_rate=600),  # 10 mm/s
    ]
    operation = machine.process_operation(Operation(commands=commands), force=True)

    assert len(operation.motion_profile) == 3

    # Junction velocity at a 90-degree corner:
    # v² = a_max * delta * sin(α) / (1 − sin(α)), α = π/4
    # v² = 100 * 0.05 * sin(π/4) / (1 − sin(π/4)) ≈ 12.07  ->  v ≈ 3.47 mm/s
    expected_corner_v = np.sqrt(
        100 * 0.05 * np.sin(np.pi / 4) / (1 - np.sin(np.pi / 4))
    )

    profile_0 = operation.motion_profile[0]
    assert profile_0.velocity(0) == pytest.approx(0.0)
    assert profile_0.elapsed_time > 0
    assert profile_0.velocity(profile_0.elapsed_time) == pytest.approx(
        expected_corner_v, abs=1e-4
    )

    profile_1 = operation.motion_profile[1]
    assert profile_1.velocity(0) == pytest.approx(expected_corner_v, abs=1e-4)
    assert profile_1.elapsed_time > 0
    assert profile_1.velocity(profile_1.elapsed_time) == pytest.approx(
        expected_corner_v, abs=1e-4
    )

    profile_2 = operation.motion_profile[2]
    assert profile_2.elapsed_time > 0
    assert profile_2.velocity(profile_2.elapsed_time) == pytest.approx(0.0)


## I/O and Data Conversion
# ==============================================================================
def test_operation_to_dataframe():
    """Tests conversion of a processed operation to a pandas DataFrame."""
    machine = Machine()
    commands = [Move(location=(10, 5, 0)), Dwell(time_s=2)]
    operation = Operation(commands=commands)

    df = machine.operation_to_dataframe(operation)

    print()
    print(df)

    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 2  # 2 rows for 2 commands

    # Check that data from both command and process_data are present
    assert "tags" in df.columns
    assert "X" in df.columns
    assert "distance" in df.columns

    # Verify some values
    assert df.loc[0, "X"] == 10
    assert df.loc[1, "elapsed_time"] == 2
    assert df.loc[1, "distance"] == 0  # Dwell has 0 distance


def test_gcode_read_write(marlin_one_layer_square, tmp_path):
    """This function verifies that writing an operation produced from a G-code file produces the same G-code"""

    machine = Machine()
    machine.exporter.write_order = ("G", "X", "Y", "Z", "E", "F")
    operation = machine.gcode_file_to_operation(marlin_one_layer_square)

    new_file = tmp_path / "new_file.gcode"
    machine.write_gcode_file(new_file, operation)

    with open(marlin_one_layer_square, mode="r") as file:
        original_lines = file.readlines()

    with open(new_file, mode="r") as file:
        new_lines = file.readlines()

    assert len(original_lines) == len(new_lines)
    for i, original_line in enumerate(original_lines):
        assert new_lines[i] == original_line


def test_baam_read_write(baam_thermometer_fragment, tmp_path):
    """This function verifies that writing an operation produced from a G-code file produces the same G-code for the BAAM. Tests variety of commands from M codes to moves to pure comments"""
    machine = CincinnatiBAAM()
    machine.exporter.write_order = ("G", "F", "S", "W", "X", "Y", "Z", "L")
    operation = machine.gcode_file_to_operation(baam_thermometer_fragment)

    new_file = tmp_path / "baam_new.nc"
    machine.write_gcode_file(new_file, operation)

    with open(baam_thermometer_fragment, mode="r") as file:
        original_lines = file.readlines()

    with open(new_file, mode="r") as file:
        new_lines = file.readlines()

    # print(original_lines)
    # print(new_lines)
    assert len(original_lines) == len(new_lines)
    for i, original_line in enumerate(original_lines):
        assert new_lines[i] == original_line


def test_absolute_machine_coordinates():
    machine = Machine()
    machine.coordinate_system = "machine"
    machine.absolute_position = True

    # Simulate a move to (10, 20, 30)
    cmd = Move(location=(10.0, 20.0, 30.0), feed_rate=100)
    pd = ProcessData()

    result = machine._move(cmd, pd)

    assert result.location == (10.0, 20.0, 30.0)
    assert result.distance == pytest.approx(37.416, 0.001)  # sqrt(10^2 + 20^2 + 30^2)
    assert machine._last_location == (10.0, 20.0, 30.0)


def test_absolute_work_coordinates():
    machine = Machine()
    machine.coordinate_system = "work"
    machine.work_offset = (100.0, 50.0, 25.0)
    machine.absolute_position = True

    # Command says (0, 0, 0) in WORK coordinates.
    # Machine should move to (100, 50, 25) in MACHINE coordinates.
    cmd = Move(location=(0.0, 0.0, 0.0), feed_rate=100)
    pd = ProcessData()

    result = machine._move(cmd, pd)

    assert result.location == (100.0, 50.0, 25.0)


def test_incremental_positioning_ignores_work_offset():
    machine = Machine()

    # Put the machine at a known starting point
    machine._last_location = (10.0, 10.0, 10.0)

    # Even if work offset is active, incremental moves should just add to last_location
    machine.coordinate_system = "work"
    machine.work_offset = (500.0, 500.0, 500.0)
    machine.incremental_position = True  # This sets absolute_position = False

    # Command a move of +5 in X, -5 in Y, 0 in Z
    cmd = Move(location=(5.0, -5.0, 0.0), feed_rate=100)
    pd = ProcessData()

    result = machine._move(cmd, pd)

    # Expected: (10+5, 10-5, 10+0) = (15, 5, 10)
    assert result.location == (15.0, 5.0, 10.0)


def test_partial_axis_movement():
    machine = Machine()
    machine._last_location = (10.0, 20.0, 30.0)
    machine.absolute_position = True
    machine.coordinate_system = "machine"

    # Command only updates X. Y and Z are None (omitted in G-code)
    cmd = Move(location=(50.0, None, None), feed_rate=100)
    pd = ProcessData()

    result = machine._move(cmd, pd)

    # Expected: X updates to 50, Y and Z remain 20 and 30
    assert result.location == (50.0, 20.0, 30.0)
    assert result.relative_movement == (40.0, 0.0, 0.0)
    assert result.distance == 40.0


## Tool Rotation
# ==============================================================================
def test_abc_to_tool_direction():
    import math

    s2 = math.sqrt(2)
    assert Machine.abc_to_tool_direction(0, 0, 0) == pytest.approx((0.0, 0.0, 1.0))
    assert Machine.abc_to_tool_direction(90, 0, 0) == pytest.approx(
        (0.0, -1.0, 0.0), abs=1e-6
    )
    assert Machine.abc_to_tool_direction(45, 0, 90) == pytest.approx(
        (0.0, -1 / s2, 1 / s2), abs=1e-6
    )


def test_tool_rotate_default_direction():
    """Commands without rotation leave tool_direction at the default (0, 0, 1)."""
    machine = Machine()
    result = machine._tool_rotate(Command(), ProcessData())
    assert result.tool_direction == (0, 0, 1)


def test_tool_rotate_updates_direction():
    """A command carrying rotation settings updates tool_direction on process_data."""
    machine = Machine()
    cmd = Command()
    cmd.settings = {"rotation": (90, 0, 0)}
    result = machine._tool_rotate(cmd, ProcessData())
    assert result.tool_direction == pytest.approx((0.0, -1.0, 0.0), abs=1e-6)


def test_tool_rotate_persists_across_commands():
    """tool_direction carries forward to subsequent commands that have no rotation."""
    machine = Machine()
    cmd_with_rotation = Command()
    cmd_with_rotation.settings = {"rotation": (90, 0, 0)}
    machine._tool_rotate(cmd_with_rotation, ProcessData())

    result = machine._tool_rotate(Command(), ProcessData())
    assert result.tool_direction == pytest.approx((0.0, -1.0, 0.0), abs=1e-6)


def test_tool_rotate_resets_on_clear_history():
    """clear_history resets tool direction back to (0, 0, 1)."""
    machine = Machine()
    cmd = Command()
    cmd.settings = {"rotation": (90, 0, 0)}
    machine._tool_rotate(cmd, ProcessData())

    machine.clear_history()
    assert machine._tool_direction == (0, 0, 1)


# ===========================================================================
# Motion limits: the motion profile is the single store
# ===========================================================================


@pytest.mark.parametrize("attribute", ["max_velocity", "max_acceleration", "max_jerk"])
def test_machine_limit_propagates_down_to_the_motion_profile(attribute):
    """Regression: a machine-level limit is the profile's, not a second copy.

    Limits used to live in two places and the code reconciling them fell back
    between them, so which was in force depended on touch order.
    """
    machine = Machine()

    setattr(machine, attribute, 1000)

    assert getattr(machine.motion_profile, attribute) == 1000
    assert getattr(machine, attribute) == 1000


@pytest.mark.parametrize("attribute", ["max_velocity", "max_acceleration", "max_jerk"])
def test_machine_limit_reads_through_to_the_motion_profile(attribute):
    """Writing the profile directly is the same assignment, seen from the machine."""
    machine = Machine()

    setattr(machine.motion_profile, attribute, 250)

    assert getattr(machine, attribute) == 250


def test_option_limits_are_pushed_onto_the_motion_profile():
    """Options are an input to the profile, not a store consulted at plan time."""
    machine = Machine(max_feedrate=3000, max_acceleration=100, max_jerk=7)

    assert machine.motion_profile.max_velocity == 50  # 3000 units/min
    assert machine.motion_profile.max_acceleration == 100
    assert machine.motion_profile.max_jerk == 7


def test_option_limits_are_reapplied_when_the_profile_is_replaced():
    """A subclass swapping in its own profile must not drop the caller's limits."""
    machine = Machine(max_acceleration=100)

    machine.motion_profile = motion.MotionProfile()

    assert machine.motion_profile.max_acceleration == 100


def test_get_motion_limits_reports_without_mutating():
    """get_motion_limits is a read of the profile, not a copy step."""
    machine = Machine()
    machine.max_acceleration = 42

    limits = machine.get_motion_limits()

    assert limits == {"velocity": None, "acceleration": 42, "jerk": None}
    assert machine.motion_profile.max_acceleration == 42


def test_settings_are_immutable():
    """Settings are frozen, so a limit cannot be edited behind the machine.

    Bug: options were mutated in place and only reached the planner if the
    caller remembered an explicit push. Cause: a mutable config object.
    Consequence: a set limit could silently never be applied.
    """
    machine = Machine()

    with pytest.raises(dataclasses.FrozenInstanceError):
        machine.settings.max_acceleration = 500


def test_replacing_settings_pushes_limits():
    """Assigning replaced settings re-pushes the limits with no explicit call."""
    machine = Machine()

    machine.settings = machine.settings.replace(max_acceleration=500)

    assert machine.max_acceleration == 500


# ---------------------------------------------------------------------------
# PrusaSlicer footer scan
# ---------------------------------------------------------------------------

_PRUSA_FOOTER_GCODE = """\
G1 X0 Y0 Z0.2 F1200
G1 X10 Y0 Z0.2 E1.0
; prusaslicer_config = begin
; machine_max_feedrate_x = 350,200
; machine_max_feedrate_z = 12,12
; machine_max_acceleration_x = 2500,1250
; machine_max_jerk_x = 9,8
; prusaslicer_config = end
"""


@pytest.fixture
def prusa_footer_file(tmp_path):
    """Minimal Marlin file carrying the footer keys, read and unread."""
    path = tmp_path / "footer.gcode"
    path.write_text(_PRUSA_FOOTER_GCODE)
    return str(path)


def test_prusaslicer_machine_reads_limits_from_footer(prusa_footer_file):
    machine = PrusaSlicerAM()
    assert (machine.max_velocity, machine.max_acceleration, machine.max_jerk) == (
        None,
        None,
        None,
    )

    machine.gcode_file_to_operation(prusa_footer_file)

    assert machine.motion_profile.max_velocity_x == 350.0
    assert machine.motion_profile.max_velocity_z == 12.0
    assert machine.motion_profile.max_acceleration_x == 2500.0
    # An axis limit is not a path ceiling.
    assert machine.max_velocity is None
    # machine_max_jerk_x is a velocity step in units/s, not a units/s^3 jerk.
    assert machine.max_jerk is None


def test_generic_desktop_machine_does_not_scan_for_a_footer(prusa_footer_file):
    """A machine with no PrusaSlicer footer inherited a scan that never matched.

    The scan lived on the generic base, so every Marlin machine paid for it and
    a non-PrusaSlicer file silently ran it to completion for nothing.
    """
    machine = DesktopAM()
    machine.gcode_file_to_operation(prusa_footer_file)

    assert machine.motion_profile.max_velocity_x is None
    assert machine.motion_profile.max_acceleration_x is None
    assert machine.max_jerk is None


def test_desktop_registry_name_still_reads_prusa_limits(prusa_footer_file):
    """machine="desktop" is the documented name and must not change behavior."""
    from gcode_emulator.emulate import registry

    machine = registry.get("desktop")()
    machine.gcode_file_to_operation(prusa_footer_file)

    assert machine.motion_profile.max_acceleration_x == 2500.0


def test_reprap_still_reads_prusa_limits(prusa_footer_file):
    machine = RepRap()
    machine.gcode_file_to_operation(prusa_footer_file)

    assert machine.motion_profile.max_acceleration_x == 2500.0


def test_configured_limits_beat_the_prusaslicer_footer(prusa_footer_file):
    """A footer records the slicer's printer profile, which can drift from the machine."""
    machine = PrusaSlicerAM(max_velocity_x=10.0)

    machine.gcode_file_to_operation(prusa_footer_file)

    assert machine.motion_profile.max_velocity_x == 10.0
    # A limit the settings leave unset still comes from the footer.
    assert machine.motion_profile.max_acceleration_x == 2500.0


def test_machines_do_not_share_a_default_parser_or_exporter():
    """Regression: default parser and exporter were built once as argument
    defaults, so every machine shared them and the last machine constructed
    set the dialect all others parsed and wrote with."""
    first = Machine()
    comment_pattern = first.parser.syntax["comment_re"].pattern
    location_words = list(first.exporter.syntax["word_map"]["location"])

    # Different dialects: parenthesized comments and a fourth location axis.
    other = CincinnatiBAAM()
    Juggerbot()

    assert first.parser is not other.parser
    assert first.exporter is not other.exporter
    assert first.exporter is not Machine().exporter
    assert first.parser.syntax["comment_re"].pattern == comment_pattern
    assert list(first.exporter.syntax["word_map"]["location"]) == location_words


@pytest.mark.parametrize("machine_type", [Machine, DesktopAM, RepRap, MasterPrint])
def test_feed_rate_time_base_has_one_store(machine_type):
    """Regression: a machine carried its own feed-rate time base that disagreed
    with the motion profile's, so converting a limit back to feed-rate units
    with it gave the wrong value."""
    machine = machine_type()

    assert not hasattr(machine, "feed_rate_time_base_s")
    assert machine.motion_profile.feed_rate_time_base_s == 60.0


_E_RESET_AT_LAYER_CHANGE = """G21
G90
G92 E0
G0 X0 Y0 Z0.5 F6000
G1 X40 Y0 E4 F1500
G1 X40 Y20 E6
G0 Z1.0
G92 E0
G1 X40 Y0 E4
G1 X40 Y20 E6
G91
G1 X-40 E4
G1 Y-20 E2
G90
"""


@pytest.mark.parametrize("machine_type", [DesktopAM, RepRap])
def test_e_reset_and_incremental_mode_deposit_forward(machine_type, tmp_path):
    """Regression: G92 E0 was ignored and G91 left E absolute, so moves after a
    layer-change reset or inside an incremental block deposited negative
    volume."""
    path = tmp_path / "reset.gcode"
    path.write_text(_E_RESET_AT_LAYER_CHANGE)

    operation = machine_type().gcode_file_to_operation(str(path), AdditiveOperation)
    deposited = [
        data.deposited_volume
        for command, data in zip(operation.commands, operation.process_data)
        if isinstance(command, MoveExtrude)
    ]

    assert deposited == pytest.approx([4.0, 2.0, 4.0, 2.0, 4.0, 2.0])
    # Presetting a position moves nothing and deposits nothing.
    for command, data in zip(operation.commands, operation.process_data):
        if type(command).__name__ == "SetPosition":
            assert data.distance == 0.0
            assert data.deposited_volume == 0.0


def test_m82_after_g91_keeps_e_absolute():
    """On a Marlin machine G91 makes E relative until an M82 says otherwise."""
    machine = DesktopAM()
    parser = machine.parser
    lines = ["G91", "M82", "G1 X1 E4", "G1 X1 E6"]
    operation = machine.process_operation(
        AdditiveOperation(commands=[parser.gcode_line_to_command(l) for l in lines])
    )
    assert [d.deposited_volume for d in operation.process_data[2:]] == pytest.approx(
        [4.0, 2.0]
    )
