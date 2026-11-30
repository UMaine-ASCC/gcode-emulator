import pytest
from gcode_emulator import read_gcode_line
from gcode_emulator.emulate.parsers import GcodeParser
from gcode_emulator.emulate import commands
from gcode_emulator.emulate._dataframe import gcode_file_to_dataframe
from gcode_emulator.emulate.machines.electroimpact import (
    ElectroImpact,
    ElectroImpactExtruder,
)


def test_parse_enable_lane_1():
    line = "N02 M301 S1 (enable 1 lane)"
    line_dict = read_gcode_line(line, flavor="electroimpact")
    assert all(key in line_dict.keys() for key in ["N", "M", "S", "comment"])

    parser = GcodeParser(syntax_name="electroimpact")
    command = parser.gcode_words_to_command(**line_dict)
    assert isinstance(command, commands.M)
    assert command.code == 301
    assert not command.is_modal_group
    assert (
        command.settings["S"] == 1
    )  # S will just linger in words until a special command type is created for M301


def test_parse_pellet_on():
    line = "N02 M09 (pellet head on)"
    line_dict = read_gcode_line(line, flavor="electroimpact")
    assert all(key in line_dict.keys() for key in ["N", "M", "comment"])

    parser = GcodeParser(syntax_name="electroimpact")
    command = parser.gcode_words_to_command(**line_dict)
    assert isinstance(command, commands.M)
    assert command.code == 9
    assert not command.is_modal_group


def test_parse_move_extrude():
    line = "N02 G1 X104.404 Y15.368 Z40.485 CP0.000 A-90.000 J21.159 F600 B0.000 K1.00"
    line_dict = read_gcode_line(line, flavor="electroimpact")
    assert all(
        key in line_dict.keys()
        for key in ["N", "G", "X", "Y", "Z", "A", "CP", "F", "J", "B", "K"]
    )

    parser = GcodeParser(syntax_name="electroimpact")
    command = parser.gcode_words_to_command(**line_dict)
    assert isinstance(command, commands.MoveExtrude)
    assert command.location == (104.404, 15.368, 40.485)
    assert command.feed_rate == 600
    assert command.extrusion_rate == 21.159

    # We can access the additional abstracted parameters via command.settings
    assert command.settings["rotation"] == [-90.0, 0.0]
    assert command.settings["extrusion_length"] == 1.0
    assert command.settings["line_number"] == 2


def test_parse_to_dataframe(tmp_path):
    gcode = """N34 M301 S1 (enable 1 lane)
N36 M09 (pellet head on)
N38 G1 X104.404 Y15.368 Z40.485 CP0.000 A-90.000 J21.159 F600 B0.000 K0.00
N40 G1 X104.404 Y15.328 Z40.485 CP0.000 A-90.000 J21.159 F600 B0.000 K1.00
N42 G1 X104.404 Y14.941 Z40.485 CP0.000 A-90.000 J21.159 F600 B0.000 K10.85
"""
    gcode_file = tmp_path / "electroimpact_test.mcd"
    gcode_file.write_text(gcode)

    df = gcode_file_to_dataframe(gcode_file, flavor="electroimpact")

    assert len(df) == 5
    assert all(
        col in df.columns for col in ["X", "Y", "Z", "A", "B", "J", "K", "F", "CP"]
    )

    # Verify X, Y, Z for the 3 movement rows (indices 2, 3, 4)
    assert df.loc[2, "X"] == 104.404
    assert df.loc[2, "Y"] == 15.368
    assert df.loc[2, "Z"] == 40.485
    assert df.loc[3, "Y"] == 15.328
    assert df.loc[4, "Y"] == 14.941

    # J (extrusion rate / bead area) is the same for all three movement lines
    assert all(df.loc[i, "J"] == 21.159 for i in range(2, 5))

    # K (cumulative extrusion length) increments across movement lines
    assert df.loc[2, "K"] == 0.0
    assert df.loc[3, "K"] == 1.0
    assert df.loc[4, "K"] == 10.85

    # F forward-filled for all movement rows
    assert all(df.loc[i, "F"] == 600 for i in range(2, 5))


def test_machine_init():
    machine = ElectroImpact()
    assert len(machine.tools) == 1
    assert isinstance(machine.tools[0], ElectroImpactExtruder)


def test_machine_volume_calculation(tmp_path):
    gcode = """N34 M301 S1 (enable 1 lane)
N36 M09 (pellet head on)
N38 G1 X104.404 Y15.368 Z40.485 CP0.000 A-90.000 J21.159 F600 B0.000 K0.00
N40 G1 X104.404 Y15.328 Z40.485 CP0.000 A-90.000 J21.159 F600 B0.000 K1.00
N42 G1 X104.404 Y14.941 Z40.485 CP0.000 A-90.000 J21.159 F600 B0.000 K10.85
N44 M10 (pellet head off)
N46 G1 X105.404
"""
    gcode_file = tmp_path / "electroimpact_vol.mcd"
    gcode_file.write_text(gcode)

    machine = ElectroImpact()
    operation = machine.gcode_file_to_operation(str(gcode_file))
    operation = machine.process_operation(operation)

    # Collect process_data only for Move commands (G1 moves)
    move_data = [
        pd
        for cmd, pd in zip(operation.commands, operation.process_data)
        if isinstance(cmd, commands.Move)
    ]

    bead_area = 21.159
    # Move 1: K=0.00, delta=0.00 -> volume=0
    assert move_data[0].deposited_volume == pytest.approx(0.0, abs=1e-6)
    # Move 2: K=1.00, delta=1.00 -> volume=21.159
    assert move_data[1].deposited_volume == pytest.approx(bead_area * 1.00, rel=1e-4)
    # Move 3: K=10.85, delta=9.85 -> volume=208.42
    assert move_data[2].deposited_volume == pytest.approx(bead_area * 9.85, rel=1e-4)
    # Move 4: Travel only -> volume = 0
    assert move_data[3].deposited_volume == 0


def test_machine_volume_no_k(tmp_path):
    """When K is absent, deposited volume falls back to bead_area * move distance."""
    gcode = """N36 M09 (pellet head on)
N38 G1 X100.000 Y0.000 Z0.000 A-90.000 J21.159 F600 B0.000
N40 G1 X110.000 Y0.000 Z0.000 A-90.000 J21.159 F600 B0.000
"""
    gcode_file = tmp_path / "electroimpact_no_k.mcd"
    gcode_file.write_text(gcode)

    machine = ElectroImpact()
    operation = machine.gcode_file_to_operation(str(gcode_file))
    operation = machine.process_operation(operation)

    move_data = [
        pd
        for cmd, pd in zip(operation.commands, operation.process_data)
        if isinstance(cmd, commands.MoveExtrude)
    ]

    assert len(move_data) == 2
    bead_area = 21.159
    # Move 2: 10 mm in X -> volume = 21.159 * 10
    assert move_data[1].deposited_volume == pytest.approx(bead_area * 10.0, rel=1e-4)
