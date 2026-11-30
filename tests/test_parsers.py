import pytest
import pandas as pd

from gcode_emulator.emulate.parsers import GcodeParser
from gcode_emulator.emulate import commands as cmds
from .fixtures import (
    default_syntax_minimal_line,
    marlin_one_layer_square,
    gcode_test_filepath,
    cead_source_line_sampler,
)


def test_gcode_words_handle_comments():
    parser = GcodeParser()
    assert isinstance(parser._gcode_words_handle_comments(raw=";comment"), cmds.Comment)
    assert isinstance(
        parser._gcode_words_handle_comments(comment=";comment"), cmds.Comment
    )

    assert parser._gcode_words_handle_comments() is None
    assert parser._gcode_words_handle_comments(G=1, X=12) is None


def test_gcode_words_handle_dwell():
    parser = GcodeParser()
    command: cmds.Dwell = parser._gcode_words_handle_dwell(G=4, P=1000)
    assert isinstance(command, cmds.Dwell)
    assert command.time_ms == 1000

    assert parser._gcode_words_handle_dwell(G=1, X=1000) is None


def test_gcode_words_handle_arc_movement():
    parser = GcodeParser()
    command: cmds.Arc = parser._gcode_words_handle_movement(
        extrude=False, mill=False, G=2, X=1, Y=1, I=2, J=3
    )
    assert isinstance(command, cmds.Arc)
    assert tuple(command.arc_center) == (2, 3)
    assert tuple(command.location) == (1, 1, None)  # always 3D


def test_gcode_words_handle_movement():

    parser = GcodeParser()
    command: cmds.Arc = parser._gcode_words_handle_movement(
        extrude=False, mill=False, G=2, X=1, Y=1, I=2, J=3
    )
    assert isinstance(command, cmds.Arc)
    assert tuple(command.arc_center) == (2, 3)
    assert tuple(command.location) == (1, 1, None)  # always 3D

    command: cmds.Move = parser._gcode_words_handle_movement(
        extrude=False, mill=False, G=1, X=1, Y=1, F=1000
    )
    assert isinstance(command, cmds.Move)
    assert tuple(command.location) == (1, 1, None)  # always 3D
    assert command.feed_rate == 1000

    command: cmds.MoveExtrude = parser._gcode_words_handle_movement(
        extrude=True, mill=False, G=1, X=1, Y=1, F=1000, E=10
    )
    assert isinstance(command, cmds.MoveExtrude)
    assert tuple(command.location) == (1, 1, None)  # always 3D
    assert command.feed_rate == 1000
    assert command.extrusion_rate == 10
    assert command.deposited_volume is None


def test_gcode_words_to_command():
    parser = GcodeParser()
    command: cmds.MoveExtrude = parser.gcode_words_to_command(G=1, X=1, F=1000, E=12)
    assert isinstance(command, cmds.MoveExtrude)
    assert tuple(command.location) == (1, None, None)
    assert command.feed_rate == 1000
    assert command.extrusion_rate == 12
    assert command.deposited_volume is None


def test_defualt_syntax_line_to_commands(default_syntax_minimal_line):
    parser = GcodeParser()
    command = parser.gcode_line_to_command(default_syntax_minimal_line)
    assert isinstance(command, cmds.MoveExtrude)
    assert command.extrusion_rate == 20.0
    assert command.feed_rate == 1800.0
    assert tuple(command.location) == (0, 0, 0.5)


def test_default_syntax_file_to_commands(marlin_one_layer_square):
    parser = GcodeParser()
    commands = parser.gcode_file_to_commands(marlin_one_layer_square)

    assert len(commands) == 5

    # G-code file contents
    # G1 X0.0 Y0.0 Z0.5 F1800
    # G1 X1.0 Y0.0 Z0.5 E1.5
    # G1 X1.0 Y1.0 Z0.5 E1.5 F2200
    # G1 X0.0 Y1.0 Z0.5 E1.5
    # G1 X0.0 Y0.0 Z0.5 E1.5
    assert isinstance(commands[0], cmds.Move)
    assert all(isinstance(cmd, cmds.MoveExtrude) for cmd in commands[1:])
    assert all(cmd.extrusion_rate == 1.5 for cmd in commands[1:])
    assert all(cmd.location[2] == 0.5 for cmd in commands)


def test_ingersoll_gcode_lines():
    """Test case can be used to spot check unique Ingersoll MasterPrint G-code lines"""
    parser = GcodeParser(syntax_name="ingersoll")

    # cmds.Extrude()
    command = parser.gcode_line_to_command("EXTRUDE(100)")
    assert isinstance(command, cmds.Extrude)
    assert command.extrusion_rate == 100.0

    # cmds.Dwell
    command = parser.gcode_line_to_command("G4 F200")
    assert isinstance(command, cmds.Dwell)
    assert command.time_s == 200

    # G90 is now parsed as AbsolutePosition (a Config subclass)
    command = parser.gcode_line_to_command("G90")
    assert isinstance(command, cmds.AbsolutePosition)

    # F setting update
    # This ensures that Parser._gcode_words_handle_single_setting_update functions properly
    command = parser.gcode_line_to_command("N100 F2000")
    assert isinstance(command, cmds.FeedRate)
    assert not isinstance(command, cmds.Move)
    assert command.code == 2000


def test_cead_gcode_lines():
    """Test case can be used to spot check CEAD AM Flexbot G-code lines"""

    parser = GcodeParser(syntax_name="cead")
    command: cmds.MoveExtrude = parser.gcode_line_to_command(
        "N56 X-25. Y274.377 Z3. A=0.0 B=0.0 C=0.0 ELX=2243.376850 E=IC(0.242)"
    )
    assert isinstance(command, cmds.MoveExtrude)
    assert tuple(command.location) == (-25, 274.377, 3.0)
    assert command.extrusion_rate == 0.242


def test_cincinnatti_gcode_lines():

    parser = GcodeParser(syntax_name="cincinnati")
    command: cmds.Move = parser.gcode_line_to_command(
        "G0 W-0.1500 (MOVE W - LAYER CHANGE)"
    )
    assert isinstance(command, cmds.Move)
    assert tuple(command.location) == (None, None, None, -0.15)

    command: cmds.Config = parser.gcode_line_to_command("M3 S300 (TURN EXTRUDER ON)")
    assert isinstance(command, cmds.Config)
    assert command.code == 3
    assert (
        "S" in command.to_dict()["settings"]
        and command.to_dict()["settings"]["S"] == 300
    )

    command: cmds.Purge = parser.gcode_line_to_command("M69 F200 P45 S3 (PURGE)")
    assert isinstance(command, cmds.Purge)
    # P is SECONDS here, per flavors["cincinnati"]["units"]["dwell_time"].
    assert command.time_s == 45
    assert command.time_ms == 45_000
    assert command.extrusion_rate == 3.0
    assert command.feed_rate == 200.0


def test_hendrick_gcode_lines():
    parser = GcodeParser(syntax_name="hendrick")

    # TODO
    # hendrick uses grouped G-codes
    # Right now we don't handle that correctly
    command = parser.gcode_line_to_command("G70 G80 G90")
    print(command.to_dict())


def test_parser_df_to_commands():
    parser = GcodeParser()

    df = pd.DataFrame(
        [
            {"raw": "; DataFrame Test", "comment": "DataFrame Test"},  # cmds.Comment
            {"raw": "M123", "M": 123, "comment": ""},  # cmds.Config
            {
                "raw": "G1 X0 Y0 Z1 I1 J1 E10 F200",
                "G": 1,
                "X": 0,
                "Y": 0,
                "Z": 1,
                "I": 1,
                "J": 1,
                "E": 10,
                "F": 200,
                "comment": "",
            },  # cmds.ArcExtrude
            {
                "raw": "G4 P0.2500 ;DWELL",
                "G": 4,
                "P": 0.2500,
                "comment": "DWELL",
            },  # cmds.Dwell
        ]
    )
    commands = parser.dataframe_to_commands(df)
    assert len(commands) == 4

    # cmds.Comment
    assert type(commands[0]) == cmds.Comment
    assert commands[0].comment == "DataFrame Test"
    assert commands[0].G is None

    # cmds.Config
    assert type(commands[1]) == cmds.M
    assert commands[1].comment == ""
    assert commands[1].code == 123
    assert commands[1].M == 123

    # cmds.ArcExtrude
    assert type(commands[2]) == cmds.ArcExtrude
    assert commands[2].comment == ""
    assert commands[2].G == 1
    assert commands[2].extrusion_rate == 10
    assert commands[2].feed_rate == 200
    assert commands[2].arc_center == (1, 1)
    assert commands[2].location == (0, 0, 1)

    # cmds.Dwell
    assert type(commands[3]) == cmds.Dwell
    assert commands[3].comment == "DWELL"
    assert commands[3].G == 4
    assert commands[3].time_ms == 0.2500
    assert commands[3].time_s == 0.2500 / 1000


def test_m_command_modal_group():
    parser = GcodeParser()
    command = parser.gcode_line_to_command(line="M1 M2 M3")
    assert len(command.code) == 3
    assert command.is_modal_group


def test_raw_text_command_preservation():
    parser = GcodeParser()
    command = parser.gcode_line_to_command(line="G1 ;comment")
    assert command.raw == "G1 ;comment"

    command = parser.gcode_words_to_command(G=1, comment="comment", raw="G1 ;comment")
    assert command.raw == "G1 ;comment"


def test_positioning_gcodes():
    # Ensures that absolute and incremental positioning are parsed correctly as AbsolutePosition
    parser = GcodeParser()
    command = parser.gcode_line_to_command(line="G90")
    assert isinstance(command, cmds.AbsolutePosition)

    command = parser.gcode_line_to_command(line="G91")
    assert isinstance(command, cmds.IncrementalPosition)


def test_work_offset_gcodes():
    parser = GcodeParser()

    # G54 without coordinates — command type, no location
    command = parser.gcode_line_to_command(line="G54")
    assert isinstance(command, cmds.WorkCoordinates)
    assert command.location == (None, None, None)

    # G54 with XYZ coordinates — location is captured via Move inheritance
    command = parser.gcode_line_to_command(line="G54 X10.0 Y20.0 Z5.0")
    assert isinstance(command, cmds.WorkCoordinates)
    assert command.location == (10.0, 20.0, 5.0)

    # G54 with partial coordinates — only specified axes populated
    command = parser.gcode_line_to_command(line="G54 X10.0 Y20.0")
    assert isinstance(command, cmds.WorkCoordinates)
    assert command.location == (10.0, 20.0, None)

    # G53 without coordinates
    command = parser.gcode_line_to_command(line="G53")
    assert isinstance(command, cmds.MachineCoordinates)
    assert command.location == (None, None, None)

    # G53 with XYZ coordinates
    command = parser.gcode_line_to_command(line="G53 X0.0 Y0.0 Z0.0")
    assert isinstance(command, cmds.MachineCoordinates)
    assert command.location == (0.0, 0.0, 0.0)


## source_line stamping


def test_source_line_matches_the_file(cead_source_line_sampler):
    """Acceptance: every command names the line it was parsed from.

    The fixture mixes DEF parameter lines (dropped by the reader), comments,
    a blank line, and a modal group (expanded into two commands), so command
    index and line number cannot be related by any offset.
    """
    parser = GcodeParser("cead")
    commands = parser.gcode_file_to_commands(str(cead_source_line_sampler))
    lines = cead_source_line_sampler.read_text(encoding="utf-8").splitlines(
        keepends=True
    )

    assert [c.source_line for c in commands] == [2, 3, 4, 5, 6, 6, 7, 9]
    # every stamp resolves to the text the command was built from
    for command in commands:
        assert lines[command.source_line - 1] == command.raw


def test_source_line_is_one_based(cead_source_line_sampler):
    parser = GcodeParser("cead")
    commands = parser.gcode_file_to_commands(str(cead_source_line_sampler))

    assert min(c.source_line for c in commands) == 2  # line 1 is a dropped DEF
    assert all(c.source_line >= 1 for c in commands)


def test_source_line_shared_across_a_modal_group(cead_source_line_sampler):
    """ "N12 G54 G90" is one line that becomes two commands."""
    parser = GcodeParser("cead")
    commands = parser.gcode_file_to_commands(str(cead_source_line_sampler))

    modal = [c for c in commands if c.source_line == 6]
    assert len(modal) == 2
    assert isinstance(modal[0], cmds.WorkCoordinates)
    assert isinstance(modal[1], cmds.AbsolutePosition)


def test_source_line_cannot_be_derived_from_command_index(cead_source_line_sampler):
    """The regression this feature exists to prevent.

    If index arithmetic were sufficient the library would not need to stamp
    anything. It is not: the reader drops lines and expands others.
    """
    parser = GcodeParser("cead")
    commands = parser.gcode_file_to_commands(str(cead_source_line_sampler))

    assert len(commands) != len(
        cead_source_line_sampler.read_text(encoding="utf-8").splitlines()
    )
    # no constant offset reproduces the stamps
    offsets = {c.source_line - i for i, c in enumerate(commands)}
    assert len(offsets) > 1


def test_source_line_survives_machine_emulation(cead_source_line_sampler):
    """commands -> process_data stays 1:1, so consumers read the line off the command."""
    from gcode_emulator.emulate import registry

    machine = registry.get("cead")()
    operation = machine.gcode_file_to_operation(str(cead_source_line_sampler))

    assert len(operation.commands) == len(operation.process_data)
    assert [c.source_line for c in operation.commands] == [2, 3, 4, 5, 6, 6, 7, 9]


def test_source_line_is_none_without_a_file():
    """A single parsed string has no file to count lines in."""
    parser = GcodeParser()
    assert parser.gcode_line_to_command("G1 X10 Y0 F500").source_line is None
    assert cmds.Move().source_line is None


def test_source_line_does_not_become_a_machine_setting(cead_source_line_sampler):
    """Config sweeps leftover words into settings, which the exporter writes out."""
    parser = GcodeParser("cead")
    commands = parser.gcode_file_to_commands(str(cead_source_line_sampler))

    for command in commands:
        assert "source_line" not in (command.settings or {})


def test_g92_parses_as_set_position():
    """G92 carries the axis and extruder positions it presets."""
    parser = GcodeParser()

    command = parser.gcode_line_to_command("G92 X1 Z3 E0")
    assert isinstance(command, cmds.SetPosition)
    assert command.code == 92
    assert command.location == (1.0, None, 3.0)
    assert command.extrusion_rate == 0.0

    extruder_only = parser.gcode_line_to_command("G92 E0")
    assert extruder_only.location == (None, None, None)
    assert extruder_only.extrusion_rate == 0.0


def test_g92_is_not_set_position_where_the_flavor_does_not_declare_it():
    """A flavor without a set_position code keeps G92 as a generic G command."""
    command = GcodeParser("ingersoll").gcode_line_to_command("G92 X1")
    assert type(command) is cmds.G
