from unittest.mock import patch

import pytest

import gcode_emulator as gr
from .fixtures import (
    default_syntax_minimal_line,
    gcode_test_filepath,
    marlin_one_layer_square,
    default_syntax_line_parameters,
    cead_syntax_minimal_line,
    test_CEAD_IC_line,
    cead_syntax_line_parameters,
    adaone_small,
    siemens_box_layer_1,
    juggerbot_syntax_minimal_line,
    cincinnati_syntax_minimal_line,
    cincinnati_syntax_bed_move_line,
    cincinnati_test_case,
    hendrick_test_case,
    ingersoll_syntax_minimal_line,
    ingersoll_extruder_line,
    ingersoll_test_hexagon,
    cead_source_line_sampler,
    cincinnati_cp1252_banner,
    undecodable_gcode,
)


def test_read_gcode_line(default_syntax_minimal_line):
    clean_line = gr.read_gcode_line(default_syntax_minimal_line)
    assert all(key in clean_line for key in ["G", "X", "Y", "Z", "F", "E", "comment"])
    assert clean_line["G"] == 1
    assert clean_line["X"] == 0.0
    assert clean_line["Y"] == 0.0
    assert clean_line["Z"] == 0.5
    assert clean_line["F"] == 1800.0
    assert clean_line["E"] == 20.0
    assert clean_line["comment"] == "my comments"


def test_gcode_line_parameters(default_syntax_line_parameters):
    line, parameters = default_syntax_line_parameters
    read_line = gr.read_gcode_line(line, parameters)
    assert read_line["X"] == 10.0


def test_read_gcode_file_marlin(marlin_one_layer_square):
    """Verifies that gr.read.read_gcode_file() produces list of clean dictionaries for words as lines"""
    lines = list(gr.read_gcode_file(filepath=marlin_one_layer_square))

    assert len(lines) == 5
    assert lines[0]["X"] == 0.0
    assert lines[0]["Y"] == 0.0
    assert lines[0]["Z"] == 0.5
    assert lines[0]["F"] == 1800

    assert lines[2]["X"] == 1.0
    assert lines[2]["Y"] == 1.0
    assert lines[2]["Z"] == 0.5
    assert lines[2]["F"] == 2200


# cead tests
def test_read_cead_line(cead_syntax_minimal_line):
    clean_line = gr.read_gcode_line(
        cead_syntax_minimal_line, flavor=gr.syntax.flavors["cead"]
    )
    assert all(
        key in clean_line
        for key in ["N", "G", "X", "Y", "Z", "A", "B", "C", "F", "E", "ELX", "comment"]
    )
    assert clean_line["G"] == 1
    assert clean_line["X"] == 0.0
    assert clean_line["Y"] == 0.0
    assert clean_line["Z"] == 0.5
    assert clean_line["A"] == 180
    assert clean_line["B"] == -180
    assert clean_line["C"] == 90
    assert clean_line["F"] == 1800.0
    assert clean_line["E"] == 0.000
    assert clean_line["ELX"] == 0.5
    assert clean_line["comment"] == "my comments"


def test_read_cead_IC(test_CEAD_IC_line):
    line, params = test_CEAD_IC_line
    clean_line = gr.read_gcode_line(
        line, named_parameters=params, flavor=gr.syntax.flavors["cead"]
    )
    assert clean_line["E"] == 0.242 * 1.2


def test_cead_line_parameters(cead_syntax_line_parameters):
    line, parameters = cead_syntax_line_parameters
    read_line = gr.read_gcode_line(line, parameters, gr.syntax.flavors["cead"])
    assert read_line["F"] == 10.0


def test_read_gcode_file_cead_adaone(adaone_small):
    """Verifies that gr.read.read_gcode_file() produces list of clean dictionaries for words as lines"""
    lines = list(
        gr.read_gcode_file(filepath=adaone_small, flavor=gr.syntax.flavors["cead"])
    )

    assert len(lines) == 30 - 2  # two parameter declaration lines
    assert lines[17 - 2]["X"] == 180.549
    assert lines[17 - 2]["Y"] == 1727.008
    assert lines[17 - 2]["Z"] == 103.715
    assert lines[17 - 2]["A"] == 180
    assert lines[17 - 2]["B"] == -180
    assert lines[17 - 2]["C"] == 90
    assert lines[17 - 2]["ELX"] == 2342.273
    assert lines[17 - 2]["F"] == 15000

    assert lines[18 - 2]["X"] == 180.549
    assert lines[18 - 2]["Y"] == 1727.008
    assert lines[18 - 2]["Z"] == 103.715
    assert lines[18 - 2]["A"] == 180
    assert lines[18 - 2]["B"] == -180
    assert lines[18 - 2]["C"] == 90
    assert lines[18 - 2]["ELX"] == 2342.273
    assert lines[18 - 2]["F"] == 6000


def test_read_gcode_file_cead_siemens(siemens_box_layer_1):
    """Verifies that gr.read.read_gcode_file() produces list of clean dictionaries for words as lines"""
    lines = list(
        gr.read_gcode_file(
            filepath=siemens_box_layer_1, flavor=gr.syntax.flavors["cead"]
        )
    )

    assert (
        len(lines) == 232
    )  # 3 parameter declare lines, but 1 modal line which splits off 2 extra lines
    assert lines[52]["X"] == -25
    assert lines[52]["Y"] == 274.377
    assert lines[52]["Z"] == 3
    assert lines[52]["A"] == 0.0
    assert lines[52]["B"] == 0.0
    assert lines[52]["C"] == 0.0
    assert lines[52]["E"] == 0.242 * 1.2  # 0.2904
    assert lines[52]["ELX"] == 2243.376850
    assert lines[51]["F"] == 1561


# JuggerBot tests
def test_read_juggerbot_line(juggerbot_syntax_minimal_line):
    clean_line = gr.read_gcode_line(
        juggerbot_syntax_minimal_line, flavor=gr.syntax.flavors["juggerbot"]
    )
    assert all(key in clean_line for key in ["G", "X", "Y", "Z", "F", "S", "comment"])
    assert clean_line["G"] == 1
    assert clean_line["X"] == 0.0
    assert clean_line["Y"] == 0.0
    assert clean_line["Z"] == 0.5
    assert clean_line["F"] == 1500.0
    assert clean_line["S"] == 20.0
    assert clean_line["comment"] == "my comments"


# def test_juggerbot_line_parameters(juggerbot_syntax_line_parameters):
#     line, parameters = juggerbot_syntax_line_parameters
#     read_line = gr.read_gcode_line(line, parameters, flavor=gr.syntax.flavors["juggerbot"])
#     assert read_line["X"] == 10.0


# Cincinnati tests
def test_read_cincinnati_line(cincinnati_syntax_minimal_line):
    clean_line = gr.read_gcode_line(
        cincinnati_syntax_minimal_line, flavor=gr.syntax.flavors["cincinnati"]
    )
    assert all(key in clean_line for key in ["G", "X", "Y", "Z", "F", "S", "comment"])
    assert clean_line["G"] == 1
    assert clean_line["X"] == 0.0
    assert clean_line["Y"] == 0.0
    assert clean_line["Z"] == 0.5
    assert clean_line["F"] == 1500.0
    assert clean_line["S"] == 20.0
    assert clean_line["comment"] == "my comments"


def test_cincinnati_bed_move_line(cincinnati_syntax_bed_move_line):
    read_line = gr.read_gcode_line(
        cincinnati_syntax_bed_move_line, flavor=gr.syntax.flavors["cincinnati"]
    )
    assert read_line["W"] == -0.2


def test_read_cincinnati_file(cincinnati_test_case):
    """Verifies that gr.read.read_gcode_file() produces list of clean dictionaries for words as lines"""
    lines = list(
        gr.read_gcode_file(
            filepath=cincinnati_test_case, flavor=gr.syntax.flavors["cincinnati"]
        )
    )

    assert len(lines) == 14601

    assert lines[27]["F"] == 120

    assert lines[41]["W"] == -0.2

    assert lines[45]["X"] == 0.3536
    assert lines[45]["Y"] == 0.0000
    assert lines[45]["Z"] == -15.0964

    assert lines[53]["X"] == 100.4950
    assert lines[53]["Y"] == 22.9849
    assert lines[53]["Z"] == -15.2298
    assert lines[53]["F"] == 76.0062
    assert lines[53]["S"] == 72.8824


# Ingersoll
def test_read_ingersoll_line(ingersoll_syntax_minimal_line):
    clean_line = gr.read_gcode_line(
        ingersoll_syntax_minimal_line, flavor=gr.syntax.flavors["ingersoll"]
    )
    assert all(key in clean_line for key in ["G", "X", "Y", "Z", "F", "comment"])
    assert clean_line["G"] == 1
    assert clean_line["X"] == 0.0
    assert clean_line["Y"] == 0.0
    assert clean_line["Z"] == 0.5
    assert clean_line["F"] == 1800.0
    assert clean_line["comment"] == "my comments"


def test_read_ingersoll_extruder_line(ingersoll_extruder_line):
    clean_line = gr.read_gcode_line(
        ingersoll_extruder_line, flavor=gr.syntax.flavors["ingersoll"]
    )
    assert clean_line["E"] == 100


def test_read_ingersoll_file(ingersoll_test_hexagon):
    """Verifies that gr.read.read_gcode_file() produces list of clean dictionaries for words as lines"""
    lines = list(
        gr.read_gcode_file(
            filepath=ingersoll_test_hexagon, flavor=gr.syntax.flavors["ingersoll"]
        )
    )

    assert len(lines) == 3424

    assert lines[32]["E"] == 100

    assert lines[41]["X"] == 6528.32
    assert lines[41]["Y"] == 2203.4359

    assert lines[56]["X"] == 6239.8864
    assert lines[56]["Y"] == 2703.01775
    assert lines[56]["Z"] == -2365.25089
    assert lines[56]["F"] == 6000
    assert lines[56]["comment"] == "Plane Change"


def test_read_hendrick_file(hendrick_test_case):

    lines = list(
        gr.read_gcode_file(
            filepath=hendrick_test_case, flavor=gr.syntax.flavors["hendrick"]
        )
    )

    # Since each group of G commands is split into its own "line" we will have more lines than line numbers in the file
    assert len(lines) == 49
    assert lines[-1]["Y"] == -3.289  # Last line

    # line number 14: G70 G80 G90 is split into 3 unique lines
    assert lines[14]["G"] == 70
    assert lines[15]["G"] == 80
    assert lines[16]["G"] == 90
    # Should no longer be in that modal group
    assert lines[17]["G"] == 0

    # line number 17 corresponds to index 21: T1 M06

    assert lines[21]["T"] == 1
    assert lines[21]["M"] == 6


## source_line stamping


def test_read_gcode_file_stamps_source_line(cead_source_line_sampler):
    words = list(gr.read_gcode_file(str(cead_source_line_sampler), "cead"))

    assert [w["source_line"] for w in words] == [2, 3, 4, 5, 6, 6, 7, 9]


def test_read_gcode_file_source_line_indexes_the_raw_text(cead_source_line_sampler):
    lines = cead_source_line_sampler.read_text(encoding="utf-8").splitlines(
        keepends=True
    )
    for words in gr.read_gcode_file(str(cead_source_line_sampler), "cead"):
        assert lines[words["source_line"] - 1] == words["raw"]


def test_read_gcode_file_skips_parameter_declarations(cead_source_line_sampler):
    """DEF lines yield nothing, which is why the stamp cannot be inferred later."""
    stamped = {
        w["source_line"]
        for w in gr.read_gcode_file(str(cead_source_line_sampler), "cead")
    }

    assert 1 not in stamped  # DEF REAL Z_COMP=0
    assert 8 not in stamped  # DEF REAL X_COMP=0


def test_read_gcode_line_has_no_source_line(default_syntax_minimal_line):
    """A lone line has no file position; only read_gcode_file can stamp."""
    assert "source_line" not in gr.read_gcode_line(default_syntax_minimal_line)


# encoding tests


def test_read_gcode_file_decodes_cp1252_banner(cincinnati_cp1252_banner):
    """Regression: a G-code file that is not valid UTF-8 must still load.

    Every file was opened as strict UTF-8 and no public entry point exposed
    `encoding`, so one undecodable banner byte aborted the whole read.
    """
    lines = list(
        gr.read_gcode_file(
            filepath=str(cincinnati_cp1252_banner),
            flavor=gr.syntax.flavors["cincinnati"],
        )
    )

    comments = [w["comment"] for w in lines if w.get("comment")]
    assert "Copyright \xa9 2024 Example Co" in comments  # decoded, not mangled
    # Search rather than index: the assertion is that parsing continues past
    # the banner, not that the move sits at a particular offset.
    assert any(w.get("W") == -0.1575 for w in lines)


def test_read_gcode_text_explicit_encoding_skips_detection(cincinnati_cp1252_banner):
    """An explicit encoding is honored verbatim, bypassing the fallback chain."""
    lines = gr.read.read_gcode_text(str(cincinnati_cp1252_banner), encoding="cp1252")

    assert lines[0] == "(Copyright \xa9 2024 Example Co)\n"


def test_read_gcode_text_warns_when_falling_back(cincinnati_cp1252_banner):
    """The fallback is reported, not silent -- it names the file and encoding."""
    with patch("logging.warning") as mock_warning:
        gr.read.read_gcode_text(str(cincinnati_cp1252_banner))

    assert mock_warning.call_count == 1
    assert "cp1252" in (mock_warning.call_args.args[-1])


def test_read_gcode_file_replaces_undecodable_bytes(undecodable_gcode):
    """A file valid in no candidate encoding still yields rows, and says so."""
    with patch("logging.warning") as mock_warning:
        lines = list(gr.read_gcode_file(filepath=str(undecodable_gcode)))

    assert mock_warning.call_count == 1
    assert "replaced" in mock_warning.call_args.args[0]
    assert lines[-1]["X"] == 1.0  # the G-code itself survived intact


def test_read_gcode_text_matches_text_mode_line_splitting(cincinnati_test_case):
    """Decoding must reproduce text-mode open(), CRLF translation included.

    A byte read plus str.splitlines keeps CRLF intact, which stops the
    $-anchored comment regexes matching.
    """
    with open(cincinnati_test_case, "r", encoding="utf-8") as f:
        expected = f.readlines()

    assert gr.read.read_gcode_text(cincinnati_test_case) == expected


def test_gcode_to_operation_loads_cp1252_file(cincinnati_cp1252_banner):
    """End to end: the public entry point loads a non-UTF-8 file unaided."""
    operation = gr.gcode_to_operation(
        str(cincinnati_cp1252_banner), machine="cincinnati"
    )

    assert len(operation.commands) == 6


# ==============================================================================
# Encoding argument validation
# ==============================================================================
def test_encoding_enum_members_are_strings():
    """Encoding names the common codecs without restricting the argument."""
    assert gr.Encoding.CP1252 == "cp1252"
    assert gr.Encoding.UTF_8.value == "utf-8"


def test_encoding_enum_is_accepted_wherever_a_string_is(gcode_test_filepath):
    from_enum = gr.read.read_gcode_text(
        gcode_test_filepath["box_reprap"], gr.Encoding.UTF_8
    )
    from_str = gr.read.read_gcode_text(gcode_test_filepath["box_reprap"], "utf-8")

    assert from_enum == from_str


def test_an_unknown_codec_raises_at_the_call_not_on_iteration(gcode_test_filepath):
    """A bad encoding must fail where it was passed.

    Bug: read_gcode_file is a generator, so an unknown codec surfaced as a
    LookupError on the caller's first next(). Cause: no argument validation
    before the generator body ran. Consequence: the traceback pointed at the
    consuming loop rather than at the bad argument.
    """
    with pytest.raises(ValueError) as excinfo:
        gr.read_gcode_file(gcode_test_filepath["box_reprap"], encoding="cp9999")

    assert "cp9999" in str(excinfo.value)


def test_a_non_string_encoding_reports_its_type(gcode_test_filepath):
    with pytest.raises(TypeError) as excinfo:
        gr.read_gcode_file(gcode_test_filepath["box_reprap"], encoding=1252)

    assert "int" in str(excinfo.value)


def test_any_codec_python_knows_is_still_accepted(gcode_test_filepath):
    """The enum is a convenience, not a whitelist."""
    lines = gr.read.read_gcode_text(gcode_test_filepath["box_reprap"], "cp437")

    assert len(lines) > 0


def test_a_fractional_code_keeps_its_fraction():
    """M862.3 and M862.1 are different codes and must not collapse to M862."""
    parser = gr.emulate.parsers.GcodeParser()

    assert parser.gcode_line_to_command("M862.3 P0.4").code == 862.3
    assert parser.gcode_line_to_command("M862.1 P0.4").code == 862.1
    assert parser.gcode_line_to_command("G38.2 X10").code == 38.2


def test_a_whole_code_is_still_an_int():
    """Reading fractional codes must not turn every code into a float.

    Consumers compare command.code against integer literals, and write-out
    formats the code directly, so M104 must not start writing as M104.0.
    """
    parser = gr.emulate.parsers.GcodeParser()
    command = parser.gcode_line_to_command("M104 S200")

    assert command.code == 104
    assert isinstance(command.code, int)


def test_a_fractional_code_survives_write_out():
    """The fraction has to reach the written line, not just the command."""
    parser = gr.emulate.parsers.GcodeParser()
    exporter = gr.emulate.exporters.GcodeExporter()

    command = parser.gcode_line_to_command("M862.3 P0.4")

    assert exporter.command_to_gcode_line(command).strip() == "M862.3 P0.4"
