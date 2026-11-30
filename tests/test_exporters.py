from pathlib import Path

import pytest
import numpy as np

from gcode_emulator.emulate.exporters import (
    GcodeExporter,
    diff_gcode,
    FORMATTING,
    LINE_ADDED,
    LINE_REMOVED,
    VALUE_CHANGED,
)
from gcode_emulator.emulate.commands import M, Move, MoveExtrude, Dwell
from gcode_emulator.emulate.additive_part import AdditivePart, Bead
from gcode_emulator.emulate.exporters import VTKExporter
from gcode_emulator.emulate.machines.small_scale_am import DesktopAM
from gcode_emulator.emulate.operations import AdditiveOperation
from .fixtures import marlin_one_layer_square


def test_exporter_instantiation():
    exporter = GcodeExporter()
    assert exporter.syntax is not None
    assert "word_map" in exporter.syntax


def test_command_to_gcode_words():
    exporter = GcodeExporter()
    command = MoveExtrude.from_words(
        G=1, X=10.0, Y=20.0, Z=0.3, E=5.0, F=1500, comment="Test extrusion move"
    )
    words = exporter.command_to_gcode_words(command)
    assert words["G"] == 1
    assert words["X"] == 10.0
    assert words["Y"] == 20.0
    assert words["Z"] == 0.3
    assert words["E"] == 5.0
    assert words["F"] == 1500
    assert words["comment"] == "Test extrusion move"


def test_config_command_to_gcode_words():
    exporter = GcodeExporter()
    command = M(code=100, comment="Set something")
    words = exporter.command_to_gcode_words(command)
    assert words["M"] == 100
    assert words["comment"] == "Set something"


def test_dwell_command_to_gcode_words():
    exporter = GcodeExporter()
    command = Dwell.from_words(G=4, S=2)
    words = exporter.command_to_gcode_words(command)
    assert words["G"] == 4
    assert words["S"] == 2


def test_command_to_gcode_line():
    exporter = GcodeExporter()
    command = MoveExtrude.from_words(G=1, X=1.0, Y=0.0, Z=0.0, E=10.0)
    command_str = exporter.command_to_gcode_line(command)
    print(command_str)
    assert command_str == "G1 X1.0 Y0.0 Z0.0 E10.0\n"


def test_command_to_pd_series():
    exporter = GcodeExporter()
    command = MoveExtrude.from_words(X=10, Y=10, Z=10, F=1000, E=100, G=1)
    series = exporter.command_to_pd_series(command)
    print(series)
    assert series["G"] == 1
    assert series["tags"] == "#MOVE_EXTRUDE"
    assert series["E"] == 100
    assert series["X"] == series["Y"] == series["Z"] == 10
    assert series["F"] == 1000


def test_command_to_gcode_words_rejects_non_command():
    exporter = GcodeExporter()
    with pytest.raises(TypeError):
        exporter.command_to_gcode_words("not a command")


def test_command_to_gcode_line_rejects_non_command():
    exporter = GcodeExporter()
    with pytest.raises(TypeError):
        exporter.command_to_gcode_line(42)


def test_command_to_pd_series_rejects_non_command():
    exporter = GcodeExporter()
    with pytest.raises(TypeError):
        exporter.command_to_pd_series(None)


def test_rapid_move_tagging():
    """Rapid moves (G0) should get tagged as RAPID_MOVE, not MOVE_EXTRUDE."""
    from gcode_emulator.emulate.commands import Move

    exporter = GcodeExporter()
    command = Move.from_words(G=0, X=10.0, Y=20.0)
    series = exporter.command_to_pd_series(command)
    assert "RAPID" in series["tags"]


def test_custom_syntax():
    """Ensure non-default syntax loads without error."""
    # Replace with an actual alternate flavor name if one exists
    exporter = GcodeExporter(syntax_name="ingersoll")
    assert exporter.syntax is not None


@pytest.fixture
def marlin_part(marlin_one_layer_square):
    machine = DesktopAM()
    operation = machine.gcode_file_to_operation(
        marlin_one_layer_square, AdditiveOperation
    )
    return AdditivePart.from_operation(operation, Bead(), (0, 0, 1))


def test_vtk_exporter_simple(tmp_path, marlin_part):
    """additive_part_to_vtk writes a .vtk file that exists on disk."""
    pytest.importorskip("pyvista")
    filepath = str(tmp_path / "test.vtk")
    VTKExporter.additive_part_to_vtk(marlin_part, filepath)
    assert Path(filepath).exists()


def test_vtk_exporter_polydata_returns_polydata(marlin_part):
    """additive_part_to_polydata returns a pv.PolyData with points and cells."""
    pv = pytest.importorskip("pyvista")

    mesh = VTKExporter.additive_part_to_polydata(marlin_part)
    assert isinstance(mesh, pv.PolyData)
    assert mesh.n_points > 0
    assert mesh.n_cells > 0


def test_vtk_exporter_polydata_cells_are_lines(marlin_part):
    """Every cell is a line segment, which is what the export claims to be.

    Regression: connectivity was passed to PolyData positionally, landing in the
    faces slot. Each segment became a degenerate polygon and PyVista, which
    draws surfaces by default, rendered an empty scene.
    """
    pytest.importorskip("pyvista")

    mesh = VTKExporter.additive_part_to_polydata(marlin_part)
    assert mesh.n_lines == mesh.n_cells


def test_vtk_exporter_scalar_field_values(marlin_part):
    """Spot-check scalar field values for plausibility."""
    pytest.importorskip("pyvista")
    mesh = VTKExporter.additive_part_to_polydata(marlin_part)
    print(mesh.cell_data.keys())
    assert np.all(np.isnan(mesh.cell_data["temperature"]))
    assert np.all(mesh.cell_data["feed_rate"] >= 0)
    assert np.all(mesh.cell_data["layer_time"] >= 0)


def test_vtk_exporter_custom_scalars(marlin_part):
    """custom_scalars are attached as cell_data under the provided name."""
    pytest.importorskip("pyvista")
    mesh = VTKExporter.additive_part_to_polydata(marlin_part)
    n = mesh.n_cells  # one value per segment
    fake_temp = np.linspace(20.0, 300.0, n)

    mesh2 = VTKExporter.additive_part_to_polydata(
        marlin_part, custom_scalars={"temperature": fake_temp}
    )
    assert np.allclose(mesh2.cell_data["temperature"], fake_temp)


def test_vtk_exporter_layer_range(marlin_part):
    """layer_range=(0,1) produces a non-empty mesh subset."""
    pv = pytest.importorskip("pyvista")

    mesh_all = VTKExporter.additive_part_to_polydata(marlin_part)
    mesh_layer = VTKExporter.additive_part_to_polydata(
        marlin_part, deposition_range=(0, 1)
    )
    assert isinstance(mesh_layer, pv.PolyData)
    assert mesh_layer.n_points <= mesh_all.n_points


def test_vtk_exporter_velocity_scalars_present(marlin_part):
    """Velocity scalars appear in cell_data when motion_profile is populated."""
    pytest.importorskip("pyvista")
    mesh = VTKExporter.additive_part_to_polydata(marlin_part)
    for field in ("initial_velocity", "target_velocity", "final_velocity"):
        assert field in mesh.cell_data, f"Expected '{field}' in mesh.cell_data"
        assert len(mesh.cell_data[field]) == mesh.n_cells


def test_vtk_exporter_velocity_scalars_final_nonnegative(marlin_part):
    """All non-NaN planned velocities are non-negative."""
    pytest.importorskip("pyvista")
    mesh = VTKExporter.additive_part_to_polydata(marlin_part)
    final_v = mesh.cell_data["final_velocity"]
    valid = final_v[~np.isnan(final_v)]
    assert np.all(valid >= 0.0)


def test_vtk_exporter_velocity_scalars_absent_without_profile(marlin_part):
    """Velocity scalars are absent and no exception is raised when motion_profile is empty."""
    pytest.importorskip("pyvista")
    marlin_part.operation.motion_profile = []
    mesh = VTKExporter.additive_part_to_polydata(marlin_part)
    assert "final_velocity" not in mesh.cell_data


def test_vtk_exporter_rejects_non_additive_part(tmp_path):
    with pytest.raises(TypeError):
        VTKExporter.additive_part_to_vtk("not a part", str(tmp_path / "test.vtk"))


def test_vtk_exporter_rejects_bad_extension(tmp_path):
    from unittest.mock import MagicMock

    with pytest.raises(ValueError):
        VTKExporter.additive_part_to_vtk(
            MagicMock(AdditivePart), str(tmp_path / "test.stl")
        )


def test_command_raw_str_preservation():
    """Ensures that the raw string is preserved when converting a command to a series"""
    exporter = GcodeExporter()
    command = MoveExtrude.from_words(X=10, G=1, raw="G1 X10")
    series = exporter.command_to_pd_series(command)
    assert series["raw"] == "G1 X10"


# ---------------------------------------------------------------------------
# diff_gcode — write-out verification
# ---------------------------------------------------------------------------

_ROUND_TRIP_GCODE = """\
G1 X0.0 Y0.0 Z0.5 F1800.0
G1 X1.0 Y0.0 Z0.5 E1.5
G1 X1.0 Y1.0 Z0.5 E1.5 F2200.0
; a trailing comment
"""


@pytest.fixture
def round_trip_file(tmp_path):
    path = tmp_path / "round_trip.gcode"
    path.write_text(_ROUND_TRIP_GCODE)
    return str(path)


def _operation_for(path):
    machine = DesktopAM()
    return machine, machine.gcode_file_to_operation(path, AdditiveOperation)


def test_diff_gcode_clean_round_trip_reports_nothing(round_trip_file):
    machine, operation = _operation_for(round_trip_file)
    assert machine.diff_gcode_file(round_trip_file, operation) == []


def test_diff_gcode_reports_a_changed_value(round_trip_file):
    machine, operation = _operation_for(round_trip_file)

    for command in operation.commands:
        if getattr(command, "feed_rate", None):
            command.feed_rate = 999.0
            break

    differences = machine.diff_gcode_file(round_trip_file, operation)

    assert len(differences) == 1
    assert differences[0].change == VALUE_CHANGED
    assert differences[0].source_line == 1
    assert differences[0].detail == ("F 1800.0 -> 999.0",)
    assert differences[0].is_semantic


def test_diff_gcode_reports_a_removed_command(round_trip_file):
    machine, operation = _operation_for(round_trip_file)
    operation.commands.pop(1)

    differences = machine.diff_gcode_file(round_trip_file, operation)

    assert [d.change for d in differences] == [LINE_REMOVED]
    assert differences[0].source_line == 2


def test_diff_gcode_reports_a_command_with_no_source_line(round_trip_file):
    machine, operation = _operation_for(round_trip_file)
    operation.commands.append(Move(location=(5.0, 5.0, 0.5), feed_rate=1000.0))

    differences = machine.diff_gcode_file(round_trip_file, operation)

    assert [d.change for d in differences] == [LINE_ADDED]
    assert differences[0].source_line is None
    assert differences[0].written_words["X"] == 5.0


def test_diff_gcode_ignores_numeric_formatting_and_word_order(tmp_path):
    """Word order and trailing zeros are how the exporter renders, not what it says.

    Comparing rendered text instead of parsed words buries a real defect under
    hundreds of these, which is why the comparison is on words.
    """
    path = tmp_path / "formatting.gcode"
    path.write_text("G1 E-2 F2400\nG1 Z.8 F4800\nM104 S215\n")
    machine, operation = _operation_for(str(path))

    assert machine.diff_gcode_file(str(path), operation) == []

    everything = machine.diff_gcode_file(str(path), operation, include_unchanged=True)
    assert [d.change for d in everything] == [FORMATTING] * 3
    assert not any(d.is_semantic for d in everything)


def test_diff_gcode_rejects_a_non_operation(round_trip_file):
    machine = DesktopAM()
    with pytest.raises(TypeError, match="must be an instance of Operation"):
        diff_gcode(round_trip_file, "not an operation", machine.exporter)


def test_diff_gcode_rejects_a_non_exporter(round_trip_file):
    _, operation = _operation_for(round_trip_file)
    with pytest.raises(TypeError, match="must be an instance of GcodeExporter"):
        diff_gcode(round_trip_file, operation, exporter=object())


def test_m83_round_trips_with_its_m_code(tmp_path):
    """M83 lost its M code on write-out: Config.from_words() never set `code`.

    `_EXTRUSION_MODE_M_CODES[code].from_words(...)` promoted attributes by
    popping `_words["code"]`, but the word_map abstraction for a config word
    is `"config"`, not `"code"` — the M code was silently dropped and the
    line wrote back as a bare comment.
    """
    machine, operation = _operation_for(str(_write(tmp_path, "M83\n")))
    line = machine.exporter.command_to_gcode_line(operation.commands[0])
    assert line.strip() == "M83"


def test_t0_round_trips_with_its_tool_word(tmp_path):
    """T0 wrote back as an empty line: `default`/`cead` had no `tool` word_map entry.

    Without it, `T0` fell through to a bare `Command` whose `_words` the
    exporter never reads, so the line was dropped entirely on write-out.
    """
    machine, operation = _operation_for(str(_write(tmp_path, "T0\n")))
    line = machine.exporter.command_to_gcode_line(operation.commands[0])
    assert line.strip() == "T0"


def test_dwell_writes_only_the_word_it_was_read_with(tmp_path):
    """A dwell wrote every dwell word a flavor declares, not just the one read.

    `default` declares both P and S as dwell words. `G4 P500` used to write
    back as `G4 P500.0 S0.5`, specifying the same dwell twice and leaving the
    line ambiguous to firmware.
    """
    machine, operation = _operation_for(str(_write(tmp_path, "G4 P500\n")))
    line = machine.exporter.command_to_gcode_line(operation.commands[0])
    assert line.strip() == "G4 P500.0"


def test_dwell_prefers_the_word_it_was_read_with_over_the_first_declared(tmp_path):
    """A dwell read with S must write back with S, not fall back to P.

    `default` declares P before S in its dwell words; without preferring the
    word actually read, a dwell read as S would silently switch to P.
    """
    machine, operation = _operation_for(str(_write(tmp_path, "G4 S0.5\n")))
    line = machine.exporter.command_to_gcode_line(operation.commands[0])
    assert line.strip() == "G4 S0.5"


def _write(tmp_path, text):
    path = tmp_path / "defect.gcode"
    path.write_text(text)
    return path


def test_g92_round_trips_with_its_words():
    """A set-position command writes back the words it was read with."""
    from gcode_emulator.emulate.parsers import GcodeParser

    command = GcodeParser().gcode_line_to_command("G92 X1 E0")
    assert GcodeExporter().command_to_gcode_line(command) == "G92 X1.0 E0.0\n"
