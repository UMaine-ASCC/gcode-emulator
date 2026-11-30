import numpy as np
import pytest

from gcode_emulator.emulate.additive_part import Bead
from gcode_emulator.emulate import extruders as extruders_module
from gcode_emulator.emulate.extruders import ScrewCalibration
from gcode_emulator.emulate.machines.juggerbot import (
    Juggerbot,
    JuggerbotExtruder,
    JuggerbotSettings,
)
from gcode_emulator.emulate.operations import AdditiveProcessData, AdditiveOperation
from gcode_emulator.emulate.commands import M, Move, MoveExtrude
from gcode_emulator.emulate.tag_literals import LINEAR_MOVE, MOVE_EXTRUDE

from .fixtures import gcode_test_filepath, juggerbot_thermometer  # noqa: F401


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def extruder():
    return JuggerbotExtruder()


@pytest.fixture
def bead_mode_extruder():
    e = JuggerbotExtruder()
    e.bead_rate_mode = True
    return e


def test_deposited_volume_bead_rate_mode(bead_mode_extruder):
    bead_mode_extruder.on = True
    bead_mode_extruder.last_bead_area = 16.0

    pd = AdditiveProcessData(distance=10.0)
    pd = bead_mode_extruder.process_command(Move(location=(10, 0, 0)), pd)

    assert pd.deposited_volume == pytest.approx(160.0)  # 16 mm² × 10 mm


def test_deposited_volume_zero_when_extruder_off(bead_mode_extruder):
    bead_mode_extruder.last_bead_area = 16.0  # on is still False

    pd = AdditiveProcessData(distance=10.0)
    pd = bead_mode_extruder.process_command(Move(location=(10, 0, 0)), pd)

    assert pd.deposited_volume == pytest.approx(0.0)


def test_deposited_volume_zero_when_no_bead_area(bead_mode_extruder):
    bead_mode_extruder.on = True
    # last_bead_area is None

    pd = AdditiveProcessData(distance=10.0)
    pd = bead_mode_extruder.process_command(Move(location=(10, 0, 0)), pd)

    assert pd.deposited_volume == pytest.approx(0.0)


def test_bead_area_persists_across_moves(bead_mode_extruder):
    """Bead area set by M3 carries forward to plain G1 moves without inline S."""
    bead_mode_extruder.on = True
    bead_mode_extruder.last_bead_area = 15.0

    for _ in range(3):
        pd = AdditiveProcessData(distance=5.0)
        pd = bead_mode_extruder.process_command(Move(location=(5, 0, 0)), pd)
        assert pd.deposited_volume == pytest.approx(75.0)  # 15 × 5


def test_bead_area_propagated_in_process_data(bead_mode_extruder):
    """_set_process_data carries last_bead_area into each move's process data."""
    bead_mode_extruder.on = True
    bead_mode_extruder.last_bead_area = 12.0

    pd = AdditiveProcessData(distance=5.0)
    pd = bead_mode_extruder.process_command(Move(location=(5, 0, 0)), pd)

    assert pd.bead_area == pytest.approx(12.0)


def test_non_additive_process_data_is_ignored(extruder):
    from gcode_emulator.emulate.operations import ProcessData

    pd = ProcessData()
    result = extruder.process_command(Move(location=(5, 0, 0)), pd)
    assert result is pd  # unchanged


# ── JuggerbotExtruder: reset_history ─────────────────────────────────────────


def test_reset_history_clears_on_and_mode(bead_mode_extruder):
    bead_mode_extruder.on = True
    bead_mode_extruder.last_bead_area = 15.0
    bead_mode_extruder.reset_history()

    assert bead_mode_extruder.on is False
    assert bead_mode_extruder.bead_rate_mode is False


# ── Juggerbot machine: initialization ────────────────────────────────────────


def test_juggerbot_machine_init():
    machine = Juggerbot()
    assert len(machine.tools) == 1
    assert isinstance(machine.tools[0], JuggerbotExtruder)


def test_juggerbot_syntax_has_expected_special_codes():
    machine = Juggerbot()
    special = machine.parser.syntax["special_codes"]
    assert special["extruder_on"] == 3
    assert special["extruder_off"] == 5
    assert special["bead_area_mode"] == 102


def test_juggerbot_location_axes():
    machine = Juggerbot()
    assert machine.parser.syntax["word_map"]["location"] == ["X", "Y", "Z", "B"]


# ── Juggerbot machine: Thermometer G-code integration ────────────────────────


def test_thermometer_parses_to_additive_operation(juggerbot_thermometer):
    machine = Juggerbot()
    op = machine.gcode_file_to_operation(str(juggerbot_thermometer))
    assert isinstance(op, AdditiveOperation)
    assert len(op.commands) > 0


def test_thermometer_has_depositing_moves(juggerbot_thermometer):
    machine = Juggerbot()
    op = machine.gcode_file_to_operation(str(juggerbot_thermometer))
    df = machine.operation_to_dataframe(op)

    depositing = df[df["deposited_volume"] > 0]
    assert len(depositing) > 0


def test_thermometer_depositing_moves_have_positive_volume(juggerbot_thermometer):
    machine = Juggerbot()
    op = machine.gcode_file_to_operation(str(juggerbot_thermometer))
    df = machine.operation_to_dataframe(op)

    depositing = df[df["deposited_volume"] > 0]
    assert (depositing["deposited_volume"] > 0).all()


def test_thermometer_depositing_moves_tagged_move_extrude(juggerbot_thermometer):
    machine = Juggerbot()
    op = machine.gcode_file_to_operation(str(juggerbot_thermometer))
    df = machine.operation_to_dataframe(op)

    depositing = df[df["deposited_volume"] > 0]
    assert depositing["tags"].str.contains(MOVE_EXTRUDE, regex=False).all()


def test_thermometer_travel_moves_tagged_linear_move(juggerbot_thermometer):
    machine = Juggerbot()
    op = machine.gcode_file_to_operation(str(juggerbot_thermometer))
    df = machine.operation_to_dataframe(op)

    # Rows with zero deposited volume that are moves should be tagged LINEAR_MOVE
    travel = df[
        (df["deposited_volume"] == 0)
        & df["tags"].str.contains(LINEAR_MOVE, regex=False)
    ]
    assert len(travel) > 0


def test_thermometer_bead_area_populated_on_depositing_moves(juggerbot_thermometer):
    machine = Juggerbot()
    op = machine.gcode_file_to_operation(str(juggerbot_thermometer))
    df = machine.operation_to_dataframe(op)

    depositing = df[df["deposited_volume"] > 0]
    assert depositing["bead_area"].notna().all()
    assert (depositing["bead_area"] > 0).all()


def test_thermometer_bead_area_matches_volume_over_distance(juggerbot_thermometer):
    """deposited_volume should equal bead_area × distance for each depositing move."""
    machine = Juggerbot()
    op = machine.gcode_file_to_operation(str(juggerbot_thermometer))
    df = machine.operation_to_dataframe(op)

    depositing = df[df["deposited_volume"] > 0].copy()
    expected = depositing["bead_area"] * depositing["distance"]
    assert ((depositing["deposited_volume"] - expected).abs() < 1e-6).all()


# ── Bead calibration and RPM override ────────────────────────────────────────

# P(q) = 1e-4 q² + 0.05 q + 2. A 10 mm² bead at 1200 mm/min is q = 200 mm³/s,
# so the controller sets P(200) = 16 RPM.
CALIBRATION = ScrewCalibration(coefficients=(1e-4, 0.05, 2.0))


def _calibrated_extruder(calibration, rpm_override=None):
    extruder = JuggerbotExtruder(JuggerbotSettings(screw_calibration=calibration))
    extruder.bead_rate_mode = True
    extruder.on = True
    extruder.last_bead_area = 10.0
    extruder.rpm_override = rpm_override
    return extruder


def _deposit_100mm(extruder):
    """Runs one 100 mm move at 1200 mm/min."""
    pd = AdditiveProcessData(distance=100.0, feed_rate=1200.0)
    return extruder.process_command(Move(location=(100, 0, 0)), pd)


def test_calibration_evaluates_highest_power_first():
    assert CALIBRATION.rpm_for_flow(200.0) == pytest.approx(16.0)


def test_calibration_without_override_deposits_commanded_area():
    """A calibrated machine without an override delivers what the G-code asks."""
    pd = _deposit_100mm(_calibrated_extruder(CALIBRATION))

    assert pd.deposited_volume == 1000.0
    assert pd.bead_area == 10.0
    assert pd.commanded_bead_area == 10.0
    assert pd.screw_rpm == pytest.approx(16.0)


def test_rpm_override_scales_deposited_area(tmp_path):
    """An override of 20 RPM against 16 RPM calibrated deposits 1.25x the area."""
    gcode = tmp_path / "bead.gcode"
    gcode.write_text("M102 S1\nG1 X0 Y0 Z0 F9000\nM3 S10\nG1 X100 Y0 Z0 F1200\nM5\n")
    machine = Juggerbot(screw_calibration=CALIBRATION.to_dict())
    machine.rpm_override = 20.0

    operation = machine.gcode_file_to_operation(str(gcode))
    df = machine.operation_to_dataframe(operation)
    row = df[df["deposited_volume"] > 0].iloc[0]

    assert row["deposited_volume"] == pytest.approx(1250.0)
    assert row["bead_area"] == pytest.approx(12.5)
    assert row["commanded_bead_area"] == 10.0
    assert row["screw_rpm"] == 20.0
    width = Bead.from_area(row["bead_area"], layer_height=2.0).width
    assert width == pytest.approx(12.5 / 2.0 - np.pi / 2.0 + 2.0)


def test_calibration_below_its_range_uses_commanded_area(monkeypatch):
    """A polynomial at or below zero RPM falls back, and warns once per run."""
    warnings = []
    monkeypatch.setattr(extruders_module.logging, "warning", warnings.append)
    below_range = ScrewCalibration(coefficients=(0.05, -10.0))  # P(200) = 0

    extruder = _calibrated_extruder(below_range, rpm_override=20.0)

    first = _deposit_100mm(extruder)
    second = _deposit_100mm(extruder)

    assert first.deposited_volume == 1000.0
    assert first.screw_rpm is None
    assert second.deposited_volume == 1000.0
    assert len(warnings) == 1


def test_screw_columns_reach_the_columnar_arrays(tmp_path):
    """Screw columns lived on a Juggerbot-only process data class that
    ProcessDataArrays did not carry, so every columnar consumer silently lost them."""
    gcode = tmp_path / "bead.gcode"
    gcode.write_text("M102 S1\nG1 X0 Y0 Z0 F9000\nM3 S10\nG1 X100 Y0 Z0 F1200\nM5\n")
    machine = Juggerbot(screw_calibration=CALIBRATION.to_dict())

    arrays = machine.gcode_file_to_operation(str(gcode)).arrays

    assert arrays.commanded_bead_area[3] == 10.0
    assert arrays.screw_rpm[3] == pytest.approx(16.0)


def test_rpm_mode_records_the_commanded_speed(tmp_path):
    gcode = tmp_path / "rpm.gcode"
    gcode.write_text("M102 S0\nG1 X0 Y0 Z0 F9000\nM3 S40\nG1 X100 Y0 Z0 F1200\nM5\n")

    arrays = Juggerbot().gcode_file_to_operation(str(gcode)).arrays

    assert arrays.screw_rpm.tolist() == [0.0, 0.0, 40.0, 40.0, 0.0]
    assert np.isnan(arrays.commanded_bead_area).all()


def test_calibration_round_trips_and_override_needs_one(tmp_path):
    machine = Juggerbot(screw_calibration=CALIBRATION.to_dict())
    path = str(tmp_path / "juggerbot.json")
    machine.settings.to_file(path)
    assert JuggerbotSettings.from_file(path).screw_calibration == CALIBRATION

    machine.rpm_override = 20.0
    machine.clear_history()
    assert machine.rpm_override == 20.0

    with pytest.raises(ValueError, match="screw_calibration"):
        Juggerbot().rpm_override = 20.0
