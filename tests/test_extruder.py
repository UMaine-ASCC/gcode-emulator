import numpy as np
import pytest

from gcode_emulator.emulate.settings import MachineSettings
from gcode_emulator.emulate.commands import MoveExtrude
from gcode_emulator.emulate.operations import AdditiveProcessData
from gcode_emulator.emulate.extruders import (
    Extruder,
    ScrewCalibration,
    StepperExtruder,
    ScrewExtruder,
)
from gcode_emulator.emulate.machines import CincinnatiBAAM, DesktopAM, MasterPrint
from gcode_emulator.emulate.machines.baam import BAAMSettings
from gcode_emulator.emulate.machines.flexbot import CEADAMFlexbot, CEADSettings
from gcode_emulator.emulate.operations import AdditiveOperation


def test_extruder_process_command():
    extruder = Extruder(MachineSettings(offset=[1, 0, 0]))
    with pytest.raises(NotImplementedError):
        extruder.process_command(
            MoveExtrude(location=(1, 0, 0), feed_rate=0, deposited_volume=0.5),
            process_data=AdditiveProcessData(),
        )


def test_stepper_extruder():

    area = np.multiply(np.power(np.divide(1, 2), 2), np.pi)  # 0.7853981634

    # Absolute extrusion is the default (RepRap/Marlin firmware default): the
    # E word is a running position, so a move deposits the DELTA from the last.
    extruder = StepperExtruder(filament_area=area)
    assert extruder.filament_area == area
    assert not extruder.relative_extrusion

    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=0.5), AdditiveProcessData()
    )
    assert extruder.last_deposited_volume == area * 0.5  # 0.5 - 0.0
    assert extruder.last_extrusion_rate == 0.5
    assert process_data.deposited_volume == area * 0.5
    assert process_data.extruder_type == StepperExtruder

    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=1), process_data
    )
    assert extruder.last_deposited_volume == area * 0.5  # 1.0 - 0.5
    assert extruder.last_extrusion_rate == 1.0
    assert process_data.deposited_volume == area * 0.5

    # Relative extrusion (M83): the E word IS this move's filament length, so
    # deposition is E directly with no delta.
    extruder.relative_extrusion = True

    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=0.5), process_data
    )
    assert extruder.last_deposited_volume == area * 0.5  # E, not a delta
    assert extruder.last_extrusion_rate == 0.5
    assert process_data.deposited_volume == area * 0.5

    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=1), process_data
    )
    assert extruder.last_deposited_volume == area * 1  # E, not a delta
    assert extruder.last_extrusion_rate == 1.0
    assert process_data.deposited_volume == area * 1


def test_stepper_extruder_m82_m83_switch_mode():
    """M83/M82 commands flip the modal E-axis mode as they are processed, so a
    relative-E file deposits each E word directly (not as an absolute delta)."""
    from gcode_emulator.emulate.commands import AbsoluteExtrusion, RelativeExtrusion

    area = 1.0
    extruder = StepperExtruder(filament_area=area)
    assert not extruder.relative_extrusion  # absolute by default

    extruder.process_command(RelativeExtrusion(), AdditiveProcessData())
    assert extruder.relative_extrusion
    # each equal E word deposits the same amount (no vanishing beads)
    for _ in range(3):
        pd = extruder.process_command(
            MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=1.5), AdditiveProcessData()
        )
        assert pd.deposited_volume == area * 1.5

    extruder.process_command(AbsoluteExtrusion(), AdditiveProcessData())
    assert not extruder.relative_extrusion


def test_screw_extruder():
    extruder = ScrewExtruder()
    extruder.on = True

    # The ScrewExtruder needs a time estimate to obtain the correct extrusion amount
    command = MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=500)
    process_data = extruder.process_command(command, AdditiveProcessData())

    assert extruder.last_deposited_volume == 0.0
    assert extruder.last_extrusion_rate == 500
    assert process_data.deposited_volume == 0.0

    # add in time component to the command process_data
    command = MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=500)
    process_data.elapsed_time = 1.0
    process_data = extruder.process_command(command, process_data)

    assert (
        abs(extruder.last_deposited_volume - 500 / 60.0) < 1e-6
    )  # Need to convert RPM to RPS
    assert extruder.last_extrusion_rate == 500
    assert abs(process_data.deposited_volume - 500 / 60.0) < 1e-6


def test_non_extrude_commands_carry_no_deposited_volume():
    """Regression: process_data.deposited_volume must be 0 for commands that
    do not extrude. The base Extruder used to stamp the persistent
    `last_deposited_volume` onto every command, so travel/config/comment rows
    inherited the previous Extrude's volume — inflating part mass, biasing
    the CG toward layer transitions, and keeping `is_depositing` True
    through travels (AdditivePart assumes volume == 0 during travel)."""
    from gcode_emulator.emulate.commands import Comment, Move

    extruder = StepperExtruder(filament_area=1.0)
    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=2.0), AdditiveProcessData()
    )
    assert process_data.deposited_volume == 2.0

    # travel move, comment, and a plain-command row: none of them deposit
    for command in (
        Move(location=(1, 0, 1), feed_rate=600),
        Comment(),
    ):
        process_data = extruder.process_command(command, AdditiveProcessData())
        assert process_data.deposited_volume == 0.0, type(command).__name__

    # the extruder's own cumulative state is untouched by the reset
    assert extruder.last_extrusion_rate == 2.0


def test_screw_extruder_only_flows_on_moves():
    """A screw keeps flowing during Move commands (recomputed per command),
    but non-Move commands must not re-stamp the stale previous volume."""
    from gcode_emulator.emulate.commands import Comment

    extruder = ScrewExtruder()
    extruder.on = True

    process_data = AdditiveProcessData()
    process_data.elapsed_time = 1.0
    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=500), process_data
    )
    assert abs(process_data.deposited_volume - 500 / 60.0) < 1e-6

    # a comment row between moves used to inherit the 500/60 volume
    process_data = extruder.process_command(Comment(), AdditiveProcessData())
    assert process_data.deposited_volume == 0.0


def test_stepper_extruder_set_position_resets_the_e_position():
    """Regression: G92 E0 was ignored, so the absolute E position was never
    reset and the next extrusion deposited a negative volume."""
    from gcode_emulator.emulate.commands import SetPosition

    extruder = StepperExtruder(filament_area=1.0)
    extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=12.0), AdditiveProcessData()
    )

    reset = extruder.process_command(
        SetPosition(code=92, extrusion_rate=0.0), AdditiveProcessData()
    )
    assert reset.deposited_volume == 0.0

    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=2, Y=0, Z=0, E=4.0), AdditiveProcessData()
    )
    assert process_data.deposited_volume == 4.0

    # A G92 that names no E leaves the extruder position alone.
    extruder.process_command(SetPosition(code=92), AdditiveProcessData())
    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=3, Y=0, Z=0, E=6.0), AdditiveProcessData()
    )
    assert process_data.deposited_volume == 2.0


def test_stepper_extruder_keeps_its_position_across_mode_switches():
    """Regression: relative mode stored the last E word as the position, so the
    first absolute move after returning from relative mode measured its deposit
    from the wrong base."""
    from gcode_emulator.emulate.commands import AbsoluteExtrusion, RelativeExtrusion

    def extrude(e):
        return extruder.process_command(
            MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=e), AdditiveProcessData()
        ).deposited_volume

    extruder = StepperExtruder(filament_area=1.0)
    assert extrude(10.0) == 10.0

    extruder.process_command(RelativeExtrusion(), AdditiveProcessData())
    assert extrude(2.0) == 2.0
    assert extrude(2.0) == 2.0
    assert extruder.last_extrusion_rate == 2.0

    # The axis sits at 14, so an absolute E16 feeds 2.
    extruder.process_command(AbsoluteExtrusion(), AdditiveProcessData())
    assert extrude(16.0) == pytest.approx(2.0)

    extruder.reset_history()
    assert extrude(3.0) == 3.0


def test_stepper_extruder_volume_driven_moves_track_position():
    """A move built from a deposited volume advances the E position in either
    mode, so a later absolute E word measures from where the axis is."""
    from gcode_emulator.emulate.commands import RelativeExtrusion, AbsoluteExtrusion

    extruder = StepperExtruder(filament_area=1.0)
    extruder.process_command(RelativeExtrusion(), AdditiveProcessData())
    for _ in range(2):
        extruder.process_command(
            MoveExtrude(location=(1, 0, 0), feed_rate=600, deposited_volume=5.0),
            AdditiveProcessData(),
        )
    extruder.process_command(AbsoluteExtrusion(), AdditiveProcessData())
    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=2, Y=0, Z=0, E=12.0), AdditiveProcessData()
    )
    assert process_data.deposited_volume == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Screw calibration and screw speed
# ---------------------------------------------------------------------------


def _run(machine, tmp_path, *lines, name="screw.nc"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return machine.gcode_file_to_operation(str(path), AdditiveOperation).arrays


def test_screw_calibration_evaluates_highest_power_first():
    assert ScrewCalibration((1e-4, 0.05, 2.0)).rpm_for_flow(200.0) == pytest.approx(
        16.0
    )


@pytest.mark.parametrize(
    "coefficients, error",
    [("abc", TypeError), ((), ValueError), ((1.0, float("nan")), ValueError)],
)
def test_screw_calibration_rejects_bad_coefficients(coefficients, error):
    with pytest.raises(error, match="Received"):
        ScrewCalibration(coefficients)


def test_screw_settings_read_a_calibration_from_a_file(tmp_path):
    settings = BAAMSettings(screw_calibration={"coefficients": [0.1, 5.0]})
    path = str(tmp_path / "baam.json")
    settings.to_file(path)

    assert BAAMSettings.from_file(path).screw_calibration == ScrewCalibration(
        (0.1, 5.0)
    )


def test_screw_settings_reject_a_non_calibration():
    with pytest.raises(TypeError, match="Received 3 of type int"):
        CEADSettings(screw_calibration=3)


def test_rpm_commanded_screw_records_its_speed(tmp_path):
    arrays = _run(
        CincinnatiBAAM(),
        tmp_path,
        "M3 S300 (ON)",
        "G1 F60 X100 Y0 Z0",
        "M5 (OFF)",
        "G0 X100 Y10 Z0",
    )

    assert arrays.screw_rpm.tolist() == [300.0, 300.0, 0.0, 0.0]


def test_volume_commanded_screw_needs_a_calibration_for_its_speed(tmp_path):
    """1000 units³ over 100 units at 600 units/min is 100 units³/s, and P(100) = 15."""
    lines = ("G1 X0 Y0 Z0 F600", "G1 X100 Y0 E1000 F600", "G1 X100 Y50")
    calibrated = _run(
        CEADAMFlexbot(screw_calibration={"coefficients": [0.1, 5.0]}), tmp_path, *lines
    )
    uncalibrated = _run(CEADAMFlexbot(), tmp_path, *lines)

    assert calibrated.screw_rpm[1] == pytest.approx(15.0)
    assert np.isnan(calibrated.screw_rpm[2])
    assert np.isnan(uncalibrated.screw_rpm).all()


def test_masterprint_leaves_screw_speed_unrecorded(tmp_path):
    arrays = _run(MasterPrint(), tmp_path, "G1 X0 Y0 Z0 F600", "M3 S40", "G1 X100 Y0")
    assert np.isnan(arrays.screw_rpm).all()


def test_a_screwless_extruder_leaves_screw_columns_nan(tmp_path):
    arrays = _run(
        DesktopAM(), tmp_path, "G1 X0 Y0 Z0 F600", "G1 X10 Y0 E1", name="d.gcode"
    )
    assert np.isnan(arrays.screw_rpm).all()
    assert np.isnan(arrays.commanded_bead_area).all()
