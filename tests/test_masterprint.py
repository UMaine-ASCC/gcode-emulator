import pytest

from gcode_emulator.emulate.machines.masterprint import (
    MasterPrint,
    MasterPrintExtruder,
    MasterPrintMotionProfile,
    MasterPrintScrewModel,
)
from gcode_emulator.emulate import AdditiveProcessData, AdditiveOperation
from gcode_emulator.emulate.commands import Extrude, Move, Dwell


def test_calibration_curve_assignment():
    model = MasterPrintScrewModel()
    assert model.rpm_coefficients == (0, 0, 1, 0)
    with pytest.raises(TypeError):
        model.rpm_coefficients = [1, 2, 3]  # Too short

    model.rpm_coefficients = (0.1, 0.2, 0.5, 10)
    assert model.rpm_coefficients == (0.1, 0.2, 0.5, 10)


def test_extrusion_calc_rpm():
    """Tests the calculation of RPM from volume based input."""

    # User just specifies a volume to extrude via a Command
    extruder = MasterPrintExtruder()
    cmd = Extrude(deposited_volume=1000.0)
    process_data = AdditiveProcessData(elapsed_time=1, feed_rate=1000)
    process_data = extruder.process_command(cmd, process_data)
    assert process_data.deposited_volume == 1000.0
    assert extruder.last_extrusion_rate > 0

    # User specifies a volume to extrude via a Command, but feed rate is zero (edge case)
    extruder = MasterPrintExtruder()
    process_data = AdditiveProcessData(elapsed_time=1, feed_rate=0)
    assert process_data.deposited_volume == 0
    assert extruder.last_extrusion_rate == 0

    # Machine is using the CA axis
    extruder = MasterPrintExtruder(volumetric_mode=True)

    # Extruder must be on to deposit volume, but CA will control the rate.
    # In an actual G-code sequence, the extruder would be turned on with a separate command, but for this test we can just set it directly.
    extruder.on = True
    cmd = Move.from_words(G=1, X=10, Y=10, Z=0, CA=5)
    process_data = AdditiveProcessData(
        elapsed_time=1, feed_rate=1000, bead_area=5 / 1000.0
    )
    process_data = extruder.process_command(cmd, process_data)
    assert process_data.deposited_volume > 0.0
    assert extruder.last_extrusion_rate > 0.0
    assert extruder.last_bead_area == 5 / 1000.0


def test_extrusion_calc_volume():
    """Tests the calculation of volume from rate based input."""

    # Typical Ingersoll Sequence
    # Turn extruder on with an RPM specification
    # Then move around to deposit material, but do not specify an extrusion rate in the move command. The extruder should continue to run at the previous RPM setting and deposit volume based on that rate and the elapsed time.
    # Turn off extruder with an RPM specification of zero, and verify that no more volume is deposited in subsequent moves

    extruder = MasterPrintExtruder()
    cmd = Extrude(extrusion_rate=500.0)
    process_data = AdditiveProcessData(elapsed_time=0)
    process_data = extruder.process_command(cmd, process_data)
    assert process_data.deposited_volume == 0
    assert extruder.last_extrusion_rate == 500.0

    cmd = Move.from_words(G=1, X=10, Y=10, Z=0)
    process_data = AdditiveProcessData(elapsed_time=2, feed_rate=1000)
    process_data = extruder.process_command(cmd, process_data)
    assert (
        process_data.deposited_volume > 0
    )  # extruder still running from previous command
    assert extruder.last_extrusion_rate == 500.0  # extruder rpm has not been updated

    cmd = Extrude(extrusion_rate=0)
    process_data = AdditiveProcessData(elapsed_time=0)
    process_data = extruder.process_command(cmd, process_data)
    assert (
        process_data.deposited_volume == 0
    )  # extruder turned off, so no volume deposited
    assert extruder.last_extrusion_rate == 0.0  # extruder rpm updated

    cmd = Move.from_words(G=1, X=10, Y=10, Z=0)
    process_data = AdditiveProcessData(elapsed_time=2, feed_rate=1000)
    process_data = extruder.process_command(cmd, process_data)
    assert process_data.deposited_volume == 0
    assert extruder.last_extrusion_rate == 0


def test_ingersoll_extruder_volumetric():
    from gcode_emulator.emulate.commands import Dwell, FeedRate, Extrude, Move
    from gcode_emulator.emulate.machines.masterprint import MasterPrintExtruder

    extruder = MasterPrintExtruder(volumetric_mode=True)

    # Extruder Sequence example:
    # N15 G1 CA=28/1000 FB=_CA_VELO
    # N16 F9000
    # N17 EXTRUDERB(True)
    # N18 G4 F0.15 ; Dwell
    # N19 G1 X14194 Y4139 Z-2966  CA=24/1000 F9000
    # N20 G1 X14201 Y4120
    # N103 EXTRUDERB(False)

    command = Move.from_words(G=1, CA=0.028)
    process_data = AdditiveProcessData(
        bead_area=0.028
    )  # MasterPrint machine handles this before calling extruder object
    process_data = extruder.process_command(command, process_data)
    assert extruder.last_deposited_volume == 0.0
    assert extruder.last_bead_area == 0.028
    assert not extruder.on
    assert process_data.bead_area == 0.028

    command = FeedRate(code=9000)
    process_data = AdditiveProcessData(feed_rate=command.code)
    process_data = extruder.process_command(command, process_data)
    assert extruder.last_deposited_volume == 0.0
    assert extruder.last_bead_area == 0.028
    assert not extruder.on
    assert process_data.bead_area == 0.028

    command = Extrude.from_words(N=17, E=1)
    process_data = AdditiveProcessData(feed_rate=9000)
    process_data = extruder.process_command(command, process_data)
    assert extruder.on
    assert extruder.last_bead_area == 0.028

    command = Dwell.from_words(N=18, G=4, F=0.15)
    process_data = AdditiveProcessData(
        feed_rate=9000, elapsed_time=0.15
    )  # Cannot remember if F is seconds or ms, doesn't matter here in the test context
    process_data = extruder.process_command(command, process_data)
    assert process_data.deposited_volume > 0
    rpm = extruder.last_extrusion_rate
    assert rpm > 0

    command = Move.from_words(N=19, G=1, X=14194, Y=4139, Z=-2966, CA=0.024)
    process_data = AdditiveProcessData(feed_rate=9000, elapsed_time=1, bead_area=0.024)
    process_data = extruder.process_command(command, process_data)
    assert process_data.deposited_volume > 0
    assert process_data.bead_area == 0.024
    assert extruder.last_bead_area == 0.024
    assert extruder.last_extrusion_rate > 0
    assert (
        extruder.last_extrusion_rate < rpm
    )  # Smaller area, less material being deposited -> slower speed
    rpm = extruder.last_extrusion_rate

    # Move without updating extruder
    command = Move.from_words(N=20, G=1, X=14201, Y=4120)
    process_data = AdditiveProcessData(feed_rate=9000, elapsed_time=1)
    process_data = extruder.process_command(command, process_data)
    assert process_data.deposited_volume > 0
    assert process_data.bead_area == 0.024
    assert extruder.last_bead_area == 0.024
    assert extruder.last_extrusion_rate > 0
    assert extruder.last_extrusion_rate == rpm  # Screw should still be at same speed

    # Turn off extrusion
    command = Extrude.from_words(N=17, E=0)
    process_data = AdditiveProcessData(feed_rate=9000)
    process_data = extruder.process_command(command, process_data)
    assert not extruder.on
    assert extruder.last_bead_area == 0.024
    assert extruder.last_extrusion_rate == 0
    assert extruder.last_deposited_volume == 0
    assert process_data.deposited_volume == 0
    assert process_data.bead_area == 0.024


def test_ca_auto_enables_volumetric_mode(tmp_path):
    """MasterPrint with default volumetric_mode (None) should auto-detect CA and enable volumetric mode."""
    gcode_content = "N02 EXTRUDERB(True)\nN04 G1 X4806.726 Y4113.172 Z-2679.671  CA=65.444/1000 F2745\n"
    gcode_file = tmp_path / "ca_test.mpf"
    gcode_file.write_text(gcode_content)

    machine = MasterPrint()
    assert machine.volumetric_mode is None  # default — not explicitly set

    operation = machine.gcode_file_to_operation(str(gcode_file))
    assert machine.volumetric_mode is True  # auto-detected from CA usage
    assert machine.tools[0].volumetric_mode is True  # propagated to extruder


def test_ca_explicit_false_still_raises(tmp_path):
    """MasterPrint with volumetric_mode explicitly set to False should still raise on CA."""
    gcode_content = "N02 EXTRUDERB(True)\nN04 G1 X4806.726 Y4113.172 Z-2679.671  CA=65.444/1000 F2745\n"
    gcode_file = tmp_path / "ca_test.mpf"
    gcode_file.write_text(gcode_content)

    machine = MasterPrint()
    machine.volumetric_mode = False  # explicit opt-out

    with pytest.raises(ValueError, match="volumetric_mode"):
        machine.gcode_file_to_operation(str(gcode_file))


def test_operation_to_dataframe_move_extrude_tags(tmp_path):
    """Move commands with deposited_volume > 0 should be tagged MOVE_EXTRUDE, not LINEAR_MOVE."""
    from gcode_emulator.emulate.tag_literals import MOVE_EXTRUDE, LINEAR_MOVE

    gcode_content = (
        "N02 EXTRUDERB(True)\n"
        "N04 G1 X4806.726 Y4113.172 Z-2679.671  CA=65.444/1000 F2745\n"
        "N06 G1 X4900.0 Y4200.0 Z-2679.671  CA=65.444/1000\n"
    )
    gcode_file = tmp_path / "ca_df_test.mpf"
    gcode_file.write_text(gcode_content)

    machine = MasterPrint()
    operation = machine.gcode_file_to_operation(str(gcode_file))
    df = machine.operation_to_dataframe(operation)

    assert "tags" in df.columns
    assert "deposited_volume" in df.columns

    # Rows where material was deposited must carry MOVE_EXTRUDE
    depositing_rows = df[df["deposited_volume"] > 0]
    assert len(depositing_rows) > 0
    assert depositing_rows["tags"].str.contains(MOVE_EXTRUDE).all()

    # None of those rows should still carry a bare LINEAR_MOVE tag
    assert not depositing_rows["tags"].str.contains(LINEAR_MOVE, regex=False).any()


def test_traverse_feed_override():
    """Verify G0 moves get the traverse feed rate."""
    machine = MasterPrint()
    machine.motion_profile.traverse_feed_rate = 15000

    cmd = Move.from_words(G=0, X=10, Y=10, Z=0)
    procss_data = AdditiveProcessData()
    machine._move(cmd, procss_data)
    assert procss_data.feed_rate == 15000


def test_ca_virtual_axis_parsing():
    """Verify CA=... updates the bead area."""
    machine = MasterPrint()
    machine.volumetric_mode = True

    # G1 move with CA
    cmd = Move.from_words(G=1, CA=5.0 / 1000.0)
    p_data = AdditiveProcessData()

    machine._handle_ca_virtual_axis(cmd, p_data)
    assert p_data.bead_area == 5


def test_ca_virtual_axis_safety():
    """Verify CA throws error if volumetric mode is off."""
    machine = MasterPrint()
    machine.volumetric_mode = False

    cmd = Move.from_words(G=1, CA=5)
    p_data = AdditiveProcessData()

    with pytest.raises(ValueError, match="volumetric_mode"):
        machine._handle_ca_virtual_axis(cmd, p_data)


def test_masterprint_extrude_sequence():

    # NOTE: Typical sequence for non-volumetric mode
    # ;Bead Start
    # EXTRUDER(80) ;TURN EXTRUDER ON
    # G4 F0.0750 ;DWELL
    # EXTRUDER(66) ;UPDATE EXTRUDER RPM
    # G1 F3750 X6028.4300 Y2962.0200 ;PERIMETER
    # G1 X6029.6500 Y2953.0900 ;PERIMETER
    # EXTRUDER(0) ;UPDATE EXTRUDER RPM
    # G1 F2500 X6028.4300 Y2962.0200 ;PERIMETER FORWARD TIP WIPE

    machine = MasterPrint()
    extruder = machine.tools[0]
    word_map = machine.parser.word_map

    command = Extrude.from_words(
        word_map, E=80
    )  # Parser will convert EXTRUDER(80) -> E80
    process_data: AdditiveProcessData = machine.process_command(
        command, operation_type=AdditiveOperation
    )
    assert process_data.elapsed_time == 0
    assert process_data.deposited_volume == 0
    assert extruder.on
    assert extruder.last_extrusion_rate == 80

    command = Dwell.from_words(word_map, G=4, F=0.075)
    process_data: AdditiveProcessData = machine.process_command(
        command, operation_type=AdditiveOperation
    )
    assert process_data.elapsed_time == 0.075
    assert process_data.deposited_volume > 0

    command = Extrude.from_words(word_map, E=66)
    process_data: AdditiveProcessData = machine.process_command(
        command, operation_type=AdditiveOperation
    )
    assert process_data.elapsed_time == 0
    assert process_data.deposited_volume == 0
    assert extruder.on
    assert extruder.last_extrusion_rate == 66

    command = Move.from_words(
        word_map, G=1, F=3750, X=6000, Y=3000, comment=";PERIMETER"
    )
    process_data: AdditiveProcessData = machine.process_command(
        command, operation_type=AdditiveOperation
    )
    process_data.elapsed_time = 1.0
    process_data = extruder.process_command(command, process_data)
    assert process_data.deposited_volume > 0.0
    assert extruder.last_extrusion_rate == 66

    command = Extrude.from_words(word_map, E=0)
    process_data: AdditiveProcessData = machine.process_command(
        command, operation_type=AdditiveOperation
    )
    assert process_data.deposited_volume == 0.0
    assert extruder.last_extrusion_rate == 0.0

    command = Move.from_words(
        word_map, G=1, F=2500, X=6500, Y=3000, comment=";PERIMETER TIP WIPE"
    )
    process_data: AdditiveProcessData = machine.process_command(
        command, operation_type=AdditiveOperation
    )
    process_data.elapsed_time = 1.0
    process_data = extruder.process_command(command, process_data)
    assert process_data.deposited_volume == 0.0
    assert extruder.last_extrusion_rate == 0.0


def test_motion_profile_forwards_each_limit_to_its_own_slot():
    """Regression: kwargs were forwarded positionally to MotionProfile.

    A parameter named angle_factor occupied the fourth position, which the base
    class reads as junction_deviation, so cornering tolerance was set by a
    parameter that claimed to be something else and was stored nowhere.
    """
    profile = MasterPrintMotionProfile(
        max_jerk=1.0,
        max_acceleration=2.0,
        max_velocity=3.0,
        traverse_feed_rate=4.0,
        junction_deviation=5.0,
    )

    assert profile.max_jerk == 1.0
    assert profile.max_acceleration == 2.0
    assert profile.max_velocity == 3.0
    assert profile.traverse_feed_rate == 4.0
    assert profile.junction_deviation == 5.0


def test_motion_profile_default_junction_deviation_is_unchanged():
    """The default corner tolerance this machine has always planned with."""
    assert MasterPrintMotionProfile().junction_deviation == 0.5


def test_volumetric_move_deposits_bead_area_times_distance(tmp_path):
    """A CA move deposits its cross-section over the distance travelled.

    Regression: the CA word was converted from mm^2/1000 twice, by the machine
    and again by the screw model, so every volumetric move billed 1000x high.
    """
    gcode_file = tmp_path / "volumetric.mpf"
    gcode_file.write_text(
        "G71\nG94\nG0 X0 Y0 Z0 F9000\nEXTRUDER(100)\nG1 F4000\n"
        "G1 X1000 Y0 Z0 CA=51.6/1000\n"
    )

    operation = MasterPrint().gcode_file_to_operation(
        str(gcode_file), operation_type=AdditiveOperation
    )
    data = operation.process_data[-1]

    assert data.bead_area == pytest.approx(51.6)
    assert data.distance == pytest.approx(1000.0)
    assert data.deposited_volume == pytest.approx(51.6 * 1000.0)


def test_volumetric_volume_is_unchanged_by_acceleration(tmp_path):
    """The same path deposits the same volume however it is split into moves.

    Regression: volume came from commanded feed rate times elapsed time. A move
    ramping from rest takes longer than distance/feed, so bead starts were
    billed material the geometry never received.
    """
    header = "G71\nG94\nG0 X0 Y0 Z0 F9000\nEXTRUDER(100)\nG1 F4000\n"

    one_move = tmp_path / "one.mpf"
    one_move.write_text(header + "G1 X1000 Y0 Z0 CA=51.6/1000\n")

    many_moves = tmp_path / "many.mpf"
    many_moves.write_text(
        header + "".join(f"G1 X{i * 10} Y0 Z0 CA=51.6/1000\n" for i in range(1, 101))
    )

    def total_volume(path):
        operation = MasterPrint().gcode_file_to_operation(
            str(path), operation_type=AdditiveOperation
        )
        return sum(data.deposited_volume for data in operation.process_data)

    assert total_volume(one_move) == pytest.approx(51.6 * 1000.0)
    assert total_volume(many_moves) == pytest.approx(total_volume(one_move))


def test_volumetric_dwell_deposits_while_the_gantry_is_parked():
    """A bead-start dwell has no distance, so the commanded rate sets the volume.

    Billing moves by distance must not silence stationary extrusion: the screw
    keeps pumping while the gantry holds position.
    """
    extruder = MasterPrintExtruder(volumetric_mode=True)
    extruder.on = True
    extruder.last_bead_area = 51.6

    process_data = AdditiveProcessData(feed_rate=4000, elapsed_time=0.15, distance=0.0)
    process_data = extruder.process_command(Dwell(time_s=0.15), process_data)

    assert process_data.deposited_volume == pytest.approx(51.6 * (4000 / 60.0) * 0.15)
