"""Cincinnati BAAM machine behavior: dwell units, purge, and axis limits."""

import numpy as np
import pytest

import gcode_emulator as gr
from gcode_emulator.emulate.commands import Move, Purge
from gcode_emulator.emulate.exporters import GcodeExporter
from gcode_emulator.emulate.extruders import ScrewExtruder
from gcode_emulator.emulate.machines.baam import BAAMMotionProfile, CincinnatiBAAM
from gcode_emulator.emulate.operations import (
    AdditiveOperation,
    AdditiveProcessData,
    ProcessData,
)
from gcode_emulator.emulate.parsers import GcodeParser

from .fixtures import baam_axis_fragment, baam_purge_fragment  # noqa: F401


def _process(fragment, **options):
    machine = CincinnatiBAAM(**options)
    operation = machine.gcode_file_to_operation(
        str(fragment), operation_type=AdditiveOperation
    )
    return machine, operation


def _purge_index(operation):
    return next(i for i, c in enumerate(operation.commands) if isinstance(c, Purge))


@pytest.mark.parametrize(
    "flavor, line, expected_seconds",
    [
        ("cincinnati", "G4 P45 (DWELL)", 45.0),
        ("cincinnati", "G4 P0.0500 (DWELL)", 0.05),
        ("default", "G4 P45", 0.045),
        ("default", "G4 S45", 45.0),
        ("juggerbot", "G4 P45", 0.045),
    ],
)
def test_dwell_time_unit_is_declared_by_the_flavor(flavor, line, expected_seconds):
    """Regression: the same P word means different things on different controls.

    The unit was implied by the word_map concept a flavor picked and hard-coded
    as /1000, so cincinnati P read as milliseconds. It now comes from the
    flavor's units.dwell_time table.
    """
    command = GcodeParser(syntax_name=flavor).gcode_line_to_command(line)

    assert command.time_s == pytest.approx(expected_seconds)


def test_dwell_unit_table_is_declared_for_every_flavor():
    """A flavor with no dwell_time table would silently time every dwell at 0."""
    for name, flavor in gr.syntax.flavors.items():
        assert "dwell_time" in flavor["units"], name


def test_purge_words_follow_the_cincinnati_definition():
    """M69: F is the move's feed rate, P the duration, S the extrusion rate."""
    command = GcodeParser(syntax_name="cincinnati").gcode_line_to_command(
        "M69 F200 P45 S3 (PURGE)"
    )

    assert isinstance(command, Purge)
    assert command.feed_rate == 200.0
    assert command.time_s == 45.0
    assert command.extrusion_rate == 3.0


def test_dwell_word_round_trips_through_the_exporter(baam_purge_fragment, tmp_path):
    """Writing a dwell back out must undo the same unit conversion.

    Reading "P30" as 30 s and then writing command.time_ms straight back out
    produced "P30000".
    """
    machine, operation = _process(baam_purge_fragment)
    destination = tmp_path / "round_trip.nc"
    machine.write_gcode_file(destination, operation)

    assert "P30" in destination.read_text()
    assert "P30000" not in destination.read_text()


def test_purge_carries_its_m_code():
    """Regression: a Purge reported code None while every other M-code had one.

    Purge lists Config.ATTRIBUTES but is not a Config subclass, so nothing
    populated `code` from the config word.
    """
    command = GcodeParser(syntax_name="cincinnati").gcode_line_to_command(
        "M69 F200 P45 S3 (PURGE)"
    )

    assert command.code == 69


@pytest.mark.parametrize(
    "line, expected",
    [
        ("M69 F200 P45 S3 (PURGE)", "M69 F200.0 P45.0 S3.0 (PURGE)"),
        # L is the cincinnati "other" concept; it has to come back as L, not OTHER
        (
            "M69 L0 P30.0 F179 S1 (PURGE ROUTINE)",
            "M69 F179.0 L0.0 P30.0 S1.0 (PURGE ROUTINE)",
        ),
        ("M66 L0.2655 (SET ACCELERATION)", "M66 L0.2655 (SET ACCELERATION)"),
    ],
)
def test_config_words_export_as_words_not_concepts(line, expected):
    """Regression: abstract word_map concepts were written out verbatim.

    settings mixes concrete G-code letters with abstract concepts and the
    exporter dumped both untranslated, so a purge lost its M code and gained a
    bogus CONFIG word.
    """
    parser = GcodeParser(syntax_name="cincinnati")
    exporter = GcodeExporter("cincinnati")

    written = exporter.command_to_gcode_line(parser.gcode_line_to_command(line))

    assert written.strip() == expected
    assert "CONFIG" not in written
    assert "OTHER" not in written


# ===========================================================================
# Purge is waste, and must not leak into the moves that follow
# ===========================================================================


def test_purge_deposits_nothing_into_the_part(baam_purge_fragment):
    """Purged material is waste: reported, but not as part deposition."""
    _, operation = _process(baam_purge_fragment)
    purge_data = operation.process_data[_purge_index(operation)]

    assert purge_data.deposited_volume == 0.0
    # 1 rev/min * 1.0 units^3/rev / 60 s/min * 30 s
    assert purge_data.purged_volume == pytest.approx(0.5)


def test_purge_does_not_leak_deposition_into_following_travels(
    baam_purge_fragment,
):
    """Regression: an M69 purge left the screw "running" for every later travel.

    Purge subclasses Extrude, so it wrote its S word into the extruder's
    last_extrusion_rate and nothing cleared it. Later travels kept depositing,
    inventing layer planes at the purge height.
    """
    _, operation = _process(baam_purge_fragment)

    extruder_on = False
    depositing_while_off = []
    for i, command in enumerate(operation.commands):
        code = getattr(command, "code", None)
        if code == 3:
            extruder_on = True
        elif code == 5:
            extruder_on = False
        if not extruder_on and operation.process_data[i].deposited_volume > 0:
            depositing_while_off.append(i)

    assert depositing_while_off == []


def test_screw_extruder_deposits_nothing_while_off():
    """A stopped screw deposits nothing, whatever rate it was last asked for."""
    extruder = ScrewExtruder()
    extruder.on = False
    extruder.last_extrusion_rate = 300.0
    process_data = AdditiveProcessData(elapsed_time=10.0, distance=5.0)

    process_data = extruder.process_command(
        Move.from_words({"location": ["X", "Y", "Z"]}, G=1, X=5), process_data
    )

    assert process_data.deposited_volume == 0.0


def test_purge_row_is_not_tagged_as_depositing(baam_purge_fragment):
    """is_depositing drives layer grouping, mass, and bounds -- keep purge out."""
    _, operation = _process(baam_purge_fragment)
    bead = gr.emulate.additive_part.Bead(width=1.0, height=1.0, density=1.0)
    part = gr.emulate.additive_part.AdditivePart.from_operation(operation, bead)

    purge_row = part.dataframe[part.dataframe["start"] == _purge_index(operation)]

    assert not purge_row["is_depositing"].any()


# ===========================================================================
# The purge location is a machine setting
# ===========================================================================


def test_purge_without_a_location_leaves_the_head_where_it_was(
    baam_purge_fragment,
):
    """Unconfigured is the documented default: dwell only, no travel modeled."""
    machine, operation = _process(baam_purge_fragment)
    purge_data = operation.process_data[_purge_index(operation)]

    assert machine.purge_location is None
    assert purge_data.location == (100.0, 0.0, 0.0)
    assert purge_data.elapsed_time == pytest.approx(30.0)


@pytest.mark.parametrize(
    "options",
    [
        {"purge_location": (0.0, 60.0, 0.0)},
        {"purge_x": 0.0, "purge_y": 60.0, "purge_z": 0.0},
    ],
)
def test_purge_location_moves_the_head_and_is_timed(baam_purge_fragment, options):
    """A configured purge point makes the file's explicit travel-back measurable.

    Without one the emulator believes the head never left the part, so the
    "TRAVEL-GO BACK" move the G-code issues has zero length.
    """
    machine, operation = _process(baam_purge_fragment, **options)
    purge_index = _purge_index(operation)
    purge_data = operation.process_data[purge_index]
    travel_back = operation.process_data[purge_index + 1]

    travel = float(np.linalg.norm(np.subtract((0.0, 60.0, 0.0), (100.0, 0.0, 0.0))))

    assert machine.purge_location == (0.0, 60.0, 0.0)
    assert purge_data.location == (0.0, 60.0, 0.0)
    # F60 units/min is 1 unit/s, so travel seconds == travel distance, plus P30
    assert purge_data.elapsed_time == pytest.approx(travel + 30.0)
    assert travel_back.distance == pytest.approx(travel)


def test_purge_location_must_have_three_components():
    """Raise with the received value rather than mis-indexing it later."""
    with pytest.raises(ValueError, match="3 components"):
        CincinnatiBAAM(purge_location=(0.0, 60.0))


# ===========================================================================
# Axis limits: Z is the toolhead, W is the table
# ===========================================================================


def _vertical_z_time(operation):
    """Elapsed time of the fragment's single pure Z-axis toolhead move."""
    return operation.process_data[3].elapsed_time


def _w_move_time(operation):
    """Elapsed time of the fragment's second pure W table move."""
    return operation.process_data[4].elapsed_time


def test_vertical_move_is_limited_by_z_speed_not_the_table(
    baam_axis_fragment,
):
    """Regression: a Z-axis move was governed by the W-table speed.

    _apply_machine_constraints preferred max_velocity_w for every vertical
    segment. W-table moves show no XYZ displacement in pass 1, so the flag only
    ever selects a Z-axis move.
    """
    base = dict(max_xy_speed=100.0, default_acceleration=1e6)

    fast_table = _process(baam_axis_fragment, z_speed=1.0, w_table_speed=10.0, **base)[
        1
    ]
    slow_table = _process(baam_axis_fragment, z_speed=1.0, w_table_speed=0.1, **base)[1]

    # The table speed differs 100x between these two runs; the Z move must not care.
    assert _vertical_z_time(fast_table) == pytest.approx(_vertical_z_time(slow_table))
    # ...and it must track z_speed, which is what actually governs it.
    slower_z = _process(baam_axis_fragment, z_speed=0.5, w_table_speed=10.0, **base)[1]
    assert _vertical_z_time(slower_z) > _vertical_z_time(fast_table)


def test_w_table_move_is_limited_by_w_table_speed(baam_axis_fragment):
    """A pure W move is table travel, timed by the table's own speed."""
    operation = _process(
        baam_axis_fragment, max_xy_speed=100.0, z_speed=1.0, w_table_speed=0.1
    )[1]

    # W steps from -1.0 to -3.0 at 0.1 units/s
    assert _w_move_time(operation) == pytest.approx(2.0 / 0.1)


def test_unconfigured_w_table_move_is_untimed_not_invented(
    baam_axis_fragment,
):
    """Regression: an unconfigured table speed used to default to 50 units/s.

    A guessed constant is silently wrong by whatever the real table speed is.
    With nothing configured the move is left untimed instead, and warns.
    """
    operation = _process(baam_axis_fragment)[1]

    assert _w_move_time(operation) == 0.0


def test_z_speed_caps_only_pure_vertical_moves():
    """The BAAM holds a Z-only move to z_speed and leaves a move with X in it alone.

    The generic planner would cap the ramp by its Z component instead.
    """
    profile = BAAMMotionProfile(max_velocity_z=1.0)
    moves = [(0, 0, 10), (10, 0, 20)]  # vertical, then a 45-degree XZ ramp
    process_data = [ProcessData(location=loc, feed_rate=600.0) for loc in moves]

    segments = profile.from_process_data(process_data)
    vertical, ramp = [s for s in segments if s is not None]

    assert vertical.target_velocity == pytest.approx(1.0)
    assert ramp.target_velocity == pytest.approx(10.0)


def test_speed_options_are_units_per_second(baam_axis_fragment):
    """max_xy_speed shares one convention with z_speed and w_table_speed.

    It used to be divided by 60 while the other two were taken raw, inside the
    same __init__, so the axes were compared against each other 60x apart.
    """
    machine, _ = _process(
        baam_axis_fragment, max_xy_speed=45.0, z_speed=1.0, w_table_speed=0.1
    )

    assert machine.motion_profile.max_velocity == pytest.approx(45.0)
    assert machine.motion_profile.max_velocity_z == pytest.approx(1.0)
    assert machine.motion_profile.max_velocity_w == pytest.approx(0.1)


def test_subclass_configured_limits_survive_process_operation(
    baam_axis_fragment,
):  # noqa: F811
    """Regression: planning used to copy options onto the profile as a side effect.

    get_motion_limits ran on every call and converted with the machine's own
    feed_rate_time_base_s, so the limits in force depended on when it last ran.
    """
    machine, _ = _process(baam_axis_fragment, max_xy_speed=45.0, z_speed=1.0)

    assert machine.max_velocity == pytest.approx(45.0)
    assert machine.motion_profile.max_velocity == pytest.approx(45.0)


def test_generic_option_limit_overrides_a_machine_specific_one(
    baam_axis_fragment,
):  # noqa: F811
    """max_feedrate is the explicit, machine-agnostic request, so it wins.

    Both land on the same profile attribute; the rule is that the generic option
    is applied last rather than the two being merged by whichever was set first.
    """
    machine, _ = _process(baam_axis_fragment, max_xy_speed=45.0, max_feedrate=9999.0)

    # max_feedrate is a feed rate, so it lands as 9999/60 units/s.
    assert machine.max_velocity == pytest.approx(9999.0 / 60.0)


# ===========================================================================
# G0 rapids
# ===========================================================================


def test_g0_uses_the_traverse_rate_when_configured(baam_axis_fragment):
    """A G0 carries no F word, so without a traverse rate it inherits the print feed.

    The fragment's rapid is 30 units long and the modal feed is F60 (1 unit/s).
    """
    modal = _process(baam_axis_fragment)[1]
    # travel_feed_rate is units/min; travel_speed would be units/s.
    traverse = _process(baam_axis_fragment, travel_feed_rate=1800.0)[1]

    assert modal.process_data[2].feed_rate == pytest.approx(60.0)
    assert traverse.process_data[2].feed_rate == pytest.approx(1800.0)
    assert traverse.process_data[2].elapsed_time < modal.process_data[2].elapsed_time


def test_g1_keeps_its_commanded_feed_rate(baam_axis_fragment):
    """The traverse rate applies to rapids only -- a G1 keeps its own F."""
    operation = _process(baam_axis_fragment, travel_feed_rate=1800.0)[1]

    assert operation.process_data[1].feed_rate == pytest.approx(60.0)


def test_purge_location_follows_reassigned_settings():
    """The purge point must track settings, not a constructor snapshot.

    Bug: _purge_location was resolved once in __init__. Cause: derived state
    cached before settings could change. Consequence: settings assigned after
    construction left an M69 purging at a stale point, or warning as
    unconfigured when a location had in fact been given.
    """
    machine = CincinnatiBAAM()
    assert machine.purge_location is None

    machine.settings = machine.settings.replace(purge_location=(10.0, 20.0, 1.0))

    assert machine.purge_location == (10.0, 20.0, 1.0)
