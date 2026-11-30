import logging
import math

import numpy as np
import pytest

import gcode_emulator as gr
from gcode_emulator.emulate import arcs
from gcode_emulator.emulate.arcs import ArcSpec, arc_path, arc_spec
from gcode_emulator.emulate.machine import Machine
from gcode_emulator.emulate.machines.hendrick import Hendrick
from gcode_emulator.emulate.motion import (
    ArcSegment,
    ConstantVelocity,
    MotionProfile,
    SCurve,
    Trapezoid,
)
from gcode_emulator.emulate.operations import ProcessData
from gcode_emulator.emulate.parsers import GcodeParser


def _write(tmp_path, *lines):
    path = tmp_path / "arcs.nc"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def test_semicircle_length_is_half_the_circumference():
    path = arc_path((0, 0, 0), (20, 0, 0), ArcSpec((10.0, 0.0), clockwise=True))
    assert path.length == pytest.approx(10.0 * math.pi)


@pytest.mark.parametrize(
    "clockwise, turns", [(False, 0.25), (True, 0.75)], ids=["G3", "G2"]
)
def test_direction_picks_the_arc_between_the_same_endpoints(clockwise, turns):
    path = arc_path((10, 0, 0), (0, 10, 0), ArcSpec((-10.0, 0.0), clockwise))
    assert path.length == pytest.approx(turns * 2.0 * math.pi * 10.0)
    assert (path.sweep < 0) is clockwise


def test_coincident_endpoints_command_a_full_circle():
    path = arc_path((0, 0, 0), (0, 0, 0), ArcSpec((10.0, 0.0), clockwise=True))
    assert path.length == pytest.approx(2.0 * math.pi * 10.0)


def test_helical_arc_adds_its_z_travel():
    path = arc_path((0, 0, 0), (20, 0, 5), ArcSpec((10.0, 0.0), clockwise=False))
    assert path.length == pytest.approx(math.hypot(10.0 * math.pi, 5.0))


def test_zero_radius_is_not_an_arc():
    assert arc_path((0, 0, 0), (5, 0, 0), ArcSpec((0.0, 0.0), True)) is None


def test_chords_stay_within_the_tolerance_and_end_exactly():
    tolerance = 0.05
    path = arc_path((0, 0, 0), (20, 0, 0), ArcSpec((10.0, 0.0), clockwise=True))
    points = path.chord_points(tolerance)

    assert np.array_equal(points[-1], path.end)
    vertices = np.vstack([path.start, points])
    radii = np.hypot(vertices[:, 0] - 10.0, vertices[:, 1])
    assert radii == pytest.approx(10.0)
    midpoints = (vertices[1:] + vertices[:-1]) / 2.0
    sagittas = 10.0 - np.hypot(midpoints[:, 0] - 10.0, midpoints[:, 1])
    assert np.all(sagittas <= tolerance + 1e-12)


def test_a_coarse_tolerance_still_splits_every_quarter_turn():
    """A tolerance near the radius would otherwise plan a semicircle as one chord."""
    path = arc_path((0, 0, 0), (20, 0, 0), ArcSpec((10.0, 0.0), clockwise=True))
    assert len(path.chord_points(9.0)) == 2


# ---------------------------------------------------------------------------
# Reading the command
# ---------------------------------------------------------------------------


def _command(**words):
    return GcodeParser().gcode_words_to_command(**words)


def test_spec_reads_direction_and_center_offset():
    spec, reason = arc_spec(_command(G=3, X=20, Y=0, I=10, J=0))
    assert reason is None
    assert spec == ArcSpec((10.0, 0.0), clockwise=False)


def test_an_omitted_center_word_is_zero():
    spec, _ = arc_spec(_command(G=2, X=20, Y=0, I=10))
    assert spec.center_offset == (10.0, 0.0)


@pytest.mark.parametrize(
    "words, reason",
    [
        (dict(G=2, X=20, Y=0, R=10), "radius (R)"),
        (dict(X=20, Y=0, I=10, J=0), "no G2 or G3"),
        (dict(G=2, X=20, Y=0), "no I or J"),
    ],
    ids=["R-form", "modal", "no-center"],
)
def test_unsupported_arcs_report_why(words, reason):
    spec, why = arc_spec(_command(**words))
    assert spec is None
    assert reason in why


# ---------------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------------


def test_machine_records_arc_length_as_distance(tmp_path):
    path = _write(tmp_path, "G90", "G0 X0 Y0 Z0", "G2 X20 Y0 I10 J0 F600")
    operation = Hendrick().gcode_file_to_operation(path)

    assert operation.process_data[-1].distance == pytest.approx(10.0 * math.pi)
    assert operation.process_data[-1].relative_movement == pytest.approx((20, 0, 0))


def test_center_offset_is_relative_to_the_start_in_incremental_mode(tmp_path):
    path = _write(tmp_path, "G0 X5 Y5 Z0", "G91", "G3 X20 Y0 I10 J0 F600")
    operation = Hendrick().gcode_file_to_operation(path)

    assert operation.process_data[-1].location == pytest.approx((25, 5, 0))
    assert operation.process_data[-1].distance == pytest.approx(10.0 * math.pi)


def test_full_circle_is_a_move_not_a_zero_length_point(tmp_path):
    path = _write(tmp_path, "G90", "G0 X0 Y0 Z0", "G2 X0 Y0 I10 J0 F600")
    operation = Hendrick().gcode_file_to_operation(path)

    assert operation.process_data[-1].distance == pytest.approx(20.0 * math.pi)
    assert isinstance(operation.motion_profile[-1], ArcSegment)
    assert operation.process_data[-1].elapsed_time > 0


def test_single_command_path_matches_the_file_path():
    machine = Machine()
    machine.process_command(_command(G=0, X=0, Y=0, Z=0))
    data = machine.process_command(_command(G=2, X=20, Y=0, I=10, J=0, F=600))
    assert data.distance == pytest.approx(10.0 * math.pi)


def test_unsupported_arc_falls_back_to_the_chord_and_warns_once(tmp_path, caplog):
    path = _write(
        tmp_path,
        "G90",
        "G0 X0 Y0 Z0",
        "G2 X20 Y0 R10 F600",
        "G2 X0 Y0 R10 F600",
    )
    with caplog.at_level(logging.WARNING):
        operation = Hendrick().gcode_file_to_operation(path)

    assert operation.process_data[-1].distance == pytest.approx(20.0)
    radius_warnings = [r for r in caplog.records if "radius (R)" in r.getMessage()]
    assert len(radius_warnings) == 1


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


def _semicircle_plan(planner, feed_rate):
    process_data = [
        ProcessData(location=(0.0, 0.0, 0.0), feed_rate=feed_rate),
        ProcessData(location=(20.0, 0.0, 0.0), feed_rate=feed_rate),
    ]
    specs = [None, ArcSpec((10.0, 0.0), clockwise=True)]
    return list(planner.from_process_data(process_data, _arc_specs=specs))


def test_planned_time_is_arc_length_over_feed_rate():
    planner = MotionProfile()
    planner.profile_type = ConstantVelocity
    segment = _semicircle_plan(planner, feed_rate=600.0)[-1]

    assert isinstance(segment, ArcSegment)
    assert segment.distance == pytest.approx(10.0 * math.pi)
    assert segment.elapsed_time == pytest.approx(10.0 * math.pi / 10.0)


@pytest.mark.parametrize("profile_type", [ConstantVelocity, Trapezoid, SCurve])
def test_every_segment_model_plans_the_arc_length(profile_type):
    """A model that drops the planned length plans the chords' shorter polyline."""
    planner = MotionProfile(max_acceleration=500.0, max_jerk=3000.0)
    planner.profile_type = profile_type
    segment = _semicircle_plan(planner, feed_rate=600.0)[-1]

    assert sum(c.distance for c in segment.chords) == pytest.approx(10.0 * math.pi)


def test_chord_junctions_hold_near_the_centripetal_limit():
    """Rounding up the chord count shortens each sagitta, so corners run slightly fast."""
    acceleration, radius = 500.0, 10.0
    planner = MotionProfile(max_acceleration=acceleration, junction_deviation=0.05)
    segment = _semicircle_plan(planner, feed_rate=60000.0)[-1]

    junctions = np.array([c.final_velocity for c in segment.chords[:-1]])
    limit = math.sqrt(acceleration * radius)
    assert junctions.max() == pytest.approx(limit, rel=0.03)


def test_arc_segment_traces_the_arc():
    planner = MotionProfile()
    planner.profile_type = ConstantVelocity
    segment = _semicircle_plan(planner, feed_rate=600.0)[-1]

    assert segment.position(0.0) == pytest.approx((0, 0, 0))
    assert segment.position(segment.elapsed_time / 2.0) == pytest.approx(
        (10, 10, 0), abs=1e-6
    )
    assert segment.position(segment.elapsed_time) == pytest.approx((20, 0, 0))


def test_planner_without_arc_specs_plans_the_chord():
    planner = MotionProfile()
    planner.profile_type = ConstantVelocity
    process_data = [
        ProcessData(location=(0.0, 0.0, 0.0), feed_rate=600.0),
        ProcessData(location=(20.0, 0.0, 0.0), feed_rate=600.0),
    ]
    segment = list(planner.from_process_data(process_data))[-1]
    assert segment.distance == pytest.approx(20.0)


def test_arc_segment_needs_a_chord():
    with pytest.raises(ValueError, match=r"Received \[\]"):
        ArcSegment([])


# ---------------------------------------------------------------------------
# Fast DataFrame path
# ---------------------------------------------------------------------------


def test_vectorized_lengths_match_single_arcs():
    starts = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 0], [0, 0, 0]], dtype=float)
    ends = np.array([[20, 0, 0], [0, 10, 0], [0, 10, 0], [20, 0, 5]], dtype=float)
    offsets = np.array([[10, 0], [-10, 0], [-10, 0], [10, 0]], dtype=float)
    clockwise = np.array([True, False, True, False])

    lengths = arcs.arc_lengths(starts, ends, offsets, clockwise)

    expected = [
        arc_path(s, e, ArcSpec(tuple(o), bool(c))).length
        for s, e, o, c in zip(starts, ends, offsets, clockwise)
    ]
    assert lengths == pytest.approx(expected)


def test_vectorized_zero_radius_is_nan():
    lengths = arcs.arc_lengths([[0, 0, 0]], [[5, 0, 0]], [[0, 0]], [True])
    assert np.isnan(lengths[0])


def test_fast_path_measures_arcs_and_times_them(tmp_path):
    path = _write(
        tmp_path,
        "G90",
        "G0 X0 Y0 Z0 F6000",
        "G2 X20 Y0 I10 J0 F600",
        "X0 Y0 I-10 J0",
        "G3 X0 Y0 I10 J0 Z-1",
    )
    df = gr.gcode_file_to_dataframe(path, fast=True, flavor="hendrick")
    arcs_rows = df[df["G"].isin([2, 3])]

    expected = [10.0 * math.pi, 10.0 * math.pi, math.hypot(20.0 * math.pi, 1.0)]
    assert arcs_rows["distance"].to_numpy() == pytest.approx(expected)
    assert arcs_rows["time"].to_numpy() == pytest.approx(np.array(expected) / 10.0)


def test_fast_path_agrees_with_the_full_emulation(tmp_path):
    path = _write(
        tmp_path,
        "G90",
        "G0 X0 Y0 Z0 F6000",
        "G2 X20 Y0 I10 J0 F600",
        "G3 X40 Y0 I10 J0",
        "G2 X40 Y0 I-5 J0 Z-2",
    )
    fast = gr.gcode_file_to_dataframe(path, fast=True, flavor="hendrick")
    full = Hendrick().gcode_file_to_operation(path)

    assert np.nansum(fast["distance"]) == pytest.approx(
        sum(p.distance for p in full.process_data)
    )


def test_fast_path_keeps_the_chord_for_an_r_arc_and_warns(tmp_path, caplog):
    path = _write(tmp_path, "G90", "G0 X0 Y0 Z0 F6000", "G2 X20 Y0 R10 F600")
    with caplog.at_level(logging.WARNING):
        df = gr.gcode_file_to_dataframe(path, fast=True, flavor="hendrick")

    assert df["distance"].iloc[-1] == pytest.approx(20.0)
    assert any("no I or J" in r.getMessage() for r in caplog.records)
