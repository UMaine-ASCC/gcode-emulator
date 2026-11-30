import numpy as np
import pytest

from gcode_emulator.emulate.motion import (
    MotionProfile,
    MotionSegment,
    LinearRamp,
    ConstantVelocity,
    Trapezoid,
    SCurve,
    extract_motion_scalars,
)
from gcode_emulator.emulate.operations import ProcessData, Operation
from gcode_emulator.emulate.commands import Move


# ===========================================================================
# MotionSegment (base)
# ===========================================================================


def test_point_on_segment():
    s0 = (0, 0, 0)
    sf = (1, 0, 0)
    profile = MotionSegment(s0, sf)
    assert not profile._s_on_segment((2, 0, 0))
    assert profile._s_on_segment((0.5, 0, 0))
    assert not profile._s_on_segment((0, 0.001, 0))


# ===========================================================================
# ConstantVelocity
# ===========================================================================


def test_const_velocity_elapsed_time():
    profile = ConstantVelocity((0, 0, 0), (10, 0, 0), 2.0)
    assert profile.elapsed_time == pytest.approx(5.0)


def test_const_velocity_boundary_positions():
    profile = ConstantVelocity((0, 0, 0), (10, 0, 0), 2.0)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [10, 0, 0])


def test_const_velocity_kinematics_uniform():
    """velocity is constant and acceleration is zero throughout."""
    profile = ConstantVelocity((0, 0, 0), (10, 0, 0), 2.0)
    for t in np.linspace(0, profile.elapsed_time, 20):
        assert profile.velocity(t) == pytest.approx(2.0)
        assert profile.acceleration(t) == pytest.approx(0.0)


def test_const_velocity_position_linear_in_time():
    """position progresses linearly; halfway in time = halfway in space."""
    profile = ConstantVelocity((0, 0, 0), (10, 0, 0), 2.0)
    mid = profile.position(profile.elapsed_time / 2)
    assert np.allclose(mid, [5, 0, 0])


def test_const_velocity_zero_raises():
    with pytest.raises(ValueError):
        ConstantVelocity((0, 0, 0), (10, 0, 0), 0.0)


def test_const_velocity_out_of_range_raises():
    profile = ConstantVelocity((0, 0, 0), (10, 0, 0), 2.0)
    with pytest.raises(ValueError):
        profile.velocity(-0.1)
    with pytest.raises(ValueError):
        profile.position(profile.elapsed_time + 0.1)


def test_const_velocity_elapsed_time_setter():
    profile = ConstantVelocity((0, 0, 0), (10, 0, 0), 2.0)
    profile.elapsed_time = 2.0  # distance=10, dt=2 -> v=5
    assert profile.v == pytest.approx(5.0)


def test_const_velocity_elapsed_time_setter_zero_raises():
    profile = ConstantVelocity((0, 0, 0), (10, 0, 0), 2.0)
    with pytest.raises(ValueError):
        profile.elapsed_time = 0.0


def test_const_velocity_diagonal_3d():
    """Works for a diagonal 3-D segment; final position is exact."""
    profile = ConstantVelocity((0, 0, 0), (3, 4, 0), 5.0)
    assert profile.elapsed_time == pytest.approx(1.0)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [3, 4, 0])


# ===========================================================================
# LinearRamp
# ===========================================================================


def test_linear_ramp_elapsed_time():
    profile = LinearRamp((0, 0, 0), (100, 0, 0), 0, 10)
    assert profile.elapsed_time == pytest.approx(np.sqrt(400))


def test_linear_ramp_boundary_positions():
    profile = LinearRamp((0, 0, 0), (100, 0, 0), 0, 10)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [100, 0, 0])


def test_linear_ramp_boundary_velocities():
    profile = LinearRamp((0, 0, 0), (100, 0, 0), 0, 10)
    assert profile.velocity(0) == pytest.approx(0.0)
    assert profile.velocity(profile.elapsed_time) == pytest.approx(10.0)


def test_linear_ramp_constant_acceleration():
    """acceleration() returns the same value at every sample point."""
    profile = LinearRamp((0, 0, 0), (100, 0, 0), 0, 10)
    for t in np.linspace(0, profile.elapsed_time, 20):
        assert profile.acceleration(t) == pytest.approx(profile._acceleration_const)


def test_linear_ramp_nonzero_initial_velocity():
    profile = LinearRamp((0, 0, 0), (50, 0, 0), 2, 8)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [50, 0, 0])
    assert profile.velocity(0) == pytest.approx(2.0)
    assert profile.velocity(profile.elapsed_time) == pytest.approx(8.0)


def test_linear_ramp_max_acceleration_clamped():
    """When required acceleration exceeds max, final_velocity is capped."""
    # required a = (20^2 - 0) / (2*10) = 20 > 2 -> clamp to 2
    profile = LinearRamp((0, 0, 0), (10, 0, 0), 0, 20, max_acceleration=2.0)
    assert profile._acceleration_const == pytest.approx(2.0)
    assert profile.final_velocity == pytest.approx(np.sqrt(40.0))
    assert np.allclose(profile.position(profile.elapsed_time), [10, 0, 0])


def test_linear_ramp_out_of_range_raises():
    profile = LinearRamp((0, 0, 0), (100, 0, 0), 0, 10)
    with pytest.raises(ValueError):
        profile.velocity(-0.1)
    with pytest.raises(ValueError):
        profile.position(profile.elapsed_time + 0.1)


def test_linear_ramp_elapsed_time_setter():
    profile = LinearRamp((0, 0, 0), (100, 0, 0), 0, 10)
    profile.elapsed_time = 25.0
    assert profile._dt == pytest.approx(25.0)
    assert profile._acceleration_const == pytest.approx(10.0 / 25.0)


def test_linear_ramp_diagonal_3d():
    profile = LinearRamp((0, 0, 0), (3, 4, 0), 0, 5)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [3, 4, 0])


# ===========================================================================
# Trapezoid
# ===========================================================================


def test_trapezoidal_elapsed_time():
    s0 = (0, 0, 0)
    sf = (10, 0, 0)
    v0, v_max = 0, 2.0
    profile = Trapezoid(s0, sf, v0, v_max)

    a = 3.0 * (v_max - v0) / profile.distance
    t_ramp = np.sqrt((2 / (3 * a)) * profile.distance)
    t_const_velocity = (1 / 3.0) * (profile.distance / v_max)
    assert profile.elapsed_time == pytest.approx(2 * t_ramp + t_const_velocity)


def test_trapezoid_distance_limited_profile():
    profile = Trapezoid(
        initial_position=(0, 0, 0),
        final_position=(30, 0, 0),
        initial_velocity=0,
        target_velocity=5,
        final_velocity=0,
        max_acceleration=None,
    )
    assert profile.elapsed_time == pytest.approx(10.0)
    assert profile._ramp_up_acceleration == pytest.approx(1.25)
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)


def test_trapezoid_distance_limited_steady_state():
    # Issue #113: entry = target = exit (mid-path steady cruise). The ramp
    # phases have zero velocity change but still occupy 1/3 of the distance
    # each; their traversal time must be distance/velocity, not zero.
    profile = Trapezoid(
        initial_position=(0, 0, 0),
        final_position=(30, 0, 0),
        initial_velocity=5,
        target_velocity=5,
        final_velocity=5,
        max_acceleration=None,
    )
    assert profile.elapsed_time == pytest.approx(30.0 / 5.0)
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)


def test_trapezoid_distance_limited_partial_ramp():
    # Issue #113: only one phase has a velocity change; the zero-change ramp
    # must still take its distance / cruise-velocity time.
    profile = Trapezoid(
        initial_position=(0, 0, 0),
        final_position=(30, 0, 0),
        initial_velocity=0,
        target_velocity=5,
        final_velocity=5,
        max_acceleration=None,
    )
    # ramp-up: 10 units at avg 2.5 = 4 s; cruise: 10 at 5 = 2 s; "ramp-down": 10 at 5 = 2 s
    assert profile.elapsed_time == pytest.approx(8.0)
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)


def test_trapezoid_acceleration_limited_full_trapezoid():
    profile = Trapezoid(
        initial_position=(0, 0, 0),
        final_position=(100, 0, 0),
        initial_velocity=0,
        target_velocity=10,
        final_velocity=0,
        max_acceleration=2,
    )
    assert profile.target_velocity == pytest.approx(10.0)
    assert profile.elapsed_time == pytest.approx(15.0)
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)


def test_trapezoid_acceleration_limited_triangular():
    profile = Trapezoid(
        initial_position=(0, 0, 0),
        final_position=(40, 0, 0),
        initial_velocity=0,
        target_velocity=10,
        final_velocity=0,
        max_acceleration=2,
    )
    assert profile.target_velocity == pytest.approx(np.sqrt(80))
    const_velocity_time = profile.t_space[2] - profile.t_space[1]
    assert const_velocity_time == pytest.approx(0.0)
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)


def test_trapezoid_acceleration_limited_linear_ramp():
    profile = Trapezoid(
        initial_position=(0, 0, 0),
        final_position=(10, 0, 0),
        initial_velocity=0,
        target_velocity=10,
        final_velocity=8,
        max_acceleration=2,
    )
    expected_peak_v = np.sqrt(40)
    assert profile.target_velocity == pytest.approx(expected_peak_v)
    assert profile.final_velocity == pytest.approx(expected_peak_v)
    assert profile._ramp_down_acceleration == 0.0
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)


def test_trapezoid_boundary_positions():
    """position at t=0 and t=elapsed_time match initial/final_position."""
    profile = Trapezoid((0, 0, 0), (30, 0, 0), 0, 5, 0)
    assert np.allclose(profile.position(0), profile.initial_position)
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)


def test_trapezoid_velocity_continuity():
    """Velocity is continuous across every phase boundary."""
    profile = Trapezoid((0, 0, 0), (100, 0, 0), 0, 10, 0, max_acceleration=2.0)
    eps = 1e-7
    for t in profile.t_space[1:-1]:
        if t > eps:
            assert profile.velocity(t - eps) == pytest.approx(
                profile.velocity(t + eps), abs=1e-4
            ), f"Velocity discontinuity at t={t}"


def test_trapezoid_position_continuity():
    """s_space waypoints match position() evaluated at the matching t_space times."""
    profile = Trapezoid((0, 0, 0), (100, 0, 0), 0, 10, 0, max_acceleration=2.0)
    for i, (t, s) in enumerate(zip(profile.t_space, profile.s_space)):
        assert np.allclose(
            profile.position(t), s, atol=1e-6
        ), f"Phase boundary {i}: position mismatch at t={t}"


def test_trapezoid_out_of_range_raises():
    profile = Trapezoid((0, 0, 0), (30, 0, 0), 0, 5, 0)
    with pytest.raises(ValueError):
        profile.velocity(-0.1)
    with pytest.raises(ValueError):
        profile.position(profile.elapsed_time + 0.1)


def test_trapezoid_asymmetric_velocities():
    """Different initial and final velocities; kinematics still correct."""
    profile = Trapezoid((0, 0, 0), (100, 0, 0), 2, 10, 4, max_acceleration=3.0)
    assert np.allclose(profile.position(0), profile.initial_position)
    assert np.allclose(profile.position(profile.elapsed_time), profile.final_position)
    assert profile.velocity(0) == pytest.approx(2.0)
    assert profile.velocity(profile.elapsed_time) == pytest.approx(4.0)


def test_trapezoid_initial_velocity_exceeds_target_clamped():
    """initial_velocity > target_velocity is silently clamped to target_velocity."""
    profile = Trapezoid((0, 0, 0), (30, 0, 0), 10, 5, 0)
    assert profile.initial_velocity == pytest.approx(5.0)


def test_trapezoid_final_velocity_exceeds_target_clamped():
    """final_velocity > target_velocity is silently clamped to target_velocity."""
    profile = Trapezoid((0, 0, 0), (30, 0, 0), 0, 5, 10)
    assert profile.final_velocity == pytest.approx(5.0)


def test_trapezoid_diagonal_3d():
    profile = Trapezoid((0, 0, 0), (3, 4, 0), 0, 5, 0, max_acceleration=2.0)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [3, 4, 0])


# ===========================================================================
# SCurve
# ===========================================================================


def test_scurve_distance_limited_boundary_positions():
    profile = SCurve((0, 0, 0), (30, 0, 0), 0, 5, 0)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [30, 0, 0], atol=1e-4)


def test_scurve_distance_limited_boundary_velocities():
    profile = SCurve((0, 0, 0), (30, 0, 0), 0, 5, 0)
    assert profile.velocity(0) == pytest.approx(0.0, abs=1e-6)
    assert profile.velocity(profile.elapsed_time) == pytest.approx(0.0, abs=1e-6)


def test_scurve_distance_limited_elapsed_time_positive():
    profile = SCurve((0, 0, 0), (30, 0, 0), 0, 5, 0)
    assert profile.elapsed_time > 0
    assert np.isfinite(profile.elapsed_time)


def test_scurve_jerk_limited_boundary_positions():
    profile = SCurve((0, 0, 0), (100, 0, 0), 0, 10, 0, max_jerk=50.0)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [100, 0, 0], atol=1e-4)


def test_scurve_jerk_limited_boundary_velocities():
    profile = SCurve((0, 0, 0), (100, 0, 0), 0, 10, 0, max_jerk=50.0)
    assert profile.velocity(0) == pytest.approx(0.0, abs=1e-6)
    assert profile.velocity(profile.elapsed_time) == pytest.approx(0.0, abs=1e-6)


def test_scurve_jerk_limited_peak_velocity_during_cruise():
    """Velocity equals target_velocity in the cruise phase."""
    profile = SCurve((0, 0, 0), (100, 0, 0), 0, 10, 0, max_jerk=50.0)
    # t_space[3]..t_space[4] is the cruise phase
    t_cruise = profile.t_space[3] + (profile.t_space[4] - profile.t_space[3]) / 2
    assert profile.velocity(t_cruise) == pytest.approx(10.0, abs=1e-4)


def test_scurve_velocity_continuity():
    """Velocity is continuous across all seven phase boundaries."""
    profile = SCurve((0, 0, 0), (100, 0, 0), 0, 10, 0, max_jerk=50.0)
    eps = 1e-7
    for t in profile.t_space[1:-1]:
        if t > eps:
            assert profile.velocity(t - eps) == pytest.approx(
                profile.velocity(t + eps), abs=1e-3
            ), f"Velocity discontinuity at t={t}"


def test_scurve_acceleration_continuity():
    """Acceleration is continuous at every phase boundary (key S-curve property)."""
    profile = SCurve((0, 0, 0), (100, 0, 0), 0, 10, 0, max_jerk=50.0)
    eps = 1e-7
    for t in profile.t_space[1:-1]:
        if t > eps:
            assert profile.acceleration(t - eps) == pytest.approx(
                profile.acceleration(t + eps), abs=1e-3
            ), f"Acceleration discontinuity at t={t}"


def test_scurve_triangular_profile():
    """Move too short for target_velocity: peak velocity is reduced, no cruise phase."""
    profile = SCurve((0, 0, 0), (10, 0, 0), 0, 100, 0, max_jerk=50.0)
    assert profile.target_velocity < 100.0
    assert profile.t_space[3] == pytest.approx(profile.t_space[4], abs=1e-4)
    assert np.allclose(profile.position(profile.elapsed_time), [10, 0, 0], atol=1e-4)


def test_scurve_with_max_acceleration_cap():
    """max_acceleration caps the jerk-derived acceleration value."""
    profile = SCurve(
        (0, 0, 0), (200, 0, 0), 0, 10, 0, max_jerk=100.0, max_acceleration=2.0
    )
    assert profile._ramp_up_acceleration <= 2.0 + 1e-9
    assert profile._ramp_down_acceleration <= 2.0 + 1e-9
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [200, 0, 0], atol=1e-4)


def test_scurve_out_of_range_raises():
    profile = SCurve((0, 0, 0), (100, 0, 0), 0, 10, 0, max_jerk=50.0)
    with pytest.raises(ValueError):
        profile.velocity(-0.1)
    with pytest.raises(ValueError):
        profile.position(profile.elapsed_time + 0.1)


def test_scurve_nonzero_initial_final_velocities():
    """Profile with non-symmetric boundary velocities reaches final position and velocities."""
    profile = SCurve((0, 0, 0), (100, 0, 0), 2, 10, 3, max_jerk=50.0)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [100, 0, 0], atol=1e-4)
    assert profile.velocity(0) == pytest.approx(2.0, abs=1e-4)
    assert profile.velocity(profile.elapsed_time) == pytest.approx(3.0, abs=1e-4)


def test_scurve_diagonal_3d():
    profile = SCurve((0, 0, 0), (3, 4, 0), 0, 5, 0, max_jerk=10.0)
    assert np.allclose(profile.position(0), [0, 0, 0])
    assert np.allclose(profile.position(profile.elapsed_time), [3, 4, 0], atol=1e-4)


def test_scurve_position_samples_lie_on_segment():
    """Every sampled position during the move lies on the original line segment."""
    profile = SCurve((0, 0, 0), (100, 0, 0), 0, 10, 0, max_jerk=50.0)
    for t in np.linspace(0, profile.elapsed_time, 50):
        assert profile._s_on_segment(
            profile.position(t)
        ), f"Position at t={t} is off the segment"


def test_scurve_final_velocity_unreachable_within_distance():
    """Segment must exit already at cruise speed, but there isn't enough
    distance to jerk-limit-ramp up to it -- the real numbers from command
    1143 of the D8 Half Moon Hex build, immediately after a dwell.

    Bug: _solve_peak_velocity's search bounds ([max(initial, final), target])
    collapsed to a single point whenever final_velocity == target_velocity,
    so it always "converged" back to the original, infeasible target_velocity.
    position(elapsed_time) then landed 5.7 mm past final_position -- a
    discontinuity when this segment was stitched next to its neighbor.
    """
    profile = SCurve(
        (0, 0, 0),
        (9.032679558137502, 0, 0),
        initial_velocity=20.833333333333332,
        target_velocity=62.5,
        final_velocity=62.5,
        max_jerk=1500,
        max_acceleration=675,
    )
    assert profile.target_velocity < 62.5
    assert profile.final_velocity < 62.5
    assert profile._ramp_down_acceleration == 0.0
    assert np.allclose(
        profile.position(profile.elapsed_time), profile.final_position, atol=1e-6
    )
    assert profile.velocity(profile.elapsed_time) == pytest.approx(
        profile.target_velocity, abs=1e-6
    )


def test_scurve_final_velocity_unreachable_general():
    """General "can't even reach final_velocity" case, analogous to
    Trapezoid's linear-ramp case (test_trapezoid_acceleration_limited_linear_ramp)."""
    profile = SCurve(
        (0, 0, 0),
        (10, 0, 0),
        initial_velocity=0,
        target_velocity=100,
        final_velocity=90,
        max_jerk=50.0,
    )
    assert profile.target_velocity < 90.0
    assert profile.final_velocity == pytest.approx(profile.target_velocity)
    assert profile._ramp_down_acceleration == 0.0
    assert np.allclose(
        profile.position(profile.elapsed_time), profile.final_position, atol=1e-6
    )


def test_scurve_triangular_profile_unaffected_by_unreachable_final_check():
    """The pre-existing symmetric triangular case (final_velocity far below
    target) still goes through _solve_peak_velocity, not the new
    final-velocity-unreachable path."""
    profile = SCurve((0, 0, 0), (10, 0, 0), 0, 100, 0, max_jerk=50.0)
    assert profile.final_velocity == pytest.approx(0.0)
    assert profile.target_velocity < 100.0
    assert np.allclose(
        profile.position(profile.elapsed_time), profile.final_position, atol=1e-4
    )


# ===========================================================================
# MotionProfile helpers
# ===========================================================================


def _make_process_data(locations, feed_rate=600.0):
    """Build a list of ProcessData from (x, y, z) tuples at a fixed feed-rate."""
    return [ProcessData(location=loc, feed_rate=feed_rate) for loc in locations]


def _default_planner(**kwargs):
    defaults = dict(max_acceleration=500.0, max_velocity=50.0, junction_deviation=0.05)
    defaults.update(kwargs)
    return MotionProfile(**defaults)


# ===========================================================================
# MotionProfile._compute_junction_velocities
# ===========================================================================


def test_junction_velocity_straight_line_is_large():
    """Colinear segments have no corner — junction velocity is effectively unconstrained."""
    planner = _default_planner()
    initial_positions = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], dtype=float)
    final_positions = np.array([[10, 0, 0], [20, 0, 0], [30, 0, 0]], dtype=float)

    junction_velocities = planner._compute_junction_velocities(
        initial_positions,
        final_positions,
        planner.max_acceleration,
        planner.junction_deviation,
    )

    # The first junction (between seg 0 and seg 1) should be very large
    # because the direction does not change.  The last element is always 0.
    assert junction_velocities[0] > 1e3
    assert junction_velocities[-1] == pytest.approx(0.0)


def test_junction_velocity_reversal_is_zero():
    """A 180-degree direction reversal forces the junction velocity to zero."""
    planner = _default_planner()
    # Segment 0: (0,0,0) -> (10,0,0);  Segment 1: (10,0,0) -> (0,0,0) — reversal
    initial_positions = np.array([[0, 0, 0], [10, 0, 0]], dtype=float)
    final_positions = np.array([[10, 0, 0], [0, 0, 0]], dtype=float)

    junction_velocities = planner._compute_junction_velocities(
        initial_positions,
        final_positions,
        planner.max_acceleration,
        planner.junction_deviation,
    )

    assert junction_velocities[0] == pytest.approx(0.0, abs=1e-9)
    assert junction_velocities[-1] == pytest.approx(0.0)


def test_junction_velocity_right_angle_is_finite_and_positive():
    """A 90-degree corner yields a finite, positive junction velocity."""
    planner = _default_planner()
    # Segment 0: (0,0,0) -> (10,0,0);  Segment 1: (10,0,0) -> (10,10,0)
    initial_positions = np.array([[0, 0, 0], [10, 0, 0]], dtype=float)
    final_positions = np.array([[10, 0, 0], [10, 10, 0]], dtype=float)

    junction_velocities = planner._compute_junction_velocities(
        initial_positions,
        final_positions,
        planner.max_acceleration,
        planner.junction_deviation,
    )

    assert junction_velocities[0] > 0.0
    assert np.isfinite(junction_velocities[0])
    assert junction_velocities[-1] == pytest.approx(0.0)


def test_junction_velocity_increases_with_junction_deviation():
    """Larger junction-deviation parameter allows higher corner speeds."""
    planner = _default_planner()
    initial_positions = np.array([[0, 0, 0], [10, 0, 0]], dtype=float)
    final_positions = np.array([[10, 0, 0], [10, 10, 0]], dtype=float)

    v_tight = planner._compute_junction_velocities(
        initial_positions,
        final_positions,
        planner.max_acceleration,
        junction_deviation=0.01,
    )
    v_loose = planner._compute_junction_velocities(
        initial_positions,
        final_positions,
        planner.max_acceleration,
        junction_deviation=0.10,
    )

    assert v_loose[0] > v_tight[0]


# ===========================================================================
# MotionProfile._forward_pass
# ===========================================================================


def test_forward_pass_starts_from_rest():
    """Entry velocity of the first segment equals the provided start velocity."""
    planner = _default_planner()
    distances = np.array([10.0, 10.0, 10.0])
    target_velocities = np.array([5.0, 5.0, 5.0])
    junction_velocities = np.array([100.0, 100.0, 0.0])

    entry_velocities, _ = planner._forward_pass(
        distances,
        target_velocities,
        junction_velocities,
        planner.max_acceleration,
        entry_velocity=0.0,
    )

    assert entry_velocities[0] == pytest.approx(0.0)


def test_forward_pass_exit_never_exceeds_target():
    """Exit velocity is always ≤ the segment's target velocity."""
    planner = _default_planner()
    distances = np.array([5.0, 5.0, 5.0])
    target_velocities = np.array([3.0, 3.0, 3.0])
    junction_velocities = np.array([100.0, 100.0, 0.0])

    _, exit_velocities = planner._forward_pass(
        distances,
        target_velocities,
        junction_velocities,
        planner.max_acceleration,
        entry_velocity=0.0,
    )

    assert np.all(exit_velocities <= target_velocities + 1e-9)


def test_forward_pass_propagates_entry_from_previous_exit():
    """Each segment's entry equals the previous segment's exit."""
    planner = _default_planner()
    distances = np.array([20.0, 20.0, 20.0])
    target_velocities = np.array([10.0, 10.0, 10.0])
    junction_velocities = np.array([100.0, 100.0, 0.0])

    entry_velocities, exit_velocities = planner._forward_pass(
        distances,
        target_velocities,
        junction_velocities,
        planner.max_acceleration,
        entry_velocity=0.0,
    )

    assert entry_velocities[1] == pytest.approx(exit_velocities[0])
    assert entry_velocities[2] == pytest.approx(exit_velocities[1])


# ===========================================================================
# MotionProfile._backward_pass
# ===========================================================================


def test_backward_pass_final_exit_is_zero():
    """After the backward pass the last segment exits at terminal_velocity (default 0)."""
    planner = _default_planner()
    distances = np.array([20.0, 20.0, 20.0])
    entry_velocities = np.array([0.0, 5.0, 8.0])
    exit_velocities = np.array([5.0, 8.0, 10.0])

    _, exit_out = planner._backward_pass(
        distances,
        entry_velocities.copy(),
        exit_velocities.copy(),
        planner.max_acceleration,
        terminal_velocity=0.0,
    )

    assert exit_out[-1] == pytest.approx(0.0)


def test_backward_pass_does_not_increase_velocities():
    """The backward pass can only lower velocities, never raise them."""
    planner = _default_planner()
    distances = np.array([10.0, 10.0, 10.0])
    entry_before = np.array([0.0, 5.0, 8.0])
    exit_before = np.array([5.0, 8.0, 10.0])

    entry_after, exit_after = planner._backward_pass(
        distances,
        entry_before.copy(),
        exit_before.copy(),
        planner.max_acceleration,
        terminal_velocity=0.0,
    )

    assert np.all(entry_after <= entry_before + 1e-9)
    assert np.all(exit_after <= exit_before + 1e-9)


# ===========================================================================
# MotionProfile.from_process_data (end-to-end)
# ===========================================================================


def test_from_process_data_yields_correct_count():
    """One segment is yielded per process data point."""
    planner = _default_planner()
    locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0), (30, 0, 0)]
    segments = list(planner.from_process_data(_make_process_data(locations)))
    assert len(segments) == len(locations)


def test_from_process_data_zero_length_yields_none():
    """Duplicate locations (zero-length moves) produce None segments."""
    planner = _default_planner()
    locations = [(0, 0, 0), (10, 0, 0), (10, 0, 0), (20, 0, 0)]
    segments = list(planner.from_process_data(_make_process_data(locations)))
    assert segments[2] is None


def test_from_process_data_machine_stops_at_end():
    """The final segment's exit velocity is zero (machine stops)."""
    planner = _default_planner()
    locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0), (30, 0, 0)]
    segments = list(planner.from_process_data(_make_process_data(locations)))
    last_segment = segments[-1]
    assert last_segment.final_velocity == pytest.approx(0.0, abs=1e-9)


def test_from_process_data_velocity_boundary_continuity():
    """Each segment's initial_velocity matches the previous segment's final_velocity."""
    planner = _default_planner()
    locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0), (30, 0, 0), (40, 0, 0)]
    segments = [
        s
        for s in planner.from_process_data(_make_process_data(locations))
        if s is not None
    ]

    for i in range(1, len(segments)):
        assert segments[i].initial_velocity == pytest.approx(
            segments[i - 1].final_velocity, abs=1e-9
        ), f"Velocity discontinuity between segment {i-1} and {i}"


def test_from_process_data_corner_slows_machine():
    """The segment arriving at a 90-degree corner exits slower than a straight path."""
    planner = _default_planner()

    # Both paths share the same first move; the corner path turns 90° at (10,0,0).
    # Segment index 0 in the filtered (non-None) list is the approach segment in both cases.
    # home=(0,0,0) and the first location=(0,0,0) produce a zero-length row that becomes None,
    # so segments[0] is (0,0,0)->(10,0,0) in both cases.
    straight_locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0), (30, 0, 0)]
    straight_segments = [
        s
        for s in planner.from_process_data(_make_process_data(straight_locations))
        if s is not None
    ]

    corner_locations = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (10, 20, 0)]
    corner_segments = [
        s
        for s in planner.from_process_data(_make_process_data(corner_locations))
        if s is not None
    ]

    # segments[0] exits *into* the corner; the straight path has no corner so it exits faster.
    straight_approach_exit = straight_segments[0].final_velocity
    corner_approach_exit = corner_segments[0].final_velocity

    assert corner_approach_exit < straight_approach_exit


def test_from_process_data_dwell_forces_zero_junction_velocity():
    """A dwell (zero-length move with elapsed_time already set by machine
    emulation) must force the machine to a stop, not carry the incoming
    velocity through unconstrained like an ordinary duplicate waypoint does.

    Bug: _compute_junction_velocities treated every zero-length segment as
    straight-through, so a real G4 dwell let the pre-dwell cruise velocity
    flow straight into the next real move as its initial_velocity, even
    though the machine was physically parked for the dwell's duration.
    """
    planner = _default_planner()
    locations = [(0, 0, 0), (10, 0, 0), (10, 0, 0), (20, 0, 0)]

    dwell_process_data = _make_process_data(locations)
    dwell_process_data[2].elapsed_time = 0.075  # mirrors Machine._dwell's preset
    dwell_segments = list(planner.from_process_data(dwell_process_data))
    assert dwell_segments[2] is None  # still zero-length, still yields None
    assert dwell_segments[3].initial_velocity == pytest.approx(0.0, abs=1e-9)

    # Contrast: an ordinary duplicate waypoint (no preset elapsed_time) still
    # carries the incoming velocity through unconstrained.
    plain_segments = list(planner.from_process_data(_make_process_data(locations)))
    assert plain_segments[3].initial_velocity > 1.0


def test_from_process_data_scurve_velocity_continuity_after_local_reduction():
    """A short SCurve segment may reduce its own final_velocity below what
    the corner-velocity/reachability passes assigned it (see
    test_scurve_final_velocity_unreachable_within_distance) -- it can't
    jerk-limit ramp to cruise speed within its own distance. Without
    carrying that reduction forward, the next segment's initial_velocity
    would silently disagree with the previous segment's actual
    final_velocity: an unphysical velocity jump baked into the trajectory.
    """
    planner = _default_planner(
        max_acceleration=675.0,
        max_velocity=62.5,
        junction_deviation=0.5,
        max_jerk=1500.0,
    )
    planner.profile_type = SCurve

    # Short, evenly spaced collinear moves -- like consecutive short beads
    # right after a big velocity mismatch (a dwell, in the real data this
    # was found against).
    locations = [(9.0 * i, 0, 0) for i in range(6)]
    process_data = _make_process_data(locations, feed_rate=62.5 * 60.0)

    segments = [s for s in planner.from_process_data(process_data) if s is not None]

    for i in range(1, len(segments)):
        assert segments[i].initial_velocity == pytest.approx(
            segments[i - 1].final_velocity, abs=1e-6
        ), f"Velocity discontinuity between segment {i-1} and {i}"

    # Confirm a reduction actually happened -- otherwise the check above is
    # vacuously true and wouldn't have caught the original bug.
    assert segments[0].final_velocity < 62.5


def test_from_process_data_scurve_deceleration_fits_within_segment():
    """Bug: the planner sized decelerations with v² + 2ad, which a jerk-limited
    ramp cannot meet. SCurve started decelerating before its start point, so
    position ran backward and elapsed_time overstated travel.
    """
    planner = _default_planner(max_jerk=2000.0)
    planner.profile_type = SCurve
    locations = [(0, 0, 0), (100, 0, 0), (102, 0, 0)]
    process_data = _make_process_data(locations, feed_rate=50.0 * 60.0)

    segments = [s for s in planner.from_process_data(process_data) if s is not None]

    for i, segment in enumerate(segments):
        t = np.linspace(0.0, segment.elapsed_time, 2001)
        along = np.array(
            [
                np.dot(
                    segment.position(x) - segment.initial_position, segment.direction
                )
                for x in t
            ]
        )
        speeds = np.array([segment.velocity(x) for x in t])
        travelled = np.sum(0.5 * (speeds[1:] + speeds[:-1]) * np.diff(t))
        assert along.min() >= -1e-9, f"Segment {i} runs behind its start point"
        assert np.all(np.diff(along) >= -1e-9), f"Segment {i} moves backward"
        assert travelled == pytest.approx(segment.distance, rel=1e-3)
    assert segments[-1].final_velocity == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("max_acceleration", [None, 1e6, 150.0])
@pytest.mark.parametrize("v_from", [0.0, 20.0])
def test_scurve_reachable_velocity_matches_ramp_distance(max_acceleration, v_from):
    """The planner's reachability for SCurve inverts the profile's own ramp
    distance, with and without a binding acceleration cap."""
    jerk, distance = 2000.0, 7.0
    v_to = SCurve._reachable_velocity(v_from, distance, max_acceleration, jerk)
    dv = v_to - v_from
    a = np.sqrt(jerk * dv / 2.0)
    if max_acceleration is not None:
        a = min(a, max_acceleration)
    assert SCurve._scurve_ramp_distance(v_from, v_to, a) == pytest.approx(distance)


def test_reachable_velocity_default_is_constant_acceleration():
    """Profiles without a jerk limit keep the planner's v² + 2ad reachability."""
    assert Trapezoid._reachable_velocity(3.0, 4.0, 2.0, None) == pytest.approx(5.0)
    assert Trapezoid._reachable_velocity(3.0, 4.0, None, None) == np.inf
    assert SCurve._reachable_velocity(3.0, 4.0, 2.0, None) == pytest.approx(5.0)


def test_from_process_data_const_velocity_has_no_carried_entry_velocity():
    """ConstantVelocity has no initial_velocity/final_velocity concept at
    all -- it must not crash the carry-forward propagation added for
    SCurve, and must fall back to the planner's own assignment untouched.
    """
    planner = _default_planner()
    planner.profile_type = ConstantVelocity
    locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0), (30, 0, 0)]

    segments = [
        s
        for s in planner.from_process_data(_make_process_data(locations))
        if s is not None
    ]
    assert len(segments) == 3
    assert all(isinstance(s, ConstantVelocity) for s in segments)


# ===========================================================================
# MotionProfile per-axis limits
# ===========================================================================


def _planned(planner, moves):
    """Plans (location, feed_rate) pairs from home, dropping zero-length moves."""
    process_data = [ProcessData(location=loc, feed_rate=f) for loc, f in moves]
    return [s for s in planner.from_process_data(process_data) if s is not None]


# A feed no limit in these tests lets a segment reach.
_UNREACHABLE_FEED = 60000.0


def test_axis_velocity_limits_scale_by_direction_cosine():
    """A 45-degree XY diagonal loads each axis by cos(45), so it runs sqrt(2) faster."""
    planner = MotionProfile(max_velocity_x=10.0, max_velocity_y=10.0)

    diagonal, x_move = _planned(
        planner, [((10, 10, 0), _UNREACHABLE_FEED), ((20, 10, 0), _UNREACHABLE_FEED)]
    )

    assert diagonal.target_velocity == pytest.approx(10.0 * np.sqrt(2.0))
    assert x_move.target_velocity == pytest.approx(10.0)


def test_path_ceiling_and_axis_limits_combine_by_minimum():
    planner = MotionProfile(max_velocity=12.0, max_velocity_x=10.0, max_velocity_y=10.0)

    diagonal, x_move = _planned(
        planner, [((10, 10, 0), _UNREACHABLE_FEED), ((20, 10, 0), _UNREACHABLE_FEED)]
    )

    assert diagonal.target_velocity == pytest.approx(12.0)
    assert x_move.target_velocity == pytest.approx(10.0)


def test_axis_acceleration_limit_shapes_a_move_along_that_axis():
    planner = MotionProfile(max_acceleration=1000.0, max_acceleration_z=10.0)

    z_move, x_move = _planned(
        planner, [((0, 0, 10), _UNREACHABLE_FEED), ((10, 0, 10), _UNREACHABLE_FEED)]
    )

    assert z_move.max_acceleration == pytest.approx(10.0)
    assert x_move.max_acceleration == pytest.approx(1000.0)

    # Rest to rest over 10 units at 10 units/s² is a triangle lasting 2 s.
    (lone_z_move,) = _planned(planner, [((0, 0, 10), _UNREACHABLE_FEED)])
    assert lone_z_move.elapsed_time == pytest.approx(2.0)


def test_axis_acceleration_limit_binds_along_the_change_in_direction():
    """A corner is slowed by the limits of the axes whose velocity it changes.

    Every corner here is already held by max_acceleration; an axis limit tightens
    it only when the turn moves that axis.
    """
    planner = _default_planner()
    # u_out - u_in for these 90-degree turns has cosine 1/sqrt(2) on both axes.
    tightened = np.sqrt(5.0 * np.sqrt(2.0) / 500.0)

    def corner(outgoing_end, axis_accelerations):
        initial = np.array([[0, 0, 0], [10, 0, 0]], dtype=float)
        final = np.array([[10, 0, 0], outgoing_end], dtype=float)
        path_only = planner._compute_junction_velocities(initial, final, 500.0, 0.05)
        limited = planner._compute_junction_velocities(
            initial, final, 500.0, 0.05, axis_accelerations=axis_accelerations
        )
        return path_only[0], limited[0]

    path_only, limited = corner([10, 10, 0], (5.0, 5.0, None))
    assert limited == pytest.approx(path_only * tightened)

    path_only, limited = corner([10, 0, 10], (None, None, 5.0))
    assert limited == pytest.approx(path_only * tightened)

    # An X-to-Y turn leaves Z still, so a Z limit adds nothing to max_acceleration.
    path_only, limited = corner([10, 10, 0], (None, None, 5.0))
    assert limited == pytest.approx(path_only)


def test_non_binding_axis_limits_leave_the_plan_unchanged():
    moves = [
        ((10, 0, 0), 6000.0),
        ((10, 10, 0), 6000.0),
        ((10, 10, 2), 600.0),
        ((20, 10, 2), 3000.0),
    ]
    limits = dict(max_acceleration=500.0, max_velocity=50.0, junction_deviation=0.05)
    huge = {
        f"{quantity}_{axis}": 1e9
        for quantity in ("max_velocity", "max_acceleration")
        for axis in "xyz"
    }

    baseline = _planned(MotionProfile(**limits), moves)
    with_axes = _planned(MotionProfile(**limits, **huge), moves)

    assert [s.elapsed_time for s in with_axes] == pytest.approx(
        [s.elapsed_time for s in baseline]
    )
    assert [s.final_velocity for s in with_axes] == pytest.approx(
        [s.final_velocity for s in baseline]
    )


# ===========================================================================
# extract_motion_scalars
# ===========================================================================


def _make_operation_with_profile(locations, feed_rate=600.0, max_acceleration=500.0):
    """Build a minimal Operation with a populated motion_profile."""
    commands = [Move(location=loc, feed_rate=feed_rate) for loc in locations]
    process_data = _make_process_data(locations, feed_rate=feed_rate)
    op = Operation(commands=commands)
    op.process_data = process_data
    planner = MotionProfile(max_acceleration=max_acceleration, max_velocity=50.0)
    op.motion_profile = list(planner.from_process_data(process_data))
    return op


def test_extract_motion_scalars_shape():
    """Returned arrays are aligned with process_data (one entry per row)."""
    locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0), (30, 0, 0)]
    op = _make_operation_with_profile(locations)
    scalars = extract_motion_scalars(op)
    n = len(op.process_data)
    for field in ("initial_velocity", "target_velocity", "final_velocity"):
        assert scalars[field].shape == (n,), f"{field} has wrong shape"


def test_extract_motion_scalars_zero_length_is_nan():
    """None segments (zero-length moves) produce NaN in all velocity fields."""
    # home=(0,0,0) and first location=(0,0,0) -> zero-length first segment -> None
    locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0)]
    op = _make_operation_with_profile(locations)
    scalars = extract_motion_scalars(op)
    assert np.isnan(scalars["final_velocity"][0])
    assert np.isnan(scalars["target_velocity"][0])


def test_extract_motion_scalars_corner_slows_final_velocity():
    """At a 90-degree corner the planned final_velocity is below target_velocity."""
    locations = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (20, 10, 0)]
    op = _make_operation_with_profile(locations)
    scalars = extract_motion_scalars(op)
    # Index 1 exits into the 90° corner — final_velocity must be < target_velocity
    assert scalars["final_velocity"][1] < scalars["target_velocity"][1]


def test_extract_motion_scalars_last_segment_stops():
    """The last segment always exits at zero (machine stops)."""
    locations = [(0, 0, 0), (10, 0, 0), (20, 0, 0)]
    op = _make_operation_with_profile(locations)
    scalars = extract_motion_scalars(op)
    assert scalars["final_velocity"][-1] == pytest.approx(0.0, abs=1e-9)


def test_extract_motion_scalars_raises_when_no_profile():
    """ValueError is raised if motion_profile has not been populated."""
    op = Operation(commands=[])
    op.process_data = []
    with pytest.raises(ValueError):
        extract_motion_scalars(op)
