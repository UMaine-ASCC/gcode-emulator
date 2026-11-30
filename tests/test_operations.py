import numpy as np
import pytest

from gcode_emulator.emulate.operations import (
    ProcessData,
    AdditiveProcessData,
    Operation,
)


def _make_operation(locations, elapsed=None, processed=True):
    operation = Operation(name="test")
    for i, loc in enumerate(locations):
        et = elapsed[i] if elapsed else 1.0
        operation.process_data.append(ProcessData(location=loc, elapsed_time=et))
    if processed:
        operation.processed_by_machine = "Machine"
    return operation


def test_process_data_to_dict_and_attrs():
    process_data = ProcessData(elapsed_time=1.5, location=(1, 2, 3))
    assert process_data.to_dict()["elapsed_time"] == 1.5
    assert "location" in process_data.attribute_names()


def test_elapsed_time_and_locations():
    operation = _make_operation([(0, 0, 0), None, (1, 1, 1)], elapsed=[2.0, 3.0, 1.0])
    assert operation.get_total_elapsed_time() == 6.0
    assert operation.get_all_locations().shape == (2, 3)


def test_bounds():
    operation = _make_operation([(0, 0, 0), (10, 5, 3)])
    mins, maxs = operation.get_bounds()
    assert mins == (0, 0, 0) and maxs == (10, 5, 3)


def test_bounds_not_processed():
    assert _make_operation([(0, 0, 0)], processed=False).get_bounds() is None


def test_statistics():
    operation = _make_operation([(0, 0, 0), (1, 1, 1)], elapsed=[1.0, 2.0])
    operation.commands = ["a", "b"]
    stats = operation.get_statistics()
    assert stats["elapsed_time"] == 3.0 and stats["n_commands"] == 2


def test_to_numpy_range_errors():
    operation = _make_operation([(0, 0, 0)])
    with pytest.raises(TypeError):
        operation.process_data_to_numpy_dict(bounds=5)
    with pytest.raises(IndexError):
        operation.process_data_to_numpy_dict(bounds=(0, 99))


def test_to_numpy_mixed_types_raises():
    operation = Operation(name="mixed")
    operation.process_data = [ProcessData(), AdditiveProcessData()]
    with pytest.raises(TypeError, match="mixed types"):
        operation.process_data_to_numpy_dict()


def _planned_diagonal(profile_type):
    """One diagonal move, planned. Diagonal so a scalar differs from its x-component."""
    from gcode_emulator.emulate.motion import MotionProfile

    operation = Operation(name="probe")
    operation.process_data.append(
        ProcessData(location=(60.0, 80.0, 0.0), feed_rate=6000.0)
    )
    planner = MotionProfile(max_acceleration=500.0, max_jerk=3000.0)
    planner.profile_type = profile_type
    planner.from_operation(operation, home=(0.0, 0.0, 0.0))
    return operation


def test_sample_motion_profile_column_layout():
    """Regression: each vector slice was written starting on its own scalar
    column, overwriting the acceleration and jerk magnitudes and leaving
    columns 14 and 15 as uninitialized allocation values."""
    from gcode_emulator.emulate.motion import SCurve

    operation = _planned_diagonal(SCurve)
    segment = operation.motion_profile[0]
    samples = operation.sample_motion_profile(20.0)

    assert samples.shape[1] == 16

    row = samples[3]
    t = row[0]
    direction = segment.direction

    assert row[4] == pytest.approx(segment.velocity(t))
    assert row[5:8] == pytest.approx(segment.velocity(t) * direction)
    assert row[8] == pytest.approx(segment.acceleration(t))
    assert row[9:12] == pytest.approx(segment.acceleration(t) * direction)
    assert row[12] == pytest.approx(segment.jerk(t))
    assert row[13:16] == pytest.approx(segment.jerk(t) * direction)

    # Every column is written; none carries an allocation artifact.
    assert np.all(np.isfinite(samples))


def test_sample_motion_profile_fills_unimplemented_columns_with_nan():
    """A segment model that defines no jerk leaves the jerk columns NaN rather
    than whatever the allocation held."""
    from gcode_emulator.emulate.motion import Trapezoid

    samples = _planned_diagonal(Trapezoid).sample_motion_profile(20.0)

    assert np.all(np.isnan(samples[:, 12:16]))
    assert np.all(np.isfinite(samples[:, 0:12]))
