import pytest
import numpy as np
import pandas as pd

from gcode_emulator.analysis import (
    _df_column_name_validation,
    _identify_additive_process_start_end_indices,
    _build_abaqus_event_series,
    operation_to_event_series,
    gcode_dataframe_to_event_series,
)
from gcode_emulator.emulate.tag_literals import (
    LINEAR_MOVE,
    EXTRUDE,
    MOVE_EXTRUDE,
    PRIME_NOZZLE,
)
from gcode_emulator.emulate.operations import AdditiveOperation
from gcode_emulator.emulate.machines.small_scale_am import DesktopAM

from .fixtures import marlin_one_layer_square


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def horizontal_df():
    """Minimal 4-row DataFrame for _build_abaqus_event_series.

    Row 0 is a travel move (no extrusion); rows 1-3 extrude. All moves are
    horizontal (dz == 0) so the Torch Error perturbation is NOT triggered.
    """
    return pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "y": [0.0, 0.0, 0.0, 0.0],
            "z": [0.5, 0.5, 0.5, 0.5],
            "dx": [1.0, 1.0, 1.0, 1.0],
            "dy": [0.0, 0.0, 0.0, 0.0],
            "dz": [0.0, 0.0, 0.0, 0.0],
            "deposited_volume": [0.0, 1.5, 1.5, 1.5],
            "elapsed_time": [1.0, 2.0, 2.0, 2.0],
            "tags": [LINEAR_MOVE, MOVE_EXTRUDE, MOVE_EXTRUDE, MOVE_EXTRUDE],
        }
    )


@pytest.fixture
def minimal_gcode_df():
    """Minimal 4-row G-code DataFrame for gcode_dataframe_to_event_series."""
    return pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "y": [0.0, 0.0, 0.0, 0.0],
            "z": [0.5, 0.5, 0.5, 0.5],
            "dx": [1.0, 1.0, 1.0, 1.0],
            "dy": [0.0, 0.0, 0.0, 0.0],
            "dz": [0.0, 0.0, 0.0, 0.0],
            "E": [0.0, 1.5, 3.0, 4.5],
            "time": [1.0, 1.0, 1.0, 1.0],
            "tags": [LINEAR_MOVE, MOVE_EXTRUDE, MOVE_EXTRUDE, MOVE_EXTRUDE],
        }
    )


@pytest.fixture
def marlin_operation(marlin_one_layer_square):
    """AdditiveOperation built from the one-layer-square Marlin G-code fixture."""
    machine = DesktopAM()
    return machine.gcode_file_to_operation(
        marlin_one_layer_square, operation_type=AdditiveOperation
    )


# ---------------------------------------------------------------------------
# 1. _df_column_name_validation
# ---------------------------------------------------------------------------


def test_passes_with_all_required_cols():
    df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    _df_column_name_validation(df, ["a", "b"])  # must not raise


def test_error_message_names_missing_col():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(KeyError, match="missing_col"):
        _df_column_name_validation(df, ["a", "missing_col"])


# ---------------------------------------------------------------------------
# 2. _identify_additive_process_start_end_indices
# ---------------------------------------------------------------------------


def test_basic_returns_correct_indices():
    df = pd.DataFrame(
        {
            "tags": [
                LINEAR_MOVE,  # 0
                MOVE_EXTRUDE,  # 1  ← first extrude
                MOVE_EXTRUDE,  # 2
                MOVE_EXTRUDE,  # 3  ← last extrude
                LINEAR_MOVE,  # 4
            ]
        }
    )
    i_start, i_end = _identify_additive_process_start_end_indices(df)
    assert i_start == 0  # one before index 1
    assert i_end == 4  # one after index 3


def test_raises_on_missing_tags_column():
    df = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(KeyError):
        _identify_additive_process_start_end_indices(df)


def test_raises_on_no_extrusion_tags():
    df = pd.DataFrame({"tags": [LINEAR_MOVE, LINEAR_MOVE, LINEAR_MOVE]})
    with pytest.raises(ValueError):
        _identify_additive_process_start_end_indices(df)


def test_recognizes_extrude_tag():
    df = pd.DataFrame({"tags": [LINEAR_MOVE, EXTRUDE, LINEAR_MOVE]})
    i_start, i_end = _identify_additive_process_start_end_indices(df)
    assert i_start == 0
    assert i_end == 2


# ---------------------------------------------------------------------------
# 3. _build_abaqus_event_series
# ---------------------------------------------------------------------------


def test_output_columns(horizontal_df):
    result = _build_abaqus_event_series(horizontal_df)
    assert list(result.columns) == ["time", "x", "y", "z", "e"]


def test_first_e_is_zero(horizontal_df):
    result = _build_abaqus_event_series(horizontal_df)
    assert result["e"].iloc[0] == 0


def test_last_e_is_zero(horizontal_df):
    result = _build_abaqus_event_series(horizontal_df)
    assert result["e"].iloc[-1] == 0


def test_extrusion_flag_is_shifted(horizontal_df):
    # The 'e' column is a lookahead: row[i].e signals whether row[i+1] extrudes.
    # Middle rows (1, 2) must be 1 because the following row is extruding.
    result = _build_abaqus_event_series(horizontal_df)
    assert result["e"].iloc[1] == 1
    assert result["e"].iloc[2] == 1


def test_time_is_cumulative(horizontal_df):
    result = _build_abaqus_event_series(horizontal_df)
    expected = pd.Series([1.0, 2.0, 2.0, 2.0]).cumsum()
    expected -= expected.iloc[0]
    np.testing.assert_allclose(result["time"].values, expected.values)


def test_spatial_scaling_applied(horizontal_df):
    scale = 2.0
    original_x = horizontal_df["x"].values.copy()
    original_z = horizontal_df["z"].values.copy()
    result = _build_abaqus_event_series(horizontal_df, spatial_scale_factor=scale)
    np.testing.assert_allclose(result["x"].values, original_x * scale)
    np.testing.assert_allclose(result["z"].values, original_z * scale)


def test_spatial_scaling_skipped_when_none(horizontal_df):
    original_x = horizontal_df["x"].values.copy()
    result = _build_abaqus_event_series(horizontal_df, spatial_scale_factor=None)
    np.testing.assert_allclose(result["x"].values, original_x)


def test_prime_commands_set_e_to_zero():
    # Row 1 is tagged as both MOVE_EXTRUDE and PRIME_NOZZLE.
    # Its deposited_volume > 0, but the prime tag zeroes its initial e before
    # the shift. After the shift(-1), row 0 inherits that 0 -> e[0] == 0.
    # Row 1 (the prime move it) gets the value shifted from row 2 -> e[1] == 1.
    df = pd.DataFrame(
        {
            "x": [0.0, 0.1, 1.0, 2.0, 3.0],
            "y": [0.0, 0.0, 0.0, 0.0, 0.0],
            "z": [0.5, 0.5, 0.5, 0.5, 0.5],
            "dx": [0.1, 0.9, 1.0, 1.0, 1.0],
            "dy": [0.0, 0.0, 0.0, 0.0, 0.0],
            "dz": [0.0, 0.0, 0.0, 0.0, 0.0],
            "deposited_volume": [0.0, 1.5, 1.5, 1.5, 1.5],
            "elapsed_time": [1.0, 0.5, 1.0, 1.0, 1.0],
            "tags": [
                LINEAR_MOVE,
                f"{MOVE_EXTRUDE}{PRIME_NOZZLE}",
                MOVE_EXTRUDE,
                MOVE_EXTRUDE,
                MOVE_EXTRUDE,
            ],
        }
    )
    result = _build_abaqus_event_series(df, spatial_scale_factor=None)
    # Row 0 looks ahead to prime (which was zeroed) -> e == 0
    assert result["e"].iloc[0] == 0
    # Row 1 (prime) looks ahead to real extrusion -> e == 1
    assert result["e"].iloc[1] == 1


def test_torch_error_perturbs_vertical_moves():
    """Verifies that the torch error is resolved by moving"""
    df = pd.DataFrame(
        {
            "x": [0.0, 0.0],
            "y": [0.0, 0.0],
            "z": [0.0, 0.5],
            "dx": [0.0, 0.0],  # no X or Y movement
            "dy": [0.0, 0.0],
            "dz": [0.5, 0.5],  # purely vertical
            "deposited_volume": [0.0, 1.5],
            "elapsed_time": [1.0, 2.0],
            "tags": [LINEAR_MOVE, MOVE_EXTRUDE],
        }
    )
    result = _build_abaqus_event_series(df, spatial_scale_factor=None)
    assert result["y"].iloc[0] == pytest.approx(1e-4)
    assert result["y"].iloc[1] == pytest.approx(1e-4)


def test_non_vertical_moves_not_perturbed(horizontal_df):
    result = _build_abaqus_event_series(horizontal_df, spatial_scale_factor=None)
    np.testing.assert_allclose(result["y"].values, 0.0)


def test_raises_on_missing_required_columns():
    df = pd.DataFrame({"x": [1.0], "y": [1.0]})  # most columns missing
    with pytest.raises(KeyError):
        _build_abaqus_event_series(df)


# ---------------------------------------------------------------------------
# 4. Integration – operation_to_event_series
# ---------------------------------------------------------------------------


def test_output_shape(marlin_operation):
    result = operation_to_event_series(marlin_operation, spatial_scale_factor=1.0)
    # 1 travel move + 4 extrusion moves
    assert len(result) == 5


def test_output_columns_integration_1(marlin_operation):
    result = operation_to_event_series(marlin_operation, spatial_scale_factor=1.0)
    assert list(result.columns) == ["time", "x", "y", "z", "e"]


def test_default_spatial_scale(marlin_operation):
    """Default scale factor converts mm -> m (1e-3)."""
    result = operation_to_event_series(marlin_operation)
    # Square side is 1 mm; row 1 moves to X=1 mm -> 0.001 m
    assert result["x"].iloc[1] == pytest.approx(1.0 * 1e-3)


def test_custom_spatial_scale(marlin_operation):
    result = operation_to_event_series(marlin_operation, spatial_scale_factor=1.0)
    # With scale=1.0 coordinates are unchanged from mm
    assert result["x"].iloc[1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Integration – gcode_dataframe_to_event_series
# ---------------------------------------------------------------------------


def test_output_columns_integration_2(minimal_gcode_df):
    result = gcode_dataframe_to_event_series(
        minimal_gcode_df, spatial_scale_factor=None
    )
    assert list(result.columns) == ["time", "x", "y", "z", "e"]


def test_missing_columns_raises_key_error():
    df = pd.DataFrame({"x": [1.0], "y": [1.0], "z": [1.0]})
    with pytest.raises(KeyError):
        gcode_dataframe_to_event_series(df)


def test_no_extrusion_tags_raises_value_error():
    df = pd.DataFrame(
        {
            "x": [0.0, 1.0],
            "y": [0.0, 0.0],
            "z": [0.5, 0.5],
            "dx": [1.0, 1.0],
            "dy": [0.0, 0.0],
            "dz": [0.0, 0.0],
            "E": [0.0, 0.0],
            "time": [1.0, 1.0],
            "tags": [LINEAR_MOVE, LINEAR_MOVE],  # no extrusion tags
        }
    )
    with pytest.raises(ValueError):
        gcode_dataframe_to_event_series(df)
