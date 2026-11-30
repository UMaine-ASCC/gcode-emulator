from pathlib import Path

import pytest
import numpy as np
import pandas as pd

from gcode_emulator.emulate._dataframe import (
    calculate_time_gcode_dataframe,
    insert_deposition_layer_indices_gcode_dataframe,
    insert_layer_indices_gcode_dataframe,
)
from gcode_emulator.emulate.commands import Move, MoveExtrude
from gcode_emulator.emulate import _dataframe as dataframe_module
from gcode_emulator.emulate.tag_literals import (
    COMMENT,
    CONFIG,
    MOVE_EXTRUDE,
    MOVE_MILL,
    POST_PRINT,
    PRIME_NOZZLE,
    RAPID_MOVE,
)
from gcode_emulator.interface import gcode_file_to_dataframe, gcode_to_operation
from gcode_emulator.syntax import flavors


def _two_layer_df():
    return pd.DataFrame(
        {
            "x": [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            "y": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            "z": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        }
    )


def test_layer_ids_default_normal_two_layers():
    df = insert_layer_indices_gcode_dataframe(_two_layer_df())
    assert df["layer_index"].nunique() == 2
    assert df.loc[df["z"] == 0.0, "layer_index"].nunique() == 1
    assert df.loc[df["z"] == 1.0, "layer_index"].nunique() == 1


def test_layer_ids_default_normal_order():
    df = insert_layer_indices_gcode_dataframe(_two_layer_df())
    assert df["layer_index"].iloc[0] < df["layer_index"].iloc[4]


def test_layer_ids_custom_normal():
    # Layers stack along X instead of Z
    df = pd.DataFrame(
        {
            "x": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            "y": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            "z": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    result = insert_layer_indices_gcode_dataframe(
        df, layer_normal=np.array([1.0, 0.0, 0.0])
    )
    assert result["layer_index"].nunique() == 2


def test_layer_ids_location_col():
    # Mirrors AdditivePart's part_df usage
    df = pd.DataFrame(
        {
            "first_location": [
                np.array([0.0, 0.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
                np.array([1.0, 0.0, 1.0]),
            ]
        }
    )
    result = insert_layer_indices_gcode_dataframe(df, location_col="first_location")
    assert result["layer_index"].nunique() == 2
    assert result.loc[0, "layer_index"] == result.loc[1, "layer_index"]
    assert result.loc[2, "layer_index"] == result.loc[3, "layer_index"]


def test_layer_height_column_inserted():
    df = insert_layer_indices_gcode_dataframe(_two_layer_df())
    assert "layer_height" in df.columns
    assert df.loc[df["z"] == 0.0, "layer_height"].iloc[0] == 0.0
    assert df.loc[df["z"] == 1.0, "layer_height"].iloc[0] == 1.0


def test_layer_ids_45deg_with_coord_resolution():
    # A 45deg build (layer_normal = (1,0,1)/sqrt(2)) where in-layer endpoints
    # differ by one G-code coordinate resolution step (1e-3 mm) in x and z.
    # Projected heights then differ by 1e-3/sqrt(2) ~= 7e-4, far above the
    # legacy 1e-6 round threshold but far below any realistic layer thickness.
    # All endpoints belonging to the same physical layer must land in one
    # layer_index, and the indices must be ordered bottom-to-top.
    normal = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    layer_thickness = 4.0
    rows = []
    for layer in range(3):
        base = layer * layer_thickness
        # Place four endpoints on the same physical layer plane, but with
        # x and z each varying by +/- 1e-3. All four share the same true
        # projected height; quantization makes their raw projections differ.
        rows.append({"x": base, "y": 0.0, "z": base})
        rows.append({"x": base + 1e-3, "y": 1.0, "z": base - 1e-3})
        rows.append({"x": base - 1e-3, "y": 2.0, "z": base + 1e-3})
        rows.append({"x": base + 2e-3, "y": 3.0, "z": base - 2e-3})
    df = pd.DataFrame(rows)

    result = insert_layer_indices_gcode_dataframe(df, layer_normal=normal)

    assert result["layer_index"].nunique() == 3
    # Each block of four consecutive rows is one physical layer.
    for layer in range(3):
        block = result.iloc[layer * 4 : (layer + 1) * 4]
        assert block["layer_index"].nunique() == 1
    # Bottom-to-top ordering: index 0 = lowest projected height.
    first_height_by_idx = result.groupby("layer_index")["layer_height"].first()
    assert first_height_by_idx.is_monotonic_increasing


## insert_deposition_layer_indices_gcode_dataframe


def _z_hop_layer_df():
    """Three height planes where the middle one carries only travel."""
    return pd.DataFrame(
        {
            "layer_index": [0, 0, 1, 1, 2, 2],
            "is_depositing": [False, True, False, False, False, True],
        }
    )


def test_deposition_layer_indices_renumbers_over_depositing_planes():
    result = insert_deposition_layer_indices_gcode_dataframe(_z_hop_layer_df())

    # Planes 0 and 2 deposit, so they become layers 0 and 1. The travel-only
    # plane 1 folds into the layer below it.
    assert result["layer_index"].to_list() == [0, 0, 0, 0, 1, 1]


def test_deposition_layer_indices_preserves_raw_ordinals():
    """The raw geometric layering must survive untouched, for debugging."""
    df = _z_hop_layer_df()
    raw = df["layer_index"].to_list()

    result = insert_deposition_layer_indices_gcode_dataframe(df)

    assert result["geometric_layer_index"].to_list() == raw
    # appended last, so column order stays predictable for consumers
    assert result.columns.to_list()[-1] == "geometric_layer_index"


def test_deposition_layer_indices_stay_dense_integers():
    result = insert_deposition_layer_indices_gcode_dataframe(_z_hop_layer_df())

    idx = result["layer_index"]
    assert np.issubdtype(idx.dtype, np.integer)
    assert sorted(idx.unique()) == [0, 1]


def test_deposition_layer_indices_rows_below_first_deposition_clip_to_zero():
    """Homing and purge moves under the first printed plane land on layer 0."""
    df = pd.DataFrame(
        {
            "layer_index": [0, 1, 1],  # plane 0 is travel-only and lowest
            "is_depositing": [False, False, True],
        }
    )
    result = insert_deposition_layer_indices_gcode_dataframe(df)
    assert result["layer_index"].to_list() == [0, 0, 0]


def test_deposition_layer_indices_pre_print_park_clips_to_zero_despite_height():
    """A pre-print park taller than the whole part must not fold to the last layer.

    Height rank alone puts a park above every depositing plane in the same
    bucket as a post-print retract — both rank above everything. Row 0 here
    reads taller (plane 3) than any depositing plane (0-2) but comes first in
    the file, and must clip to layer 0 like any other pre-print row.
    """
    df = pd.DataFrame(
        {
            "layer_index": [3, 0, 1, 2],
            "is_depositing": [False, True, True, True],
        }
    )
    result = insert_deposition_layer_indices_gcode_dataframe(df)
    assert result["layer_index"].to_list() == [0, 0, 1, 2]


def test_deposition_layer_indices_post_print_retract_still_folds_to_last_layer():
    """A tall move after printing ends still folds into the last layer, unchanged."""
    df = pd.DataFrame(
        {
            "layer_index": [0, 1, 2, 3],
            "is_depositing": [True, True, True, False],
        }
    )
    result = insert_deposition_layer_indices_gcode_dataframe(df)
    assert result["layer_index"].to_list() == [0, 1, 2, 2]


def test_deposition_layer_indices_no_deposition_collapses_to_zero():
    df = pd.DataFrame(
        {"layer_index": [0, 1, 2], "is_depositing": [False, False, False]}
    )
    result = insert_deposition_layer_indices_gcode_dataframe(df)

    assert result["layer_index"].to_list() == [0, 0, 0]
    assert result["geometric_layer_index"].to_list() == [0, 1, 2]


def test_deposition_layer_indices_missing_column_raises():
    with pytest.raises(KeyError):
        insert_deposition_layer_indices_gcode_dataframe(
            pd.DataFrame({"layer_index": [0, 1]})
        )


def test_move_time_is_seconds_for_all_flavors():
    # Every supported dialect specifies F in units/min, matching the
    # emulation path (MotionProfile.feed_rate_time_base_s = 60). Travelling
    # 10 units at F600 (10 units/s) must take 1 s in the fast path too.
    for name in flavors:
        df = pd.DataFrame({"G": [1], "F": [600.0], "distance": [10.0]})
        df = calculate_time_gcode_dataframe(df, name)
        assert df["time"].iloc[0] == pytest.approx(1.0), name


_TRAVEL_BETWEEN_EXTRUSIONS = """G21
G90
G0 X0 Y0 Z0.5 F6000
G1 X40 Y0 E4 F1500
G1 X40 Y20 E6
G0 Z1.0
G0 X0 Y0
G1 X40 Y0 E10
"""


def test_fast_path_rapid_moves_carry_no_extrusion_tag(tmp_path):
    """Regression: the fast path tagged a move as extruding whenever E was
    present after forward fill, so every rapid following an extrusion read as
    depositing and disagreed with full emulation."""
    path = tmp_path / "travel.gcode"
    path.write_text(_TRAVEL_BETWEEN_EXTRUSIONS)

    df = gcode_file_to_dataframe(str(path), fast=True)
    rapid = df["tags"].str.contains(RAPID_MOVE, regex=False)
    extruding = df["tags"].str.contains(MOVE_EXTRUDE, regex=False)

    assert rapid.sum() == 3
    assert not (rapid & extruding).any()
    assert not df.loc[rapid, "tags"].str.contains(PRIME_NOZZLE, regex=False).any()

    # Full emulation is the reference for which moves extrude.
    operation = gcode_to_operation(str(path), machine="desktopam")
    moves = [c for c in operation.commands if isinstance(c, Move)]
    expected = [isinstance(c, MoveExtrude) for c in moves]
    assert extruding[df["G"].isin([0, 1])].tolist() == expected


_MIXED_ROWS = """; header comment
G21
G90
G1 X0 Y0 Z0.5 F1500
G1 E2
G1 X40 Y0 E6
; mid comment
G92 E0
G91
G90
G4 P100
G1 X40 Y20 E4
"""


def _tags_by_line(tmp_path):
    path = tmp_path / "mixed.gcode"
    path.write_text(_MIXED_ROWS)
    df = gcode_file_to_dataframe(str(path), fast=True)
    return {raw.strip(): tags for raw, tags in zip(df["raw"], df["tags"])}


def test_fast_path_tag_exclusions_apply(tmp_path):
    """Regression: exclusion patterns never matched, so comment and mode-change
    rows collected extrusion and move tags and rows repeated a tag."""
    tags = _tags_by_line(tmp_path)

    assert tags["; header comment"] == COMMENT
    assert tags["; mid comment"] == COMMENT
    for line in ("G92 E0", "G91", "G90"):
        assert tags[line] == CONFIG, line
    assert MOVE_EXTRUDE not in tags["G4 P100"]
    assert PRIME_NOZZLE not in tags["G4 P100"]

    # A stationary extrusion primes; a moving one extrudes. Never both.
    assert PRIME_NOZZLE in tags["G1 E2"]
    assert MOVE_EXTRUDE not in tags["G1 E2"]
    assert MOVE_EXTRUDE in tags["G1 X40 Y0 E6"]
    assert PRIME_NOZZLE not in tags["G1 X40 Y0 E6"]


@pytest.mark.parametrize(
    "filename, flavor",
    [
        ("marlin.gcode", "default"),
        ("box_reprap.gcode", "default"),
        ("cead_interlayer_ramp.mpf", "cead"),
        ("adaone_small.mpf", "cead"),
        ("hendrick_5axis.nc", "hendrick"),
    ],
)
def test_fast_path_tags_are_mutually_consistent(filename, flavor):
    """Invariants every tagged row holds, whatever the dialect."""
    path = Path(__file__).parent / "gcode" / filename
    df = dataframe_module.gcode_file_to_dataframe(str(path), flavor=flavor)

    exclusive = (CONFIG, PRIME_NOZZLE, MOVE_EXTRUDE, MOVE_MILL)
    for tags in df["tags"].unique():
        # START, END, and POST_PRINT mark ranges, so they sit beside any tag.
        names = [t for t in tags.split("#") if t]
        assert len(names) == len(set(names)), tags
        if COMMENT in tags:
            assert tags.replace(POST_PRINT, "") == COMMENT, tags
        assert sum(t in tags for t in exclusive) <= 1, tags
