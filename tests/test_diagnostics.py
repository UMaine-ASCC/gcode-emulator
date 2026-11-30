import numpy as np
import pandas as pd
import pytest

from gcode_emulator.emulate._dataframe import insert_layer_indices_gcode_dataframe
from gcode_emulator.emulate.additive_part import AdditivePart, Bead, BeadShape
from gcode_emulator.emulate.operations import AdditiveOperation, AdditiveProcessData
from gcode_emulator.emulate.diagnostics import (
    check_layer_grouping,
    check_extrusion,
    check_geometry,
    check_additive_part,
    format_layer_grouping_report,
    format_additive_part_report,
)


def _make_part(deposited_volume=1, layer_normal=(0, 0, 1)):
    operation = AdditiveOperation(
        process_data=[
            AdditiveProcessData(0.0, (0, 0, 0)),
            AdditiveProcessData(
                1.0, (2, 0, 0), deposited_volume=deposited_volume, distance=2
            ),
            AdditiveProcessData(1.0, (2, 0, 1), deposited_volume=0, distance=1),
            AdditiveProcessData(
                1.0, (0, 0, 1), deposited_volume=deposited_volume, distance=2
            ),
        ]
    )
    operation.processed_by_machine = float
    bead = Bead(shape=BeadShape.RECTANGLE, density=1.0)
    return AdditivePart.from_operation(operation, bead, layer_normal=list(layer_normal))


def _clean_z_up_df(n_layers=10, pts_per_layer=20, thickness=1.0):
    rows = []
    for layer in range(n_layers):
        for i in range(pts_per_layer):
            rows.append({"x": float(i), "y": 0.0, "z": layer * thickness})
    return pd.DataFrame(rows)


def test_check_layer_grouping_healthy():
    df = _clean_z_up_df()
    df = insert_layer_indices_gcode_dataframe(df)

    diag = check_layer_grouping(df)

    assert diag["n_layers"] == 10
    assert diag["monotonic"] is True
    assert diag["rank_correlation"] > 0.999
    assert diag["n_slivers"] == 0
    assert diag["n_outlier_gaps"] == 0
    assert diag["warnings"] == []
    assert abs(diag["median_gap"] - 1.0) < 1e-9


def test_check_layer_grouping_flags_slivers():
    # Build a part where most layers are healthy but a few are travel-only
    # singletons at unique heights.
    df = _clean_z_up_df(n_layers=10, pts_per_layer=20)
    sliver_rows = pd.DataFrame(
        [{"x": 0.0, "y": 0.0, "z": 0.5 + i * 1.0} for i in range(5)]
    )
    df = pd.concat([df, sliver_rows], ignore_index=True)
    df = insert_layer_indices_gcode_dataframe(df)

    diag = check_layer_grouping(df)

    assert diag["n_slivers"] >= 5
    assert any("layers contain" in w for w in diag["warnings"])


def test_check_layer_grouping_flags_outlier_gap():
    # 10 layers at 1mm spacing, plus one extra layer at z=500 (a probe move).
    df = _clean_z_up_df(n_layers=10, pts_per_layer=20)
    probe = pd.DataFrame([{"x": 0.0, "y": 0.0, "z": 500.0}])
    df = pd.concat([df, probe], ignore_index=True)
    df = insert_layer_indices_gcode_dataframe(df)

    diag = check_layer_grouping(df)

    assert diag["n_outlier_gaps"] >= 1
    assert diag["max_gap"] > 50 * diag["median_gap"]
    assert any("outlier" in w.lower() for w in diag["warnings"])


def test_check_layer_grouping_missing_columns():
    df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 0.0], "z": [0.0, 0.0]})
    try:
        check_layer_grouping(df)
    except KeyError as e:
        assert "layer_index" in str(e)
    else:
        raise AssertionError("expected KeyError for missing columns")


def test_format_layer_grouping_report_includes_key_fields():
    df = insert_layer_indices_gcode_dataframe(_clean_z_up_df())
    report = format_layer_grouping_report(check_layer_grouping(df))
    assert "n_layers" in report
    assert "monotonic" in report
    assert "rank correlation" in report


def test_check_extrusion_healthy():
    part = _make_part(deposited_volume=1)
    ext = check_extrusion(part.dataframe)
    assert ext["n_depositing_rows"] > 0
    assert ext["depositing_distance"] > 0
    assert ext["n_depositions"] >= 1
    assert ext["warnings"] == []


def test_check_extrusion_flags_missing_extrusion():
    # The silent-failure case: G-code parsed but extruder never registered volume.
    part = _make_part(deposited_volume=0)
    ext = check_extrusion(part.dataframe)
    assert ext["n_depositing_rows"] == 0
    assert any("did not register" in w for w in ext["warnings"])


def test_check_extrusion_no_columns():
    df = pd.DataFrame({"x": [0.0], "y": [0.0], "z": [0.0]})
    ext = check_extrusion(df)
    assert ext["has_is_depositing_col"] is False
    assert any("is_depositing" in w for w in ext["warnings"])


def test_check_geometry_healthy():
    part = _make_part()
    geom = check_geometry(part)
    assert geom["bounds"] is not None
    assert geom["dims"] == (2.0, 0.0, 1.0)
    # y is degenerate in this fixture, so we expect a warning
    assert any("zero extent" in w for w in geom["warnings"])


def test_check_geometry_no_deposition():
    part = _make_part(deposited_volume=0)
    geom = check_geometry(part)
    # No deposition -> bounds may be None or zero-extent; either way warnings fire
    assert geom["warnings"]


def test_check_additive_part_healthy_aggregates():
    # Use a normal where the y-degenerate axis does not match the build direction
    # so we don't trip the geometry zero-extent warning on the build axis.
    part = _make_part()
    diag = check_additive_part(part)
    assert "extrusion" in diag
    assert "geometry" in diag
    assert "layer_grouping" in diag
    assert diag["n_layers"] >= 1
    # The aggregated warnings list should mention any sub-check warnings with prefix
    if diag["warnings"]:
        assert all(":" in w for w in diag["warnings"])


def test_check_additive_part_no_extrusion_flags_clearly():
    part = _make_part(deposited_volume=0)
    diag = check_additive_part(part)
    # Should surface at least one warning about extrusion not registering.
    assert any("extrusion" in w and "register" in w for w in diag["warnings"])


def test_format_additive_part_report_includes_sections():
    part = _make_part()
    report = format_additive_part_report(check_additive_part(part))
    assert "Extrusion" in report
    assert "Geometry" in report
    assert "n_layers" in report
