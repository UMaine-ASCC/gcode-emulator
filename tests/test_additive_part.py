import pytest
import numpy as np
import pandas as pd
from dataclasses import dataclass

from gcode_emulator.emulate.additive_part import (
    Bead,
    Segment,
    Filament,
    Layer,
    AdditivePart,
    BeadShape,
    calc_bead_areas,
    fill_missing_bead_areas,
)
from gcode_emulator.emulate.operations import (
    AdditiveOperation,
    AdditiveProcessData,
    ProcessData,
    ProcessDataArrays,
)

from .fixtures import (  # noqa: F401
    gcode_test_filepath,
    box_reprap,
    juggerbot_thermometer,
)


## Bead Tests
def test_bead_creation_defaults():
    """Test that a Bead can be created with default values."""
    b = Bead(shape=BeadShape.RECTANGLE)
    assert b.width == 1.0
    assert b.height == 1.0
    assert b.area == 1.0
    assert b.density == 1000.0


def test_bead_creation_custom_values():
    """Test that a Bead can be created with custom values."""
    b = Bead(width=5.0, height=5.0, density=1200.0, shape=BeadShape.RECTANGLE)
    assert b.width == 5.0
    assert b.area == 25.0
    assert b.density == 1200.0


## Segment Tests
def test_segment_properties():
    """Test the calculated properties of a segment."""
    segment = Segment(
        start_location=(0, 0, 0),
        end_location=(10, 0, 0),
        bead=Bead(width=2, height=1, shape=BeadShape.RECTANGLE, density=1000.0),
        process_data=AdditiveProcessData(elapsed_time=5.0),
    )

    assert segment.length == pytest.approx(10.0)
    assert segment.volume == pytest.approx(20.0)
    assert segment.mass == pytest.approx(20000.0)
    assert segment.centroid == (5.0, 0.0, 0.0)
    assert segment.deposition_time == 5.0


def test_segment_invalid_bead_type_raises_error():
    """Test that a ValueError is raised for an incorrect 'bead' type."""

    with pytest.raises(ValueError, match="Segment.bead must be an instance of Bead"):
        Segment(
            start_location=(0, 0, 0),
            end_location=(1, 1, 1),
            bead={"area": 1.0},  # Pass a dict instead of a Bead
            process_data=AdditiveProcessData(elapsed_time=5.0),
        )


## Filament Tests
@pytest.fixture
def filament_right_triangle():
    bead = Bead(density=1.0, shape=BeadShape.RECTANGLE)
    seg1 = Segment((0, 0, 0), (3, 0, 0), bead, AdditiveProcessData(elapsed_time=2.0))
    seg2 = Segment((3, 0, 0), (3, 3, 0), bead, AdditiveProcessData(elapsed_time=2.0))
    return Filament(segments=[seg1, seg2])


def test_empty_filament():
    """Test the properties of a default, empty filament."""
    empty = Filament()
    assert empty.locations.shape == (0, 3)
    assert empty.length == 0
    assert empty.mass == 0
    assert empty.calc_bounds() == None
    assert np.all(np.isnan(empty.calc_center_of_gravity()))


def test_filament_properties(filament_right_triangle):
    """Test calculated properties of a filament with multiple segments."""
    assert filament_right_triangle.length == pytest.approx(6.0)
    assert filament_right_triangle.mass == pytest.approx(6.0)
    assert filament_right_triangle.deposition_time == pytest.approx(4.0)


def test_filament_locations(filament_right_triangle):
    """Test the aggregation of unique vertex locations."""
    expected = np.array([[0, 0, 0], [3, 0, 0], [3, 3, 0]])
    np.testing.assert_array_equal(filament_right_triangle.locations, expected)


def test_filament_bounds(filament_right_triangle):
    """Test the bounding box calculation."""
    expected_min = (0.0, 0.0, 0.0)
    expected_max = (3.0, 3.0, 0.0)
    assert filament_right_triangle.calc_bounds() == (expected_min, expected_max)


def test_filament_center_of_gravity():
    """Test the mass-weighted center of gravity calculation."""
    bead = Bead(shape=BeadShape.RECTANGLE, density=1.0)
    filament = Filament(
        [
            Segment((0, 0, 0), (10, 0, 0), bead, AdditiveProcessData()),
            Segment((10, 0, 0), (20, 0, 0), bead, AdditiveProcessData()),
        ]
    )
    expected_cog = np.array([10, 0.0, 0.0])
    np.testing.assert_allclose(filament.calc_center_of_gravity(), expected_cog)


## Layer Tests
@pytest.mark.parametrize(
    "point, expected",
    [
        (np.array([[0, 0, 5]]), True),
        (np.array([[0, 0, 5.1]]), False),
        (np.array([[0, 0, 4.999999999]]), True),
    ],
)
def test_layer_points_on_layer(point, expected):
    """Test checking if points are on the layer plane."""
    layer = Layer(plane_location=(0, 0, 5), plane_normal=(0, 0, 1))
    assert np.all(layer._points_on_layer(point)) == expected


def test_layer_center_of_gravity():
    """Test the center of gravity for a symmetric layer."""
    bead = Bead(density=1.0)
    f1 = Filament([Segment((0, 0, 5), (10, 0, 5), bead, AdditiveProcessData())])
    f2 = Filament([Segment((0, 10, 5), (10, 10, 5), bead, AdditiveProcessData())])
    layer = Layer(filaments=[f1, f2])

    expected_cog = np.array([5.0, 5.0, 5.0])
    np.testing.assert_allclose(layer.calc_center_of_gravity(), expected_cog)


## AdditivePart Tests
def test_empty_part():
    """Test properties of a part with no layers."""
    empty_part = AdditivePart(
        operation=None, dataframe=None, bead=None, layer_normal=None
    )
    assert empty_part.mass == 0
    assert empty_part.deposition_length == 0
    assert empty_part.calc_deposition_bounds() == None
    assert empty_part.calc_moment_of_inertia().shape == (3, 3)


def test_part_properties():
    """Test the aggregate properties of a multi-layer part."""
    operation = AdditiveOperation(
        process_data=[
            AdditiveProcessData(0.0, (0, 0, 0)),
            AdditiveProcessData(1.0, (2, 0, 0), deposited_volume=1, distance=2),
            AdditiveProcessData(1.0, (2, 0, 1), deposited_volume=0, distance=1),
            AdditiveProcessData(1.0, (0, 0, 1), deposited_volume=1, distance=2),
        ]
    )
    bead = Bead(shape=BeadShape.RECTANGLE, density=1.0)

    part = AdditivePart.from_operation(operation, bead, layer_normal=[0, 0, 1])
    assert part.n_layers == 2
    assert part.deposition_length == pytest.approx(4.0)
    assert part.mass == pytest.approx(4.0)
    assert part.calc_deposition_bounds() == ((0.0, 0.0, 0.0), (2.0, 0.0, 1.0))


def test_part_center_of_gravity():
    """Test the center of gravity for a symmetric part."""
    operation = AdditiveOperation(
        process_data=[
            AdditiveProcessData(0.0, location=(0, 0, 0)),
            AdditiveProcessData(
                1.0, location=(2, 0, 0), deposited_volume=1, distance=2
            ),
            AdditiveProcessData(
                1.0, location=(2, 2, 0), deposited_volume=1, distance=2
            ),
            AdditiveProcessData(
                1.0, location=(0, 0, 1), deposited_volume=0, distance=1
            ),
            AdditiveProcessData(
                1.0, location=(2, 0, 1), deposited_volume=1, distance=2
            ),
            AdditiveProcessData(
                1.0, location=(2, 2, 1), deposited_volume=1, distance=2
            ),
        ]
    )

    bead = Bead(density=1.0)
    part = AdditivePart.from_operation(operation, bead, layer_normal=[0, 0, 1])
    assert part.n_layers == 2
    expected_cog = np.array([1.5, 0.5, 0.5])
    cg = part.calc_center_of_gravity()
    np.testing.assert_allclose(part.calc_center_of_gravity(), expected_cog)


def test_part_moment_of_inertia():
    """Check that MoI runs and returns a symmetric 3x3 matrix."""
    operation = AdditiveOperation(
        process_data=[
            AdditiveProcessData(0.0, location=(0, 0, 0)),
            AdditiveProcessData(
                1.0, location=(2, 0, 0), deposited_volume=1, distance=2
            ),
        ]
    )
    bead = Bead(density=1.0)
    part = AdditivePart.from_operation(operation, bead, layer_normal=[0, 0, 1])

    moi = part.calc_moment_of_inertia()
    assert isinstance(moi, np.ndarray)
    assert moi.shape == (3, 3)
    assert moi[0, 1] == moi[1, 0]  # Check for symmetry


def test_part_get_statistics():
    """Test the statistics dictionary generation."""
    operation = AdditiveOperation(
        process_data=[
            AdditiveProcessData(0.0, (0, 0, 0)),
            AdditiveProcessData(1.0, (2, 0, 0), deposited_volume=1, distance=2),
            AdditiveProcessData(1.0, (2, 0, 1), deposited_volume=0, distance=1),
            AdditiveProcessData(1.0, (0, 0, 1), deposited_volume=1, distance=2),
        ]
    )
    operation.processed_by_machine = (
        float  # Must me processed by a machine of any type to generate stats
    )
    bead = Bead(shape=BeadShape.RECTANGLE, density=1.0)
    part = AdditivePart.from_operation(operation, bead, layer_normal=[0, 0, 1])

    stats = part.get_statistics()
    assert stats["n_layers"] == 2
    assert stats["mass"] == pytest.approx(4.0)
    assert stats["deposition_bounds"] == ((0.0, 0.0, 0.0), (2.0, 0.0, 1.0))


def test_filament_construct_from_process_dataframe():

    locations = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
    process_data = []
    for loc in locations:
        process_data.append(
            AdditiveProcessData(
                elapsed_time=1.0,
                location=loc,
                tool_direction=(0, 0, 1),
                deposited_volume=1,
            ).to_dict()
        )

    df = pd.DataFrame(process_data)
    bead = Bead()
    filament = Filament.from_process_dataframe(df, bead)

    assert len(filament.segments) == 3
    assert filament.segments[0].bead.width == 1.0
    assert filament.segments[0].start_location == (0, 0, 0)
    assert filament.segments[1].start_location == (1, 0, 0)
    assert filament.segments[2].start_location == (2, 0, 0)
    assert filament.segments[2].end_location == (3, 0, 0)

    # Changing one filament bead should not impact the others. The bead was copied
    filament.segments[0].bead.width = 2.0
    assert filament.segments[0].bead.width == 2.0
    assert filament.segments[1].bead.width == 1.0


@pytest.fixture
def square_3_layers():
    return np.asarray(
        [
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
            (0, 0, 1),
            (0, 0, 2),
            (1, 0, 2),
            (1, 1, 2),
            (0, 1, 2),
            (0, 0, 2),
        ]
    )


## Bead.from_area
def test_bead_from_area():
    bead = Bead.from_area(
        area=4.0, aspect_ratio=4, density=800.0, shape=BeadShape.RECTANGLE
    )
    assert bead.area == pytest.approx(4.0)
    assert bead.density == 800.0
    assert bead.width / bead.height == pytest.approx(4.0)


@pytest.mark.parametrize("shape", [BeadShape.RECTANGLE, BeadShape.ROUNDED_RECTANGLE])
def test_bead_from_area_round_trips_by_aspect_ratio(shape):
    """The area equation of the requested shape is what gets inverted.

    from_area used to invert a plain rectangle regardless of shape, so a
    rounded-rectangle bead came back ~18% larger than the area asked for.
    """
    bead = Bead.from_area(area=4.0, aspect_ratio=3.0, shape=shape)
    assert bead.shape == shape
    assert bead.area == pytest.approx(4.0)
    assert bead.width / bead.height == pytest.approx(3.0)


@pytest.mark.parametrize("shape", [BeadShape.RECTANGLE, BeadShape.ROUNDED_RECTANGLE])
def test_bead_from_area_round_trips_by_layer_height(shape):
    bead = Bead.from_area(area=4.0, layer_height=0.5, shape=shape)
    assert bead.shape == shape
    assert bead.height == pytest.approx(0.5)
    assert bead.area == pytest.approx(4.0)


def test_bead_from_area_layer_height_overrides_aspect_ratio():
    bead = Bead.from_area(area=4.0, aspect_ratio=99.0, layer_height=0.5)
    assert bead.height == pytest.approx(0.5)
    assert bead.area == pytest.approx(4.0)


def test_bead_from_area_rounded_rectangle_matches_manual_inversion():
    """Parity with the width formula LFAM users invert by hand."""
    area, height = 21.159, 2.5
    bead = Bead.from_area(area=area, layer_height=height)
    expected = area / height - (np.pi / 4.0) * height + height
    assert bead.width == pytest.approx(expected)


def test_bead_from_area_density_defaults():
    """density was annotated, not defaulted, so it used to be required."""
    bead = Bead.from_area(4.0)
    assert bead.density == 1000.0
    assert bead.shape == BeadShape.ROUNDED_RECTANGLE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"area": 0.0},
        {"area": -1.0},
        {"area": 4.0, "aspect_ratio": 0.0},
        {"area": 4.0, "layer_height": 0.0},
        # a rounded rectangle needs width >= height
        {"area": 4.0, "aspect_ratio": 0.5},
        {"area": 0.1, "layer_height": 2.0},
    ],
)
def test_bead_from_area_rejects_degenerate_geometry(kwargs):
    with pytest.raises(ValueError):
        Bead.from_area(**kwargs)


def test_bead_from_area_rejects_unknown_shape():
    with pytest.raises(NotImplementedError):
        Bead.from_area(4.0, shape="triangle")


## Layer — untested public methods
def test_layer_filament_is_on_layer_true():
    bead = Bead(density=1.0, shape=BeadShape.RECTANGLE)
    f = Filament([Segment((0, 0, 0), (1, 0, 0), bead, AdditiveProcessData())])
    layer = Layer(plane_location=(0, 0, 0), plane_normal=(0, 0, 1))
    assert layer.filament_is_on_layer(f) is True


def test_layer_filament_is_on_layer_false():
    bead = Bead(density=1.0, shape=BeadShape.RECTANGLE)
    f = Filament([Segment((0, 0, 0), (1, 0, 1), bead, AdditiveProcessData())])
    layer = Layer(plane_location=(0, 0, 0), plane_normal=(0, 0, 1))
    assert layer.filament_is_on_layer(f) is False


def test_layer_calc_bounds():
    bead = Bead(density=1.0, shape=BeadShape.RECTANGLE)
    f1 = Filament([Segment((0, 0, 0), (2, 0, 0), bead, AdditiveProcessData())])
    f2 = Filament([Segment((0, 0, 0), (0, 3, 0), bead, AdditiveProcessData())])
    layer = Layer(filaments=[f1, f2])
    assert layer.calc_bounds() == ((0.0, 0.0, 0.0), (2.0, 3.0, 0.0))


def test_layer_properties():
    bead = Bead(width=2.0, height=1.0, density=500.0, shape=BeadShape.RECTANGLE)
    seg = Segment((0, 0, 0), (4, 0, 0), bead, AdditiveProcessData(elapsed_time=2.0))
    layer = Layer(filaments=[Filament([seg])])
    assert layer.length == pytest.approx(4.0)
    assert layer.volume == pytest.approx(8.0)  # length * bead.area (2*1)
    assert layer.mass == pytest.approx(4000.0)  # volume * density
    assert layer.deposition_time == pytest.approx(2.0)


## AdditivePart helpers
@pytest.fixture
def two_layer_part():
    operation = AdditiveOperation(
        process_data=[
            AdditiveProcessData(0.0, (0, 0, 0)),
            AdditiveProcessData(1.0, (2, 0, 0), deposited_volume=1, distance=2),
            AdditiveProcessData(1.0, (2, 0, 1), deposited_volume=0, distance=1),
            AdditiveProcessData(1.0, (0, 0, 1), deposited_volume=1, distance=2),
        ]
    )
    operation.processed_by_machine = float
    bead = Bead(shape=BeadShape.RECTANGLE, density=1.0)
    return AdditivePart.from_operation(operation, bead, layer_normal=[0, 0, 1])


## AdditivePart — timing properties
def test_part_layer_times(two_layer_part):
    times = two_layer_part.layer_times
    assert len(times) == two_layer_part.n_layers
    assert all(v > 0 for v in times.values())


## AdditivePart — volume
def test_part_volume(two_layer_part):
    assert two_layer_part.volume == pytest.approx(
        two_layer_part.deposition_length * two_layer_part.bead.area
    )


## AdditivePart — generate_deposition_paths
def test_generate_deposition_paths_yields_paths(two_layer_part):
    paths = list(two_layer_part.generate_deposition_paths())
    assert len(paths) > 0
    for path in paths:
        assert isinstance(path, list)
        assert all(len(pt) == 3 for pt in path)


## AdditivePart — _validate_layer_range
def test_validate_layer_range_default(two_layer_part):
    result = two_layer_part._validate_layer_range(None)
    assert result == (0, two_layer_part.n_layers)


def test_validate_layer_range_out_of_range_raises(two_layer_part):
    with pytest.raises(IndexError):
        two_layer_part._validate_layer_range((0, 999))


def test_validate_layer_range_wrong_type_raises(two_layer_part):
    with pytest.raises(TypeError):
        two_layer_part._validate_layer_range("all")


## AdditivePart — from_process_data validation
def test_from_process_data_zero_layer_normal_raises():
    with pytest.raises(ValueError):
        AdditivePart.from_process_data(
            [AdditiveProcessData(1.0, (0, 0, 0))],
            Bead(),
            layer_normal=[0, 0, 0],
        )


def test_from_process_data_wrong_normal_length_raises():
    with pytest.raises(ValueError):
        AdditivePart.from_process_data(
            [AdditiveProcessData(1.0, (0, 0, 0))],
            Bead(),
            layer_normal=[0, 1],
        )


## AdditivePart — get_statistics completeness
def test_get_statistics_all_keys(two_layer_part):
    stats = two_layer_part.get_statistics()
    expected_keys = {
        "n_layers",
        "layer_times",
        "deposition_times",
        "deposition_bounds",
        "deposition_length",
        "deposition_volume",
        "mass",
        "center_of_gravity",
        "moment_of_inertia",
    }
    assert expected_keys.issubset(stats.keys())


def test_additive_part_construct_from_process_data(square_3_layers):
    process_data = []
    for i, loc in enumerate(square_3_layers):
        volume = 1 if (i > 0 and square_3_layers[i - 1][-1] == loc[-1]) else 0
        process_data.append(
            AdditiveProcessData(
                elapsed_time=1.0,
                location=loc,
                tool_direction=(0, 0, 1),
                deposited_volume=volume,
            )
        )
    additive_part = AdditivePart.from_process_data(
        process_data, Bead(), layer_normal=[0, 0, 1]
    )

    # Three layers each with one filament containing 5 locations
    assert additive_part.n_layers == 3.0

    # All segments should have deposition volume = 1.
    all_segment_deposition_volumes = []
    for layer in additive_part.generate_layers():
        for filament in layer.filaments:
            for segment in filament.segments:
                all_segment_deposition_volumes.append(
                    segment.process_data.deposited_volume
                )
    assert all([volume == 1.0 for volume in all_segment_deposition_volumes])


def test_pre_print_park_bills_to_the_first_layer_not_the_last():
    """A pre-print park above the part's top must bill its time to layer 0.

    Bug: a park issued before the first bead (e.g. a machine retracting to a
    safe height before descending to print) reads taller than every layer
    the part reaches. `insert_deposition_layer_indices_gcode_dataframe` used
    to fold anything taller than the last depositing plane into the last
    layer by height alone, misattributing the park's time to the final layer
    instead of the first.
    """
    process_data = [
        AdditiveProcessData(
            elapsed_time=5.0, location=(0, 0, 10.0), deposited_volume=0
        ),
        AdditiveProcessData(elapsed_time=1.0, location=(0, 0, 0.0), deposited_volume=0),
        AdditiveProcessData(elapsed_time=1.0, location=(1, 0, 0.0), deposited_volume=1),
        AdditiveProcessData(elapsed_time=1.0, location=(1, 1, 1.0), deposited_volume=0),
        AdditiveProcessData(elapsed_time=1.0, location=(0, 1, 1.0), deposited_volume=1),
    ]
    part = AdditivePart.from_process_data(process_data, Bead(), layer_normal=[0, 0, 1])

    layer_times = part.layer_times
    assert layer_times[0] == pytest.approx(5.0 + 1.0 + 1.0)
    assert layer_times[1] == pytest.approx(1.0 + 1.0)


def test_segment_centroids_masses_returns_empty_on_no_deposition():
    """Verify empty return when no deposition segments exist."""
    process_data = [
        AdditiveProcessData(elapsed_time=1.0, location=(0, 0, 0), deposited_volume=0),
        AdditiveProcessData(elapsed_time=1.0, location=(1, 0, 0), deposited_volume=0),
    ]
    bead = Bead(density=1000.0)
    part = AdditivePart.from_process_data(process_data, bead, layer_normal=[0, 0, 1])
    res = part._calc_segment_centroids_masses()
    assert res.shape == (0, 4)


def test_process_data_mass_attribution_unbiased(tmp_path):
    """Regression (mass-attribution carryover): on a symmetric two-layer
    square printed with cumulative E values, the use_process_data=True path
    must place the CG at the geometric center and its total mass must equal
    the commanded extrusion exactly. Before the fix, layer-transition rows
    (comment / Z move / travel) each inherited the previous Extrude's
    deposited_volume: mass was overcounted, the CG was dragged toward the
    layer-transition corner, and the whole part collapsed into a single
    deposition run."""
    import gcode_emulator as gr

    gcode = """G21
G90
G92 E0
;LAYER:0
G1 Z1.0 F600
G0 X0 Y0 F9000
G1 X10 Y0 E10.0 F1200
G1 X10 Y10 E20.0
G1 X0 Y10 E30.0
G1 X0 Y0 E40.0
;LAYER:1
G1 Z2.0 F600
G0 X0 Y0 F9000
G1 X10 Y0 E50.0
G1 X10 Y10 E60.0
G1 X0 Y10 E70.0
G1 X0 Y0 E80.0
"""
    gcode_file = tmp_path / "square_two_layers.gcode"
    gcode_file.write_text(gcode)

    part = gr.gcode_to_additive_part(
        str(gcode_file),
        Bead(width=1.0, height=0.5, density=1.0),
        machine="desktop",
    )

    cm = part._calc_segment_centroids_masses(use_process_data=True)
    # total mass == commanded E (filament_area = 1) — nothing double-counted
    assert cm[:, 3].sum() == pytest.approx(80.0)
    # symmetric part: CG at the geometric center, both mass models agreeing
    for cg in (
        part.calc_center_of_gravity(cm),
        part.calc_center_of_gravity(use_process_data=False),
    ):
        assert tuple(cg) == pytest.approx((5.0, 5.0, 1.5))
    # travels no longer count as deposition: one run per layer, and the
    # deposition length excludes the Z hop and travel moves
    assert len(part.deposition_dataframe) == 2
    assert part.deposition_length == pytest.approx(80.0)


def test_relative_extrusion_m83_deposits_every_bead(tmp_path):
    """End-to-end regression: a relative-E (M83) file must deposit EVERY
    extruding move, not just those whose E exceeds the previous move's.

    The extruder used to compute deposition as an absolute E delta regardless
    of mode, so under M83 (where the E word is the per-move amount) repeated
    or decreasing E values deposited zero — hiding ~half the beads from mass,
    deposition_length, and is_depositing (the Tideman/box_reprap swiss-cheese).
    Here three equal-length moves each carry E1.0 in relative mode, so the
    honest deposition length is 30, not 10.
    """
    import gcode_emulator as gr

    gcode = tmp_path / "rel_e.gcode"
    gcode.write_text(
        "G21\nG90\nM83\n"
        "G1 Z1 F1800\n"
        "G1 X10 Y0 E1\n"
        "G1 X10 Y10 E1\n"
        "G1 X0 Y10 E1\n",
        encoding="utf-8",
    )
    bead = Bead(width=1.0, height=1.0, density=1.0, shape=BeadShape.RECTANGLE)
    part = gr.gcode_to_additive_part(str(gcode), bead, machine="desktop")

    assert part.deposition_length == pytest.approx(30.0)  # buggy M83 gave 10


def test_absolute_extrusion_default_still_deltas(tmp_path):
    """A file with no M82/M83 stays absolute (Marlin default): the cumulative
    E positions are differenced, so deposition length is the swept path, not
    the (much larger) sum of cumulative E readings."""
    import gcode_emulator as gr

    gcode = tmp_path / "abs_e.gcode"
    gcode.write_text(
        "G21\nG90\n"  # no M83 -> absolute E
        "G1 Z1 F1800\n"
        "G1 X10 Y0 E1\n"
        "G1 X10 Y10 E2\n"
        "G1 X0 Y10 E3\n",
        encoding="utf-8",
    )
    bead = Bead(width=1.0, height=1.0, density=1.0, shape=BeadShape.RECTANGLE)
    part = gr.gcode_to_additive_part(str(gcode), bead, machine="desktop")

    assert part.deposition_length == pytest.approx(30.0)


## Layer indexing over travel-only planes


def _part_from_gcode(path, machine="desktop", layer_normal=(0, 0, 1)):
    from gcode_emulator.emulate import registry

    operation = registry.get(machine)().gcode_file_to_operation(str(path))
    return AdditivePart.from_operation(operation, Bead(), layer_normal=layer_normal)


@pytest.fixture
def z_hop_part(tmp_path):
    """The reproduction from the issue: a travel-only plane between two layers.

    Deposition sits on planes 0 and 2; plane 1 holds only the z-hop. The old
    positional indexing made generate_layers() walk indices 0 and 1, yielding
    the z-hop plane as an empty layer while the real second layer at index 2
    was unreachable.
    """
    gcode = tmp_path / "z_hop.gcode"
    gcode.write_text(
        "G0 X0 Y0 Z0\n"
        "G1 X10 Y0 Z0 E1\n"
        "G0 X10 Y0 Z1\n"
        "G0 X0 Y0 Z1\n"
        "G0 X0 Y0 Z2\n"
        "G1 X10 Y0 Z2 E2\n",
        encoding="utf-8",
    )
    return _part_from_gcode(gcode)


def test_z_hop_geometric_planes_are_preserved(z_hop_part):
    """The raw geometric layering stays on the dataframe, gaps and all."""
    ldf = z_hop_part._layer_df
    depositing = ldf[ldf["is_depositing"]]

    assert sorted(depositing["geometric_layer_index"].unique()) == [0, 2]
    assert ldf["geometric_layer_index"].nunique() == 3  # incl. the travel-only plane


def test_z_hop_layer_index_is_renumbered(z_hop_part):
    ldf = z_hop_part._layer_df
    depositing = ldf[ldf["is_depositing"]]

    assert sorted(depositing["layer_index"].unique()) == [0, 1]
    assert z_hop_part.n_layers == 2


def test_z_hop_every_layer_is_reachable_and_non_empty(z_hop_part):
    """The bug: one yielded layer was empty and one real layer was lost."""
    layers = list(z_hop_part.generate_layers())

    assert len(layers) == z_hop_part.n_layers == 2
    assert [len(layer.filaments) for layer in layers] == [1, 1]
    # plane 1 was the z-hop; the second layer sits at height 2
    assert [layer.plane_location for layer in layers] == [0.0, 2.0]


def test_z_hop_travel_folds_into_preceding_layer(z_hop_part):
    ldf = z_hop_part._layer_df
    z_hop_rows = ldf[ldf["geometric_layer_index"] == 1]

    assert not z_hop_rows.empty
    assert (z_hop_rows["layer_index"] == 0).all()


@pytest.mark.parametrize(
    "fixture_name, machine, expected_layers",
    [
        ("box_reprap", "desktop", 200),
        ("juggerbot_thermometer", "juggerbot", 25),
    ],
)
def test_every_layer_reachable_on_real_files(
    request, fixture_name, machine, expected_layers
):
    """Regression on production files.

    box_reprap lost its top 2 layers and the Juggerbot thermometer lost 13 of
    25 — deposition sat as high as geometric plane 49 while n_layers was 25, so
    generate_layers() never asked for them.
    """
    part = _part_from_gcode(request.getfixturevalue(fixture_name), machine=machine)
    layers = list(part.generate_layers())

    assert part.n_layers == expected_layers
    assert len(layers) == part.n_layers
    assert all(layer.filaments for layer in layers)
    # more height planes than deposition layers is exactly the condition that broke
    assert part._layer_df["geometric_layer_index"].nunique() > part.n_layers


def test_layer_index_is_dense_and_integral(box_reprap):  # noqa: F811
    part = _part_from_gcode(box_reprap)
    idx = part._layer_df["layer_index"]

    assert np.issubdtype(idx.dtype, np.integer)
    assert sorted(idx.unique()) == list(range(part.n_layers))


def test_layer_times_cover_every_layer_and_preserve_total(box_reprap):  # noqa: F811
    """Folding travel into the preceding layer keeps the time accounting whole."""
    part = _part_from_gcode(box_reprap)
    times = part.layer_times

    assert len(times) == part.n_layers
    assert sum(times.values()) == pytest.approx(part.dataframe["elapsed_time"].sum())


def test_top_layer_reachable_through_layer_range(box_reprap):  # noqa: F811
    """The upper bound of _validate_layer_range now names a real layer."""
    part = _part_from_gcode(box_reprap)
    top = part.n_layers - 1

    layers = list(part.generate_layers((top, part.n_layers)))
    assert len(layers) == 1
    assert layers[0].filaments


## calc_bead_areas / fill_missing_bead_areas


@pytest.fixture
def mixed_bead_area_process_data():
    """One entry of each case calc_bead_areas has to distinguish."""
    return [
        # machine reported the area outright
        AdditiveProcessData(distance=10.0, deposited_volume=50.0, bead_area=16.0),
        # derivable: 20 mm^3 over 10 mm
        AdditiveProcessData(distance=10.0, deposited_volume=20.0),
        # travel: no material
        AdditiveProcessData(distance=10.0, deposited_volume=0.0),
        # retraction: negative volume is not an area
        AdditiveProcessData(distance=10.0, deposited_volume=-5.0),
        # prime/dwell: no distance to spread the volume over
        AdditiveProcessData(distance=0.0, deposited_volume=5.0),
    ]


def test_calc_bead_areas_reports_and_derives(mixed_bead_area_process_data):
    areas = calc_bead_areas(mixed_bead_area_process_data)

    assert areas[0] == pytest.approx(16.0)  # reported value is not recomputed
    assert areas[1] == pytest.approx(2.0)  # 20 / 10
    assert np.isnan(areas[2:]).all()  # travel, retraction, zero distance


def test_calc_bead_areas_is_pure(mixed_bead_area_process_data):
    calc_bead_areas(mixed_bead_area_process_data)
    assert [d.bead_area for d in mixed_bead_area_process_data] == [
        16.0,
        None,
        None,
        None,
        None,
    ]


def test_calc_bead_areas_accepts_arrays_and_operation(mixed_bead_area_process_data):
    from_list = calc_bead_areas(mixed_bead_area_process_data)
    from_arrays = calc_bead_areas(
        ProcessDataArrays.from_process_data_list(mixed_bead_area_process_data)
    )
    from_operation = calc_bead_areas(
        AdditiveOperation(process_data=mixed_bead_area_process_data)
    )

    np.testing.assert_allclose(from_arrays, from_list)
    np.testing.assert_allclose(from_operation, from_list)


def test_calc_bead_areas_empty_input():
    assert calc_bead_areas([]).shape == (0,)
    assert calc_bead_areas(AdditiveOperation()).shape == (0,)


def test_calc_bead_areas_rejects_non_additive_process_data():
    with pytest.raises(TypeError):
        calc_bead_areas([ProcessData(distance=10.0)])


def test_calc_bead_areas_rejects_unsupported_type():
    with pytest.raises(TypeError):
        calc_bead_areas("not process data")


def test_fill_missing_bead_areas(mixed_bead_area_process_data):
    n_filled = fill_missing_bead_areas(mixed_bead_area_process_data)

    assert n_filled == 1
    assert mixed_bead_area_process_data[0].bead_area == 16.0  # untouched
    assert mixed_bead_area_process_data[1].bead_area == pytest.approx(2.0)
    # nothing derivable stays None rather than becoming a meaningless 0.0
    assert [d.bead_area for d in mixed_bead_area_process_data[2:]] == [None] * 3

    # idempotent: a second pass has nothing left to fill
    assert fill_missing_bead_areas(mixed_bead_area_process_data) == 0


def test_fill_missing_bead_areas_refreshes_operation_arrays(
    mixed_bead_area_process_data,
):
    """The cached columnar view must not keep serving pre-fill bead areas."""
    operation = AdditiveOperation(process_data=mixed_bead_area_process_data)
    assert operation.arrays.bead_area[1] is None  # build the cache first

    fill_missing_bead_areas(operation)

    assert operation.arrays.bead_area[1] == pytest.approx(2.0)


def test_fill_missing_bead_areas_rejects_process_data_arrays(
    mixed_bead_area_process_data,
):
    arrays = ProcessDataArrays.from_process_data_list(mixed_bead_area_process_data)
    with pytest.raises(TypeError):
        fill_missing_bead_areas(arrays)


def test_calc_bead_areas_stepper_file(box_reprap):  # noqa: F811
    """End-to-end: a machine that never reports bead area still yields one.

    box_reprap.gcode runs on a StepperExtruder, so every process data entry has
    bead_area None. The derived areas must be self-consistent with the volume
    the emulator computed.
    """
    from gcode_emulator.emulate import registry

    operation = registry.get("desktop")().gcode_file_to_operation(str(box_reprap))
    arrays = operation.arrays
    assert all(area is None for area in arrays.bead_area)

    areas = calc_bead_areas(operation)
    depositing = ~np.isnan(areas)

    assert depositing.sum() > 0
    assert (areas[depositing] > 0).all()
    np.testing.assert_allclose(
        areas[depositing] * arrays.distance[depositing],
        arrays.deposited_volume[depositing],
    )
    # a uniform slicer-generated square: one nominal bead throughout, to within
    # the rounding of the 3-decimal coordinates it was derived from
    assert areas[depositing].std() / areas[depositing].mean() < 1e-6
