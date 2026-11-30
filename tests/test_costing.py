import dataclasses

import numpy as np
import pytest

import gcode_emulator as gr
from gcode_emulator.costing import (
    ACTIVITIES,
    AdditiveCostModel,
    AdditiveCostEstimate,
    cost_by_entry,
    estimate_cost,
)
from gcode_emulator.emulate.additive_part import AdditivePart, Bead
from gcode_emulator.emulate.machines import CincinnatiBAAM, DesktopAM
from gcode_emulator.emulate.operations import AdditiveOperation

from .fixtures import baam_purge_fragment, marlin_one_layer_square  # noqa: F401


def _part_from(path, machine=None, density=1.0):
    machine = machine or DesktopAM()
    operation = machine.gcode_file_to_operation(str(path), AdditiveOperation)
    return AdditivePart.from_operation(operation, Bead(density=density), (0, 0, 1))


def _summed_volumes(part):
    """The volumes the estimate should have billed, totalled independently."""
    arrays = part.operation.arrays
    deposited = np.nan_to_num(np.asarray(arrays.deposited_volume, dtype=float))
    purged = np.nan_to_num(np.asarray(arrays.purged_volume, dtype=float))
    return float(deposited.sum()), float(purged.sum())


# ---------------------------------------------------------------------------
# The three cost categories
# ---------------------------------------------------------------------------


def test_each_cost_category_is_the_product_of_its_rate(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square, density=2.5)
    model = AdditiveCostModel(
        material_cost_per_mass=4.0,
        machine_cost_per_hour=60.0,
        fixed_overhead=100.0,
    )

    estimate = estimate_cost(part, model)
    deposited, purged = _summed_volumes(part)

    assert estimate.material_mass == pytest.approx((deposited + purged) * 2.5)
    assert estimate.material_cost == pytest.approx(estimate.material_mass * 4.0)
    assert estimate.hours == pytest.approx(
        part.operation.get_total_elapsed_time() / 3600.0
    )
    assert estimate.machine_cost == pytest.approx(estimate.hours * 60.0)
    assert estimate.fixed_overhead == 100.0
    assert estimate.total == pytest.approx(
        estimate.material_cost + estimate.machine_cost + 100.0
    )


def test_breakdown_reports_every_category(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    estimate = estimate_cost(
        part,
        AdditiveCostModel(
            material_cost_per_mass=1.0, machine_cost_per_hour=1.0, fixed_overhead=7.0
        ),
    )

    breakdown = estimate.breakdown()

    assert set(breakdown) == {
        "part_material",
        "purged_material",
        "machine",
        "overhead",
        "total",
    }
    assert breakdown["overhead"] == 7.0
    assert breakdown["total"] == pytest.approx(estimate.total)
    categories = sum(v for k, v in breakdown.items() if k != "total")
    assert categories == pytest.approx(estimate.total)


def test_overhead_can_be_charged_against_machine_time(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    estimate = estimate_cost(
        part,
        AdditiveCostModel(
            material_cost_per_mass=0.0,
            machine_cost_per_hour=0.0,
            overhead_cost_per_hour=120.0,
        ),
    )

    assert estimate.fixed_overhead == 0.0
    assert estimate.hourly_overhead == pytest.approx(estimate.hours * 120.0)
    assert estimate.overhead_cost == pytest.approx(estimate.hourly_overhead)
    assert estimate.total == pytest.approx(estimate.hourly_overhead)


def test_fixed_and_hourly_overhead_add(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    estimate = estimate_cost(
        part,
        AdditiveCostModel(
            material_cost_per_mass=0.0,
            machine_cost_per_hour=0.0,
            fixed_overhead=200.0,
            overhead_cost_per_hour=150.0,
        ),
    )

    assert estimate.overhead_cost == pytest.approx(200.0 + estimate.hours * 150.0)
    assert estimate.breakdown()["overhead"] == pytest.approx(estimate.overhead_cost)


# ---------------------------------------------------------------------------
# Material accounting
# ---------------------------------------------------------------------------


def test_purged_material_is_billed_and_reported_apart_from_the_part(
    baam_purge_fragment,  # noqa: F811
):
    """Purge is waste the shop still pays for, so it is billed but not part mass.

    The screw runs 1 rev/min at 1.0 units^3/rev for 30 s, so the purge is
    0.5 units^3 of material that never reaches the part.
    """
    part = _part_from(baam_purge_fragment, machine=CincinnatiBAAM(), density=2.0)
    estimate = estimate_cost(
        part, AdditiveCostModel(material_cost_per_mass=10.0, machine_cost_per_hour=0.0)
    )

    assert estimate.purged_volume == pytest.approx(0.5)
    assert estimate.purged_mass == pytest.approx(1.0)
    assert estimate.part_mass > 0
    assert estimate.material_mass == pytest.approx(
        estimate.part_mass + estimate.purged_mass
    )
    assert estimate.material_cost == pytest.approx(estimate.material_mass * 10.0)
    assert estimate.purged_material_cost == pytest.approx(1.0 * 10.0)
    assert estimate.part_material_cost == pytest.approx(estimate.part_mass * 10.0)
    assert estimate.breakdown()["purged_material"] == pytest.approx(10.0)


def test_retracted_filament_is_not_billed_twice(marlin_one_layer_square):
    """Deposition is summed net: retracted filament is extruded again later."""
    part = _part_from(marlin_one_layer_square)
    arrays = np.nan_to_num(
        np.asarray(part.operation.arrays.deposited_volume, dtype=float)
    )
    estimate = estimate_cost(
        part, AdditiveCostModel(material_cost_per_mass=1.0, machine_cost_per_hour=0.0)
    )

    assert estimate.part_volume == pytest.approx(arrays.sum())
    assert estimate.part_volume <= arrays[arrays > 0].sum()


def test_mass_conversion_scales_material_but_not_machine_time(
    marlin_one_layer_square,
):
    """The library cannot know what volume x density produced, so it is declared."""
    part = _part_from(marlin_one_layer_square, density=1.0)
    rates = dict(material_cost_per_mass=3.0, machine_cost_per_hour=30.0)

    unscaled = estimate_cost(part, AdditiveCostModel(**rates))
    scaled = estimate_cost(part, AdditiveCostModel(**rates, mass_conversion=0.001))

    assert scaled.material_mass == pytest.approx(unscaled.material_mass * 0.001)
    assert scaled.material_cost == pytest.approx(unscaled.material_cost * 0.001)
    assert scaled.machine_cost == pytest.approx(unscaled.machine_cost)


def test_mass_unit_is_carried_into_the_estimate(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    estimate = estimate_cost(
        part,
        AdditiveCostModel(
            material_cost_per_mass=1.0, machine_cost_per_hour=1.0, mass_unit="lb"
        ),
    )

    assert estimate.mass_unit == "lb"
    assert "lb" in str(estimate)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_estimate_cost_rejects_a_non_part():
    with pytest.raises(TypeError, match="must be an AdditivePart"):
        estimate_cost("not a part", AdditiveCostModel(1.0, 1.0))


def test_estimate_cost_rejects_a_non_model(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    with pytest.raises(TypeError, match="must be an AdditiveCostModel"):
        estimate_cost(part, {"material_cost_per_mass": 1.0})


def test_estimate_cost_requires_a_bead_to_weigh_the_material(
    marlin_one_layer_square,
):
    part = _part_from(marlin_one_layer_square)
    part.bead = None

    with pytest.raises(ValueError, match="no bead"):
        estimate_cost(part, AdditiveCostModel(1.0, 1.0))


@pytest.mark.parametrize(
    "field",
    [
        "material_cost_per_mass",
        "machine_cost_per_hour",
        "fixed_overhead",
        "overhead_cost_per_hour",
    ],
)
def test_cost_model_rejects_a_negative_rate(field):
    with pytest.raises(ValueError, match="must not be negative"):
        AdditiveCostModel(
            **{"material_cost_per_mass": 1.0, "machine_cost_per_hour": 1.0, field: -1.0}
        )


def test_cost_model_rejects_a_non_numeric_rate():
    with pytest.raises(TypeError, match="must be a number"):
        AdditiveCostModel(material_cost_per_mass="4.50", machine_cost_per_hour=1.0)


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_costing_is_reachable_from_the_package_root(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    estimate = gr.estimate_cost(
        part,
        gr.AdditiveCostModel(material_cost_per_mass=1.0, machine_cost_per_hour=1.0),
    )

    assert isinstance(estimate, AdditiveCostEstimate)
    for name in (
        "AdditiveCostModel",
        "AdditiveCostEstimate",
        "estimate_cost",
        "costing",
    ):
        assert name in gr.__all__


# ---------------------------------------------------------------------------
# Time by activity
# ---------------------------------------------------------------------------


def _write(tmp_path, *lines):
    path = tmp_path / "activities.gcode"
    path.write_text("\n".join(lines) + "\n")
    return path


def _stationary_steps_file(tmp_path):
    """A deposit, a stationary retraction, a 2 s dwell, a re-prime, and a travel."""
    return _write(
        tmp_path,
        "G90",
        "M83",
        "G1 X0 Y0 Z0.5 F1800",
        "G1 X10 Y0 E1 F600",
        "G1 E-0.5 F1800",
        "G4 P2000",
        "G1 E0.5 F1800",
        "G1 X20 Y0 F3000",
    )


def _rates(**overrides):
    rates = dict(
        material_cost_per_mass=10.0,
        machine_cost_per_hour=60.0,
        overhead_cost_per_hour=30.0,
        fixed_overhead=5.0,
    )
    rates.update(overrides)
    return AdditiveCostModel(**rates)


def test_activity_hours_sum_to_machine_time(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    estimate = estimate_cost(part, _rates())

    assert tuple(estimate.hours_by_activity) == ACTIVITIES
    assert sum(estimate.hours_by_activity.values()) == pytest.approx(estimate.hours)
    assert estimate.hours_by_activity["deposit"] > 0
    assert estimate.hours_by_activity["travel"] > 0


def test_purge_is_its_own_activity(baam_purge_fragment):  # noqa: F811
    """The M69 purge runs the screw for 30 s without depositing on the part."""
    part = _part_from(baam_purge_fragment, machine=CincinnatiBAAM(), density=2.0)
    hours = estimate_cost(part, _rates()).hours_by_activity

    assert hours["purge"] == pytest.approx(30.0 / 3600.0)
    assert hours["deposit"] > 0
    assert hours["travel"] > 0
    assert hours["dwell"] == 0.0


def test_stationary_steps_are_dwell_or_other(tmp_path):
    part = _part_from(_stationary_steps_file(tmp_path))
    entries = cost_by_entry(part, _rates())

    assert list(entries["activity"]) == [
        None,
        None,
        "travel",
        "deposit",
        "other",
        "dwell",
        "other",
        "travel",
    ]
    hours = estimate_cost(part, _rates()).hours_by_activity
    assert hours["dwell"] == pytest.approx(2.0 / 3600.0)


def test_activity_costs_split_time_cost_by_hours(baam_purge_fragment):  # noqa: F811
    part = _part_from(baam_purge_fragment, machine=CincinnatiBAAM(), density=2.0)
    estimate = estimate_cost(part, _rates())
    costs = estimate.activity_costs()

    assert sum(costs.values()) == pytest.approx(
        estimate.machine_cost + estimate.hourly_overhead
    )
    for activity, hours in estimate.hours_by_activity.items():
        assert costs[activity] == pytest.approx(hours * (60.0 + 30.0))


def test_activity_costs_are_zero_without_machine_time(marlin_one_layer_square):
    estimate = estimate_cost(_part_from(marlin_one_layer_square), _rates())
    idle = dataclasses.replace(estimate, hours=0.0)

    assert idle.activity_costs() == {activity: 0.0 for activity in ACTIVITIES}


# ---------------------------------------------------------------------------
# Cost per entry
# ---------------------------------------------------------------------------


def test_entry_totals_plus_fixed_overhead_equal_the_estimate(
    baam_purge_fragment,  # noqa: F811
):
    part = _part_from(baam_purge_fragment, machine=CincinnatiBAAM(), density=2.0)
    entries = cost_by_entry(part, _rates())
    estimate = estimate_cost(part, _rates())

    assert entries["total"].sum() + 5.0 == pytest.approx(estimate.total)
    assert entries["purged_material_cost"].sum() == pytest.approx(
        estimate.purged_material_cost
    )
    assert entries["part_material_cost"].sum() == pytest.approx(
        estimate.part_material_cost
    )


def test_one_row_per_process_data_entry(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    entries = cost_by_entry(part, _rates())

    assert len(entries) == len(part.operation.process_data)
    assert entries.index.name == "entry"
    assert list(entries.columns) == [
        "layer_index",
        "activity",
        "hours",
        "machine_cost",
        "overhead_cost",
        "part_material_cost",
        "purged_material_cost",
        "total",
    ]


def test_material_cost_is_nan_where_no_material_moved(tmp_path):
    """A retraction is a negative cost: the material is extruded again later."""
    part = _part_from(_stationary_steps_file(tmp_path))
    material = cost_by_entry(part, _rates())["part_material_cost"]

    assert material[3] == pytest.approx(10.0)
    assert material[4] == pytest.approx(-5.0)
    assert np.isnan(material[5])
    assert np.isnan(material[7])


def test_a_layer_change_counts_toward_the_layer_it_arrives_at(tmp_path):
    path = _write(
        tmp_path,
        "G90",
        "M83",
        "G1 X0 Y0 Z0.5 F1800",
        "G1 X10 Y0 E1 F600",
        "G1 Z1.0 F600",
        "G1 X0 Y0 E1 F600",
    )
    entries = cost_by_entry(_part_from(path), _rates())

    assert list(entries["layer_index"].iloc[3:]) == [0, 1, 1]
    by_layer = entries.groupby("layer_index")["hours"].sum()
    assert by_layer.sum() == pytest.approx(entries["hours"].sum())


def test_cost_by_entry_rejects_a_non_part():
    with pytest.raises(TypeError, match="cost_by_entry: part must be an AdditivePart"):
        cost_by_entry("not a part", AdditiveCostModel(1.0, 1.0))


def test_cost_by_entry_rejects_a_non_model(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    with pytest.raises(TypeError, match="must be an AdditiveCostModel"):
        cost_by_entry(part, {"material_cost_per_mass": 1.0})


def test_cost_by_entry_requires_a_bead(marlin_one_layer_square):
    part = _part_from(marlin_one_layer_square)
    part.bead = None
    with pytest.raises(ValueError, match="no bead"):
        cost_by_entry(part, AdditiveCostModel(1.0, 1.0))


def test_cost_by_entry_is_reachable_from_the_package_root():
    assert "cost_by_entry" in gr.__all__
    assert gr.cost_by_entry is cost_by_entry
