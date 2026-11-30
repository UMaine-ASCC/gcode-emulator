"""First-order part and manufacturing cost estimates.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import ZERO_TOLERANCE
from .emulate.additive_part import AdditivePart

__all__ = [
    "ACTIVITIES",
    "AdditiveCostModel",
    "AdditiveCostEstimate",
    "cost_by_entry",
    "estimate_cost",
]

#: Seconds in an hour. Elapsed time is in seconds throughout the library.
_SECONDS_PER_HOUR = 3600.0

#: Activity of a process-data entry, first match wins: ``purge`` purged;
#: ``deposit`` moved and deposited; ``travel`` moved only; ``other`` retracted
#: or primed in place; ``dwell`` paused.
ACTIVITIES = ("deposit", "travel", "purge", "dwell", "other")


@dataclass(frozen=True)
class AdditiveCostModel:
    """The rates a cost estimate is built from.

    Attributes:
        material_cost_per_mass (float): Currency per ``mass_unit`` of material
            consumed. A price quoted per pound is used by setting
            ``mass_unit="lb"`` and supplying the matching ``mass_conversion``.
        machine_cost_per_hour (float): Currency per hour of machine time.
        fixed_overhead (float): Currency added once to every estimate, for
            recurring costs the hourly rate does not capture. Defaults to 0.0.
        overhead_cost_per_hour (float): Currency per hour of machine time, added
            to ``fixed_overhead``. Use it for burden that scales with how long
            the job occupies the cell. Defaults to 0.0.
        mass_unit (str): Names the unit ``material_cost_per_mass`` is quoted in.
            Carried into the estimate so a number can be read back later.
            Defaults to "kg".
        mass_conversion (float): Multiplies the part's computed mass
            (``volume x density`` in the G-code's own units) to produce
            ``mass_unit``. Defaults to 1.0, which is correct when the bead
            density is expressed so that mass already lands in ``mass_unit``.
    """

    material_cost_per_mass: float
    machine_cost_per_hour: float
    fixed_overhead: float = 0.0
    overhead_cost_per_hour: float = 0.0
    mass_unit: str = "kg"
    mass_conversion: float = 1.0

    def __post_init__(self):
        for name in (
            "material_cost_per_mass",
            "machine_cost_per_hour",
            "fixed_overhead",
            "overhead_cost_per_hour",
            "mass_conversion",
        ):
            value = getattr(self, name)
            if not isinstance(
                value, (int, float, np.integer, np.floating)
            ) or isinstance(value, bool):
                raise TypeError(
                    f"AdditiveCostModel.{name} must be a number. "
                    f"Received {value!r} of type {type(value).__name__}"
                )
            if value < 0:
                raise ValueError(
                    f"AdditiveCostModel.{name} must not be negative. Received {value!r}"
                )


@dataclass(frozen=True)
class AdditiveCostEstimate:
    """A costed part, reported as a breakdown.

    Attributes:
        material_cost (float): Cost of all material consumed, part and waste.
        part_material_cost (float): Cost of the material deposited into the part.
        purged_material_cost (float): Cost of the material purged as waste.
        machine_cost (float): Cost of machine time.
        fixed_overhead (float): The model's fixed overhead, unmodified.
        hourly_overhead (float): Overhead charged against machine time.
        overhead_cost (float): ``fixed_overhead + hourly_overhead``.
        total (float): Material, machine and overhead, summed.
        part_mass (float): Mass deposited into the part, in ``mass_unit``.
        purged_mass (float): Mass purged as waste, in ``mass_unit``.
        material_mass (float): ``part_mass + purged_mass``.
        mass_unit (str): The unit the three masses are expressed in.
        hours (float): Machine time.
        part_volume (float): Deposited volume in the G-code's own length units
            cubed, net of retractions.
        purged_volume (float): Purged volume in the same units.
        density (float): The bead density the masses were computed with.
        hours_by_activity (dict[str, float]): Machine time per activity in
            ``ACTIVITIES``. The values sum to ``hours``, and ``deposit`` is the
            time spent extruding.
    """

    material_cost: float
    part_material_cost: float
    purged_material_cost: float
    machine_cost: float
    fixed_overhead: float
    hourly_overhead: float
    overhead_cost: float
    total: float
    part_mass: float
    purged_mass: float
    material_mass: float
    mass_unit: str
    hours: float
    part_volume: float
    purged_volume: float
    density: float
    hours_by_activity: dict

    def breakdown(self) -> dict:
        """Returns the cost categories and the total, keyed by name.

        Material is split into what reached the part and what was purged, so the
        four categories sum to the total.

        Returns:
            dict: ``part_material``, ``purged_material``, ``machine``,
                ``overhead``, and ``total``.
        """
        return {
            "part_material": self.part_material_cost,
            "purged_material": self.purged_material_cost,
            "machine": self.machine_cost,
            "overhead": self.overhead_cost,
            "total": self.total,
        }

    def activity_costs(self) -> dict:
        """Returns the cost of machine time spent on each activity.

        Machine cost and hourly overhead both accrue per hour, so each activity
        carries its share of the two. The values sum to
        ``machine_cost + hourly_overhead``.

        Returns:
            dict[str, float]: Currency per activity, keyed as
                ``hours_by_activity``.
        """
        time_cost = self.machine_cost + self.hourly_overhead
        if self.hours <= 0.0:
            return {activity: 0.0 for activity in self.hours_by_activity}
        return {
            activity: float(time_cost * hours / self.hours)
            for activity, hours in self.hours_by_activity.items()
        }

    def __str__(self):
        return (
            f"material {self.material_cost:,.2f} "
            f"({self.material_mass:,.4f} {self.mass_unit}, "
            f"{self.purged_mass:,.4f} purged) + "
            f"machine {self.machine_cost:,.2f} ({self.hours:,.3f} h) + "
            f"overhead {self.overhead_cost:,.2f} = {self.total:,.2f}"
        )


def _check_inputs(part, model, caller: str):
    """Raises unless a part and model can be costed.

    Raises:
        TypeError: If ``part`` is not an ``AdditivePart`` or ``model`` is not a
            ``AdditiveCostModel``.
        ValueError: If the part has no bead, or its operation has no process
            data.
    """
    if not isinstance(part, AdditivePart):
        raise TypeError(
            f"{caller}: part must be an AdditivePart. "
            f"Received {part!r} of type {type(part).__name__}"
        )
    if not isinstance(model, AdditiveCostModel):
        raise TypeError(
            f"{caller}: model must be an AdditiveCostModel. "
            f"Received {model!r} of type {type(model).__name__}"
        )
    if part.bead is None:
        raise ValueError(
            f"{caller}: the part has no bead, so material has no density to "
            "be weighed with. Build the part with a Bead carrying a density."
        )
    operation = part.operation
    if operation is None or not operation.process_data:
        raise ValueError(
            f"{caller}: the part's operation carries no process data, so "
            "no material was emulated. Process the operation with a machine first."
        )


def _entries(part: AdditivePart) -> dict:
    """Reads the per-entry quantities costing needs from a part's process data.

    Returns:
        dict[str, np.ndarray]: ``seconds``, ``deposited`` and ``purged`` volume
            (NaN where not reported), and ``activity`` (None where an entry
            took no time and moved nothing).
    """
    arrays = part.operation.arrays
    seconds = np.nan_to_num(np.asarray(arrays.elapsed_time, dtype=float), nan=0.0)
    distance = np.nan_to_num(np.asarray(arrays.distance, dtype=float), nan=0.0)
    deposited = np.asarray(arrays.deposited_volume, dtype=float)
    purged = np.asarray(arrays.purged_volume, dtype=float)

    moved = distance > ZERO_TOLERANCE
    net_deposit = np.nan_to_num(deposited, nan=0.0)
    activity = np.select(
        [
            np.nan_to_num(purged, nan=0.0) > 0.0,
            moved & (net_deposit > 0.0),
            moved,
            net_deposit != 0.0,
            seconds > 0.0,
        ],
        ["purge", "deposit", "travel", "other", "dwell"],
        default="",
    ).astype(object)
    activity[activity == ""] = None
    return {
        "seconds": seconds,
        "deposited": deposited,
        "purged": purged,
        "activity": activity,
    }


def estimate_cost(part: AdditivePart, model: AdditiveCostModel) -> AdditiveCostEstimate:
    """Estimates what a part costs in material, machine time and overhead.

    NOTE: this is a first-order estimate. It does not model scrap from failed
    builds, support material removal, post-processing, setup labor, etc.

    Args:
        part (AdditivePart): A part whose operation has been processed by a
            machine. Its ``bead.density`` supplies the density.
        model (AdditiveCostModel): The rates to apply.

    Returns:
        AdditiveCostEstimate: The breakdown, with every input carried alongside it.

    Raises:
        TypeError: If ``part`` is not an ``AdditivePart`` or ``model`` is not a
            ``AdditiveCostModel``.
        ValueError: If the part has no bead, or its operation has no process
            data.

    Examples:
        >>> import gcode_emulator as gr
        >>> from gcode_emulator.costing import AdditiveCostModel, estimate_cost
        >>>
        >>> bead = gr.emulate.additive_part.Bead(width=8.0, height=2.0, density=1.2e-6)
        >>> part = gr.gcode_to_additive_part('part.gcode', bead, machine='cincinnati')
        >>> model = AdditiveCostModel(
        ...     material_cost_per_mass=4.50,   # currency per kg
        ...     machine_cost_per_hour=95.0,
        ...     fixed_overhead=250.0,
        ... )
        >>> estimate = estimate_cost(part, model)
        >>> estimate.breakdown()['total']
    """
    _check_inputs(part, model, "estimate_cost")
    entries = _entries(part)
    # Deposition is summed net of retractions: retracted material is extruded again.
    part_volume = float(np.nansum(entries["deposited"]))
    purged_volume = float(np.nansum(entries["purged"]))
    hours_by_activity = {
        activity: float(entries["seconds"][entries["activity"] == activity].sum())
        / _SECONDS_PER_HOUR
        for activity in ACTIVITIES
    }

    density = part.bead.density
    scale = model.mass_conversion
    part_mass = part_volume * density * scale
    purged_mass = purged_volume * density * scale
    material_mass = part_mass + purged_mass

    hours = part.operation.get_total_elapsed_time() / _SECONDS_PER_HOUR

    part_material_cost = part_mass * model.material_cost_per_mass
    purged_material_cost = purged_mass * model.material_cost_per_mass
    material_cost = part_material_cost + purged_material_cost
    machine_cost = hours * model.machine_cost_per_hour
    hourly_overhead = hours * model.overhead_cost_per_hour
    overhead_cost = model.fixed_overhead + hourly_overhead

    return AdditiveCostEstimate(
        material_cost=material_cost,
        part_material_cost=part_material_cost,
        purged_material_cost=purged_material_cost,
        machine_cost=machine_cost,
        fixed_overhead=model.fixed_overhead,
        hourly_overhead=hourly_overhead,
        overhead_cost=overhead_cost,
        total=material_cost + machine_cost + overhead_cost,
        part_mass=part_mass,
        purged_mass=purged_mass,
        material_mass=material_mass,
        mass_unit=model.mass_unit,
        hours=hours,
        part_volume=part_volume,
        purged_volume=purged_volume,
        density=density,
        hours_by_activity=hours_by_activity,
    )


def cost_by_entry(part: AdditivePart, model: AdditiveCostModel) -> pd.DataFrame:
    """Costs every process-data entry of a part on its own.

    Grouping is left to the caller. Entry totals plus ``model.fixed_overhead``
    equal ``estimate_cost(part, model).total``. A layer change counts toward the
    layer it arrives at.

    Args:
        part (AdditivePart): A part whose operation has been processed by a
            machine. Its ``bead.density`` supplies the density.
        model (AdditiveCostModel): The rates to apply.

    Returns:
        pd.DataFrame: One row per process-data entry, in order, with columns
            ``layer_index``, ``activity`` (see ``ACTIVITIES``; None where the
            entry took no time and moved nothing), ``hours``, ``machine_cost``,
            ``overhead_cost`` (hourly overhead only), ``part_material_cost``,
            ``purged_material_cost``, and ``total``. Material costs are NaN where
            an entry moved no material. A retraction carries a negative part
            material cost, because the material is extruded again later.

    Raises:
        TypeError: If ``part`` is not an ``AdditivePart`` or ``model`` is not a
            ``AdditiveCostModel``.
        ValueError: If the part has no bead, or its operation has no process
            data.

    Examples:
        >>> entries = gr.cost_by_entry(part, model)
        >>> entries.groupby("layer_index")["total"].sum()
        >>> entries.groupby("activity")["hours"].sum()
    """
    _check_inputs(part, model, "cost_by_entry")
    entries = _entries(part)
    count = len(entries["seconds"])
    hours = entries["seconds"] / _SECONDS_PER_HOUR
    cost_per_volume = (
        part.bead.density * model.mass_conversion * model.material_cost_per_mass
    )

    deposited = entries["deposited"]
    purged = entries["purged"]
    part_material = np.where(
        np.nan_to_num(deposited, nan=0.0) != 0.0, deposited * cost_per_volume, np.nan
    )
    purged_material = np.where(
        np.nan_to_num(purged, nan=0.0) > 0.0, purged * cost_per_volume, np.nan
    )
    machine = hours * model.machine_cost_per_hour
    overhead = hours * model.overhead_cost_per_hour

    return pd.DataFrame(
        {
            "layer_index": _entry_layer_index(part, count),
            "activity": entries["activity"],
            "hours": hours,
            "machine_cost": machine,
            "overhead_cost": overhead,
            "part_material_cost": part_material,
            "purged_material_cost": purged_material,
            "total": machine
            + overhead
            + np.nan_to_num(part_material, nan=0.0)
            + np.nan_to_num(purged_material, nan=0.0),
        },
        index=pd.RangeIndex(count, name="entry"),
    )


def _entry_layer_index(part: AdditivePart, count: int) -> np.ndarray:
    """Returns each entry's layer index, NaN where the part assigned none."""
    # NOTE: AdditivePart keeps its per-entry layer frame private by design; the
    # index is published here as a cost column instead of on AdditivePart.
    layer_df = part._layer_df  # pylint: disable=protected-access
    if layer_df is None or "cmd_index" not in layer_df:
        return np.full(count, np.nan)
    by_entry = layer_df.set_index("cmd_index")["layer_index"]
    return by_entry.reindex(range(count)).to_numpy(dtype=float)
