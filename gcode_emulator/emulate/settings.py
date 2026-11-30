"""MachineSettings: validated, exportable machine configuration and alias resolution."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from typing import Any

from ..syntax import resolve_flavor

ABS_EXTRUSION = "absolute"
REL_EXTRUSION = "relative"
EXTRUSION_TYPES = (ABS_EXTRUSION, REL_EXTRUSION)

#: Environment variable naming a settings file, applied when no ``settings=``
#: argument is given.
SETTINGS_ENV_VAR = "GCODE_EMULATOR_SETTINGS"

# Legacy and vendor spellings mapped onto canonical fields. Keeping them means a
# slicer config or an existing caller still resolves after the rename.
#
# NOTE: a feed rate is units/min and a kinematic limit is units/s. An alias
# named as a feed converts on the way in; a vendor key that is already units/s
# (Marlin machine_max_feedrate_*) does not, despite its spelling.
ALIASES = {
    "max_feedrate": "max_velocity",
    "max_xy_speed": "max_velocity",
    # NOTE: machine_max_feedrate_e is not read. The planner has no E axis, and
    # collapsing E and X onto max_velocity let whichever resolved last win.
    "machine_max_feedrate_x": "max_velocity_x",
    "machine_max_feedrate_y": "max_velocity_y",
    "machine_max_feedrate_z": "max_velocity_z",
    "default_acceleration": "max_acceleration",
    "machine_max_acceleration_x": "max_acceleration_x",
    "machine_max_acceleration_y": "max_acceleration_y",
    "machine_max_acceleration_z": "max_acceleration_z",
    # NOTE: a slicer states travel_speed in units/s, so it needs no conversion.
    # The feed-rate spellings of the same limit are units/min and do.
    "travel_speed": "travel_velocity",
    "travel_feed_rate": "travel_velocity",
    "traverse_feed_rate": "travel_velocity",
}

# Aliases that name a velocity as a feed rate. They are read as units/min and
# divided by this on the way onto the units/s field they resolve to.
SECONDS_PER_MINUTE = 60.0
ALIAS_DIVISORS = {
    "max_feedrate": SECONDS_PER_MINUTE,
    "travel_feed_rate": SECONDS_PER_MINUTE,
    "traverse_feed_rate": SECONDS_PER_MINUTE,
}

#: Per-axis kinematic limits the motion planner enforces alongside the path limits.
AXIS_LIMIT_FIELDS = (
    "max_velocity_x",
    "max_velocity_y",
    "max_velocity_z",
    "max_acceleration_x",
    "max_acceleration_y",
    "max_acceleration_z",
)


def _convert_alias(key, value):
    """Applies an alias's unit conversion, when it has one.

    Args:
        key (str): The key as the caller spelled it, before alias resolution.
        value: The value the caller supplied.

    Returns:
        The value in the target field's unit, unchanged when the alias needs no
        conversion or the value is not a number.
    """
    divisor = ALIAS_DIVISORS.get(key)
    if divisor is None or value is None:
        return value
    try:
        return float(value) / divisor
    # NOTE: leave a bad value alone so the field's own coercion rejects it and
    # names the field, rather than raising here about a division.
    except (TypeError, ValueError):
        return value


class UnknownSettingError(ValueError):
    """Raised when a settings key is not declared by the machine."""


def _coerce_float(value, field_name):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{field_name} must be a number or None. "
            f"Received {value!r} of type {type(value).__name__}"
        ) from exc


@dataclasses.dataclass(frozen=True)
class MachineSettings:
    """Configuration a machine accepts, declared as fields.

    Subclass this to add machine-specific settings; declaring a field is what
    makes a key legal, documented, and exportable.

    Attributes:
        flavor (str): G-code dialect name resolved through
            :func:`~gcode_emulator.syntax.resolve_flavor`.
        max_velocity (float | None): Path-speed ceiling in units/s. Applied by
            the planner after feed rates are converted, together with any
            per-axis limit. The ``max_feedrate`` alias states the same ceiling
            in units/min and is divided by 60. Defaults to None.
        max_acceleration (float | None): Path acceleration limit in units/s^2.
            Also drives the junction-deviation corner model. Defaults to None.
        max_jerk (float | None): Jerk limit in units/s^3, used only by SCurve
            segments. It has no alias: a firmware "jerk" is usually an
            instantaneous velocity step in units/s, which is a different
            quantity. Defaults to None.
        max_velocity_x (float | None): X-axis velocity limit in units/s. The
            planner caps each segment at the path speed where its X component
            reaches this. Defaults to None, meaning no X limit.
        max_velocity_y (float | None): Y-axis velocity limit in units/s.
            Defaults to None.
        max_velocity_z (float | None): Z-axis velocity limit in units/s.
            Defaults to None.
        max_acceleration_x (float | None): X-axis acceleration limit in
            units/s^2, applied to segment ramps by direction and to corners
            along the change in direction. Defaults to None.
        max_acceleration_y (float | None): Y-axis acceleration limit in
            units/s^2. Defaults to None.
        max_acceleration_z (float | None): Z-axis acceleration limit in
            units/s^2. Defaults to None.
        travel_velocity (float | None): Rapid (G0) velocity in units/s. The
            ``travel_feed_rate`` and ``traverse_feed_rate`` aliases state the
            same limit in units/min and are divided by 60; ``travel_speed`` is
            the slicer spelling and is already units/s. Defaults to None,
            meaning a G0 inherits the modal feed.
        junction_deviation (float | None): Cornering parameter in length units.
            Larger values carry more speed through a corner. Also the largest
            gap between a G2/G3 arc and its planned chords. Defaults to None.
        offset (tuple): Machine origin offset, one entry per location axis of
            the flavor. Padded with zeros to the flavor's axis count.
        extrusion_type (str): Initial E-axis mode, "absolute" or "relative".
            A tool's own state takes over once processing starts.
        units (str): Length unit label. Informational; the library is
            unit-agnostic.
    """

    flavor: str = "default"

    max_velocity: float | None = None
    max_acceleration: float | None = None
    max_jerk: float | None = None

    max_velocity_x: float | None = None
    max_velocity_y: float | None = None
    max_velocity_z: float | None = None
    max_acceleration_x: float | None = None
    max_acceleration_y: float | None = None
    max_acceleration_z: float | None = None

    travel_velocity: float | None = None

    junction_deviation: float | None = None

    offset: tuple = ()
    extrusion_type: str = ABS_EXTRUSION
    units: str = "mm"

    def __post_init__(self):
        object.__setattr__(self, "flavor", str(self.flavor))

        for name in (
            "max_velocity",
            "max_acceleration",
            "max_jerk",
            *AXIS_LIMIT_FIELDS,
        ):
            object.__setattr__(self, name, _coerce_float(getattr(self, name), name))
        for name in ("travel_velocity", "junction_deviation"):
            object.__setattr__(self, name, _coerce_float(getattr(self, name), name))

        extrusion_type = str(self.extrusion_type).strip().lower()
        if extrusion_type not in EXTRUSION_TYPES:
            raise ValueError(
                f"extrusion_type must be one of {EXTRUSION_TYPES}. "
                f"Received {self.extrusion_type!r} of type "
                f"{type(self.extrusion_type).__name__}"
            )
        object.__setattr__(self, "extrusion_type", extrusion_type)

        object.__setattr__(self, "offset", self._padded_offset(self.offset))

    def _padded_offset(self, offset) -> tuple:
        """Pads the offset to one entry per location axis of the flavor."""
        axis_count = len(self.syntax["word_map"]["location"])
        values = [0.0] * axis_count
        for i, value in enumerate(tuple(offset or ())[:axis_count]):
            values[i] = float(value) if value is not None else 0.0
        return tuple(values)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def syntax(self) -> dict:
        """dict: The resolved flavor definition for this machine."""
        return resolve_flavor(self.flavor)

    @classmethod
    def field_names(cls) -> tuple:
        """Returns every settings key this class declares."""
        return tuple(f.name for f in dataclasses.fields(cls))

    @classmethod
    def _aliases(cls) -> dict:
        """Returns the alias spellings this class resolves, mapped to their fields.

        A subclass extends this with its own vendor vocabulary, which keeps a
        machine-specific spelling from resolving on every machine.
        """
        return ALIASES

    @classmethod
    def accepts(cls, key: str) -> bool:
        """Reports whether *key* resolves to a declared field, alias included."""
        return cls._aliases().get(key, key) in cls.field_names()

    def to_dict(self) -> dict:
        """Returns the settings as a plain dict, suitable for JSON."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def replace(self, **changes) -> "MachineSettings":
        """Returns a copy with *changes* applied, resolving aliases.

        Args:
            **changes: Settings keys, canonical or aliased.

        Returns:
            MachineSettings: A new instance of the same class.

        Raises:
            UnknownSettingError: If a key is not declared by this class.
        """
        resolved, unknown = self._resolve(changes)
        if unknown:
            raise UnknownSettingError(self._unknown_message(unknown))
        return dataclasses.replace(self, **resolved)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def _resolve(cls, data: dict) -> tuple[dict, list]:
        """Splits a mapping into canonical known settings and unknown keys."""
        declared = cls.field_names()
        aliases = cls._aliases()
        resolved: dict[str, Any] = {}
        unknown = []
        for key, value in data.items():
            canonical = aliases.get(key, key)
            if canonical in declared:
                resolved[canonical] = _convert_alias(key, value)
            else:
                unknown.append(key)
        return resolved, unknown

    @classmethod
    def _unknown_message(cls, unknown: list) -> str:
        return (
            f"{cls.__name__} does not accept {sorted(unknown)}. "
            f"Accepted settings: {sorted(cls.field_names())}. "
            f"Accepted aliases: {sorted(k for k in cls._aliases() if cls.accepts(k))}. "
            f"Aliases converted on the way in: {sorted(ALIAS_DIVISORS)} "
            f"(stated in units/min, divided by {SECONDS_PER_MINUTE:.0f})"
        )

    @classmethod
    def from_mapping(cls, data: dict, strict: bool = True) -> "MachineSettings":
        """Builds settings from a mapping, resolving aliases.

        Args:
            data (dict): Settings keys, canonical or aliased.
            strict (bool, optional): When True an unknown key raises. When False
                unknown keys are dropped and logged, which is what bulk slicer
                configs need. Defaults to True.

        Returns:
            MachineSettings: An instance of this class.

        Raises:
            UnknownSettingError: If *strict* and a key is not declared.
        """
        resolved, unknown = cls._resolve(dict(data or {}))
        if unknown:
            if strict:
                raise UnknownSettingError(cls._unknown_message(unknown))
            logging.debug(
                "%s ignored %d setting(s) it does not declare: %s",
                cls.__name__,
                len(unknown),
                sorted(unknown),
            )
        return cls(**resolved)

    @classmethod
    def from_file(cls, filepath: str, strict: bool = False) -> "MachineSettings":
        """Builds settings from a configuration file.

        Reads a hand-written ``.json``, a slicer export (``.ini``, ``.config``,
        ``.s2c``, ``.3mf``), or a G-code header, and keeps the keys this class
        declares. A ``machine`` key naming the machine is ignored; the caller
        has already chosen the class.

        Args:
            filepath (str): Path to a configuration file.
            strict (bool, optional): When True an undeclared key raises.
                Defaults to False, because a slicer records far more than any
                machine accepts; what is dropped is logged at DEBUG.

        Returns:
            MachineSettings: An instance of this class.

        Raises:
            ValueError: If the file extension is not a supported format.
            UnknownSettingError: If *strict* and a key is not declared.
        """
        from .config_files import read_config_file

        data = dict(read_config_file(filepath, flavor=cls().flavor))
        data.pop("machine", None)
        return cls.from_mapping(data, strict=strict)

    def to_file(self, filepath: str, machine: str | None = None) -> None:
        """Writes the settings to a JSON file.

        Args:
            filepath (str): Destination path.
            machine (str, optional): Machine name recorded alongside the
                settings, for a human reading the file. Defaults to None.
        """
        data = self.to_dict()
        if machine is not None:
            data = {"machine": machine, **data}
        with open(filepath, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=False)
            handle.write("\n")


def read_settings_file(filepath: str) -> dict:
    """Reads a JSON settings file into a plain mapping.

    Args:
        filepath (str): Path to a JSON settings file.

    Returns:
        dict: The file's keys, with any ``machine`` name removed.
    """
    with open(filepath, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    data.pop("machine", None)
    return data


def infer_settings(filepath: str, flavor: str = "default", file_type: str = "") -> dict:
    """Reads candidate settings out of a slicer config or a G-code header.

    Slicers record far more than a machine accepts, so this returns a plain dict
    for a caller to inspect and narrow. Feed it to
    :meth:`MachineSettings.from_mapping` with ``strict=False`` to keep only the
    keys a machine declares.

    Args:
        filepath (str): A ``.gcode``/``.nc``/``.mpf`` file, or a ``.ini``,
            ``.config``, ``.json``, ``.s2c``, or ``.3mf`` config.
        flavor (str, optional): G-code dialect, which decides how a header is
            parsed. Defaults to "default".
        file_type (str, optional): Forces a format instead of inferring it from
            the extension. Accepts "gcode", "config", "json", "3mf".
            Defaults to "", meaning infer.

    Returns:
        dict: Every key/value pair found, none of them validated.

    Raises:
        ValueError: If the file extension is not recognized.
    """
    from .config_files import read_config_file

    return read_config_file(filepath, flavor=flavor, file_type=file_type)


def settings_from_env(cls: type, strict: bool = True):
    """Loads settings named by :data:`SETTINGS_ENV_VAR`, if it is set.

    Args:
        cls (type): The :class:`MachineSettings` subclass to build.
        strict (bool, optional): See :meth:`MachineSettings.from_mapping`.
            Defaults to True.

    Returns:
        MachineSettings | None: The loaded settings, or None when the variable
        is unset or names a file that cannot be read.
    """
    filepath = os.environ.get(SETTINGS_ENV_VAR)
    if not filepath:
        return None
    try:
        return cls.from_file(filepath, strict=strict)
    except (FileNotFoundError, PermissionError, json.JSONDecodeError) as exc:
        logging.warning(
            "%s=%s could not be read (%s); ignoring it.",
            SETTINGS_ENV_VAR,
            filepath,
            exc,
        )
        return None
