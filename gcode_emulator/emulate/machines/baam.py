import dataclasses
import logging

import numpy as np
from copy import copy

from ...constants import ZERO_TOLERANCE
from ..motion import MotionProfile
from ..machine import Machine
from ..extruders import ScrewExtruder, ScrewSettings
from ..operations import AdditiveProcessData, AdditiveOperation, ProcessDataArrays
from ..registry import register
from ..commands import (
    Move,
    Config,
    Purge,
)


class BAAMMotionProfile(MotionProfile):
    """Plans BAAM toolhead moves and independent W-table moves."""

    def __init__(
        self,
        max_jerk=None,
        max_acceleration=None,
        max_velocity=None,
        max_velocity_z=None,
        max_velocity_w=None,
        traverse_feed_rate=None,
        junction_deviation=0.05,
    ):
        """Velocity planner for the BAAM's X/Y/Z toolhead and W table.

        Args:
            max_jerk (float, optional): Jerk limit (units/s^3). Defaults to None.
            max_acceleration (float, optional): Acceleration limit (units/s^2).
                Defaults to None.
            max_velocity (float, optional): X/Y ceiling (units/s). Defaults to None.
            max_velocity_z (float, optional): Z-axis toolhead ceiling (units/s).
                Defaults to None.
            max_velocity_w (float, optional): W-table ceiling (units/s). Applies
                only to table moves, never to Z-axis moves. Defaults to None.
            traverse_feed_rate (float, optional): Rapid (G0) feed rate in
                units/min, matching the F word. When None, a G0 runs at whatever
                feed rate is modally in effect. Defaults to None.
            junction_deviation (float, optional): Corner-rounding tolerance in
                length units. Defaults to 0.05.
        """
        super().__init__(
            max_jerk=max_jerk,
            max_acceleration=max_acceleration,
            max_velocity=max_velocity,
            junction_deviation=junction_deviation,
        )
        self.max_velocity_z = max_velocity_z
        self.max_velocity_w = max_velocity_w
        self.traverse_feed_rate = traverse_feed_rate

    def _axis_limits(self, quantity):
        # NOTE: the BAAM holds only pure vertical moves to max_velocity_z (Rule 2
        # below), so the base planner's per-segment Z velocity cap is withheld.
        limits = super()._axis_limits(quantity)
        if quantity == "max_velocity":
            return limits[:2] + (None,)
        return limits

    def _apply_machine_constraints(
        self,
        initial_positions,
        final_positions,
        target_velocities,
        junction_velocities,
    ):
        """Enforce BAAM-specific motion rules before the two-pass planner runs.

        Rule 1 — Stop before vertical (Z-only) moves: layer changes require the
        machine to come to a full stop. Setting the junction velocity to zero at
        the boundary before a vertical segment lets the backward pass propagate
        the required deceleration through the full approach.

        Rule 2 — Cap speed on vertical moves: a pure vertical segment is always
        a Z-axis toolhead move, so ``max_velocity_z`` limits it. W-table moves
        show no XYZ displacement here.
        """
        dxyz = final_positions - initial_positions
        is_vertical = (
            (np.abs(dxyz[:, 0]) < ZERO_TOLERANCE)
            & (np.abs(dxyz[:, 1]) < ZERO_TOLERANCE)
            & (np.abs(dxyz[:, 2]) > ZERO_TOLERANCE)
        )

        if not np.any(is_vertical):
            return target_velocities, junction_velocities

        target_velocities = target_velocities.copy()
        junction_velocities = junction_velocities.copy()

        vertical_limit = self.max_velocity_z or self.max_velocity

        for idx in np.where(is_vertical)[0]:
            if vertical_limit is not None:
                target_velocities[idx] = min(target_velocities[idx], vertical_limit)
            # Force a full stop at both ends of every vertical segment so the
            # backward pass propagates deceleration through the whole approach.
            if idx > 0:
                junction_velocities[idx - 1] = 0.0
            junction_velocities[idx] = 0.0

        return target_velocities, junction_velocities


@dataclasses.dataclass(frozen=True)
class BAAMSettings(ScrewSettings):
    """Settings a Cincinnati BAAM accepts.

    Attributes:
        max_velocity_z (float | None): Z-axis toolhead velocity limit in
            units/s, applied to pure vertical moves only. Defaults to None.
        max_velocity_w (float | None): W-axis build-table velocity limit in
            units/s. Defaults to None.
        purge_location (tuple | None): Off-part point an M69 purges at, as
            (x, y, z). The control holds this, so no G-code states it.
            Defaults to None.
        purge_x (float | None): X of the purge point, when given per axis.
        purge_y (float | None): Y of the purge point, when given per axis.
        purge_z (float | None): Z of the purge point, when given per axis.
    """

    flavor: str = "cincinnati"
    max_velocity_z: float | None = None
    max_velocity_w: float | None = None
    purge_location: tuple | None = None
    purge_x: float | None = None
    purge_y: float | None = None
    purge_z: float | None = None

    @classmethod
    def _aliases(cls) -> dict:
        """Adds the BAAM's own slicer spellings to the shared aliases."""
        return {
            **super()._aliases(),
            "z_speed": "max_velocity_z",
            "w_table_speed": "max_velocity_w",
        }


@register("cincinnati", aliases=["baam", "cincinnatibaam"])
class CincinnatiBAAM(Machine):
    """
    An emulation environment for a Cincinnati BAAM (Big Area Additive Manufacturing)
    machine.

    This class extends the generic Machine to include BAAM-specific behaviors:

    1.  **4-Axis Coordinate System (X, Y, Z, W):** It handles the W-axis,
        which acts as a dynamic Z-offset for the build plate. The final Z
        position is calculated as ``Z_command - W_command``.
    2.  **Custom M-Codes:** It processes BAAM-specific G-code commands for
        extruder control (M3/M5), parking (M68), etc.
    """

    settings_type = BAAMSettings

    def __init__(self, **options):
        self._purge_location = None
        super().__init__(
            **options,
        )
        self.tools = [ScrewExtruder()]
        self.tools[0].on = False

        self._last_w = self._initial_w()

        self._warned_unlocated_purge = False
        self._warned_untimed_w_move = False

        # NOTE: junction_deviation defaults higher than the planner's; assigning
        # the profile re-pushes settings, so a configured value still wins.
        self.motion_profile = BAAMMotionProfile(junction_deviation=0.5)

        self.process_command_helpers = (
            self._config,
            self._move,
            self._apply_traverse_speed,
            self._dwell,
        )

    def _apply_traverse_speed(
        self, command: Move, process_data: AdditiveProcessData
    ) -> AdditiveProcessData:
        """Runs G0 rapids at the machine's traverse rate rather than the modal feed.

        A G0 often carries no F word, so the rapid otherwise inherits the last
        print feed. No-op unless ``travel_speed`` is set. Its own helper because
        ``_process_commands_batch`` filters out base-helper overrides.

        Args:
            command (Move): The command being processed.
            process_data (AdditiveProcessData): Data for this command.

        Returns:
            AdditiveProcessData: Updated with the traverse feed rate on a G0.
        """
        traverse_feed_rate = self.motion_profile.traverse_feed_rate
        if (
            traverse_feed_rate is not None
            and isinstance(command, Move)
            and getattr(command, "G", None) == 0
        ):
            process_data.feed_rate = traverse_feed_rate
        return process_data

    def apply_option_limits(self):
        """Pushes settings onto the profile, including the BAAM axis limits.

        Returns:
            dict: The base limits applied, keyed 'velocity', 'acceleration',
            'jerk'.
        """
        limits = super().apply_option_limits()
        if self._settings is not None:
            # Derived state, not a constructor snapshot: reassigning settings
            # must move the purge point with them.
            self._purge_location = self._configured_purge_location(self._settings)
        profile = self._motion_profile
        # Only a BAAM profile carries per-axis limits, and the base profile is
        # still in place while super().__init__ runs.
        if self._settings is None or not isinstance(profile, BAAMMotionProfile):
            return limits
        if self._settings.max_velocity_z is not None:
            profile.max_velocity_z = self._settings.max_velocity_z
        if self._settings.max_velocity_w is not None:
            profile.max_velocity_w = self._settings.max_velocity_w
        return limits

    def _initial_w(self):
        offset = self.settings.offset
        return offset[3] if offset and len(offset) > 3 else 0.0

    @staticmethod
    def _configured_purge_location(settings):
        """Resolves the purge point from settings, or None when not configured.

        NOTE: an M69 sends the head off the part, but the destination is a
        machine setting absent from the G-code. Accepts ``purge_location`` or
        ``purge_x`` / ``purge_y`` / ``purge_z``.

        Args:
            settings (BAAMSettings): The machine's resolved settings.

        Returns:
            tuple[float, float, float] | None: The purge point, or None.
        """
        location = settings.purge_location
        if location is None:
            axes = [getattr(settings, f"purge_{axis}") for axis in ("x", "y", "z")]
            if all(value is None for value in axes):
                return None
            location = [0.0 if value is None else value for value in axes]

        if len(location) != 3:
            raise ValueError(
                f"CincinnatiBAAM purge_location must have 3 components (x, y, z). "
                f"Received {location!r} of length {len(location)}."
            )
        return tuple(float(value) for value in location)

    @property
    def purge_location(self):
        """tuple | None: Where an M69 sends the head, or None if not configured."""
        return self._purge_location

    def _purge(
        self, command: Purge, process_data: AdditiveProcessData
    ) -> AdditiveProcessData:
        """Sends the head to the purge point, when one is configured.

        The planner times the travel like any other move, at the command's own
        feed rate. Pass 3 of ``process_operation`` then adds the stationary dwell.

        Args:
            command (Purge): The M69 purge command.
            process_data (AdditiveProcessData): Data for this command.

        Returns:
            AdditiveProcessData: Updated with the purge location when configured.
        """
        if self._purge_location is None:
            if not self._warned_unlocated_purge:
                logging.warning(
                    "CincinnatiBAAM: M69 purge encountered with no purge location "
                    "configured. The purge dwell is timed, but the travel to and "
                    "from the purge point is not, and the head is treated as "
                    "stationary. Pass purge_location=(x, y, z) (or purge_x/y/z) "
                    "to model it."
                )
                self._warned_unlocated_purge = True
            return process_data

        process_data.location = self._purge_location
        if command.feed_rate is not None:
            process_data.feed_rate = command.feed_rate
        return process_data

    @staticmethod
    def _configured_purge_location(settings):
        """Resolves the purge point from settings, or None when not configured.

        NOTE: an M69 sends the head off the part, but the destination is a
        machine setting absent from the G-code. Accepts ``purge_location`` or
        ``purge_x`` / ``purge_y`` / ``purge_z``.

        Args:
            settings (BAAMSettings): The machine's resolved settings.

        Returns:
            tuple[float, float, float] | None: The purge point, or None.
        """
        location = settings.purge_location
        if location is None:
            axes = [getattr(settings, f"purge_{axis}") for axis in ("x", "y", "z")]
            if all(value is None for value in axes):
                return None
            location = [0.0 if value is None else value for value in axes]

        if len(location) != 3:
            raise ValueError(
                f"CincinnatiBAAM purge_location must have 3 components (x, y, z). "
                f"Received {location!r} of length {len(location)}."
            )
        return tuple(float(value) for value in location)

    @property
    def purge_location(self):
        """tuple | None: Where an M69 sends the head, or None if not configured."""
        return self._purge_location

    def _purge(
        self, command: Purge, process_data: AdditiveProcessData
    ) -> AdditiveProcessData:
        """Sends the head to the purge point, when one is configured.

        The planner times the travel like any other move, at the command's own
        feed rate. Pass 3 of ``process_operation`` then adds the stationary dwell.

        Args:
            command (Purge): The M69 purge command.
            process_data (AdditiveProcessData): Data for this command.

        Returns:
            AdditiveProcessData: Updated with the purge location when configured.
        """
        if self._purge_location is None:
            if not self._warned_unlocated_purge:
                logging.warning(
                    "CincinnatiBAAM: M69 purge encountered with no purge location "
                    "configured. The purge dwell is timed, but the travel to and "
                    "from the purge point is not, and the head is treated as "
                    "stationary. Pass purge_location=(x, y, z) (or purge_x/y/z) "
                    "to model it."
                )
                self._warned_unlocated_purge = True
            return process_data

        process_data.location = self._purge_location
        if command.feed_rate is not None:
            process_data.feed_rate = command.feed_rate
        return process_data

    def clear_history(self):
        """Clears history and resets BAAM-specific state."""
        super().clear_history()
        self._last_w = self._initial_w()
        if self.tools:
            self.tools[0].on = False

    def _config(
        self, command: Config, process_data: AdditiveProcessData
    ) -> AdditiveProcessData:
        """Processes BAAM-specific M-codes for extruder and machine control."""

        process_data = super()._config(command, process_data)

        if isinstance(command, Purge):
            return self._purge(command, process_data)

        if not isinstance(command, Config):
            return process_data

        tool: ScrewExtruder = self.tools[0]

        # NOTE: THESE ARE SPECIFIC M CODES FOR THE BAAM
        # TODO: Does the BAAM use modal groups? E.g. (M3 S300 M100)
        if command.code == 3:  # Extruder On. EX: M3 S300
            tool.on = True

            # We need to safely pull out the S parameter, that is the RPM control.
            # A Config built via from_words() (as M3 S300 is here) never
            # populates settings — Config opts out of the generic word_map
            # collection that would do it — so S only ever reaches the
            # leftover words, not settings. Checking falsy rather than
            # `is None` covers settings being {} (today) as well as the
            # None it used to be before Config.settings stopped losing it.
            settings = command.to_dict().get("settings")
            if not settings:
                settings = command.to_dict().get("words", {})

            if "S" in settings.keys():
                tool.last_extrusion_rate = float(settings["S"])
                tool.last_deposited_volume = 0.0
                process_data = tool._set_process_data(process_data)

        elif command.code == 5:  # Extruder Off
            tool.on = False
            tool.last_extrusion_rate = 0.0
            tool.last_deposited_volume = 0.0
            process_data = tool._set_process_data(process_data)

        elif command.code == 68:  # Park (M68)
            process_data.location = self.home

        return process_data

    def _dwell(self, command, process_data):
        """Processes Dwell and Purge commands.

        Note: this override is called via the slow ``process_command`` path only.
        ``_process_commands_batch`` inlines dwell logic and never calls this method,
        so the Purge feed_rate assignment below is bypassed in the fast path.  That
        is intentional: BAAM's screw extruder uses RPM × elapsed_time for volume
        (not feed_rate), so the stored feed_rate on a Purge command does not affect
        any downstream calculation.
        """
        process_data = super()._dwell(command, process_data)
        if isinstance(command, Purge):
            process_data.feed_rate = command.feed_rate
        return process_data

    def gcode_file_to_operation(
        self,
        filepath: str,
        operation_type=AdditiveOperation,
        encoding: str | None = None,
    ):
        return super().gcode_file_to_operation(filepath, operation_type, encoding)

    def process_operation(
        self, operation: AdditiveOperation, force=False
    ) -> AdditiveOperation:
        """Fully processes an additive operation, including a second pass for extruder data.

        This method extends the base `Machine`'s processing pipeline to accommodate
        the `ScrewExtruder`'s dependency on accurate time estimates for its
        calculations.

        The process is as follows:

        1.  It first calls `super().process_operation()`, which runs the full
            kinematic simulation and applies the motion profile. This is the
            critical step that calculates and populates the `elapsed_time` for
            each movement command.
        2.  It then performs a second pass, iterating through each command and its
            now time-aware `process_data`. This allows the extruder tool to use
            the `elapsed_time` to accurately calculate `deposited_volume`.

        Args:
            operation (AdditiveOperation): The additive manufacturing operation to process.
            force (bool, optional): If True, re-processes the operation even
                if it has been processed before. Defaults to False.

        Returns:
            AdditiveOperation: The operation with fully populated process data,
                including time-dependent extruder calculations.
        """
        # Pass 1: XYZ motion profile with raw (un-W-corrected) locations.
        # W correction is intentionally deferred to pass 3 so W-only moves
        # (zero XYZ distance) don't appear as vertical toolhead displacements
        # and corrupt elapsed_time.
        operation = super().process_operation(operation, force, skip_tool=True)

        # Pass 2: tool second pass — deposited_volume from elapsed_time.
        # Reset tool state so we replay from the start of the file; otherwise
        # last_extrusion_rate is left at its end-of-pass-1 value and volumes are wrong.
        for tool in self.tools:
            tool.reset_history()
        self.tools[0].on = False  # BAAM starts with extruder off; M3 enables it
        for i, command in enumerate(operation.commands):
            if isinstance(command, Config):
                # Replay _config to update tool state (M3/M5 set RPM and on/off).
                # Save/restore location so M68 park doesn't overwrite pass-1 positions.
                saved_location = operation.process_data[i].location
                operation.process_data[i] = self._config(
                    command, operation.process_data[i]
                )
                operation.process_data[i].location = saved_location
            for tool in self.tools:
                operation.process_data[i] = tool.process_command(
                    command, operation.process_data[i]
                )

        # Pass 3: W-axis location correction + W-axis elapsed_time.
        # Runs after the motion profile so XYZ elapsed_time is already committed.
        # Pure W moves (table movements) get elapsed_time = |ΔW| / w_table_speed.
        # All Move commands get their Z corrected to abs_Z = Z_gcode - W_table.
        # NOTE: no invented fallback. An unknown table speed leaves the W move
        # untimed and warns, rather than guessing at one silently.
        w_speed = (
            self.motion_profile.max_velocity_w
            or self.motion_profile.max_velocity_z
            or self.motion_profile.max_velocity
        )
        last_w = self._initial_w()
        for i, command in enumerate(operation.commands):
            # With a purge location the planner has timed the travel (see
            # _purge) and the dwell is added here. Without one the command never
            # moved, so the batch pass's dwell time already stands.
            if isinstance(command, Purge) and self._purge_location is not None:
                operation.process_data[i].elapsed_time += command.time_s

            if isinstance(command, Move):
                loc = command.location
                w = loc[3] if (len(loc) > 3 and loc[3] is not None) else last_w
                is_pure_w = all(loc[j] is None for j in range(min(3, len(loc))))
                if is_pure_w:
                    if w_speed:
                        operation.process_data[i].elapsed_time = (
                            abs(w - last_w) / w_speed
                        )
                    elif not self._warned_untimed_w_move:
                        logging.warning(
                            "CincinnatiBAAM: W-table move with no w_table_speed, "
                            "z_speed, or max_xy_speed configured. Table moves are "
                            "left untimed. Pass w_table_speed=<units/s> to model "
                            "them."
                        )
                        self._warned_untimed_w_move = True
                x, y, z = operation.process_data[i].location
                operation.process_data[i].location = (x, y, z - float(w))
                last_w = w

        operation._invalidate_arrays()
        return operation
