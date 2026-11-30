import dataclasses
import logging
import math

import pandas as pd

from ..constants import ZERO_TOLERANCE
from .operations import AdditiveProcessData
from .tools import Tool
from .settings import (
    MachineSettings,
    REL_EXTRUSION,
    ABS_EXTRUSION,
    SECONDS_PER_MINUTE,
)
from . import commands


class Extruder(Tool):
    """A generic base class for an additive manufacturing extruder.

    This class provides the core structure for tracking extrusion state, such as
    the last deposited volume and extrusion rate. It is not meant to be used
    directly but should be subclassed to implement a specific physical model
    for a given extrusion technology.

    Attributes:
        last_deposited_volume (float): The volume of material deposited by the
            most recent `commands.Extrude` command.
        last_extrusion_rate (float): The control value for the extrusion rate
            (e.g., RPM, mm/s, volumetric flow) set by the most recent command.
    """

    #: E-axis mode this tool always uses, or None to take the machine's initial
    #: mode. A screw is rate-controlled, so it declares its mode here.
    default_extrusion_type = None

    def __init__(self, settings: MachineSettings = None, options=None):
        """Initializes a new Extruder instance.

        Args:
            settings (MachineSettings, optional): Machine and tool
                configuration. Defaults to None.
            options (MachineSettings, optional): Deprecated alias for
                *settings*. Defaults to None.
        """
        super().__init__(settings=settings, options=options)
        self.last_deposited_volume: float = 0.0  # Most recent deposition volume output
        self.last_extrusion_rate: float = 0.0  # Most recent extrusion rate control
        self.last_bead_area: float = None  # Most recent bead area control/output

        # Defer to settings on init, then to extruder state, which a header
        # M82/M83 sets as the run is processed.
        self._extrusion_type = ABS_EXTRUSION
        self.extrusion_type = self._initial_extrusion_type()

    def reset_history(self):
        super().reset_history()
        self.last_deposited_volume = 0.0
        self.last_extrusion_rate: float = 0.0
        self.last_bead_area = None
        # re-establish the file's default E-axis mode; a header M82/M83 then
        # sets the actual mode as the run is processed
        if self.settings is not None:
            self.extrusion_type = self._initial_extrusion_type()

    def _initial_extrusion_type(self):
        """Returns the E-axis mode to start from.

        Returns:
            str: ``default_extrusion_type`` when the tool declares one, else the
            machine's configured initial mode.
        """
        return self.default_extrusion_type or self.settings.extrusion_type

    @property
    def extrusion_type(self):
        return self._extrusion_type

    @extrusion_type.setter
    def extrusion_type(self, val):
        if not isinstance(val, str):
            raise TypeError(
                f"Invalid extrusion_type: '{type(val).__name__}'. Must be str."
            )
        val_lower = val.lower()
        if val_lower == REL_EXTRUSION.lower():
            clean_value = REL_EXTRUSION
        elif val_lower == ABS_EXTRUSION.lower():
            clean_value = ABS_EXTRUSION
        else:
            raise ValueError(
                f"Invalid extrusion_type: '{val}'. "
                f"Must be '{REL_EXTRUSION}' or '{ABS_EXTRUSION}'."
            )
        self._extrusion_type = clean_value

    @property
    def relative_extrusion(self):
        return self._extrusion_type == REL_EXTRUSION

    @relative_extrusion.setter
    def relative_extrusion(self, val):
        if not isinstance(val, bool):
            raise TypeError(
                f"Invalid relative_extrusion type: '{type(val).__name__}'. Type must be bool"
            )
        self._extrusion_type = REL_EXTRUSION if val else ABS_EXTRUSION

    def process_command(
        self, command: commands.Command, process_data: AdditiveProcessData
    ):
        """Processes a command to update the extruder's state.

        If the command is an `commands.Extrude` command, this method dispatches to the
        appropriate `_calc_*` method to update the tool's state based on the
        extrusion model implemented by the subclass.

        Args:
            command (Command): The command to process.
            process_data (AdditiveProcessData): The data object to populate with
                post-processing information.

        Returns:
            The updated AdditiveProcessData object.
        """

        # Modal E-axis addressing (M82/M83). These arrive in command order, so
        # a header M83 flips the mode before any move is processed. Without
        # this the mode was fixed at construction and relative-E files were
        # deposited as if absolute
        if isinstance(command, commands.RelativeExtrusion):
            self._extrusion_type = REL_EXTRUSION
        elif isinstance(command, commands.AbsoluteExtrusion):
            self._extrusion_type = ABS_EXTRUSION

        if isinstance(command, commands.Extrude):
            # We have two control options from the command:
            # deposited_volume: Controls the amount of material directly, the required tool setting (extrusion_rate) is calculated
            # exrusion_rate_code: Controls the tool extrusion setting directly, the deposited volume is calculated.
            if pd.notna(command.deposited_volume):
                self._calc_last_extrusion_rate(command, process_data)
            elif pd.notna(command.extrusion_rate):
                self._calc_last_deposited_volume(command, process_data)
            else:
                logging.warning(
                    "Extruder: Processing extrude command without extrusion data"
                )

        process_data = super().process_command(command, process_data)
        process_data = self._set_process_data(process_data)
        if not isinstance(command, commands.Extrude) and isinstance(
            process_data, AdditiveProcessData
        ):
            # A command that does not extrude deposits nothing. Without this
            # reset, `last_deposited_volume` from the previous Extrude is
            # carried onto travel/config/comment rows and
            # keeps `is_depositing` True through travels (AdditivePart
            # assumes deposited_volume == 0 during travel). Subclasses that
            # model deposition during non-Extrude commands (ScrewExtruder
            # moves, MasterPrint dwells) re-stamp after this.
            process_data.deposited_volume = 0.0
        return process_data

    def _calc_last_extrusion_rate(
        self, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """(Abstract) Calculates the extrusion rate from a deposited volume.

        This method must be implemented by a subclass to define the physical
        relationship between a desired volume and the required machine control value.
        """
        raise NotImplementedError(
            "Subclasses must implement _calc_last_extrusion_rate."
        )

    def _calc_last_deposited_volume(
        self, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """(Abstract) Calculates the deposited volume from an extrusion rate.

        This method must be implemented by a subclass to define the physical
        relationship between a machine control value and the resulting deposited volume.
        """
        raise NotImplementedError(
            "Subclasses must implement _calc_last_deposited_volume."
        )

    def _set_process_data(self, process_data: AdditiveProcessData):
        """Populates the process_data object with the final state of the extruder."""
        if not isinstance(process_data, AdditiveProcessData):
            return process_data
        process_data.deposited_volume = (
            self.last_deposited_volume
        )  # NOTE: If multiple tools are extruding simultaneously, this will not work!
        process_data.extruder_type = type(self)
        process_data.bead_area = self.last_bead_area
        return process_data


class ScrewModel:
    """(Abstract) Defines the physical calculation interface for a screw extruder.

    This class acts as a strategy for the `ScrewExtruder`,
    separating the physical model (how RPM relates to volume) from the
    extruder's state-holding logic.

    Attributes:
        nozzle_diameter (float): The diameter of the extruder nozzle (in length units).
        displacement (float): The volume of material extruded per full
                revolution of the screw (e.g., in units³/revolution).
        flow_rate_time_base_s (float): The conversion factor (in seconds)
            for the extrusion rate. Defaults to 60.0 to convert RPM
            (units/minute) to the emulator's standard units/second.
    """

    def __init__(self, nozzle_diameter=0, displacement=1.0):
        """Initializes the screw model's physical parameters.

        Args:
            nozzle_diameter (float): The diameter of the extruder nozzle (in length units).
            displacement (float): The volume of material extruded per full
                revolution of the screw (e.g., in units³/revolution).
        """
        self.nozzle_diameter = float(nozzle_diameter)
        self.displacement = float(displacement)
        self.flow_rate_time_base_s = 60.0

    def calc_deposited_volume(
        self, extruder, command: commands.Command, process_data: AdditiveProcessData
    ):
        """Calculates deposited volume from screw RPM and elapsed time.

        Returns:
            (float, float): A tuple of (deposited_volume, extrusion_rate).
        """

        raise NotImplementedError()

    def calc_extrusion_rate(
        self, extruder, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """Calculates the required screw RPM to achieve a target deposited volume.

        Returns:
            (float, float): A tuple of (extrusion_rate, deposited_volume).
        """
        raise NotImplementedError()


class LinearScrewModel(ScrewModel):
    """A linear model for a screw extruder.

    This model assumes a direct, linear relationship between the screw's
    rotational speed (RPM) and the volumetric flow rate:
    `Flow Rate (units³/min) = RPM * displacement`.
    """

    def __init__(self, nozzle_diameter=0, displacement=1.0):
        super().__init__(nozzle_diameter, displacement)

    def calc_deposited_volume(
        self, extruder, command: commands.Command, process_data: AdditiveProcessData
    ):
        """Calculates deposited volume based on RPM and time.

        Uses the formula:
        `Volume = (RPM * displacement / self.flow_rate_time_base_s) * elapsed_time`

        Returns:
            (float, float): A tuple of (deposited_volume, extrusion_rate).
        """
        # For a screw extruder, the extrusion rate code isn't always supplied for every command
        # Sometimes it's set via a configuration command
        extrusion_rate = extruder.last_extrusion_rate

        if isinstance(command, commands.Extrude) and command.extrusion_rate is not None:
            extrusion_rate = command.extrusion_rate

        if not extruder.on:
            return (0.0, extrusion_rate)

        if extrusion_rate is None or self.displacement is None:
            return (0.0, extrusion_rate)

        flow_rate = (
            extrusion_rate * self.displacement
        ) / self.flow_rate_time_base_s  # unit^3/s

        if (
            process_data.elapsed_time == 0.0
            and process_data.distance is not None
            and process_data.distance > 0
        ):
            return (0.0, extrusion_rate)

        return (flow_rate * process_data.elapsed_time, extrusion_rate)

    def calc_extrusion_rate(
        self, extruder, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """Calculates the required screw RPM to achieve a target deposited volume.

        Uses the formula:
        `RPM = (Volume / elapsed_time * self.flow_rate_time_base_s) / displacement`

        Returns:
            (float, float): A tuple of (extrusion_rate, deposited_volume).
        """
        deposited_volume = extruder.last_deposited_volume

        if command.deposited_volume is not None:
            deposited_volume = command.deposited_volume

        if deposited_volume is None:
            return (0.0, deposited_volume)

        # To avoid division by zero, return and don't update the tool's extrusion rate
        if (
            abs(process_data.elapsed_time) < ZERO_TOLERANCE
            or abs(self.displacement) < ZERO_TOLERANCE
        ):
            return (0.0, deposited_volume)

        flow_rate = (
            deposited_volume / process_data.elapsed_time
        ) * 60.0  # convert to RPM
        return (flow_rate / self.displacement, deposited_volume)


class MeltPumpModel(ScrewModel):
    """A special model where the control value directly specifies deposition volume.

    This model assumes the `extrusion_rate` in a command (e.g., 'E100') is a
    direct specification of the *cumulative* volume deposited so far (e.g., 100 mm³).
    The volume deposited for a given move is the delta between the current E value
    and the previous E value: ``deposited_volume = max(E_current - E_last, 0)``.

    Time and displacement are ignored — rate == volume.

    ``calc_deposited_volume`` is the method called for both ``MoveExtrude`` commands
    (explicit E) and plain ``Move`` commands (no E, i.e. implicit extruder off).
    """

    def __init__(self, nozzle_diameter=0, displacement=1.0):
        super().__init__(nozzle_diameter, displacement)

    def calc_deposited_volume(
        self, extruder, command: commands.Command, process_data: AdditiveProcessData
    ):
        """Calculates the deposited volume based on the command's extrusion rate.

        For the MeltPump, the command's extrusion rate is taken directly as the
        deposited volume, as they are equivalent.

        Returns:
            (float, float): A tuple of (deposited_volume, extrusion_rate).
        """
        last_rate = (
            extruder.last_extrusion_rate
            if extruder.last_extrusion_rate is not None
            else 0.0
        )
        extrusion_rate = last_rate
        if isinstance(command, commands.Extrude) and command.extrusion_rate is not None:
            extrusion_rate = command.extrusion_rate

        return (max(extrusion_rate - last_rate, 0.0), extrusion_rate)

    def calc_extrusion_rate(
        self, extruder, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """Calculates the required extrusion rate based on the command's deposited volume.

        For the MeltPumpExtruder, the command's volume is taken directly as the
        required tool extrusion rate, as they are equivalent.

        Returns:
            (float, float): A tuple of (extrusion_rate, deposited_volume).
        """
        deposited_volume = extruder.last_deposited_volume
        if (
            isinstance(command, commands.Extrude)
            and command.deposited_volume is not None
        ):
            deposited_volume = command.deposited_volume

        return (deposited_volume, deposited_volume)


@dataclasses.dataclass(frozen=True)
class ScrewCalibration:
    """Screw speed the controller sets for a designed volumetric flow.

    The controller sets ``RPM = P(q)``, where ``q`` is the bead area times the
    feed speed.

    Attributes:
        coefficients (tuple[float, ...]): Polynomial coefficients of ``P``,
            highest power first, with ``q`` in units³/s and RPM in rev/min.
        material (str): Material the calibration was run with. Informational.
        source (str): Where the coefficients came from. Informational.
    """

    coefficients: tuple
    material: str = ""
    source: str = ""

    def __post_init__(self):
        try:
            coefficients = tuple(float(c) for c in self.coefficients)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"ScrewCalibration coefficients must be a sequence of numbers. "
                f"Received {self.coefficients!r} of type "
                f"{type(self.coefficients).__name__}"
            ) from exc
        if not coefficients or not all(math.isfinite(c) for c in coefficients):
            raise ValueError(
                f"ScrewCalibration coefficients must be non-empty and finite. "
                f"Received {self.coefficients!r}"
            )
        object.__setattr__(self, "coefficients", coefficients)

    def rpm_for_flow(self, flow: float) -> float:
        """Evaluates the calibration polynomial.

        Args:
            flow (float): Designed volumetric flow in units³/s.

        Returns:
            float: Screw speed in RPM. Not bounded below, so a flow under the
                calibrated range can return a value at or below zero.
        """
        rpm = 0.0
        for coefficient in self.coefficients:
            rpm = rpm * flow + coefficient
        return rpm

    def to_dict(self) -> dict:
        """Returns the calibration as a JSON-safe dict."""
        return {
            "coefficients": list(self.coefficients),
            "material": self.material,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScrewCalibration":
        """Builds a calibration from the dict ``to_dict`` returns."""
        return cls(**data)


@dataclasses.dataclass(frozen=True)
class ScrewSettings(MachineSettings):
    """Settings shared by machines whose extruder is a screw.

    Attributes:
        screw_calibration (ScrewCalibration | None): Maps a designed flow to the
            screw speed the controller sets. Accepts a dict, as read from a
            settings file. Defaults to None.
    """

    screw_calibration: ScrewCalibration | None = None

    def __post_init__(self):
        super().__post_init__()
        calibration = self.screw_calibration
        if isinstance(calibration, dict):
            object.__setattr__(
                self, "screw_calibration", ScrewCalibration.from_dict(calibration)
            )
        elif calibration is not None and not isinstance(calibration, ScrewCalibration):
            raise TypeError(
                f"screw_calibration must be a ScrewCalibration, a dict, or None. "
                f"Received {calibration!r} of type {type(calibration).__name__}"
            )

    def to_dict(self) -> dict:
        """Returns the settings as a plain dict, suitable for JSON."""
        data = super().to_dict()
        if self.screw_calibration is not None:
            data["screw_calibration"] = self.screw_calibration.to_dict()
        return data


class ScrewExtruder(Extruder):
    """An extruder controlled by screw RPM, which processes pellets into a bead.

    The `extrusion_rate` control value is interpreted as the screw's rotational
    speed (e.g., in RPM). The deposited volume is calculated based on this speed,
    the tool's displacement factor, and the command's duration.

    Attributes:
        nozzle_diameter (float): The diameter of the extruder nozzle.
        displacement (float): A factor representing the volume of material
            extruded per full revolution of the screw (e.g., in mm^3/revolution).
        last_screw_rpm (float | None): Screw speed recorded on the most recent
            command, in RPM. None when neither the G-code nor a calibration
            states it.
    """

    #: The command extrusion rate specifies screw RPM, never a distance.
    default_extrusion_type = REL_EXTRUSION

    def __init__(
        self,
        settings: MachineSettings = None,
        model: ScrewModel = None,
        options=None,
    ):
        super().__init__(settings=settings, options=options)

        if model is None:
            model = LinearScrewModel()
        elif not isinstance(model, ScrewModel):
            raise TypeError(
                f"ScrewExtruder requires a ScrewModel. Received instance of {type(model).__name__} as model."
            )

        self.model = model
        self.last_screw_rpm = None
        self._warned_out_of_range = False

    def reset_history(self):
        super().reset_history()
        self.last_screw_rpm = None
        self._warned_out_of_range = False

    @property
    def calibration(self):
        """ScrewCalibration | None: The calibration in this tool's settings."""
        return getattr(self.settings, "screw_calibration", None)

    def _commanded_rpm(self):
        """Screw speed the G-code states, or None where it states a flow instead."""
        return self.last_extrusion_rate if self.on else 0.0

    def _commanded_flow(self, process_data: AdditiveProcessData):
        """Volumetric flow the G-code states in units³/s, or None."""
        return None

    def _rpm_for_flow(self, flow: float):
        """Screw speed the calibration sets for a flow, or None outside its range.

        Args:
            flow (float): Designed volumetric flow in units³/s.

        Returns:
            float | None: RPM, or None without a calibration or where the
                polynomial gives a speed at or below zero.
        """
        calibration = self.calibration
        if calibration is None:
            return None
        rpm = calibration.rpm_for_flow(flow)
        if rpm > 0.0:
            return rpm
        # The polynomial extrapolates badly below its calibrated flow.
        if not self._warned_out_of_range:
            logging.warning(
                f"{type(self).__name__}: screw calibration gives {rpm:.4g} RPM for "
                f"a flow of {flow:.4g} units^3/s, outside its calibrated range. "
                f"Screw speed is left unknown."
            )
            self._warned_out_of_range = True
        return None

    def _update_screw_rpm(self, process_data: AdditiveProcessData):
        """Records the stated screw speed, or the calibrated one for a stated flow."""
        rpm = self._commanded_rpm()
        if rpm is None:
            flow = self._commanded_flow(process_data)
            rpm = self._rpm_for_flow(flow) if flow is not None else None
        self.last_screw_rpm = rpm

    def _set_process_data(self, process_data: AdditiveProcessData):
        process_data = super()._set_process_data(process_data)
        if isinstance(process_data, AdditiveProcessData):
            # A stated speed holds on every row, M3 and M5 included; a calibrated
            # one is set per depositing move by _update_screw_rpm.
            stated = self._commanded_rpm()
            if stated is not None:
                self.last_screw_rpm = stated
            process_data.screw_rpm = self.last_screw_rpm
        return process_data

    def process_command(
        self, command: commands.Command, process_data: AdditiveProcessData
    ):

        # A purge runs the screw off the part: material consumed, not deposited.
        # Recorded as waste and kept out of the screw's state, which following
        # travel moves would otherwise deposit from.
        if isinstance(command, commands.Purge):
            process_data = super(Extruder, self).process_command(command, process_data)
            process_data = self._set_process_data(process_data)
            if isinstance(process_data, AdditiveProcessData):
                process_data.deposited_volume = 0.0
                process_data.purged_volume = self._purge_volume(command, process_data)
            return process_data

        # Call super() first so that we can grab the tool orientation logic from the base Tool
        process_data = super().process_command(command, process_data)

        if not isinstance(command, commands.Extrude) and isinstance(
            command, commands.Move
        ):
            # A screw keeps flowing during moves: recompute for this command
            # and re-stamp. Non-Move commands keep the base class's zero —
            # re-stamping unconditionally here used to overwrite it with the
            # stale volume of the previous command.
            self._calc_last_deposited_volume(command, process_data)
            process_data = self._set_process_data(process_data)

        return process_data

    def _purge_volume(
        self, command: commands.Purge, process_data: AdditiveProcessData
    ) -> float:
        """Volume pushed through the nozzle by a purge, as waste.

        Uses the command's own rate and duration, so a purge neither reads nor
        disturbs the screw's running state.

        Args:
            command (commands.Purge): The purge command.
            process_data (AdditiveProcessData): Data for this command.

        Returns:
            float: The purged volume in units^3, 0.0 when the command carries no
                extrusion rate.
        """
        rate = command.extrusion_rate
        if rate is None or self.model.displacement is None:
            return 0.0
        # Purge duration, not elapsed_time: with a purge location configured
        # elapsed_time also carries the travel there.
        return (float(rate) * self.model.displacement / 60.0) * command.time_s

    def _calc_last_deposited_volume(
        self, command: commands.Command, process_data: AdditiveProcessData
    ):
        """Calculates deposited volume from screw RPM and elapsed time."""

        deposited_volume, extrusion_rate = self.model.calc_deposited_volume(
            self, command, process_data
        )

        self.last_deposited_volume = deposited_volume
        self.last_extrusion_rate = extrusion_rate
        self._update_screw_rpm(process_data)

    # Model relating volume to RPM
    def _calc_last_extrusion_rate(
        self, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """Calculates the required screw RPM to achieve a target deposited volume."""

        extrusion_rate, deposited_volume = self.model.calc_extrusion_rate(
            self, command, process_data
        )

        self.last_extrusion_rate = extrusion_rate
        self.last_deposited_volume = deposited_volume
        self._update_screw_rpm(process_data)


class MeltPumpExtruder(ScrewExtruder):
    """A special ScrewExtruder where the control value directly specifies deposition volume.

    This model assumes the `extrusion_rate` in a command is a direct
    specification of the volume to be deposited for that command's duration.
    It operates in a relative mode.
    """

    def __init__(
        self,
        settings: MachineSettings = None,
        model: ScrewModel = None,
        options=None,
    ):

        # this will set the model to LinearScrew by default if model = None. We overwrite that below
        super().__init__(settings, model, options=options)

        if model is None:
            model = MeltPumpModel()
        elif not isinstance(MeltPumpModel):
            raise TypeError(
                f"MeltPumpExtruder requires a MeltPumpModel. Received instance of {type(model).__name__} as model."
            )

        self.model = model

    def _commanded_rpm(self):
        # The control value is volume, so the G-code never states a speed.
        return None

    def _commanded_flow(self, process_data: AdditiveProcessData):
        """Flow of a depositing move: volume per length times feed speed."""
        distance = process_data.distance or 0.0
        feed_rate = process_data.feed_rate or 0.0
        if self.last_deposited_volume <= 0.0 or distance <= 0.0 or feed_rate <= 0.0:
            return None
        return self.last_deposited_volume / distance * feed_rate / SECONDS_PER_MINUTE


class StepperExtruder(Extruder):
    """An extruder controlled by filament length, common in FDM/FFF printers.

    This model processes a continuous filament. The `extrusion_rate` control
    value represents the length of filament to feed (in relative mode) or the
    absolute position of the extruder motor (in absolute mode).

    Attributes:
        filament_area (float): The cross-sectional area of the filament,
            calculated from its diameter.
    """

    def __init__(
        self,
        settings: MachineSettings = None,
        filament_area=1.0,
        extrusion_multiplier=1.0,
        options=None,
    ):
        super().__init__(settings, options=options)
        self.filament_area = filament_area
        if self.filament_area < ZERO_TOLERANCE:
            logging.warning("StepperExtruder tool: filament_area is 0.")
        self.extrusion_multiplier = extrusion_multiplier
        # NOTE: the running E position, kept in both modes. last_extrusion_rate
        # holds the last E word, which in relative mode is a length, so an
        # absolute move measured from it used the wrong base.
        self._e_position = 0.0

        # E-axis mode is MODAL: it starts at the firmware/options default
        # (absolute per RepRap/Marlin) and is switched by M82/M83 as the file
        # is processed. It is deliberately NOT forced here — forcing relative
        # made absolute-E files deposit correctly only by cancelling the (then
        # inverted) volume formula, and hid the mode from M82/M83 entirely.

    # Extrudes by specified length
    # Volume is unit of extrusion multiplied by area of filament
    def _calc_last_extrusion_rate(
        self, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """Calculates the filament length required to deposit a given volume."""

        # e = deposit / area
        e = command.deposited_volume / self.filament_area
        e = e / self.extrusion_multiplier
        self._e_position += e

        if self._extrusion_type == ABS_EXTRUSION:
            # absolute: the E word is the new position
            self.last_extrusion_rate = self._e_position
        else:
            # relative: the E word is this move's filament length
            self.last_extrusion_rate = e

        self.last_deposited_volume = command.deposited_volume

    def _calc_last_deposited_volume(
        self, command: commands.Extrude, process_data: AdditiveProcessData
    ):
        """Calculates the deposited volume from a given filament length."""

        if self.relative_extrusion:
            # relative (M83): the E word IS this move's filament length
            # deposit = e * area * multiplier
            length = command.extrusion_rate
        else:
            # absolute (M82): E is a running position, so this move's filament
            # length is the delta from the last E position
            # deposit = (new_e - old_e) * area * multiplier
            length = command.extrusion_rate - self._e_position

        self.last_deposited_volume = (
            length * self.filament_area * self.extrusion_multiplier
        )
        self._e_position += length
        self.last_extrusion_rate = command.extrusion_rate

    def reset_history(self):
        """Resets the extruder state, returning the E position to zero."""
        super().reset_history()
        self._e_position = 0.0

    def process_command(
        self, command: commands.Command, process_data: AdditiveProcessData
    ):
        """Processes a command, presetting the E position on a SetPosition.

        Args:
            command (Command): The command to process.
            process_data (AdditiveProcessData): The data object to populate.

        Returns:
            AdditiveProcessData: The updated process data.
        """
        # NOTE: an ignored E preset leaves the absolute position stale, so the
        # next extrusion deposits a negative volume.
        if (
            isinstance(command, commands.SetPosition)
            and command.extrusion_rate is not None
        ):
            self._e_position = float(command.extrusion_rate)
            self.last_extrusion_rate = self._e_position
        return super().process_command(command, process_data)
